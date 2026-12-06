from collections import deque
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import re
import time
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from src.core.engine import SentimentEngine
from src.core.schemas import MessageInput, PredictionResult
from src.streaming.aggregator import SlidingWindowAggregator
from src.streaming.connectors import ChatConnector, ReplayConnector
from src.streaming.filters import FloodFilter
from src.streaming.schemas import (
    AggregatorConfig,
    FloodFilterConfig,
    ScoredStreamMessage,
    SpikeDetectorConfig,
    SpikeEvent,
    StreamMessage,
    StreamScoringConfig,
    StreamSnapshot,
    StreamSummary,
    TimelinePoint,
    ensure_utc,
)
from src.streaming.spike_detector import SpikeDetector

_URL_RE = re.compile(r"http\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_LATIN_TOKEN_RE = re.compile(
    r"(?<![а-яёА-ЯЁa-zA-Z0-9_])[a-zA-Z0-9_]*[a-zA-Z][a-zA-Z0-9_]*(?:['’-][a-zA-Z0-9_]+)*(?![а-яёА-ЯЁa-zA-Z0-9_])"
)
_CYRILLIC_RE = re.compile(r"[а-яёА-ЯЁ]")
_WHITESPACE_RE = re.compile(r"\s+")


def prepare_text_for_russian_scoring(
    text: str,
    strip_latin: bool = True,
) -> Tuple[str, bool]:
    """
    Готовит временную копию текста для русскоязычной модели без изменения исходного сообщения.

    При strip_latin=True удаляет ссылки, @упоминания и отдельные англоязычные токены/эмоуты
    (например, Twitch-смайлы KEKW, PogChamp, 4Head) и проверяет наличие кириллицы.
    Возвращает кортеж (подготовленный_текст, пригоден_ли_для_ML_оценки).
    """
    candidate = str(text)
    if strip_latin:
        candidate = _URL_RE.sub(" ", candidate)
        candidate = _MENTION_RE.sub(" ", candidate)
        candidate = _LATIN_TOKEN_RE.sub(" ", candidate)
        candidate = _WHITESPACE_RE.sub(" ", candidate).strip()
        return candidate, bool(_CYRILLIC_RE.search(candidate))

    candidate = _WHITESPACE_RE.sub(" ", candidate).strip()
    return candidate, bool(candidate)


class StreamPipeline:
    """Сквозной потоковый пайплайн: запись лога -> фильтрация -> ML-классификация -> окно -> всплески."""

    def __init__(
        self,
        engine: SentimentEngine,
        filter_config: Optional[FloodFilterConfig] = None,
        aggregator_config: Optional[AggregatorConfig] = None,
        spike_config: Optional[SpikeDetectorConfig] = None,
        scoring_config: Optional[StreamScoringConfig] = None,
        recent_limit: int = 100,
        max_recorded_messages: int = 50000,
        log_path: Optional[Path] = None,
    ) -> None:
        if recent_limit < 1:
            raise ValueError("recent_limit must be greater than or equal to 1")
        if max_recorded_messages < 1:
            raise ValueError("max_recorded_messages must be greater than or equal to 1")

        self.engine = engine
        self.flood_filter = FloodFilter(filter_config)
        self.aggregator = SlidingWindowAggregator(aggregator_config)
        self.spike_detector = SpikeDetector(spike_config)
        self.scoring_config = scoring_config or StreamScoringConfig()
        self.recent_limit = int(recent_limit)
        self.max_recorded_messages = int(max_recorded_messages)
        self._log_path: Optional[Path] = Path(log_path) if log_path is not None else None

        self._total_received: int = 0
        self._accepted_count: int = 0
        self._filtered_count: int = 0
        self._non_russian_count: int = 0
        self._low_confidence_count: int = 0
        self._filtered_reasons: Dict[str, int] = {}
        self._cumulative_counts: Dict[str, int] = {
            "positive": 0,
            "neutral": 0,
            "negative": 0,
        }
        self._cumulative_sentiment_sum: float = 0.0
        self._sentiment_scored_count: int = 0

        self._first_recorded_ts: Optional[datetime] = None
        self._recorded_messages: Deque[StreamMessage] = deque(maxlen=self.max_recorded_messages)
        self._scored_history: Deque[ScoredStreamMessage] = deque(maxlen=self.max_recorded_messages)
        self._recent_messages: Deque[ScoredStreamMessage] = deque(maxlen=self.recent_limit)
        self._last_timeline: List[TimelinePoint] = []
        self._last_spikes: List[SpikeEvent] = []
        self._last_latency_ms: float = 0.0

    @property
    def log_path(self) -> Optional[Path]:
        """Путь к файлу автосохранения сырого лога (.jsonl), если он задан."""
        return self._log_path

    def _format_raw_jsonl_line(self, msg: StreamMessage) -> str:
        ts_utc = ensure_utc(msg.timestamp)
        if self._first_recorded_ts is None:
            self._first_recorded_ts = ts_utc
        offset_sec = msg.offset_sec
        if offset_sec is None:
            offset_sec = round(max(0.0, (ts_utc - self._first_recorded_ts).total_seconds()), 6)
        return json.dumps(
            {
                "offset_sec": offset_sec,
                "timestamp": ts_utc.isoformat(),
                "author": msg.author,
                "text": msg.text,
                "source": msg.source,
            },
            ensure_ascii=False,
        )

    def _write_lines_to_disk(self, lines: Sequence[str], mode: str = "a") -> None:
        if self._log_path is None or not lines:
            return
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open(mode=mode, encoding="utf-8") as handle:
            for line in lines:
                handle.write(line + "\n")
            handle.flush()

    def set_log_path(
        self,
        log_path: Optional[Path],
        backfill_existing: bool = True,
    ) -> Optional[Path]:
        """Включает или отключает запись сырого лога сессии в .jsonl-файл на диске."""
        if log_path is None:
            self._log_path = None
            return None

        target = Path(log_path)
        changed = self._log_path != target
        self._log_path = target
        if changed and backfill_existing and self._recorded_messages:
            lines = [self._format_raw_jsonl_line(m) for m in self._recorded_messages]
            self._write_lines_to_disk(lines, mode="w")
        return self._log_path

    def get_recorded_messages(self) -> List[StreamMessage]:
        """Возвращает все сохранённые исходные сообщения текущей сессии без изменений."""
        return list(self._recorded_messages)

    def export_raw_jsonl(self) -> str:
        """Сериализует полный необработанный лог сессии в формат JSONL для ReplayConnector."""
        return "\n".join(self._format_raw_jsonl_line(m) for m in self._recorded_messages)

    def export_scored_csv(self) -> bytes:
        """Экспортирует историю оценённых сообщений в CSV (utf-8-sig) с исходными текстами."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "timestamp",
                "offset_sec",
                "author",
                "source",
                "text",
                "clean_text",
                "label",
                "confidence",
                "sentiment_score",
                "triggers",
                "scoring_note",
            ]
        )
        for item in self._scored_history:
            writer.writerow(
                [
                    ensure_utc(item.timestamp).isoformat(),
                    item.offset_sec if item.offset_sec is not None else "",
                    item.author or "",
                    item.source,
                    item.text,
                    item.clean_text,
                    item.label,
                    item.confidence,
                    item.sentiment_score,
                    ", ".join(item.triggers),
                    item.scoring_note or "",
                ]
            )
        return buf.getvalue().encode("utf-8-sig")

    def reset(self) -> None:
        """Сбрасывает все накопительные счётчики, буферы, лог сессии и состояние детектора."""
        self.flood_filter.reset()
        self.aggregator.reset()
        self.spike_detector.reset()

        self._total_received = 0
        self._accepted_count = 0
        self._filtered_count = 0
        self._non_russian_count = 0
        self._low_confidence_count = 0
        self._filtered_reasons.clear()
        self._cumulative_counts = {
            "positive": 0,
            "neutral": 0,
            "negative": 0,
        }
        self._cumulative_sentiment_sum = 0.0
        self._sentiment_scored_count = 0

        self._first_recorded_ts = None
        self._recorded_messages.clear()
        self._scored_history.clear()
        self._recent_messages.clear()
        self._last_timeline = []
        self._last_spikes = []
        self._last_latency_ms = 0.0

        if self._log_path is not None and self._log_path.is_file():
            self._log_path.write_text("", encoding="utf-8")

    def _build_snapshot(self, total_latency_ms: float) -> StreamSnapshot:
        latest_point = self._last_timeline[-1] if self._last_timeline else None
        avg_sentiment_index = (
            round(self._cumulative_sentiment_sum / self._sentiment_scored_count, 4)
            if self._sentiment_scored_count > 0
            else 0.0
        )
        latest_sentiment_index = (
            latest_point.sentiment_index if latest_point is not None else 0.0
        )
        latest_messages_per_sec = (
            latest_point.messages_per_sec if latest_point is not None else 0.0
        )
        peak_messages_per_sec = max(
            (point.messages_per_sec for point in self._last_timeline),
            default=0.0,
        )

        summary = StreamSummary(
            total_received=self._total_received,
            accepted_count=self._accepted_count,
            filtered_count=self._filtered_count,
            filtered_reasons=dict(self._filtered_reasons),
            counts=dict(self._cumulative_counts),
            avg_sentiment_index=avg_sentiment_index,
            latest_sentiment_index=latest_sentiment_index,
            latest_messages_per_sec=latest_messages_per_sec,
            peak_messages_per_sec=peak_messages_per_sec,
            spike_count=len(self._last_spikes),
            recorded_count=len(self._recorded_messages),
            non_russian_count=self._non_russian_count,
            low_confidence_count=self._low_confidence_count,
        )
        return StreamSnapshot(
            summary=summary,
            latest_point=latest_point,
            timeline=list(self._last_timeline),
            spikes=list(self._last_spikes),
            recent_messages=list(self._recent_messages),
            total_latency_ms=total_latency_ms,
        )

    def _score_accepted_batch(
        self,
        accepted: Sequence[StreamMessage],
    ) -> List[ScoredStreamMessage]:
        prepared = [
            prepare_text_for_russian_scoring(
                msg.text,
                strip_latin=self.scoring_config.ignore_latin_tokens,
            )
            for msg in accepted
        ]

        ml_indices: List[int] = []
        engine_inputs: List[MessageInput] = []
        for idx, (src_msg, (scoring_text, should_score)) in enumerate(zip(accepted, prepared)):
            if should_score:
                ml_indices.append(idx)
                engine_inputs.append(
                    MessageInput(text=scoring_text, timestamp=src_msg.timestamp)
                )

        ml_results_by_idx: Dict[int, PredictionResult] = {}
        if engine_inputs:
            batch_response = self.engine.predict_batch(engine_inputs)
            for orig_idx, pred in zip(ml_indices, batch_response.results):
                ml_results_by_idx[orig_idx] = pred

        min_conf = float(self.scoring_config.min_confidence)
        scored_batch: List[ScoredStreamMessage] = []

        for idx, src_msg in enumerate(accepted):
            pred = ml_results_by_idx.get(idx)
            if pred is None or not pred.clean_text.strip():
                self._non_russian_count += 1
                exclude_flag = self.scoring_config.non_russian_policy == "exclude_from_sentiment"
                scored_msg = ScoredStreamMessage(
                    text=src_msg.text,
                    clean_text="",
                    label="neutral",
                    confidence=0.0,
                    probabilities={"positive": 0.0, "neutral": 1.0, "negative": 0.0},
                    sentiment_score=0.0,
                    triggers=[],
                    timestamp=ensure_utc(src_msg.timestamp),
                    author=src_msg.author,
                    source=src_msg.source,
                    offset_sec=src_msg.offset_sec,
                    latency_ms=pred.latency_ms if pred is not None else 0.0,
                    scoring_note="non_russian",
                    exclude_from_sentiment=exclude_flag,
                )
            elif pred.confidence < min_conf:
                self._low_confidence_count += 1
                scored_msg = ScoredStreamMessage(
                    text=src_msg.text,
                    clean_text=pred.clean_text,
                    label="neutral",
                    confidence=pred.confidence,
                    probabilities=dict(pred.probabilities),
                    sentiment_score=0.0,
                    triggers=list(pred.triggers),
                    timestamp=ensure_utc(pred.timestamp or src_msg.timestamp),
                    author=src_msg.author,
                    source=src_msg.source,
                    offset_sec=src_msg.offset_sec,
                    latency_ms=pred.latency_ms,
                    scoring_note="low_confidence",
                )
            else:
                p_pos = float(pred.probabilities.get("positive", 0.0))
                p_neg = float(pred.probabilities.get("negative", 0.0))
                sentiment_score = round(max(-1.0, min(1.0, p_pos - p_neg)), 4)
                scored_msg = ScoredStreamMessage(
                    text=src_msg.text,
                    clean_text=pred.clean_text,
                    label=pred.label,
                    confidence=pred.confidence,
                    probabilities=dict(pred.probabilities),
                    sentiment_score=sentiment_score,
                    triggers=list(pred.triggers),
                    timestamp=ensure_utc(pred.timestamp or src_msg.timestamp),
                    author=src_msg.author,
                    source=src_msg.source,
                    offset_sec=src_msg.offset_sec,
                    latency_ms=pred.latency_ms,
                    scoring_note=None,
                )

            scored_batch.append(scored_msg)

        return scored_batch

    def ingest(self, messages: Sequence[StreamMessage]) -> StreamSnapshot:
        """Сохраняет исходные сообщения, фильтрует флуд, оценивает и агрегирует батч."""
        msg_list = list(messages)
        if not msg_list:
            return self.snapshot()

        t0 = time.perf_counter()

        raw_lines: List[str] = []
        for raw_msg in msg_list:
            self._recorded_messages.append(raw_msg)
            raw_lines.append(self._format_raw_jsonl_line(raw_msg))
        if self._log_path is not None:
            self._write_lines_to_disk(raw_lines, mode="a")

        filter_result = self.flood_filter.filter_batch(msg_list)

        self._total_received += len(msg_list)
        self._accepted_count += len(filter_result.accepted)
        self._filtered_count += filter_result.dropped_count
        for reason, count in filter_result.dropped_reasons.items():
            self._filtered_reasons[reason] = self._filtered_reasons.get(reason, 0) + count

        if filter_result.accepted:
            scored_batch = self._score_accepted_batch(filter_result.accepted)
            for scored_msg in scored_batch:
                if scored_msg.label in self._cumulative_counts:
                    self._cumulative_counts[scored_msg.label] += 1
                if not scored_msg.exclude_from_sentiment:
                    self._cumulative_sentiment_sum += scored_msg.sentiment_score
                    self._sentiment_scored_count += 1
                self._recent_messages.append(scored_msg)
                self._scored_history.append(scored_msg)

            self.aggregator.add_messages(scored_batch)
            self._last_timeline = self.aggregator.build_timeline()
            self._last_spikes = self.spike_detector.detect(self._last_timeline)

        self._last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return self._build_snapshot(total_latency_ms=self._last_latency_ms)

    def snapshot(self) -> StreamSnapshot:
        """Возвращает текущее состояние пайплайна без добавления новых сообщений."""
        return self._build_snapshot(total_latency_ms=self._last_latency_ms)

    def step(self, connector: ChatConnector, max_messages: int = 100) -> StreamSnapshot:
        """Опрашивает коннектор и при наличии новых сообщений прогоняет их через ingest."""
        messages = connector.poll(max_messages=max_messages)
        if messages:
            return self.ingest(messages)
        return self.snapshot()

    def analyze_log(
        self,
        log_path: Path = ReplayConnector.DEFAULT_DEMO_LOG_PATH,
    ) -> StreamSnapshot:
        """Сбрасывает пайплайн и целиком анализирует записанный лог чата."""
        self.reset()
        connector = ReplayConnector(log_path=log_path)
        messages = connector.read_all()
        return self.ingest(messages)
