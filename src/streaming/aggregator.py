from bisect import bisect_right
from collections import Counter
from datetime import datetime, timedelta
from typing import List, Optional, Sequence, Tuple

from src.streaming.schemas import (
    AggregatorConfig,
    ScoredStreamMessage,
    TimelinePoint,
    ensure_utc,
)


class SlidingWindowAggregator:
    """Агрегатор временных рядов по скользящему окну (window_start, window_end]."""

    def __init__(self, config: Optional[AggregatorConfig] = None) -> None:
        self.config = config or AggregatorConfig()
        self._entries: List[Tuple[datetime, int, ScoredStreamMessage]] = []
        self._timestamps: List[datetime] = []
        self._seq: int = 0

    def reset(self) -> None:
        """Очищает буфер сообщений."""
        self._entries.clear()
        self._timestamps.clear()
        self._seq = 0

    def add_messages(self, messages: Sequence[ScoredStreamMessage]) -> None:
        """Добавляет сообщения с сохранением хронологического порядка и лимита истории."""
        if not messages:
            return

        for msg in messages:
            ts = ensure_utc(msg.timestamp)
            entry = (ts, self._seq, msg)
            self._seq += 1
            if not self._timestamps or ts >= self._timestamps[-1]:
                self._entries.append(entry)
                self._timestamps.append(ts)
            else:
                idx = bisect_right(self._timestamps, ts)
                self._entries.insert(idx, entry)
                self._timestamps.insert(idx, ts)

        max_hist = self.config.max_history_messages
        if len(self._entries) > max_hist:
            self._entries = self._entries[-max_hist:]
            self._timestamps = self._timestamps[-max_hist:]

    def compute_point(self, window_end: datetime) -> TimelinePoint:
        """Вычисляет агрегированные метрики для окна (window_end - W, window_end]."""
        end_utc = ensure_utc(window_end)
        start_utc = end_utc - timedelta(seconds=self.config.window_seconds)

        left = bisect_right(self._timestamps, start_utc)
        right = bisect_right(self._timestamps, end_utc)
        in_win = [self._entries[i][2] for i in range(left, right)]

        message_count = len(in_win)
        messages_per_sec = round(message_count / self.config.window_seconds, 4)

        counts = {"positive": 0, "neutral": 0, "negative": 0}
        if message_count == 0:
            return TimelinePoint(
                window_start=start_utc,
                window_end=end_utc,
                window_seconds=self.config.window_seconds,
                message_count=0,
                messages_per_sec=messages_per_sec,
                sentiment_index=0.0,
                positive_ratio=0.0,
                neutral_ratio=0.0,
                negative_ratio=0.0,
                counts=counts,
                top_triggers=[],
            )

        sentiment_sum = 0.0
        scored_count = 0
        trigger_counts: Counter[str] = Counter()
        for msg in in_win:
            if msg.label in counts:
                counts[msg.label] += 1
            for trigger in msg.triggers:
                trigger_counts[trigger] += 1
            if not msg.exclude_from_sentiment:
                sentiment_sum += msg.sentiment_score
                scored_count += 1

        if scored_count > 0:
            sentiment_index = round(sentiment_sum / scored_count, 4)
            scored_msgs = [msg for msg in in_win if not msg.exclude_from_sentiment]
            scored_counts = {"positive": 0, "neutral": 0, "negative": 0}
            for msg in scored_msgs:
                if msg.label in scored_counts:
                    scored_counts[msg.label] += 1
            positive_ratio = round(scored_counts["positive"] / scored_count, 4)
            neutral_ratio = round(scored_counts["neutral"] / scored_count, 4)
            negative_ratio = round(scored_counts["negative"] / scored_count, 4)
        else:
            sentiment_index = 0.0
            positive_ratio = 0.0
            neutral_ratio = 0.0
            negative_ratio = 0.0

        top_triggers = [
            token
            for token, _ in sorted(
                trigger_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )[: self.config.top_triggers_limit]
        ]

        return TimelinePoint(
            window_start=start_utc,
            window_end=end_utc,
            window_seconds=self.config.window_seconds,
            message_count=message_count,
            messages_per_sec=messages_per_sec,
            sentiment_index=sentiment_index,
            positive_ratio=positive_ratio,
            neutral_ratio=neutral_ratio,
            negative_ratio=negative_ratio,
            counts=counts,
            top_triggers=top_triggers,
        )

    def build_timeline(
        self,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> List[TimelinePoint]:
        """Строит равномерный временной ряд точек от start до end с шагом step_seconds."""
        if not self._entries:
            return []

        t_start = ensure_utc(start) if start is not None else self._timestamps[0]
        t_end = ensure_utc(end) if end is not None else self._timestamps[-1]

        if t_end < t_start:
            return []

        points: List[TimelinePoint] = []
        step_sec = self.config.step_seconds
        step_idx = 0
        last_t = t_start
        t = t_start

        while t <= t_end:
            points.append(self.compute_point(t))
            last_t = t
            step_idx += 1
            t = t_start + timedelta(seconds=step_idx * step_sec)

        if (t_end - last_t).total_seconds() > 1e-6:
            points.append(self.compute_point(t_end))

        return points
