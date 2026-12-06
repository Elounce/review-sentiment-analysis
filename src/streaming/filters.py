from bisect import bisect_left, bisect_right, insort
from datetime import datetime, timedelta
import re
from typing import Dict, List, Optional, Sequence

from src.streaming.schemas import (
    FloodFilterConfig,
    FloodFilterResult,
    StreamMessage,
    ensure_utc,
)

_WHITESPACE_RE = re.compile(r"\s+")
_REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}")


def normalize_dedup_key(text: str, collapse_repeats: bool = True) -> str:
    """Строит нормализованный ключ сравнения для дедупликации без изменения исходного текста."""
    normalized = _WHITESPACE_RE.sub(" ", text.strip().lower())
    if collapse_repeats:
        normalized = _REPEATED_CHAR_RE.sub(r"\1\1", normalized)
    return normalized


class FloodFilter:
    """Детерминированный фильтр коротких сообщений, авторского флуда и повторяющегося спама."""

    def __init__(self, config: Optional[FloodFilterConfig] = None) -> None:
        self.config = config or FloodFilterConfig()
        self._max_seen_ts: Optional[datetime] = None
        self._author_history: Dict[str, List[datetime]] = {}
        self._key_history: Dict[str, List[datetime]] = {}

    def reset(self) -> None:
        """Сбрасывает накопленную историю временных меток и watermark."""
        self._max_seen_ts = None
        self._author_history.clear()
        self._key_history.clear()

    @staticmethod
    def _count_in_window(
        history: Optional[List[datetime]],
        lower_exclusive: datetime,
        upper_inclusive: datetime,
    ) -> int:
        if not history:
            return 0
        left = bisect_right(history, lower_exclusive)
        right = bisect_right(history, upper_inclusive)
        return max(0, right - left)

    @staticmethod
    def _prune_store(store: Dict[str, List[datetime]], cutoff: datetime) -> None:
        empty_keys: List[str] = []
        for key, timestamps in store.items():
            idx = bisect_left(timestamps, cutoff)
            if idx > 0:
                del timestamps[:idx]
            if not timestamps:
                empty_keys.append(key)
        for key in empty_keys:
            del store[key]

    def filter_batch(self, messages: Sequence[StreamMessage]) -> FloodFilterResult:
        """Фильтрует батч сообщений в хронологическом порядке по UTC timestamp."""
        if not messages:
            return FloodFilterResult(accepted=[], dropped_count=0, dropped_reasons={})

        ordered = sorted(
            enumerate(messages),
            key=lambda item: (ensure_utc(item[1].timestamp), item[0]),
        )

        accepted: List[StreamMessage] = []
        dropped_reasons: Dict[str, int] = {}
        dropped_count = 0

        if not self.config.enabled:
            for _, msg in ordered:
                if len(msg.text.strip()) == 0:
                    dropped_count += 1
                    dropped_reasons["too_short"] = dropped_reasons.get("too_short", 0) + 1
                    continue
                accepted.append(msg)
            return FloodFilterResult(
                accepted=accepted,
                dropped_count=dropped_count,
                dropped_reasons=dropped_reasons,
            )

        window_delta = timedelta(seconds=self.config.dedup_window_sec)

        for _, msg in ordered:
            t = ensure_utc(msg.timestamp)
            if self._max_seen_ts is None or t > self._max_seen_ts:
                self._max_seen_ts = t

            stripped = msg.text.strip()
            if len(stripped) < self.config.min_text_length:
                dropped_count += 1
                dropped_reasons["too_short"] = dropped_reasons.get("too_short", 0) + 1
                continue

            lower_bound = t - window_delta
            author_key = msg.author.strip() if msg.author is not None else ""
            if author_key:
                author_count = self._count_in_window(
                    self._author_history.get(author_key),
                    lower_bound,
                    t,
                )
                if author_count >= self.config.max_messages_per_author_window:
                    dropped_count += 1
                    dropped_reasons["author_flood"] = (
                        dropped_reasons.get("author_flood", 0) + 1
                    )
                    continue

            dedup_key = normalize_dedup_key(
                msg.text,
                collapse_repeats=self.config.collapse_repeated_chars_for_dedup,
            )
            key_count = self._count_in_window(
                self._key_history.get(dedup_key),
                lower_bound,
                t,
            )
            if key_count >= self.config.max_identical_global:
                dropped_count += 1
                dropped_reasons["duplicate_flood"] = (
                    dropped_reasons.get("duplicate_flood", 0) + 1
                )
                continue

            accepted.append(msg)
            if author_key:
                insort(self._author_history.setdefault(author_key, []), t)
            insort(self._key_history.setdefault(dedup_key, []), t)

        if self._max_seen_ts is not None:
            prune_cutoff = self._max_seen_ts - window_delta
            self._prune_store(self._author_history, prune_cutoff)
            self._prune_store(self._key_history, prune_cutoff)

        return FloodFilterResult(
            accepted=accepted,
            dropped_count=dropped_count,
            dropped_reasons=dropped_reasons,
        )
