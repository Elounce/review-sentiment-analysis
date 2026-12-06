from datetime import datetime
import math
from typing import Dict, List, Optional, Sequence

from src.streaming.schemas import (
    SpikeDetectorConfig,
    SpikeEvent,
    SpikeKind,
    TimelinePoint,
)

_KIND_LABELS: Dict[SpikeKind, str] = {
    "positive_surge": "Всплеск позитива",
    "negative_surge": "Волна негатива",
    "volume_surge": "Всплеск активности",
}


class SpikeDetector:
    """Каузальный детектор всплесков тональности и скорости потока."""

    def __init__(self, config: Optional[SpikeDetectorConfig] = None) -> None:
        self.config = config or SpikeDetectorConfig()
        self._last_triggered: Dict[SpikeKind, datetime] = {}

    def reset(self) -> None:
        """Сбрасывает историю срабатываний cooldown."""
        self._last_triggered.clear()

    def evaluate_point(
        self,
        point: TimelinePoint,
        history: Sequence[TimelinePoint],
    ) -> Optional[SpikeEvent]:
        """Оценивает текущую точку относительно предшествующей базовой истории."""
        baseline = list(history[-self.config.baseline_points :])
        if (
            len(baseline) < self.config.min_baseline_points
            or point.message_count < self.config.min_messages_in_window
        ):
            return None

        rates = [p.messages_per_sec for p in baseline]
        rate_mean = sum(rates) / len(rates)
        rate_var = sum((r - rate_mean) ** 2 for r in rates) / len(rates)
        rate_std = max(math.sqrt(rate_var), self.config.std_floor)
        rate_z = (point.messages_per_sec - rate_mean) / rate_std
        rate_ratio = point.messages_per_sec / max(rate_mean, 0.1)
        is_rate_spike = (
            rate_z >= self.config.rate_z_threshold
            and rate_ratio >= self.config.rate_ratio_threshold
        )

        sent_mean = sum(p.sentiment_index for p in baseline) / len(baseline)
        sent_delta = point.sentiment_index - sent_mean
        is_positive_shift = (
            point.sentiment_index >= self.config.positive_sentiment_floor
            and sent_delta >= self.config.sentiment_delta_threshold
        )
        is_negative_shift = (
            point.sentiment_index <= self.config.negative_sentiment_ceiling
            and sent_delta <= -self.config.sentiment_delta_threshold
        )

        kind: Optional[SpikeKind] = None
        if is_positive_shift and (
            is_rate_spike or sent_delta >= self.config.sentiment_delta_threshold * 1.5
        ):
            kind = "positive_surge"
        elif is_negative_shift and (
            is_rate_spike or sent_delta <= -self.config.sentiment_delta_threshold * 1.5
        ):
            kind = "negative_surge"
        elif is_rate_spike:
            kind = "volume_surge"
        else:
            return None

        last_ts = self._last_triggered.get(kind)
        if (
            last_ts is not None
            and (point.window_end - last_ts).total_seconds() < self.config.cooldown_seconds
        ):
            return None

        self._last_triggered[kind] = point.window_end
        severity = round(max(rate_z, abs(sent_delta) * 4.0), 3)
        baseline_rate = round(rate_mean, 4)
        baseline_sent = round(sent_mean, 4)

        summary = (
            f"{_KIND_LABELS[kind]}: {point.messages_per_sec:.2f} сообщ/с "
            f"(база {baseline_rate:.2f}), индекс {point.sentiment_index:+.2f} "
            f"(база {baseline_sent:+.2f})"
        )

        return SpikeEvent(
            timestamp=point.window_end,
            kind=kind,
            severity=severity,
            messages_per_sec=point.messages_per_sec,
            baseline_messages_per_sec=baseline_rate,
            sentiment_index=point.sentiment_index,
            baseline_sentiment_index=baseline_sent,
            message_count=point.message_count,
            triggers=list(point.top_triggers),
            summary=summary,
        )

    def detect(self, timeline: Sequence[TimelinePoint]) -> List[SpikeEvent]:
        """Последовательно оценивает весь временной ряд и возвращает всплески."""
        self.reset()
        events: List[SpikeEvent] = []
        for idx, point in enumerate(timeline):
            event = self.evaluate_point(point, timeline[:idx])
            if event is not None:
                events.append(event)
        return events
