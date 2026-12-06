from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

SentimentLabel = Literal["positive", "neutral", "negative"]
SpikeKind = Literal["positive_surge", "negative_surge", "volume_surge"]
StreamSource = Literal["replay", "twitch", "youtube", "api", "custom"]
NonRussianPolicy = Literal["neutral", "exclude_from_sentiment"]


def ensure_utc(dt: Optional[datetime]) -> datetime:
    """Нормализует временную метку к timezone-aware UTC."""
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class StreamMessage(BaseModel):
    """Входное сообщение потока с обязательной временной меткой UTC."""

    text: str = Field(..., min_length=1)
    timestamp: datetime
    author: Optional[str] = None
    source: str = "replay"
    offset_sec: Optional[float] = None

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Текст сообщения не должен быть пустым.")
        return value

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class ScoredStreamMessage(BaseModel):
    """Сообщение потока после ML-классификации и расчёта индекса тональности."""

    text: str
    clean_text: str
    label: SentimentLabel
    confidence: float
    probabilities: Dict[str, float]
    sentiment_score: float
    triggers: List[str]
    timestamp: datetime
    author: Optional[str] = None
    source: str = "replay"
    offset_sec: Optional[float] = None
    latency_ms: float
    scoring_note: Optional[str] = None
    exclude_from_sentiment: bool = False

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class StreamScoringConfig(BaseModel):
    """Параметры фильтрации нецелевых токенов и порога уверенности при потоковой оценке."""

    ignore_latin_tokens: bool = True
    min_confidence: float = Field(default=0.42, ge=0.0, le=1.0)
    non_russian_policy: NonRussianPolicy = "neutral"


class FloodFilterConfig(BaseModel):
    """Параметры защиты от флуда и слишком коротких сообщений."""

    enabled: bool = True
    min_text_length: int = Field(default=2, ge=1)
    dedup_window_sec: float = Field(default=5.0, gt=0.0)
    max_identical_global: int = Field(default=3, ge=1)
    max_messages_per_author_window: int = Field(default=5, ge=1)
    collapse_repeated_chars_for_dedup: bool = True


class FloodFilterResult(BaseModel):
    """Результат работы фильтра флуда на батче сообщений."""

    accepted: List[StreamMessage]
    dropped_count: int
    dropped_reasons: Dict[str, int] = Field(default_factory=dict)


class AggregatorConfig(BaseModel):
    """Конфигурация скользящего временного окна."""

    window_seconds: float = Field(default=10.0, gt=0.0, le=3600.0)
    step_seconds: float = Field(default=5.0, gt=0.0, le=600.0)
    max_history_messages: int = Field(default=5000, ge=100)
    top_triggers_limit: int = Field(default=5, ge=1, le=20)


class TimelinePoint(BaseModel):
    """Агрегированная точка временного ряда на окне (window_start, window_end]."""

    window_start: datetime
    window_end: datetime
    window_seconds: float
    message_count: int
    messages_per_sec: float
    sentiment_index: float
    positive_ratio: float
    neutral_ratio: float
    negative_ratio: float
    counts: Dict[str, int]
    top_triggers: List[str]

    @field_validator("window_start", "window_end")
    @classmethod
    def normalize_window_bounds_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class SpikeDetectorConfig(BaseModel):
    """Параметры детектора всплесков активности и тональности."""

    baseline_points: int = Field(default=12, ge=2, le=200)
    min_baseline_points: int = Field(default=4, ge=2, le=50)
    min_messages_in_window: int = Field(default=5, ge=1)
    rate_z_threshold: float = Field(default=2.0, gt=0.0)
    rate_ratio_threshold: float = Field(default=1.8, ge=1.0)
    sentiment_delta_threshold: float = Field(default=0.25, gt=0.0, le=2.0)
    positive_sentiment_floor: float = Field(default=0.20, ge=-1.0, le=1.0)
    negative_sentiment_ceiling: float = Field(default=-0.20, ge=-1.0, le=1.0)
    cooldown_seconds: float = Field(default=10.0, ge=0.0)
    std_floor: float = Field(default=0.05, gt=0.0)


class SpikeEvent(BaseModel):
    """Зафиксированный всплеск (хайлайт позитива, волна негатива или скачок скорости)."""

    timestamp: datetime
    kind: SpikeKind
    severity: float
    messages_per_sec: float
    baseline_messages_per_sec: float
    sentiment_index: float
    baseline_sentiment_index: float
    message_count: int
    triggers: List[str]
    summary: str

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class StreamSummary(BaseModel):
    """Сводная статистика потоковой сессии."""

    total_received: int
    accepted_count: int
    filtered_count: int
    filtered_reasons: Dict[str, int]
    counts: Dict[str, int]
    avg_sentiment_index: float
    latest_sentiment_index: float
    latest_messages_per_sec: float
    peak_messages_per_sec: float
    spike_count: int
    recorded_count: int = 0
    non_russian_count: int = 0
    low_confidence_count: int = 0


class StreamSnapshot(BaseModel):
    """Актуальное состояние потокового пайплайна для UI и REST API."""

    summary: StreamSummary
    latest_point: Optional[TimelinePoint] = None
    timeline: List[TimelinePoint]
    spikes: List[SpikeEvent]
    recent_messages: List[ScoredStreamMessage]
    total_latency_ms: float
