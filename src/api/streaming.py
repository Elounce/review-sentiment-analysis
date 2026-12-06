from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Callable, List, Literal, Optional

from fastapi import APIRouter, Body, HTTPException, Request, Response
from pydantic import BaseModel, Field, field_validator, model_validator

from src.core.engine import SentimentEngine
from src.core.preprocess import PROJECT_ROOT
from src.streaming.connectors import (
    ChatConnector,
    ConnectorError,
    ReplayConnector,
    TwitchIRCConnector,
    YouTubeLiveConnector,
)
from src.streaming.pipeline import StreamPipeline
from src.streaming.schemas import (
    AggregatorConfig,
    FloodFilterConfig,
    NonRussianPolicy,
    SpikeDetectorConfig,
    StreamMessage,
    StreamScoringConfig,
    StreamSnapshot,
    ensure_utc,
)


class NoActiveSessionError(RuntimeError):
    """Исключение при попытке выполнить шаг без активной потоковой сессии."""


class StreamMessageInput(BaseModel):
    """Входное сообщение потока для пакетного анализа через REST API."""

    text: str
    timestamp: datetime
    author: Optional[str] = None
    source: str = "api"
    offset_sec: Optional[float] = None

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Текст сообщения не должен быть пустым.")
        return value

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class StreamAnalyzeRequest(BaseModel):
    """Запрос на анализ временной динамики и всплесков в переданном батче сообщений."""

    messages: List[StreamMessageInput] = Field(..., min_length=1)
    window_seconds: float = Field(default=10.0, gt=0.0, le=3600.0)
    step_seconds: float = Field(default=5.0, gt=0.0, le=600.0)
    apply_flood_filter: bool = True
    max_identical_global: int = Field(default=3, ge=1, le=500)
    ignore_latin_tokens: bool = True
    min_confidence: float = Field(default=0.42, ge=0.0, le=1.0)
    non_russian_policy: NonRussianPolicy = "neutral"
    flood_config: Optional[FloodFilterConfig] = None
    spike_config: Optional[SpikeDetectorConfig] = None


class StreamReplayRequest(BaseModel):
    """Параметры оффлайн-анализа демонстрационного лога чата."""

    window_seconds: float = Field(default=10.0, gt=0.0, le=3600.0)
    step_seconds: float = Field(default=5.0, gt=0.0, le=600.0)
    apply_flood_filter: bool = True
    max_identical_global: int = Field(default=3, ge=1, le=500)
    ignore_latin_tokens: bool = True
    min_confidence: float = Field(default=0.42, ge=0.0, le=1.0)
    non_russian_policy: NonRussianPolicy = "neutral"
    flood_config: Optional[FloodFilterConfig] = None
    spike_config: Optional[SpikeDetectorConfig] = None
    max_messages: Optional[int] = Field(default=None, ge=1)


class StreamAnalyzeResponse(StreamSnapshot):
    """Результат потокового анализа с длительностью охваченного интервала."""

    duration_sec: float = 0.0


class StreamSessionStartRequest(BaseModel):
    """Запрос на запуск управляемой потоковой сессии."""

    mode: Literal["replay", "twitch", "youtube"]
    target: Optional[str] = None
    speed: float = Field(default=1.0, gt=0.0, le=50.0)
    replay_loop: bool = False
    anchor_to_now: bool = False
    window_seconds: float = Field(default=10.0, gt=0.0, le=3600.0)
    step_seconds: float = Field(default=5.0, gt=0.0, le=600.0)
    apply_flood_filter: bool = True
    max_identical_global: int = Field(default=3, ge=1, le=500)
    ignore_latin_tokens: bool = True
    min_confidence: float = Field(default=0.42, ge=0.0, le=1.0)
    non_russian_policy: NonRussianPolicy = "neutral"
    flood_config: Optional[FloodFilterConfig] = None
    spike_config: Optional[SpikeDetectorConfig] = None
    save_log: bool = False
    log_path: Optional[str] = None

    @model_validator(mode="after")
    def validate_live_target(self) -> "StreamSessionStartRequest":
        if self.mode in {"twitch", "youtube"} and (
            self.target is None or not self.target.strip()
        ):
            raise ValueError(
                f"Поле 'target' обязательно и не должно быть пустым для режима '{self.mode}'."
            )
        return self


class StreamSessionStepRequest(BaseModel):
    """Параметры очередного шага опроса активного потокового коннектора."""

    max_messages: int = Field(default=100, ge=1, le=1000)
    step_count: Optional[int] = Field(default=None, ge=1, le=1000)


class StreamSessionStatusResponse(BaseModel):
    """Текущее состояние управляемой потоковой сессии."""

    active: bool
    mode: Optional[str] = None
    target: Optional[str] = None
    snapshot: Optional[StreamSnapshot] = None
    error: Optional[str] = None


def _build_pipeline_from_request(
    engine: SentimentEngine,
    req: StreamAnalyzeRequest | StreamReplayRequest | StreamSessionStartRequest,
    log_path: Optional[Path] = None,
) -> StreamPipeline:
    """Создаёт StreamPipeline с общими настройками фильтрации, окна, всплесков и оценки."""
    filter_cfg = (
        req.flood_config.model_copy()
        if req.flood_config is not None
        else FloodFilterConfig(
            enabled=req.apply_flood_filter,
            max_identical_global=req.max_identical_global,
        )
    )
    return StreamPipeline(
        engine=engine,
        filter_config=filter_cfg,
        aggregator_config=AggregatorConfig(
            window_seconds=req.window_seconds,
            step_seconds=req.step_seconds,
        ),
        spike_config=req.spike_config,
        scoring_config=StreamScoringConfig(
            ignore_latin_tokens=req.ignore_latin_tokens,
            min_confidence=req.min_confidence,
            non_russian_policy=req.non_russian_policy,
        ),
        log_path=log_path,
    )


def _compute_duration_sec(snapshot: StreamSnapshot) -> float:
    if snapshot.summary.accepted_count <= 1 or len(snapshot.timeline) < 2:
        return 0.0
    delta = (
        snapshot.timeline[-1].window_end - snapshot.timeline[0].window_end
    ).total_seconds()
    return round(max(0.0, delta), 6)


class StreamSessionManager:
    """Потокобезопасный менеджер управляемых потоковых сессий (Replay / Twitch / YouTube)."""

    def __init__(
        self,
        engine: Optional[SentimentEngine] = None,
        engine_getter: Optional[Callable[[], SentimentEngine]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._engine: Optional[SentimentEngine] = engine
        self._engine_getter: Optional[Callable[[], SentimentEngine]] = engine_getter
        self._connector: Optional[ChatConnector] = None
        self._pipeline: Optional[StreamPipeline] = None
        self._last_pipeline: Optional[StreamPipeline] = None
        self._active: bool = False
        self._mode: Optional[str] = None
        self._target: Optional[str] = None
        self._last_snapshot: Optional[StreamSnapshot] = None
        self._error: Optional[str] = None

    def _resolve_engine(
        self, override: Optional[SentimentEngine] = None
    ) -> SentimentEngine:
        if override is not None:
            return override
        if self._engine_getter is not None:
            return self._engine_getter()
        if self._engine is None:
            self._engine = SentimentEngine()
        return self._engine

    @property
    def is_active(self) -> bool:
        with self._lock:
            return (
                self._active
                and self._connector is not None
                and self._pipeline is not None
            )

    def _close_connector_safely(self) -> None:
        if self._connector is not None:
            try:
                self._connector.close()
            except Exception:
                pass
        if self._pipeline is not None:
            self._last_pipeline = self._pipeline
        self._connector = None
        self._pipeline = None
        self._active = False

    def export_raw_jsonl(self) -> Optional[str]:
        with self._lock:
            target_pipeline = self._pipeline or self._last_pipeline
            if target_pipeline is None or not target_pipeline.get_recorded_messages():
                return None
            return target_pipeline.export_raw_jsonl()

    def export_scored_csv(self) -> Optional[bytes]:
        with self._lock:
            target_pipeline = self._pipeline or self._last_pipeline
            if target_pipeline is None or not target_pipeline.get_recorded_messages():
                return None
            return target_pipeline.export_scored_csv()

    def status(self) -> StreamSessionStatusResponse:
        with self._lock:
            return StreamSessionStatusResponse(
                active=self._active,
                mode=self._mode,
                target=self._target,
                snapshot=self._last_snapshot,
                error=self._error,
            )

    def start(
        self,
        config: StreamSessionStartRequest,
        engine: Optional[SentimentEngine] = None,
    ) -> StreamSessionStatusResponse:
        with self._lock:
            self.stop()
            eng = self._resolve_engine(engine)
            if not eng.is_loaded:
                raise FileNotFoundError(
                    "Модель не загружена. Сначала обучите модель: python src/train.py"
                )

            connector: ChatConnector
            resolved_target: str
            if config.mode == "replay":
                log_path = (
                    Path(config.target.strip())
                    if (config.target is not None and config.target.strip())
                    else ReplayConnector.DEFAULT_DEMO_LOG_PATH
                )
                resolved_target = str(log_path)
                connector = ReplayConnector(
                    log_path=log_path,
                    speed=config.speed,
                    anchor_to_now=config.anchor_to_now,
                    loop=config.replay_loop,
                )
            elif config.mode == "twitch":
                assert config.target is not None
                connector = TwitchIRCConnector(channel=config.target.strip())
                resolved_target = connector.channel
            else:
                assert config.target is not None
                connector = YouTubeLiveConnector(video_id_or_url=config.target.strip())
                resolved_target = connector.video_id

            resolved_log_path: Optional[Path] = None
            if config.log_path and config.log_path.strip():
                resolved_log_path = Path(config.log_path.strip())
            elif config.save_log:
                ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                resolved_log_path = (
                    PROJECT_ROOT / "data" / "logs" / f"stream_{config.mode}_{ts_tag}.jsonl"
                )

            pipeline = _build_pipeline_from_request(
                engine=eng,
                req=config,
                log_path=resolved_log_path,
            )

            try:
                connector.connect()
            except ConnectorError as exc:
                try:
                    connector.close()
                except Exception:
                    pass
                self._connector = None
                self._pipeline = None
                self._active = False
                self._mode = config.mode
                self._target = resolved_target
                self._error = str(exc)
                raise

            self._connector = connector
            self._pipeline = pipeline
            self._active = True
            self._mode = config.mode
            self._target = resolved_target
            self._last_snapshot = pipeline.snapshot()
            self._error = None
            return self.status()

    def step(
        self,
        max_messages: int = 100,
        step_count: Optional[int] = None,
    ) -> StreamSnapshot:
        with self._lock:
            if not self._active or self._connector is None or self._pipeline is None:
                raise NoActiveSessionError("Нет активной потоковой сессии.")

            if not self._pipeline.engine.is_loaded:
                raise FileNotFoundError(
                    "Модель не загружена. Сначала обучите модель: python src/train.py"
                )

            try:
                if step_count is not None and isinstance(
                    self._connector, ReplayConnector
                ):
                    msgs = self._connector.poll_step(count=step_count)
                    snapshot = (
                        self._pipeline.ingest(msgs)
                        if msgs
                        else self._pipeline.snapshot()
                    )
                else:
                    snapshot = self._pipeline.step(
                        self._connector, max_messages=max_messages
                    )
            except ConnectorError as exc:
                self._error = str(exc)
                self._close_connector_safely()
                raise

            self._last_snapshot = snapshot
            self._error = None
            return snapshot

    def stop(self) -> StreamSessionStatusResponse:
        with self._lock:
            self._close_connector_safely()
            return self.status()


def _get_engine(request: Request) -> SentimentEngine:
    eng = getattr(request.app.state, "engine", None)
    if eng is None:
        eng = SentimentEngine()
        request.app.state.engine = eng
    return eng


def _ensure_engine_loaded(engine: SentimentEngine) -> None:
    if not engine.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Модель не загружена ({engine.model_path}, {engine.vectorizer_path}). "
                "Сначала обучите модель: python src/train.py"
            ),
        )


def _get_stream_manager(request: Request) -> StreamSessionManager:
    manager = getattr(request.app.state, "stream_manager", None)
    if manager is None:
        manager = StreamSessionManager(
            engine_getter=lambda: _get_engine(request),
        )
        request.app.state.stream_manager = manager
    return manager


router = APIRouter(prefix="/api/v1/stream", tags=["streaming"])


@router.post(
    "/analyze",
    response_model=StreamAnalyzeResponse,
    summary="Анализ временной динамики тональности и всплесков в батче сообщений",
)
def analyze_stream(
    payload: StreamAnalyzeRequest,
    request: Request,
) -> StreamAnalyzeResponse:
    engine = _get_engine(request)
    _ensure_engine_loaded(engine)

    stream_messages = [
        StreamMessage(
            text=item.text,
            timestamp=item.timestamp,
            author=item.author,
            source=item.source,
            offset_sec=item.offset_sec,
        )
        for item in payload.messages
    ]

    pipeline = _build_pipeline_from_request(engine=engine, req=payload)
    try:
        snapshot = pipeline.ingest(stream_messages)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return StreamAnalyzeResponse(
        **snapshot.model_dump(),
        duration_sec=_compute_duration_sec(snapshot),
    )


@router.post(
    "/replay",
    response_model=StreamAnalyzeResponse,
    summary="Оффлайн-воспроизведение и анализ демонстрационного лога чата",
)
def replay_stream(
    request: Request,
    payload: Optional[StreamReplayRequest] = Body(default=None),
) -> StreamAnalyzeResponse:
    engine = _get_engine(request)
    _ensure_engine_loaded(engine)

    req = payload or StreamReplayRequest()
    log_path = ReplayConnector.DEFAULT_DEMO_LOG_PATH
    if not log_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Демонстрационный лог чата не найден: {log_path}",
        )

    connector = ReplayConnector(log_path=log_path)
    try:
        messages = connector.read_all()
    except ConnectorError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        connector.close()

    if req.max_messages is not None:
        messages = messages[: req.max_messages]

    pipeline = _build_pipeline_from_request(engine=engine, req=req)
    try:
        snapshot = pipeline.ingest(messages)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return StreamAnalyzeResponse(
        **snapshot.model_dump(),
        duration_sec=_compute_duration_sec(snapshot),
    )


@router.get(
    "/status",
    response_model=StreamSessionStatusResponse,
    summary="Получение статуса текущей потоковой сессии",
)
def stream_status(request: Request) -> StreamSessionStatusResponse:
    manager = _get_stream_manager(request)
    return manager.status()


@router.post(
    "/session/start",
    response_model=StreamSessionStatusResponse,
    summary="Запуск потоковой сессии (Replay / Twitch / YouTube)",
)
def start_stream_session(
    payload: StreamSessionStartRequest,
    request: Request,
) -> StreamSessionStatusResponse:
    engine = _get_engine(request)
    _ensure_engine_loaded(engine)
    manager = _get_stream_manager(request)

    try:
        return manager.start(payload, engine=engine)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ConnectorError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post(
    "/session/step",
    response_model=StreamSessionStatusResponse,
    summary="Выполнение шага опроса активного потокового коннектора",
)
def step_stream_session(
    request: Request,
    payload: Optional[StreamSessionStepRequest] = Body(default=None),
) -> StreamSessionStatusResponse:
    engine = _get_engine(request)
    _ensure_engine_loaded(engine)
    manager = _get_stream_manager(request)

    if not manager.is_active:
        raise HTTPException(status_code=409, detail="Нет активной потоковой сессии.")

    req = payload or StreamSessionStepRequest()
    try:
        manager.step(max_messages=req.max_messages, step_count=req.step_count)
    except NoActiveSessionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ConnectorError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return manager.status()


@router.post(
    "/session/stop",
    response_model=StreamSessionStatusResponse,
    summary="Остановка активной потоковой сессии",
)
def stop_stream_session(request: Request) -> StreamSessionStatusResponse:
    manager = _get_stream_manager(request)
    return manager.stop()


@router.get(
    "/log/jsonl",
    summary="Скачивание полного сырого лога чата текущей или завершённой сессии (.jsonl)",
)
def download_stream_log_jsonl(request: Request) -> Response:
    manager = _get_stream_manager(request)
    content = manager.export_raw_jsonl()
    if content is None:
        raise HTTPException(status_code=404, detail="Записанный лог сессии пуст или отсутствует.")
    return Response(
        content=content.encode("utf-8"),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="stream_chat_log.jsonl"'},
    )


@router.get(
    "/log/csv",
    summary="Скачивание результатов анализа потоковой сессии (.csv)",
)
def download_stream_log_csv(request: Request) -> Response:
    manager = _get_stream_manager(request)
    content = manager.export_scored_csv()
    if content is None:
        raise HTTPException(status_code=404, detail="Нет данных потоковой сессии для экспорта.")
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="stream_sentiment_results.csv"'},
    )
