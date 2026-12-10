from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Body, FastAPI, HTTPException, Request

from src.api.streaming import StreamSessionManager, router as streaming_router
from src.core.engine import SentimentEngine
from src.core.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    FeedbackRequest,
    FeedbackResponse,
    MessageInput,
    ModelInfoResponse,
    PredictionResult,
    RetrainRequest,
    RetrainResponse,
)
from src.core.trainer import train_model


def create_app(engine: Optional[SentimentEngine] = None) -> FastAPI:
    """Фабрика FastAPI-приложения с подключаемым экземпляром SentimentEngine."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        if getattr(fastapi_app.state, "engine", None) is None:
            fastapi_app.state.engine = SentimentEngine()
        try:
            yield
        finally:
            manager = getattr(fastapi_app.state, "stream_manager", None)
            if manager is not None:
                manager.stop()

    fastapi_app = FastAPI(
        title="Проектирование высокоскоростной системы анализа тональности текстов для пакетной и потоковой обработки сообщений",
        description=(
            "Универсальный REST API для пакетной и потоковой классификации тональности текстов "
            "на базе наивного байесовского классификатора и линейных моделей Scikit-Learn."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    fastapi_app.state.engine = engine

    def get_engine(request: Request) -> SentimentEngine:
        eng = getattr(request.app.state, "engine", None)
        if eng is None:
            eng = SentimentEngine()
            request.app.state.engine = eng
        return eng

    def _resolve_app_engine() -> SentimentEngine:
        eng = getattr(fastapi_app.state, "engine", None)
        if eng is None:
            eng = SentimentEngine()
            fastapi_app.state.engine = eng
        return eng

    fastapi_app.state.stream_manager = StreamSessionManager(
        engine=engine,
        engine_getter=_resolve_app_engine,
    )

    @fastapi_app.get("/health", summary="Проверка работоспособности сервиса")
    def health(request: Request):
        eng = get_engine(request)
        return {
            "status": "ok" if eng.is_loaded else "degraded",
            "model_loaded": eng.is_loaded,
        }

    @fastapi_app.get(
        "/api/v1/model-info",
        response_model=ModelInfoResponse,
        summary="Метаданные текущей модели и метрики кросс-валидации",
    )
    def model_info(request: Request) -> ModelInfoResponse:
        return get_engine(request).get_info()

    @fastapi_app.post(
        "/api/v1/predict",
        response_model=PredictionResult,
        summary="Классификация одного сообщения",
    )
    def predict(payload: MessageInput, request: Request) -> PredictionResult:
        eng = get_engine(request)
        try:
            return eng.predict(payload)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @fastapi_app.post(
        "/api/v1/predict-batch",
        response_model=BatchPredictResponse,
        summary="Пакетная классификация списка сообщений",
    )
    def predict_batch(payload: BatchPredictRequest, request: Request) -> BatchPredictResponse:
        eng = get_engine(request)
        try:
            return eng.predict_batch(payload.messages)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @fastapi_app.post(
        "/api/v1/feedback",
        response_model=FeedbackResponse,
        summary="Сохранение исправленной пользователем разметки",
    )
    def save_feedback(payload: FeedbackRequest, request: Request) -> FeedbackResponse:
        eng = get_engine(request)
        total = eng.save_feedback(
            text=payload.text,
            correct_label=payload.correct_label,
            original_label=payload.original_label,
        )
        return FeedbackResponse(status="saved", feedback_count=total)

    @fastapi_app.post(
        "/api/v1/retrain",
        response_model=RetrainResponse,
        summary="Переобучение модели с настраиваемыми параметрами и горячая перезагрузка весов",
    )
    def retrain(
        request: Request,
        payload: Optional[RetrainRequest] = Body(default=None),
    ) -> RetrainResponse:
        eng = get_engine(request)
        req = payload or RetrainRequest()
        train_model(
            models_dir=eng.model_path.parent,
            preprocessing_profile=req.preprocessing_profile,
            algorithm=req.algorithm,
            use_char_ngrams=req.use_char_ngrams,
            use_stopwords=req.use_stopwords,
            calibrate=req.calibrate,
            alpha=req.alpha,
            c_value=req.c_value,
            max_features=req.max_features,
            ngram_max=req.ngram_max,
            filter_non_russian=req.filter_non_russian,
        )
        eng.preprocessing_profile = req.preprocessing_profile
        eng.reload()
        return RetrainResponse(status="retrained", model_info=eng.get_info())

    fastapi_app.include_router(streaming_router)

    return fastapi_app


app = create_app()
