from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

ModelAlgorithm = Literal[
    "multinomial_nb",
    "complement_nb",
    "bernoulli_nb",
    "logistic_regression",
    "linear_svc",
    "ensemble_nb_lr",
]


class MessageInput(BaseModel):
    """Входное сообщение для классификации эмоциональной окраски."""

    text: str = Field(..., description="Исходный текст сообщения")
    timestamp: Optional[datetime] = Field(
        default=None,
        description="Опциональная временная метка сообщения для потокового анализа",
    )

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Текст сообщения не должен быть пустым.")
        return value


class PredictionResult(BaseModel):
    """Результат классификации одного сообщения."""

    text: str
    clean_text: str
    label: str
    confidence: float
    probabilities: Dict[str, float]
    triggers: List[str]
    timestamp: Optional[datetime] = None
    latency_ms: float


class BatchPredictRequest(BaseModel):
    """Запрос на пакетную классификацию списка сообщений."""

    messages: List[MessageInput] = Field(..., min_length=1)


class BatchPredictResponse(BaseModel):
    """Результат пакетной классификации со сводной статистикой."""

    results: List[PredictionResult]
    summary: Dict[str, int]
    total: int
    total_latency_ms: float


class FeedbackRequest(BaseModel):
    """Запрос на сохранение пользовательского исправления ошибки модели."""

    text: str
    correct_label: str
    original_label: str

    @field_validator("text")
    @classmethod
    def validate_feedback_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Текст отзыва не должен быть пустым.")
        return value

    @field_validator("correct_label", "original_label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        allowed = {"positive", "neutral", "negative"}
        if value not in allowed:
            raise ValueError(f"Недопустимая метка класса: {value}. Ожидается: {sorted(allowed)}")
        return value


class FeedbackResponse(BaseModel):
    """Ответ после записи обратной связи."""

    status: str
    feedback_count: int


class ModelInfoResponse(BaseModel):
    """Информация о загруженной модели и метриках её обучения."""

    model_loaded: bool
    algorithm: Optional[str] = None
    preprocessing_profile: Optional[str] = None
    classes: List[str] = Field(default_factory=list)
    vocab_size: int = 0
    dataset_size: Optional[int] = None
    cv_f1_macro_mean: Optional[float] = None
    cv_f1_macro_std: Optional[float] = None
    trained_at: Optional[str] = None
    feedback_count: int = 0
    metadata: Optional[Dict[str, object]] = None


class RetrainRequest(BaseModel):
    """Параметры переобучения модели классификации тональности."""

    algorithm: ModelAlgorithm = "multinomial_nb"
    preprocessing_profile: Literal["nb_default", "minimal"] = "nb_default"
    use_char_ngrams: bool = True
    use_stopwords: bool = False
    calibrate: bool = True
    alpha: float = Field(default=0.1, gt=0.0, le=10.0)
    c_value: float = Field(default=1.5, gt=0.0, le=20.0)
    max_features: int = Field(default=25000, ge=1000, le=100000)
    ngram_max: int = Field(default=2, ge=1, le=3)
    filter_non_russian: bool = True


class RetrainResponse(BaseModel):
    """Ответ после запуска переобучения модели."""

    status: str
    model_info: ModelInfoResponse
