import csv
import json
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd

from .preprocess import PROJECT_ROOT, PreprocessingProfile, clean
from .schemas import (
    BatchPredictResponse,
    MessageInput,
    ModelInfoResponse,
    PredictionResult,
)
from .trainer import compute_vocab_size

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "nb_model.pkl"
DEFAULT_VECTORIZER_PATH = PROJECT_ROOT / "models" / "vectorizer.pkl"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"
DEFAULT_FEEDBACK_PATH = PROJECT_ROOT / "data" / "feedback.csv"


class SentimentEngine:
    """
    Ядро классификации эмоциональной окраски сообщений.

    Инкапсулирует загрузку весов, предобработку по профилю, одиночный и пакетный
    инференс со сквозным пробросом timestamp, извлечение слов-триггеров и
    сохранение обратной связи.
    """

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        vectorizer_path: Path = DEFAULT_VECTORIZER_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
        feedback_path: Path = DEFAULT_FEEDBACK_PATH,
        preprocessing_profile: Optional[PreprocessingProfile] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.vectorizer_path = Path(vectorizer_path)
        self.metadata_path = Path(metadata_path)
        self.feedback_path = Path(feedback_path)
        self._explicit_profile = preprocessing_profile is not None
        self.preprocessing_profile: PreprocessingProfile = preprocessing_profile or "nb_default"

        self._lock = threading.RLock()
        self.model = None
        self.vectorizer = None
        self.metadata: Optional[Dict[str, object]] = None

        self.reload()

    @property
    def is_loaded(self) -> bool:
        """Проверяет, загружены ли модель и векторизатор в память."""
        with self._lock:
            return self.model is not None and self.vectorizer is not None

    def reload(self) -> bool:
        """Перезагружает веса модели, векторизатор и метаданные с диска."""
        with self._lock:
            if not self.model_path.is_file() or not self.vectorizer_path.is_file():
                self.model = None
                self.vectorizer = None
                self.metadata = None
                return False

            self.model = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vectorizer_path)

            if self.metadata_path.is_file():
                try:
                    self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                except Exception:
                    self.metadata = None
            else:
                self.metadata = None

            if not self._explicit_profile and isinstance(self.metadata, dict):
                meta_profile = self.metadata.get("preprocessing_profile")
                if meta_profile in ("nb_default", "minimal"):
                    self.preprocessing_profile = meta_profile

            return True

    def _ensure_loaded(self) -> None:
        if not self.is_loaded:
            raise FileNotFoundError(
                f"Артефакты модели не найдены ({self.model_path}, {self.vectorizer_path}). "
                "Сначала обучите модель: python src/train.py"
            )

    def _normalize_message(self, item: Union[str, MessageInput]) -> MessageInput:
        if isinstance(item, MessageInput):
            return item
        return MessageInput(text=str(item))

    @staticmethod
    def _extract_class_weights(estimator, class_idx: int) -> Optional[np.ndarray]:
        """Извлекает вектор весов признаков для линейных, байесовских, калиброванных и ансамблевых моделей."""
        if hasattr(estimator, "feature_log_prob_"):
            return np.asarray(estimator.feature_log_prob_[class_idx], dtype=float)
        if hasattr(estimator, "coef_"):
            coef = np.asarray(estimator.coef_, dtype=float)
            return coef[class_idx] if coef.shape[0] > 1 else coef[0]
        if hasattr(estimator, "calibrated_classifiers_") and estimator.calibrated_classifiers_:
            collected = []
            for cal in estimator.calibrated_classifiers_:
                inner = getattr(cal, "estimator", None) or getattr(cal, "base_estimator", None)
                if inner is not None:
                    w = SentimentEngine._extract_class_weights(inner, class_idx)
                    if w is not None:
                        collected.append(w)
            if collected:
                return np.mean(collected, axis=0)
        if hasattr(estimator, "estimators_") and estimator.estimators_:
            collected = []
            for inner in estimator.estimators_:
                w = SentimentEngine._extract_class_weights(inner, class_idx)
                if w is not None:
                    collected.append(w)
            if collected:
                return np.mean(collected, axis=0)
        return None

    def explain_vector(self, x_row, pred_class: str, top_n: int = 3) -> List[str]:
        """Возвращает ключевые токены, оказавшие наибольшее влияние на выбор класса."""
        with self._lock:
            self._ensure_loaded()
            if x_row.nnz == 0:
                return []

            classes = list(self.model.classes_)
            if pred_class not in classes:
                return []
            class_idx = classes.index(pred_class)

            class_weights = self._extract_class_weights(self.model, class_idx)
            if class_weights is None:
                return []

            coo = x_row.tocoo()
            words = self.vectorizer.get_feature_names_out()

            word_weights = []
            char_weights = []
            for col, val in zip(coo.col, coo.data):
                raw_name = str(words[col])
                score = float(class_weights[col] * val)
                if raw_name.startswith("char__"):
                    char_weights.append((raw_name[6:], score))
                elif raw_name.startswith("word__"):
                    word_weights.append((raw_name[6:], score))
                else:
                    word_weights.append((raw_name, score))

            chosen = word_weights if word_weights else char_weights
            chosen.sort(key=lambda pair: pair[1], reverse=True)
            return [token.replace("не_", "не ") for token, _ in chosen[:top_n]]

    def explain(self, text: str, pred_class: Optional[str] = None, top_n: int = 3) -> List[str]:
        """Извлекает ключевые слова-триггеры для переданного исходного текста."""
        with self._lock:
            self._ensure_loaded()
            cleaned = clean(text, profile=self.preprocessing_profile)
            x_vec = self.vectorizer.transform([cleaned])
            target_class = pred_class or str(self.model.predict(x_vec)[0])
            return self.explain_vector(x_vec, target_class, top_n=top_n)

    def predict(self, message: Union[str, MessageInput], top_n_triggers: int = 3) -> PredictionResult:
        """Классифицирует одно сообщение и возвращает полный результат с метриками."""
        batch_response = self.predict_batch([message], top_n_triggers=top_n_triggers)
        return batch_response.results[0]

    def predict_batch(
        self,
        messages: Sequence[Union[str, MessageInput]],
        top_n_triggers: int = 3,
    ) -> BatchPredictResponse:
        """Выполняет пакетную классификацию списка сообщений за один проход векторизатора."""
        normalized = [self._normalize_message(m) for m in messages]
        if not normalized:
            return BatchPredictResponse(results=[], summary={}, total=0, total_latency_ms=0.0)

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded()
            cleaned_texts = [clean(m.text, profile=self.preprocessing_profile) for m in normalized]
            x_matrix = self.vectorizer.transform(cleaned_texts)
            preds = self.model.predict(x_matrix)
            probas = self.model.predict_proba(x_matrix)
            classes = [str(c) for c in self.model.classes_]

            total_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = round(total_ms / len(normalized), 3)

            results: List[PredictionResult] = []
            summary: Dict[str, int] = {cls_name: 0 for cls_name in classes}

            for idx, msg in enumerate(normalized):
                label = str(preds[idx])
                row_proba = probas[idx]
                proba_map = {
                    classes[c_idx]: round(float(row_proba[c_idx]), 4)
                    for c_idx in range(len(classes))
                }
                confidence = round(float(max(row_proba)), 4)
                triggers = self.explain_vector(x_matrix[idx], label, top_n=top_n_triggers)

                summary[label] = summary.get(label, 0) + 1
                results.append(
                    PredictionResult(
                        text=msg.text,
                        clean_text=cleaned_texts[idx],
                        label=label,
                        confidence=confidence,
                        probabilities=proba_map,
                        triggers=triggers,
                        timestamp=msg.timestamp,
                        latency_ms=per_item_ms,
                    )
                )

        return BatchPredictResponse(
            results=results,
            summary=summary,
            total=len(results),
            total_latency_ms=round(total_ms, 3),
        )

    def save_feedback(self, text: str, correct_label: str, original_label: str) -> int:
        """Сохраняет исправленную разметку пользователя в CSV и возвращает число записей."""
        with self._lock:
            self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
            file_exists = self.feedback_path.is_file()

            with self.feedback_path.open(mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["text", "label", "model_prediction"])
                writer.writerow([text, correct_label, original_label])

            return self.get_feedback_count()

    def get_feedback_count(self) -> int:
        """Возвращает количество записей обратной связи в data/feedback.csv."""
        if not self.feedback_path.is_file():
            return 0
        try:
            df = pd.read_csv(self.feedback_path)
            return int(len(df))
        except Exception:
            return 0

    def get_info(self) -> ModelInfoResponse:
        """Собирает сводную информацию о модели, метриках обучения и объёме фидбека."""
        with self._lock:
            feedback_count = self.get_feedback_count()
            if not self.is_loaded:
                return ModelInfoResponse(model_loaded=False, feedback_count=feedback_count)

            classes = [str(c) for c in self.model.classes_]
            vocab_size = compute_vocab_size(self.vectorizer)
            meta = self.metadata or {}

            return ModelInfoResponse(
                model_loaded=True,
                algorithm=str(meta.get("algorithm") or type(self.model).__name__),
                preprocessing_profile=str(meta.get("preprocessing_profile") or self.preprocessing_profile),
                classes=classes,
                vocab_size=vocab_size,
                dataset_size=meta.get("dataset_size"),
                cv_f1_macro_mean=meta.get("cv_f1_macro_mean"),
                cv_f1_macro_std=meta.get("cv_f1_macro_std"),
                trained_at=meta.get("trained_at"),
                feedback_count=feedback_count,
                metadata=meta or None,
            )
