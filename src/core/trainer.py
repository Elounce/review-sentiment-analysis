from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .preprocess import PROJECT_ROOT, PreprocessingProfile, clean
from .schemas import ModelAlgorithm

DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

_CYRILLIC_RE = re.compile(r"[а-яёА-ЯЁ]")

# Стоп-слова без отрицаний ('не', 'нет', 'ни', 'без'), усилителей ('очень', 'сильно', 'крайне')
# и слов сомнения ('вроде', 'кажется'), чтобы не терять смысловые акценты.
SAFE_STOPWORDS: List[str] = [
    "а", "и", "в", "во", "на", "с", "со", "к", "ко", "по", "о", "об", "от", "до",
    "из", "у", "за", "над", "под", "при", "про", "для", "же", "бы", "ли",
    "то", "вот", "ну", "это", "этот", "эта", "эти", "весь", "всё", "все", "тут",
    "там", "где", "когда", "как", "что", "кто", "он", "она", "оно", "они",
    "мы", "вы", "ты", "я", "мой", "твой", "свой", "наш", "ваш", "его", "её", "их",
]

ALGORITHM_LABELS: Dict[ModelAlgorithm, str] = {
    "multinomial_nb": "MultinomialNB",
    "complement_nb": "ComplementNB",
    "bernoulli_nb": "BernoulliNB",
    "logistic_regression": "LogisticRegression",
    "linear_svc": "LinearSVC",
    "ensemble_nb_lr": "Ensemble (MNB + LogReg)",
}


def compute_vocab_size(vectorizer: Any) -> int:
    """Возвращает суммарный размер словаря для TfidfVectorizer или FeatureUnion."""
    if hasattr(vectorizer, "vocabulary_") and vectorizer.vocabulary_ is not None:
        return int(len(vectorizer.vocabulary_))
    if hasattr(vectorizer, "transformer_list"):
        total = 0
        for _, transformer in vectorizer.transformer_list:
            if hasattr(transformer, "vocabulary_") and transformer.vocabulary_ is not None:
                total += len(transformer.vocabulary_)
        return int(total)
    return 0


def load_all_data(
    data_dir: Path = DEFAULT_DATA_DIR,
    filter_non_russian: bool = True,
) -> pd.DataFrame:
    """Загружает, объединяет и дедуплицирует доступные датасеты и пользовательский фидбек."""
    base_corpus = (
        "unified_corpus.csv"
        if (Path(data_dir) / "unified_corpus.csv").is_file()
        else "external_corpus.csv"
    )
    sources = [
        base_corpus,
        "reviews.csv",
        "Dataset.csv",
        "extra_sentiment.csv",
        "stream_corpus.csv",
        "feedback.csv",
    ]
    dfs: List[pd.DataFrame] = []

    for filename in sources:
        file_path = Path(data_dir) / filename
        if file_path.is_file():
            df_part = pd.read_csv(file_path)[["text", "label"]]
            dfs.append(df_part)
            print(f"Загружен {file_path.relative_to(PROJECT_ROOT) if file_path.is_relative_to(PROJECT_ROOT) else file_path}: {len(df_part)} записей")

    if not dfs:
        raise FileNotFoundError(f"Не найден ни один файл датасета в папке {data_dir}!")

    full_df = pd.concat(dfs, ignore_index=True)
    full_df = full_df.dropna(subset=["text", "label"])
    full_df["text"] = full_df["text"].astype(str)
    full_df = full_df[full_df["text"].str.strip().str.len() > 2]
    if filter_non_russian:
        full_df = full_df[full_df["text"].str.contains(_CYRILLIC_RE, regex=True)]
    # Оставляем последнее исправление при дубликатах (приоритет свежему feedback)
    full_df = full_df.drop_duplicates(subset=["text"], keep="last").reset_index(drop=True)

    return full_df


def build_vectorizer(
    max_features: int = 25000,
    ngram_max: int = 2,
    min_df: int = 2,
    use_char_ngrams: bool = True,
    use_stopwords: bool = False,
) -> Tuple[Any, Dict[str, object]]:
    """Создаёт word- или комбинированный word + char_wb TF-IDF векторизатор."""
    stop_words = SAFE_STOPWORDS if use_stopwords else None
    word_tfidf = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, int(ngram_max)),
        min_df=min_df,
        sublinear_tf=True,
        stop_words=stop_words,
    )
    if not use_char_ngrams:
        params: Dict[str, object] = {
            "max_features": max_features,
            "ngram_range": [1, int(ngram_max)],
            "min_df": min_df,
            "sublinear_tf": True,
            "use_char_ngrams": False,
            "use_stopwords": bool(use_stopwords),
        }
        return word_tfidf, params

    char_max_features = max(35000, int(max_features) + 10000)
    char_min_df = max(2, int(min_df))
    union = FeatureUnion(
        [
            ("word", word_tfidf),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=char_max_features,
                    min_df=char_min_df,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    params = {
        "max_features": max_features,
        "char_max_features": char_max_features,
        "ngram_range": [1, int(ngram_max)],
        "char_ngram_range": [3, 5],
        "min_df": min_df,
        "sublinear_tf": True,
        "use_char_ngrams": True,
        "use_stopwords": bool(use_stopwords),
    }
    return union, params


def build_estimator(
    algorithm: ModelAlgorithm = "multinomial_nb",
    alpha: float = 0.1,
    c_value: float = 1.5,
    calibrate: bool = True,
    random_state: int = 42,
    min_class_count: int = 10,
) -> Tuple[Any, bool]:
    """Создаёт классификатор по выбранному алгоритму и флагам калибровки."""
    if algorithm == "complement_nb":
        base = ComplementNB(alpha=alpha)
        can_calibrate = True
    elif algorithm == "multinomial_nb":
        base = MultinomialNB(alpha=alpha)
        can_calibrate = True
    elif algorithm == "bernoulli_nb":
        base = BernoulliNB(alpha=alpha)
        can_calibrate = True
    elif algorithm == "logistic_regression":
        return LogisticRegression(max_iter=1000, C=c_value, random_state=random_state), False
    elif algorithm == "linear_svc":
        base = LinearSVC(C=min(c_value, 1.0) if c_value == 1.5 else c_value, random_state=random_state)
        cal_cv = max(2, min(5, int(min_class_count)))
        return CalibratedClassifierCV(base, cv=cal_cv, method="sigmoid"), True
    elif algorithm == "ensemble_nb_lr":
        return (
            VotingClassifier(
                estimators=[
                    ("mnb", MultinomialNB(alpha=alpha)),
                    (
                        "lr",
                        LogisticRegression(max_iter=1000, C=c_value, random_state=random_state),
                    ),
                ],
                voting="soft",
                weights=[1, 2],
            ),
            False,
        )
    else:
        raise ValueError(f"Неизвестный алгоритм обучения: {algorithm}")

    if calibrate and can_calibrate and min_class_count >= 2:
        cal_cv = max(2, min(5, int(min_class_count)))
        return CalibratedClassifierCV(base, cv=cal_cv, method="sigmoid"), True
    return base, False


def train_model(
    data_dir: Path = DEFAULT_DATA_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    preprocessing_profile: PreprocessingProfile = "nb_default",
    algorithm: ModelAlgorithm = "multinomial_nb",
    use_char_ngrams: bool = True,
    use_stopwords: bool = False,
    calibrate: bool = True,
    alpha: float = 0.1,
    c_value: float = 1.5,
    max_features: int = 25000,
    ngram_max: int = 2,
    min_df: Optional[int] = None,
    filter_non_russian: bool = True,
    n_splits: int = 10,
    random_state: int = 42,
) -> Tuple[Any, Any, Dict[str, object]]:
    """
    Выполняет полный цикл обучения с честной кросс-валидацией без утечки IDF:
    1. Загрузка и очистка датасетов (с опциональной фильтрацией нерусских строк).
    2. Оценка Pipeline(Vectorizer, Classifier) через StratifiedKFold.
    3. Сбор out-of-fold метрик по каждому классу и матрицы ошибок.
    4. Финальное обучение на всём корпусе и сохранение весов + metadata.json.
    """
    algo_title = ALGORITHM_LABELS.get(algorithm, algorithm)
    print("=" * 60)
    print(f"ОБУЧЕНИЕ МОДЕЛИ ({algo_title})")
    print("=" * 60)

    df = load_all_data(data_dir=data_dir, filter_non_russian=filter_non_russian)
    df["clean_text"] = df["text"].apply(lambda t: clean(t, profile=preprocessing_profile))
    df = df[df["clean_text"].str.strip().str.len() > 0].reset_index(drop=True)

    X = df["clean_text"]
    y = df["label"]
    class_distribution = {str(k): int(v) for k, v in y.value_counts().to_dict().items()}
    min_class_count = min(class_distribution.values()) if class_distribution else 2

    print(f"\nИтоговый датасет: {len(df)} уникальных записей")
    print(f"Распределение классов: {class_distribution}")

    resolved_min_df = min_df if min_df is not None else (2 if len(df) >= 2000 else 1)
    effective_splits = max(2, min(int(n_splits), int(min_class_count)))
    fold_min_class_count = max(
        1,
        (int(min_class_count) * (effective_splits - 1)) // effective_splits,
    )

    vectorizer_step, vectorizer_params = build_vectorizer(
        max_features=max_features,
        ngram_max=ngram_max,
        min_df=resolved_min_df,
        use_char_ngrams=use_char_ngrams,
        use_stopwords=use_stopwords,
    )
    estimator_step, is_calibrated = build_estimator(
        algorithm=algorithm,
        alpha=alpha,
        c_value=c_value,
        calibrate=calibrate,
        random_state=random_state,
        min_class_count=fold_min_class_count,
    )

    pipeline = Pipeline([
        ("tfidf", vectorizer_step),
        ("clf", estimator_step),
    ])

    cv = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)
    cv_jobs = min(effective_splits, 4) if len(df) >= 20000 else 1
    print(f"\nЧестная {effective_splits}-фолдовая стратифицированная кросс-валидация (Pipeline, n_jobs={cv_jobs})...")
    oof_preds = cross_val_predict(pipeline, X, y, cv=cv, n_jobs=cv_jobs)
    scores = np.array(
        [
            f1_score(y.iloc[test_idx], oof_preds[test_idx], average="macro")
            for _, test_idx in cv.split(X, y)
        ],
        dtype=float,
    )

    labels_sorted = sorted(class_distribution.keys())
    report_dict = classification_report(
        y, oof_preds, labels=labels_sorted, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y, oof_preds, labels=labels_sorted).tolist()

    f1_mean = round(float(scores.mean()), 4)
    f1_std = round(float(scores.std()), 4)
    print(f"F1-macro по фолдам: {[round(float(s), 3) for s in scores]}")
    print(f"Средний F1-macro: {f1_mean:.4f} ± {f1_std:.4f}")

    # Финальное обучение на всех данных
    pipeline.fit(X, y)
    fitted_vectorizer = pipeline.named_steps["tfidf"]
    fitted_model = pipeline.named_steps["clf"]

    target_models_dir = Path(models_dir)
    target_models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_model, target_models_dir / "nb_model.pkl")
    joblib.dump(fitted_vectorizer, target_models_dir / "vectorizer.pkl")

    per_class_metrics = {
        lbl: {
            "precision": round(float(report_dict[lbl]["precision"]), 4),
            "recall": round(float(report_dict[lbl]["recall"]), 4),
            "f1": round(float(report_dict[lbl]["f1-score"]), 4),
            "support": int(report_dict[lbl]["support"]),
        }
        for lbl in labels_sorted
        if lbl in report_dict
    }

    feature_label = "Word+Char" if use_char_ngrams else "Word"
    display_algo = (
        f"{algo_title} ({feature_label}, Calibrated)"
        if is_calibrated
        else f"{algo_title} ({feature_label})"
    )

    metadata: Dict[str, object] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": display_algo,
        "algorithm_key": algorithm,
        "calibrated": is_calibrated,
        "use_char_ngrams": use_char_ngrams,
        "use_stopwords": use_stopwords,
        "alpha": alpha,
        "c_value": c_value,
        "filter_non_russian": filter_non_russian,
        "preprocessing_profile": preprocessing_profile,
        "vectorizer_params": vectorizer_params,
        "vocab_size": compute_vocab_size(fitted_vectorizer),
        "dataset_size": int(len(df)),
        "class_distribution": class_distribution,
        "cv_folds": effective_splits,
        "cv_random_state": random_state,
        "cv_f1_macro_mean": f1_mean,
        "cv_f1_macro_std": f1_std,
        "cv_fold_scores": [round(float(s), 4) for s in scores],
        "per_class_metrics": per_class_metrics,
        "confusion_matrix_labels": labels_sorted,
        "confusion_matrix": cm,
    }

    (target_models_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Модель, векторизатор и metadata.json сохранены в", target_models_dir)
    return fitted_model, fitted_vectorizer, metadata
