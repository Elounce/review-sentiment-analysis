from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

from .preprocess import PROJECT_ROOT, PreprocessingProfile, clean

DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"


def load_all_data(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Загружает, объединяет и дедуплицирует доступные датасеты и пользовательский фидбек."""
    sources = [
        "external_corpus.csv",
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
    # Оставляем последнее исправление при дубликатах (приоритет свежему feedback)
    full_df = full_df.drop_duplicates(subset=["text"], keep="last").reset_index(drop=True)

    return full_df


def train_model(
    data_dir: Path = DEFAULT_DATA_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    preprocessing_profile: PreprocessingProfile = "nb_default",
    alpha: float = 0.5,
    max_features: int = 15000,
    min_df: Optional[int] = None,
    n_splits: int = 10,
    random_state: int = 42,
) -> Tuple[ComplementNB, TfidfVectorizer, Dict[str, object]]:
    """
    Выполняет полный цикл обучения с честной кросс-валидацией без утечки IDF:
    1. Загрузка и очистка датасетов.
    2. Оценка Pipeline(TfidfVectorizer, ComplementNB) через StratifiedKFold.
    3. Сбор out-of-fold метрик по каждому классу и матрицы ошибок.
    4. Финальное обучение на всём корпусе и сохранение весов + metadata.json.
    """
    print("=" * 60)
    print("ОБУЧЕНИЕ МОДЕЛИ НАИВНОГО БАЙЕСА (ComplementNB)")
    print("=" * 60)

    df = load_all_data(data_dir=data_dir)
    df["clean_text"] = df["text"].apply(lambda t: clean(t, profile=preprocessing_profile))
    df = df[df["clean_text"].str.strip().str.len() > 0].reset_index(drop=True)

    X = df["clean_text"]
    y = df["label"]
    class_distribution = {str(k): int(v) for k, v in y.value_counts().to_dict().items()}

    print(f"\nИтоговый датасет: {len(df)} уникальных записей")
    print(f"Распределение классов: {class_distribution}")

    resolved_min_df = min_df if min_df is not None else (2 if len(df) >= 2000 else 1)

    vectorizer_params = {
        "max_features": max_features,
        "ngram_range": [1, 2],
        "min_df": resolved_min_df,
        "sublinear_tf": True,
    }

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=max_features,
                ngram_range=(1, 2),
                min_df=resolved_min_df,
                sublinear_tf=True,
            ),
        ),
        ("clf", ComplementNB(alpha=alpha)),
    ])

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    print(f"\nЧестная {n_splits}-фолдовая стратифицированная кросс-валидация (Pipeline)...")
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1_macro")
    oof_preds = cross_val_predict(pipeline, X, y, cv=cv)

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
    fitted_vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    fitted_model: ComplementNB = pipeline.named_steps["clf"]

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

    metadata: Dict[str, object] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": "ComplementNB",
        "alpha": alpha,
        "preprocessing_profile": preprocessing_profile,
        "vectorizer_params": vectorizer_params,
        "vocab_size": len(fitted_vectorizer.vocabulary_),
        "dataset_size": int(len(df)),
        "class_distribution": class_distribution,
        "cv_folds": n_splits,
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
