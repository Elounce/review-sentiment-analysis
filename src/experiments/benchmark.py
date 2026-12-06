from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Dict, List

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.core.preprocess import clean  # noqa: E402
from src.core.trainer import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, load_all_data  # noqa: E402


def run_benchmark(
    data_dir: Path = DEFAULT_DATA_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    n_splits: int = 5,
    max_features: int = 15000,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    Проводит сравнительный бенчмарк классификаторов на едином датасете
    с честной стратифицированной кросс-валидацией (Pipeline) и замером скорости.
    """
    print("=" * 65)
    print("НАУЧНЫЙ БЕНЧМАРК МОДЕЛЕЙ КЛАССИФИКАЦИИ ЭМОЦИОНАЛЬНОЙ ОКРАСКИ")
    print("=" * 65)

    df = load_all_data(data_dir=data_dir)
    print("\nПредобработка текста (профиль nb_default)...")
    t_prep = time.perf_counter()
    df["clean_text"] = df["text"].apply(lambda t: clean(t, profile="nb_default"))
    df = df[df["clean_text"].str.strip().str.len() > 0].reset_index(drop=True)
    prep_sec = round(time.perf_counter() - t_prep, 2)
    print(f"Предобработка {len(df)} сообщений завершена за {prep_sec} с.")

    X = df["clean_text"]
    y = df["label"]
    resolved_min_df = 2 if len(df) >= 2000 else 1

    def _word_vec():
        return TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            min_df=resolved_min_df,
            sublinear_tf=True,
        )

    def _union_vec():
        return FeatureUnion([
            (
                "word",
                TfidfVectorizer(
                    max_features=25000,
                    ngram_range=(1, 2),
                    min_df=resolved_min_df,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=35000,
                    min_df=max(2, resolved_min_df),
                    sublinear_tf=True,
                ),
            ),
        ])

    candidates = [
        ("ComplementNB (alpha=0.5)", _word_vec, ComplementNB(alpha=0.5)),
        ("ComplementNB (alpha=1.0)", _word_vec, ComplementNB(alpha=1.0)),
        ("MultinomialNB (alpha=0.5)", _word_vec, MultinomialNB(alpha=0.5)),
        ("BernoulliNB (alpha=0.5)", _word_vec, BernoulliNB(alpha=0.5)),
        ("LogisticRegression (C=1.0)", _word_vec, LogisticRegression(max_iter=1000, C=1.0, random_state=random_state)),
        ("LinearSVC (C=1.0)", _word_vec, LinearSVC(C=1.0, random_state=random_state)),
        ("SGDClassifier (log_loss)", _word_vec, SGDClassifier(loss="log_loss", max_iter=1000, random_state=random_state)),
        ("ComplementNB (Word+Char, Cal)", _union_vec, CalibratedClassifierCV(ComplementNB(alpha=0.3), cv=5, method="sigmoid")),
        ("MultinomialNB (Word+Char, Cal)", _union_vec, CalibratedClassifierCV(MultinomialNB(alpha=0.3), cv=5, method="sigmoid")),
        ("LogisticRegression (Word+Char)", _union_vec, LogisticRegression(max_iter=1000, C=1.5, random_state=random_state)),
        ("Ensemble MNB+LR (Word+Char)", _union_vec, VotingClassifier([("mnb", MultinomialNB(alpha=0.3)), ("lr", LogisticRegression(max_iter=1000, C=1.5, random_state=random_state))], voting="soft", weights=[1, 2])),
    ]

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    sample_texts = X.iloc[: min(1000, len(X))].tolist()

    results: List[Dict[str, object]] = []
    print(f"\nЗапуск {n_splits}-фолдовой кросс-валидации для {len(candidates)} моделей...\n")

    for name, vec_factory, clf in candidates:
        pipe = Pipeline([
            ("tfidf", vec_factory()),
            ("clf", clf),
        ])

        cv_out = cross_validate(
            pipe,
            X,
            y,
            cv=cv,
            scoring=["f1_macro", "accuracy"],
            n_jobs=1,
        )

        # Замер времени обучения и инференса на полном корпусе
        t_fit = time.perf_counter()
        pipe.fit(X, y)
        fit_sec = time.perf_counter() - t_fit

        # Прогрев + замер скорости инференса на 1000 сообщений
        _ = pipe.predict(sample_texts)
        runs = 5
        t_inf = time.perf_counter()
        for _ in range(runs):
            _ = pipe.predict(sample_texts)
        avg_inf_ms = ((time.perf_counter() - t_inf) / runs) * 1000.0
        scaled_1000_ms = avg_inf_ms * (1000.0 / len(sample_texts))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_model = Path(tmpdir) / "clf.pkl"
            joblib.dump(pipe.named_steps["clf"], tmp_model)
            size_kb = tmp_model.stat().st_size / 1024.0

        row = {
            "model": name,
            "f1_macro_mean": round(float(cv_out["test_f1_macro"].mean()), 4),
            "f1_macro_std": round(float(cv_out["test_f1_macro"].std()), 4),
            "accuracy_mean": round(float(cv_out["test_accuracy"].mean()), 4),
            "fit_time_sec": round(float(fit_sec), 3),
            "infer_1000_ms": round(float(scaled_1000_ms), 2),
            "clf_size_kb": round(float(size_kb), 1),
        }
        results.append(row)
        print(
            f"  {name:<28} | F1={row['f1_macro_mean']:.4f} ± {row['f1_macro_std']:.4f} "
            f"| Acc={row['accuracy_mean']:.4f} | Fit={row['fit_time_sec']}s "
            f"| Infer1k={row['infer_1000_ms']}ms | Size={row['clf_size_kb']}KB"
        )

    results.sort(key=lambda r: r["f1_macro_mean"], reverse=True)

    payload: Dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_size": int(len(df)),
        "cv_folds": n_splits,
        "preprocessing_profile": "nb_default",
        "max_features": max_features,
        "min_df": resolved_min_df,
        "results": results,
    }

    target_dir = Path(models_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_file = target_dir / "benchmark.json"
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nРезультаты бенчмарка сохранены в {out_file}")
    return payload


if __name__ == "__main__":
    run_benchmark()
