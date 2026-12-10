import argparse
from pathlib import Path
import sys

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.core.preprocess import clean  # noqa: E402
from src.core.trainer import ALGORITHM_LABELS, load_all_data, train_model  # noqa: E402

__all__ = ["load_all_data", "train_model"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение и оценка модели анализа тональности")
    parser.add_argument(
        "--algorithm",
        choices=list(ALGORITHM_LABELS.keys()),
        default="multinomial_nb",
    )
    parser.add_argument("--profile", choices=["nb_default", "minimal"], default="nb_default")
    parser.add_argument("--no-char-ngrams", action="store_true")
    parser.add_argument("--use-stopwords", action="store_true")
    parser.add_argument("--no-calibrate", action="store_true")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--c-value", type=float, default=1.5)
    parser.add_argument("--max-features", type=int, default=25000)
    parser.add_argument("--ngram-max", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--cv-folds", type=int, default=10)
    parser.add_argument("--keep-non-russian", action="store_true")
    args = parser.parse_args()

    model, vectorizer, metadata = train_model(
        preprocessing_profile=args.profile,
        algorithm=args.algorithm,
        use_char_ngrams=not args.no_char_ngrams,
        use_stopwords=args.use_stopwords,
        calibrate=not args.no_calibrate,
        alpha=args.alpha,
        c_value=args.c_value,
        max_features=args.max_features,
        ngram_max=args.ngram_max,
        filter_non_russian=not args.keep_non_russian,
        n_splits=args.cv_folds,
    )

    print("\nКонтрольные тесты работы классификатора:")
    test_phrases = [
        "Товар супер, всё доставили быстро и качественно!",
        "Полный кринж, а не товар, деньги на ветер.",
        "В целом пойдет, работает обычно, без восторгов.",
        "Не понравилось качество, не рекомендую покупать.",
        "Брак пришел, не включается вообще.",
        "Обычный китайский провод, заряжает нормально.",
    ]
    for phrase in test_phrases:
        cleaned = clean(phrase, profile=args.profile)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        proba = max(model.predict_proba(vec)[0])
        print(f"  [{pred.upper():<8}] ({proba:.0%}) -> '{phrase}'")

    print(f"\nОбучение завершено ({metadata['algorithm']}). CV F1-macro: {metadata['cv_f1_macro_mean']:.4f}")
