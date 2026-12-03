from pathlib import Path
import sys

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.core.preprocess import clean  # noqa: E402
from src.core.trainer import load_all_data, train_model  # noqa: E402

__all__ = ["load_all_data", "train_model"]


if __name__ == "__main__":
    model, vectorizer, metadata = train_model()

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
        cleaned = clean(phrase)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        proba = max(model.predict_proba(vec)[0])
        print(f"  [{pred.upper():<8}] ({proba:.0%}) -> '{phrase}'")

    print(f"\nОбучение завершено. CV F1-macro: {metadata['cv_f1_macro_mean']:.4f}")
