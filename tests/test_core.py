from datetime import datetime, timezone

import pytest

from src.core.engine import SentimentEngine
from src.core.preprocess import clean
from src.core.schemas import MessageInput
from src.core.trainer import load_all_data


def test_clean_nb_default_negation_and_slang():
    text = "Полный кринж, мне НЕ понравилось качество! https://example.com <b>тест</b>"
    cleaned = clean(text, profile="nb_default")

    assert "http" not in cleaned
    assert "<b>" not in cleaned
    assert "не_понравиться" in cleaned
    # Слово 'кринж' должно нормализоваться через slang_dict.csv
    assert "стыдно" in cleaned or "плохо" in cleaned


def test_clean_preserves_elongated_letters():
    # Повторы букв не должны схлопываться, чтобы не терять информацию об интенсивности
    cleaned_nb = clean("Огоооонь просто сууупер", profile="nb_default")
    assert "оооо" in cleaned_nb
    assert "ууу" in cleaned_nb

    cleaned_min = clean("Огоооонь!!! https://example.com 🔥", profile="minimal")
    assert cleaned_min == "Огоооонь!!! 🔥"


def test_clean_unknown_profile_raises():
    with pytest.raises(ValueError):
        clean("тест", profile="unknown_profile")  # type: ignore[arg-type]


def test_engine_predict_and_timestamp_passthrough(tmp_path):
    engine = SentimentEngine(feedback_path=tmp_path / "feedback.csv")
    assert engine.is_loaded

    ts = datetime(2026, 12, 3, 12, 0, 0, tzinfo=timezone.utc)
    result = engine.predict(
        MessageInput(text="Товар отличный, доставка быстрая!", timestamp=ts)
    )

    assert result.label in {"positive", "neutral", "negative"}
    assert result.label == "positive"
    assert result.timestamp == ts
    assert 0.0 <= result.confidence <= 1.0
    assert abs(sum(result.probabilities.values()) - 1.0) < 1e-2
    assert result.latency_ms >= 0.0
    assert isinstance(result.triggers, list)


def test_engine_predict_batch_and_feedback(tmp_path):
    fb_path = tmp_path / "feedback.csv"
    engine = SentimentEngine(feedback_path=fb_path)

    messages = [
        MessageInput(text="Очень понравилось качество, рекомендую!"),
        MessageInput(text="Полный кринж, сломалось на второй день."),
        MessageInput(text="Обычный товар, за свою цену пойдёт."),
    ]
    batch = engine.predict_batch(messages)

    assert batch.total == 3
    assert len(batch.results) == 3
    assert sum(batch.summary.values()) == 3
    assert batch.results[0].label == "positive"
    assert batch.results[1].label == "negative"

    count = engine.save_feedback("Тестовый отзыв", "negative", "positive")
    assert count == 1
    assert fb_path.is_file()
    assert engine.get_info().feedback_count == 1


def test_load_all_data_includes_optional_stream_corpus(tmp_path):
    (tmp_path / "reviews.csv").write_text(
        "text,label\nОтличный товар рекомендую,positive\n",
        encoding="utf-8",
    )
    (tmp_path / "stream_corpus.csv").write_text(
        "text,label\nТрансляция супер спасибо спикеру,positive\n",
        encoding="utf-8",
    )
    df = load_all_data(data_dir=tmp_path)
    assert len(df) == 2
    assert "Трансляция супер спасибо спикеру" in set(df["text"])
