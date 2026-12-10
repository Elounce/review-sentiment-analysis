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


def test_clean_supports_stream_chat_slang():
    assert "хорошо" in clean("крутяк зачёт нормик", profile="nb_default")
    assert "плохо" in clean("лагает и нет звука", profile="nb_default")
    # Словоформы сленга: 'чилим' и 'инпут лаг'
    assert "отдыхать" in clean("сидим чилим на стриме", profile="nb_default")
    assert "хорошо" in clean("сидим чилим на стриме", profile="nb_default")
    assert "плохо" in clean("жёсткий инпут лаг", profile="nb_default")
    assert "сбой" in clean("инпутлаг бесит", profile="nb_default")


def test_train_model_supports_word_char_calibrated_and_explain(tmp_path):
    from src.core.trainer import train_model

    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    data_dir.mkdir()
    (data_dir / "reviews.csv").write_text(
        "text,label\n"
        "Отличный стрим всё супер рекомендую,positive\n"
        "Замечательный доклад очень круто,positive\n"
        "Классная подача материала отлично,positive\n"
        "Прекрасный эфир всё очень понравилось,positive\n"
        "Обычный обзор стандартный формат,neutral\n"
        "Нормально но ничего особенного,neutral\n"
        "Средний уровень обычный звук,neutral\n"
        "Стандартная трансляция как обычно,neutral\n"
        "Ужасный звук всё лагает и виснет,negative\n"
        "Полный кринж не понравилось плохо,negative\n"
        "Отвратительное качество полный провал,negative\n"
        "Очень плохой эфир ничего не слышно,negative\n"
        "Pure English review without Cyrillic,negative\n",
        encoding="utf-8",
    )

    _, _, meta = train_model(
        data_dir=data_dir,
        models_dir=models_dir,
        algorithm="multinomial_nb",
        use_char_ngrams=True,
        calibrate=True,
        filter_non_russian=True,
        n_splits=2,
    )
    assert meta["dataset_size"] == 12  # English-only row filtered out
    assert meta["calibrated"] is True
    assert meta["use_char_ngrams"] is True
    assert meta["vocab_size"] > 0

    engine = SentimentEngine(
        model_path=models_dir / "nb_model.pkl",
        vectorizer_path=models_dir / "vectorizer.pkl",
        metadata_path=models_dir / "metadata.json",
        feedback_path=data_dir / "feedback.csv",
    )
    pred = engine.predict("Отличный стрим всё супер!")
    assert pred.triggers
    assert all(not tok.startswith(("word__", "char__")) for tok in pred.triggers)

    # Ensemble MNB+LogReg also produces clean triggers and valid probabilities
    _, _, ens_meta = train_model(
        data_dir=data_dir,
        models_dir=models_dir,
        algorithm="ensemble_nb_lr",
        use_char_ngrams=True,
        calibrate=False,
        n_splits=3,
    )
    assert "Ensemble" in str(ens_meta["algorithm"])
    engine.reload()
    pred_ens = engine.predict("Ужасный звук всё лагает!")
    assert pred_ens.triggers
    assert all(not tok.startswith(("word__", "char__")) for tok in pred_ens.triggers)


def test_load_all_data_prefers_unified_and_keeps_feedback_priority(tmp_path):
    (tmp_path / "external_corpus.csv").write_text(
        "text,label,domain\nСтарый внешний текст,positive,rureviews\n",
        encoding="utf-8",
    )
    (tmp_path / "unified_corpus.csv").write_text(
        "text,label,domain\n"
        "Текст из объединённого корпуса,positive,monohime\n"
        "Переопределяемый отзыв,positive,k1tub_geo\n",
        encoding="utf-8",
    )
    (tmp_path / "feedback.csv").write_text(
        "text,label\nПереопределяемый отзыв,negative\n",
        encoding="utf-8",
    )

    df = load_all_data(data_dir=tmp_path)
    by_text = dict(zip(df["text"], df["label"]))
    assert "Старый внешний текст" not in by_text
    assert by_text["Текст из объединённого корпуса"] == "positive"
    assert by_text["Переопределяемый отзыв"] == "negative"


def test_prepare_data_normalizes_and_merges_all_sources(tmp_path):
    import pandas as pd
    from src.prepare_data import build_unified_corpus

    raw_dir = tmp_path / "raw"
    for sub in ("k1tub_sentiment", "monohime_ru_sentiment", "rusentitweet", "cedr_v1", "sentirueval2016"):
        (raw_dir / sub).mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        {
            "text": ["Китуб отлично", "Китуб нейтрально", "Китуб плохо"],
            "label": [1, 0, 2],
            "src": ["geo", "geo", "geo"],
        }
    ).to_parquet(raw_dir / "k1tub_sentiment" / "train.parquet", index=False)

    pd.DataFrame(
        {
            "text": ["Монохим рад", "Монохим обычно", "Монохим ужасно"],
            "sentiment": [1, 0, 2],
        }
    ).to_parquet(raw_dir / "monohime_ru_sentiment" / "train.parquet", index=False)

    pd.DataFrame(
        {
            "text": ["Твит крутой", "Пропустить твит", "Pure English tweet"],
            "label": ["positive", "skip", "negative"],
        }
    ).to_parquet(raw_dir / "rusentitweet" / "train.parquet", index=False)

    pd.DataFrame(
        {
            "text": ["Радость в чате", "Без эмоций", "Злость и грусть", "Смешанная реакция"],
            "labels": [[0], [], [1, 4], [0, 4]],
            "source": ["twitter", "lj", "lenta", "twitter"],
        }
    ).to_parquet(raw_dir / "cedr_v1" / "train.parquet", index=False)

    pd.DataFrame(
        {
            "text": ["Отзыв про банк хороший", "Обычный тариф", "Банк ужасный"],
            "label": [1, 0, -1],
        }
    ).to_parquet(raw_dir / "sentirueval2016" / "train.parquet", index=False)

    out_csv = tmp_path / "unified.csv"
    df = build_unified_corpus(raw_dir=raw_dir, output_path=out_csv, download=False, balance=False)
    labels_by_text = dict(zip(df["text"], df["label"]))

    assert labels_by_text["Китуб отлично"] == "positive"
    assert labels_by_text["Китуб нейтрально"] == "neutral"
    assert labels_by_text["Китуб плохо"] == "negative"
    assert labels_by_text["Монохим рад"] == "positive"
    assert labels_by_text["Монохим обычно"] == "neutral"
    assert labels_by_text["Монохим ужасно"] == "negative"
    assert labels_by_text["Твит крутой"] == "positive"
    assert "Пропустить твит" not in labels_by_text
    assert "Pure English tweet" not in labels_by_text
    assert labels_by_text["Радость в чате"] == "positive"
    assert labels_by_text["Без эмоций"] == "neutral"
    assert labels_by_text["Злость и грусть"] == "negative"
    assert "Смешанная реакция" not in labels_by_text
    assert labels_by_text["Отзыв про банк хороший"] == "positive"
    assert labels_by_text["Обычный тариф"] == "neutral"
    assert labels_by_text["Банк ужасный"] == "negative"


def test_fetch_youtube_comments_filters_and_deduplicates():
    from src.youtube_comments import YouTubeCommentsError, fetch_youtube_comments

    class FakeDownloader:
        def __init__(self):
            self.calls = []

        def get_comments_from_url(self, youtube_url, sort_by=0):
            self.calls.append((youtube_url, sort_by))
            return iter(
                [
                    {"text": "Отличный обзор, всё понятно!", "author": "u1", "time": "1 day ago", "votes": "5"},
                    {"text": "Nice video!", "author": "u2", "time": "1 day ago", "votes": "1"},
                    {"text": "ок", "author": "u3", "time": "1 day ago", "votes": "0"},
                    {"text": "Отличный обзор, всё понятно!", "author": "u4", "time": "1 day ago", "votes": "0"},
                    {"text": "Не понравилось качество звука.", "author": "u5", "time": "2 hours ago", "votes": "2"},
                ]
            )

    fake = FakeDownloader()
    items = fetch_youtube_comments(
        "https://youtu.be/dQw4w9WgXcQ?t=10",
        limit=10,
        sort_by="recent",
        russian_only=True,
        downloader=fake,
    )
    assert fake.calls == [("https://www.youtube.com/watch?v=dQw4w9WgXcQ", 1)]
    assert [it["text"] for it in items] == [
        "Отличный обзор, всё понятно!",
        "Не понравилось качество звука.",
    ]
    assert items[0]["video_id"] == "dQw4w9WgXcQ"

    # Without russian_only English comments are preserved too
    all_items = fetch_youtube_comments(
        "dQw4w9WgXcQ",
        limit=10,
        sort_by="popular",
        russian_only=False,
        downloader=FakeDownloader(),
    )
    assert "Nice video!" in [it["text"] for it in all_items]

    with pytest.raises(YouTubeCommentsError):
        fetch_youtube_comments("https://ozon.ru/product/123", downloader=FakeDownloader())
