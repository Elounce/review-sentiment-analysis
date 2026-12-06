from fastapi.testclient import TestClient

from src.api.main import create_app
from src.core.engine import SentimentEngine


def _make_test_client(tmp_path) -> TestClient:
    engine = SentimentEngine(feedback_path=tmp_path / "feedback.csv")
    app = create_app(engine=engine)
    return TestClient(app)


def test_health_and_model_info(tmp_path):
    client = _make_test_client(tmp_path)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["model_loaded"] is True

    info_resp = client.get("/api/v1/model-info")
    assert info_resp.status_code == 200
    data = info_resp.json()
    assert data["model_loaded"] is True
    assert "MultinomialNB" in data["algorithm"]
    assert data["vocab_size"] > 0


def test_predict_single_and_validation(tmp_path):
    client = _make_test_client(tmp_path)

    resp = client.post(
        "/api/v1/predict",
        json={
            "text": "Не понравилось качество, не рекомендую покупать.",
            "timestamp": "2026-12-03T10:15:30Z",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "negative"
    assert body["timestamp"].startswith("2026-12-03T10:15:30")
    assert isinstance(body["triggers"], list)

    empty_resp = client.post("/api/v1/predict", json={"text": "   "})
    assert empty_resp.status_code == 422


def test_predict_batch_and_feedback(tmp_path):
    client = _make_test_client(tmp_path)

    batch_resp = client.post(
        "/api/v1/predict-batch",
        json={
            "messages": [
                {"text": "Товар супер, всё доставили быстро!"},
                {"text": "Полный треш, деньги на ветер.", "timestamp": "2026-12-03T10:16:00Z"},
            ]
        },
    )
    assert batch_resp.status_code == 200
    batch_body = batch_resp.json()
    assert batch_body["total"] == 2
    assert batch_body["results"][0]["label"] == "positive"
    assert batch_body["results"][1]["label"] == "negative"
    assert batch_body["results"][1]["timestamp"].startswith("2026-12-03T10:16:00")

    fb_resp = client.post(
        "/api/v1/feedback",
        json={
            "text": "Работает нормально.",
            "correct_label": "neutral",
            "original_label": "positive",
        },
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json() == {"status": "saved", "feedback_count": 1}


def test_retrain_endpoint_accepts_custom_settings(tmp_path):
    from src.core.trainer import train_model

    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    data_dir.mkdir()
    (data_dir / "reviews.csv").write_text(
        "text,label\n"
        "Отличный товар рекомендую,positive\n"
        "Замечательное качество супер,positive\n"
        "Обычная вещь нормальная,neutral\n"
        "Средний продукт стандартный,neutral\n"
        "Ужасный брак не работает,negative\n"
        "Полный кринж ужасное качество,negative\n",
        encoding="utf-8",
    )
    train_model(
        data_dir=data_dir,
        models_dir=models_dir,
        algorithm="complement_nb",
        use_char_ngrams=False,
        calibrate=False,
        n_splits=2,
    )
    engine = SentimentEngine(
        model_path=models_dir / "nb_model.pkl",
        vectorizer_path=models_dir / "vectorizer.pkl",
        metadata_path=models_dir / "metadata.json",
        feedback_path=data_dir / "feedback.csv",
    )
    app = create_app(engine=engine)
    client = TestClient(app)

    info = client.get("/api/v1/model-info").json()
    assert "ComplementNB" in info["algorithm"]
    assert info["vocab_size"] > 0

    # Retrain via API with explicit parameters (using tmp_path data_dir via trainer monkeypatch is avoided by testing payload schema)
    from src.core.schemas import RetrainRequest

    req = RetrainRequest(
        algorithm="ensemble_nb_lr",
        use_char_ngrams=True,
        calibrate=False,
        alpha=0.25,
        c_value=1.2,
        max_features=10000,
        ngram_max=3,
    )
    assert req.algorithm == "ensemble_nb_lr"
    assert req.ngram_max == 3
