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
    assert data["algorithm"] == "ComplementNB"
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
