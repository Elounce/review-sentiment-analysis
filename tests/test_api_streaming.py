import ast
import importlib
import py_compile
import sys

from fastapi.testclient import TestClient
import pytest

from src.api.main import create_app
from src.core.engine import SentimentEngine
from src.core.preprocess import PROJECT_ROOT
from src.streaming.connectors import (
    ConnectorConnectionError,
    ConnectorDependencyError,
    ReplayConnector,
    TwitchIRCConnector,
    YouTubeLiveConnector,
)


def _make_loaded_app(tmp_path):
    engine = SentimentEngine(feedback_path=tmp_path / "feedback.csv")
    return create_app(engine=engine), engine


def _make_unloaded_app(tmp_path):
    engine = SentimentEngine(
        model_path=tmp_path / "missing_model.pkl",
        vectorizer_path=tmp_path / "missing_vec.pkl",
        metadata_path=tmp_path / "missing_meta.json",
        feedback_path=tmp_path / "feedback.csv",
    )
    assert engine.is_loaded is False
    return create_app(engine=engine), engine


# ---------------------------------------------------------------------------
# POST /api/v1/stream/analyze
# ---------------------------------------------------------------------------


def test_api_stream_analyze_valid_validation_and_unloaded(tmp_path):
    app, _ = _make_loaded_app(tmp_path)
    client = TestClient(app)

    resp = client.post(
        "/api/v1/stream/analyze",
        json={
            "window_seconds": 10.0,
            "step_seconds": 5.0,
            "messages": [
                {
                    "text": "Всем привет, ждём начала доклада.",
                    "timestamp": "2026-12-06T12:00:00Z",
                    "author": "u1",
                },
                {
                    "text": "Огоооонь, отличный доклад, просто супер!",
                    "timestamp": "2026-12-06T12:00:05Z",
                    "author": "u2",
                },
                {
                    "text": "Полный ужас, качество отвратительное!",
                    "timestamp": "2026-12-06T12:00:10Z",
                    "author": "u3",
                },
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["total_received"] == 3
    assert body["summary"]["accepted_count"] == 3
    assert isinstance(body["timeline"], list) and len(body["timeline"]) >= 2
    assert isinstance(body["spikes"], list)
    assert body["duration_sec"] == pytest.approx(10.0)
    assert len(body["recent_messages"]) == 3

    # Empty list -> 422
    empty_list_resp = client.post("/api/v1/stream/analyze", json={"messages": []})
    assert empty_list_resp.status_code == 422

    # Whitespace-only message -> 422
    blank_text_resp = client.post(
        "/api/v1/stream/analyze",
        json={
            "messages": [
                {"text": "   ", "timestamp": "2026-12-06T12:00:00Z"},
            ]
        },
    )
    assert blank_text_resp.status_code == 422

    # Unloaded engine -> 503
    unloaded_app, _ = _make_unloaded_app(tmp_path)
    unloaded_client = TestClient(unloaded_app)
    resp_503 = unloaded_client.post(
        "/api/v1/stream/analyze",
        json={
            "messages": [
                {"text": "Проверка недоступности модели", "timestamp": "2026-12-06T12:00:00Z"}
            ]
        },
    )
    assert resp_503.status_code == 503


# ---------------------------------------------------------------------------
# POST /api/v1/stream/replay
# ---------------------------------------------------------------------------


def test_api_stream_replay_empty_and_json_bodies_deterministic(tmp_path):
    app, _ = _make_loaded_app(tmp_path)
    client = TestClient(app)

    resp_no_body = client.post("/api/v1/stream/replay")
    resp_empty_json = client.post("/api/v1/stream/replay", json={})

    assert resp_no_body.status_code == 200
    assert resp_empty_json.status_code == 200

    body1 = resp_no_body.json()
    body2 = resp_empty_json.json()

    assert body1["summary"] == body2["summary"]
    assert body1["timeline"] == body2["timeline"]
    assert body1["spikes"] == body2["spikes"]
    assert body1["duration_sec"] == body2["duration_sec"]

    assert body1["summary"]["filtered_count"] >= 1
    assert body1["duration_sec"] > 0.0
    spike_kinds = {sp["kind"] for sp in body1["spikes"]}
    assert "positive_surge" in spike_kinds
    assert "negative_surge" in spike_kinds

    # Partial max_messages option
    resp_limited = client.post("/api/v1/stream/replay", json={"max_messages": 20})
    assert resp_limited.status_code == 200
    assert resp_limited.json()["summary"]["total_received"] == 20


def test_api_stream_replay_unloaded_and_missing_log(tmp_path, monkeypatch):
    unloaded_app, _ = _make_unloaded_app(tmp_path)
    assert TestClient(unloaded_app).post("/api/v1/stream/replay").status_code == 503

    app, _ = _make_loaded_app(tmp_path)
    monkeypatch.setattr(
        ReplayConnector,
        "DEFAULT_DEMO_LOG_PATH",
        tmp_path / "nonexistent_demo_log.jsonl",
    )
    resp_404 = TestClient(app).post("/api/v1/stream/replay")
    assert resp_404.status_code == 404


# ---------------------------------------------------------------------------
# Session lifecycle: start / step / stop / status
# (tested both WITHOUT and WITH `with TestClient(app)`)
# ---------------------------------------------------------------------------


def _assert_replay_session_lifecycle(client: TestClient) -> None:
    # Initial status: inactive
    init_status = client.get("/api/v1/stream/status")
    assert init_status.status_code == 200
    assert init_status.json()["active"] is False
    assert init_status.json()["snapshot"] is None

    # Step before start -> 409
    no_session_step = client.post("/api/v1/stream/session/step", json={"step_count": 10})
    assert no_session_step.status_code == 409

    # Start replay session
    start_resp = client.post(
        "/api/v1/stream/session/start",
        json={"mode": "replay", "speed": 2.0, "window_seconds": 10.0, "step_seconds": 5.0},
    )
    assert start_resp.status_code == 200
    start_data = start_resp.json()
    assert start_data["active"] is True
    assert start_data["mode"] == "replay"
    assert start_data["error"] is None

    # Step 15 messages deterministically via step_count
    step_resp = client.post(
        "/api/v1/stream/session/step",
        json={"step_count": 15},
    )
    assert step_resp.status_code == 200
    step_data = step_resp.json()
    assert step_data["active"] is True
    assert step_data["snapshot"]["summary"]["total_received"] == 15

    # Status reflects stepped snapshot
    status_resp = client.get("/api/v1/stream/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["active"] is True
    assert status_resp.json()["snapshot"]["summary"]["total_received"] == 15

    # Stop preserves snapshot and marks session inactive
    stop_resp = client.post("/api/v1/stream/session/stop")
    assert stop_resp.status_code == 200
    stop_data = stop_resp.json()
    assert stop_data["active"] is False
    assert stop_data["snapshot"]["summary"]["total_received"] == 15

    # Step after stop -> 409
    after_stop_step = client.post("/api/v1/stream/session/step")
    assert after_stop_step.status_code == 409


def test_api_stream_session_lifecycle_without_context_manager(tmp_path):
    app, _ = _make_loaded_app(tmp_path)
    client = TestClient(app)
    _assert_replay_session_lifecycle(client)


def test_api_stream_session_lifecycle_with_context_manager(tmp_path):
    app, _ = _make_loaded_app(tmp_path)
    with TestClient(app) as client:
        _assert_replay_session_lifecycle(client)


def test_api_stream_session_validation_unloaded_and_connector_errors(tmp_path, monkeypatch):
    app, engine = _make_loaded_app(tmp_path)
    client = TestClient(app)

    # Missing / blank target on twitch & youtube -> 422
    for bad_payload in [
        {"mode": "twitch"},
        {"mode": "twitch", "target": "   "},
        {"mode": "youtube"},
        {"mode": "youtube", "target": ""},
    ]:
        resp = client.post("/api/v1/stream/session/start", json=bad_payload)
        assert resp.status_code == 422

    # Invalid replay target path -> ConnectorConnectionError -> 503
    bad_replay = client.post(
        "/api/v1/stream/session/start",
        json={"mode": "replay", "target": str(tmp_path / "does_not_exist.jsonl")},
    )
    assert bad_replay.status_code == 503
    assert client.get("/api/v1/stream/status").json()["active"] is False

    # Twitch connection failure -> 503
    def fail_twitch_connect(self):
        raise ConnectorConnectionError("mock twitch offline")

    monkeypatch.setattr(TwitchIRCConnector, "connect", fail_twitch_connect)
    twitch_503 = client.post(
        "/api/v1/stream/session/start",
        json={"mode": "twitch", "target": "demo_channel"},
    )
    assert twitch_503.status_code == 503

    # YouTube missing pytchat -> ConnectorDependencyError -> 503
    def fail_youtube_dep(self):
        raise ConnectorDependencyError("pytchat not installed")

    monkeypatch.setattr(YouTubeLiveConnector, "connect", fail_youtube_dep)
    yt_503 = client.post(
        "/api/v1/stream/session/start",
        json={"mode": "youtube", "target": "dQw4w9WgXcQ"},
    )
    assert yt_503.status_code == 503

    # Unloaded engine -> 503 on /session/start
    unloaded_app, _ = _make_unloaded_app(tmp_path)
    unloaded_client = TestClient(unloaded_app)
    assert (
        unloaded_client.post("/api/v1/stream/session/start", json={"mode": "replay"}).status_code
        == 503
    )

    # Unloaded engine during active session -> 503 on /session/step
    start_ok = client.post("/api/v1/stream/session/start", json={"mode": "replay"})
    assert start_ok.status_code == 200
    engine.model = None
    step_503 = client.post("/api/v1/stream/session/step", json={"step_count": 5})
    assert step_503.status_code == 503
    client.post("/api/v1/stream/session/stop")


# ---------------------------------------------------------------------------
# Streamlit UI in-process verification (§6.6)
# ---------------------------------------------------------------------------


def test_streamlit_streaming_tab_inprocess_and_compiles(monkeypatch):
    streaming_tab_path = PROJECT_ROOT / "app" / "streaming_tab.py"
    streamlit_app_path = PROJECT_ROOT / "app" / "streamlit_app.py"

    # Both UI files compile cleanly without syntax errors
    py_compile.compile(str(streaming_tab_path), doraise=True)
    py_compile.compile(str(streamlit_app_path), doraise=True)

    # Verify app/streaming_tab.py does not import uvicorn or pytchat directly
    tree = ast.parse(streaming_tab_path.read_text(encoding="utf-8"))
    imported_roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "uvicorn" not in imported_roots
    assert "pytchat" not in imported_roots

    # Import app.streaming_tab in isolation from uvicorn/pytchat
    for blocked in ("uvicorn", "pytchat"):
        monkeypatch.setitem(sys.modules, blocked, None)
    sys.modules.pop("app.streaming_tab", None)
    mod = importlib.import_module("app.streaming_tab")
    assert callable(getattr(mod, "render_streaming_tab", None))


def test_streamlit_app_apptest_smoke(monkeypatch):
    import matplotlib

    monkeypatch.setenv("MPLBACKEND", "Agg")
    matplotlib.use("Agg")

    from streamlit.testing.v1 import AppTest

    app_path = PROJECT_ROOT / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()

    assert not at.exception
    # По умолчанию активен пользовательский режим (2 вкладки, без кнопок переобучения)
    assert len(at.tabs) == 2
    assert not [b for b in at.button if b.key == "sidebar_retrain_btn"]

    # Run Replay log end-to-end inside User mode and verify no widget/state exceptions
    run_all_buttons = [b for b in at.button if b.key == "stream_btn_run_all"]
    assert len(run_all_buttons) == 1
    run_all_buttons[0].click().run()
    assert not at.exception

    # Switch to Dev mode via sidebar toggle and verify all 3 tabs and dev controls render
    dev_toggles = [t for t in at.toggle if t.key == "ui_dev_mode_toggle"]
    assert len(dev_toggles) == 1
    dev_toggles[0].set_value(True).run()
    assert not at.exception
    assert len(at.tabs) == 3
    assert [b for b in at.button if b.key == "sidebar_retrain_btn"]
    assert [b for b in at.button if b.key == "stream_retrain_btn"]

    # Switch source mode to Twitch inside Dev mode (exercises stream_autosave_log update)
    source_radios = [r for r in at.radio if r.key == "stream_source_mode"]
    assert len(source_radios) == 1
    source_radios[0].set_value("twitch").run()
    assert not at.exception


def test_api_stream_analyze_emotes_and_session_log_export(tmp_path):
    app, _ = _make_loaded_app(tmp_path)
    client = TestClient(app)

    # Before any session -> 404 on log exports
    assert client.get("/api/v1/stream/log/jsonl").status_code == 404
    assert client.get("/api/v1/stream/log/csv").status_code == 404

    resp = client.post(
        "/api/v1/stream/analyze",
        json={
            "messages": [
                {"text": "KEKW", "timestamp": "2026-12-06T12:00:00Z", "author": "u1"},
                {"text": "PogChamp LUL", "timestamp": "2026-12-06T12:00:01Z", "author": "u2"},
                {
                    "text": "отличный доклад KEKW",
                    "timestamp": "2026-12-06T12:00:02Z",
                    "author": "u3",
                },
            ],
            "ignore_latin_tokens": True,
            "min_confidence": 0.42,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["non_russian_count"] == 2
    by_text = {m["text"]: m for m in body["recent_messages"]}
    assert by_text["KEKW"]["label"] == "neutral"
    assert by_text["PogChamp LUL"]["label"] == "neutral"
    assert by_text["отличный доклад KEKW"]["label"] == "positive"

    # Session start -> step -> stop -> export logs (preserved even after stop)
    assert (
        client.post(
            "/api/v1/stream/session/start",
            json={"mode": "replay", "max_identical_global": 10},
        ).status_code
        == 200
    )
    assert (
        client.post("/api/v1/stream/session/step", json={"step_count": 10}).status_code
        == 200
    )
    assert client.post("/api/v1/stream/session/stop").status_code == 200

    jsonl_resp = client.get("/api/v1/stream/log/jsonl")
    assert jsonl_resp.status_code == 200
    assert len(jsonl_resp.text.strip().splitlines()) == 10

    csv_resp = client.get("/api/v1/stream/log/csv")
    assert csv_resp.status_code == 200
    assert "scoring_note" in csv_resp.content.decode("utf-8-sig")

    # Exclude non-Russian messages from sentiment index via API
    excl_resp = client.post(
        "/api/v1/stream/analyze",
        json={
            "messages": [
                {"text": "KEKW", "timestamp": "2026-12-06T12:00:00Z", "author": "u1"},
                {"text": "PogChamp", "timestamp": "2026-12-06T12:00:01Z", "author": "u2"},
                {
                    "text": "Товар супер, всё очень понравилось!",
                    "timestamp": "2026-12-06T12:00:02Z",
                    "author": "u3",
                },
            ],
            "ignore_latin_tokens": True,
            "non_russian_policy": "exclude_from_sentiment",
        },
    )
    assert excl_resp.status_code == 200
    excl_body = excl_resp.json()
    assert excl_body["latest_point"]["message_count"] == 3
    assert excl_body["summary"]["avg_sentiment_index"] > 0.4
    assert excl_body["latest_point"]["positive_ratio"] == pytest.approx(1.0)
