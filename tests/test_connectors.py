from datetime import datetime, timedelta, timezone
import importlib
import json
import socket
from types import SimpleNamespace
from typing import List, Optional

import pytest

from src.streaming.connectors import (
    ConnectorConnectionError,
    ConnectorDependencyError,
    ReplayConnector,
    TwitchIRCConnector,
    YouTubeLiveConnector,
    extract_youtube_video_id,
    normalize_twitch_channel,
    parse_twitch_irc_line,
)


# ---------------------------------------------------------------------------
# ReplayConnector
# ---------------------------------------------------------------------------


def test_replay_connector_validation_and_error_cases(tmp_path):
    with pytest.raises(ValueError):
        ReplayConnector(speed=0.0)
    with pytest.raises(ValueError):
        ReplayConnector(speed=-1.5)
    with pytest.raises(ValueError):
        ReplayConnector(loop_gap_sec=-0.1)

    missing_conn = ReplayConnector(log_path=tmp_path / "missing.jsonl")
    with pytest.raises(ConnectorConnectionError):
        missing_conn.connect()

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    empty_conn = ReplayConnector(log_path=empty_file)
    with pytest.raises(ConnectorConnectionError):
        empty_conn.connect()

    unconnected = ReplayConnector(log_path=ReplayConnector.DEFAULT_DEMO_LOG_PATH)
    with pytest.raises(ConnectorConnectionError):
        unconnected.poll()
    with pytest.raises(ConnectorConnectionError):
        unconnected.poll_step()


def test_replay_connector_loads_demo_log_and_read_all():
    conn = ReplayConnector(log_path=ReplayConnector.DEFAULT_DEMO_LOG_PATH)
    messages = conn.read_all()

    assert conn.is_connected is True
    assert len(messages) > 50
    assert conn.progress == 1.0
    assert conn.is_finished is True
    assert all(msg.source == "replay" for msg in messages)
    assert all(msg.timestamp.tzinfo == timezone.utc for msg in messages)

    offsets = [msg.offset_sec for msg in messages]
    assert offsets[0] == 0.0
    assert offsets == sorted(offsets)
    conn.close()
    assert conn.is_connected is False


def test_replay_connector_poll_step_and_anchor_to_now(tmp_path):
    log_file = tmp_path / "sample.jsonl"
    records = [
        {"offset_sec": 0.0, "timestamp": "2020-01-01T10:00:00Z", "author": "u1", "text": "первое"},
        {"offset_sec": 2.5, "timestamp": "2020-01-01T10:00:02.500000Z", "author": "u2", "text": "второе"},
        {"offset_sec": 5.0, "timestamp": "2020-01-01T10:00:05Z", "author": "u3", "text": "третье"},
    ]
    log_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")

    before = datetime.now(timezone.utc)
    with ReplayConnector(log_path=log_file, anchor_to_now=True) as conn:
        batch1 = conn.poll_step(2)
        assert [m.text for m in batch1] == ["первое", "второе"]
        assert conn.is_finished is False

        batch2 = conn.poll_step(5)
        assert [m.text for m in batch2] == ["третье"]
        assert conn.is_finished is True
        assert conn.poll_step(5) == []

        after = datetime.now(timezone.utc)
        assert before - timedelta(seconds=2) <= batch1[0].timestamp <= after + timedelta(seconds=2)
        assert (batch2[0].timestamp - batch1[0].timestamp).total_seconds() == pytest.approx(5.0, abs=1e-4)


def test_replay_connector_paced_poll_and_loop_monotonic_shift(tmp_path):
    log_file = tmp_path / "loop.jsonl"
    records = [
        {"offset_sec": 0.0, "timestamp": "2026-01-01T12:00:00Z", "author": "u1", "text": "старт"},
        {"offset_sec": 2.0, "timestamp": "2026-01-01T12:00:02Z", "author": "u2", "text": "середина"},
        {"offset_sec": 4.0, "timestamp": "2026-01-01T12:00:04Z", "author": "u3", "text": "финиш"},
    ]
    log_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")

    clock_now = [10.0]
    conn = ReplayConnector(
        log_path=log_file,
        speed=2.0,
        loop=True,
        loop_gap_sec=1.5,
        clock=lambda: clock_now[0],
    )
    conn.connect()

    # At t=10.0 (elapsed 0.0) -> offset 0.0 emitted
    p0 = conn.poll(max_messages=10)
    assert [m.text for m in p0] == ["старт"]
    assert p0[0].offset_sec == 0.0

    # At t=11.0 -> elapsed = (11.0 - 10.0) * 2.0 = 2.0 -> offset 2.0 emitted
    clock_now[0] = 11.0
    p1 = conn.poll(max_messages=10)
    assert [m.text for m in p1] == ["середина"]

    # At t=12.0 -> elapsed = 4.0 -> offset 4.0 emitted (finishes loop 0)
    clock_now[0] = 12.0
    p2 = conn.poll(max_messages=10)
    assert [m.text for m in p2] == ["финиш"]

    # Next poll starts loop 1; timestamps and offset_sec shift monotonically by duration(4.0) + loop_gap(1.5) = 5.5
    p3 = conn.poll(max_messages=10)
    assert [m.text for m in p3] == ["старт"]
    assert p3[0].offset_sec == pytest.approx(5.5)
    assert (p3[0].timestamp - p0[0].timestamp).total_seconds() == pytest.approx(5.5)
    assert p3[0].timestamp > p2[0].timestamp


# ---------------------------------------------------------------------------
# TwitchIRCConnector (fully mocked socket, zero network access)
# ---------------------------------------------------------------------------


class _FakeSocket:
    def __init__(self, recv_actions: List[object], connect_error: Optional[Exception] = None):
        self._actions = list(recv_actions)
        self._connect_error = connect_error
        self.sent: List[bytes] = []
        self.connected_to = None
        self.timeout = None
        self.closed = False

    def settimeout(self, timeout: float) -> None:
        self.timeout = timeout

    def connect(self, addr) -> None:
        if self._connect_error is not None:
            raise self._connect_error
        self.connected_to = addr

    def sendall(self, data: bytes) -> None:
        self.sent.append(data)

    def recv(self, bufsize: int) -> bytes:
        if not self._actions:
            raise socket.timeout("no more scripted frames")
        action = self._actions.pop(0)
        if isinstance(action, BaseException):
            raise action
        return action  # type: ignore[return-value]

    def close(self) -> None:
        self.closed = True


def test_twitch_helpers_channel_normalization_and_line_parsing():
    assert normalize_twitch_channel("#MyChannel") == "mychannel"
    assert normalize_twitch_channel("https://www.twitch.tv/TestStream") == "teststream"
    assert normalize_twitch_channel("twitch.tv/Stream_01") == "stream_01"

    with pytest.raises(ValueError):
        normalize_twitch_channel("   ")
    with pytest.raises(ValueError):
        normalize_twitch_channel("https://twitch.tv/")

    tagged = "@badge-info=;color=#FF0000 :ivan_ru!ivan_ru@ivan_ru.tmi.twitch.tv PRIVMSG #demo :Огоооонь стрим!"
    msg = parse_twitch_irc_line(tagged)
    assert msg is not None
    assert msg.author == "ivan_ru"
    assert msg.text == "Огоооонь стрим!"
    assert msg.source == "twitch"

    assert parse_twitch_irc_line(":tmi.twitch.tv NOTICE #demo :Welcome") is None
    assert parse_twitch_irc_line(":u!u@u.tmi.twitch.tv PRIVMSG #demo :   ") is None


def test_twitch_connector_ping_pong_utf8_chunk_reassembly_and_overflow():
    # Split a multi-byte UTF-8 Cyrillic message right in the middle of a 2-byte character!
    full_payload = (
        b"PING :tmi.twitch.tv\r\n"
        + ":viewer1!v1@v1.tmi.twitch.tv PRIVMSG #demo :Привет мир!\r\n".encode("utf-8")
        + ":viewer2!v2@v2.tmi.twitch.tv PRIVMSG #demo :Отличный доклад\r\n".encode("utf-8")
        + ":viewer3!v3@v3.tmi.twitch.tv PRIVMSG #demo :Супер демо\r\n".encode("utf-8")
    )
    # Find the UTF-8 byte boundary inside "Привет" and split there
    privet_bytes = "Привет".encode("utf-8")
    split_pos = full_payload.index(privet_bytes) + 3  # inside 2-byte Cyrillic char
    chunk1 = full_payload[:split_pos]
    chunk2 = full_payload[split_pos:]

    fake_sock = _FakeSocket([chunk1, chunk2, socket.timeout()])
    conn = TwitchIRCConnector(
        channel="#DemoChan",
        nick="justinfan12345",
        socket_factory=lambda: fake_sock,
    )
    conn.connect()
    assert conn.is_connected is True
    assert fake_sock.connected_to == ("irc.chat.twitch.tv", 6667)
    handshake = b"".join(fake_sock.sent).decode("utf-8")
    assert "PASS SCHMOOPIIE" in handshake
    assert "NICK justinfan12345" in handshake
    assert "JOIN #demochan" in handshake

    # max_messages=2 causes the 3rd message to remain in _pending_messages
    batch1 = conn.poll(max_messages=2)
    assert [m.author for m in batch1] == ["viewer1", "viewer2"]
    assert batch1[0].text == "Привет мир!"
    assert "\ufffd" not in batch1[0].text
    assert len(conn._pending_messages) == 1

    # PONG must have been sent in response to PING
    sent_text = b"".join(fake_sock.sent).decode("utf-8")
    assert "PONG :tmi.twitch.tv\r\n" in sent_text

    # Second poll drains _pending_messages cleanly
    batch2 = conn.poll(max_messages=2)
    assert [m.author for m in batch2] == ["viewer3"]
    assert batch2[0].text == "Супер демо"

    # Timeout returns [] without dropping connection
    assert conn.poll(max_messages=5) == []
    assert conn.is_connected is True

    conn.close()
    assert conn.is_connected is False
    assert fake_sock.closed is True


def test_twitch_connector_errors_and_eof():
    fail_connect_sock = _FakeSocket([], connect_error=OSError("network unreachable"))
    conn_fail = TwitchIRCConnector("demo", socket_factory=lambda: fail_connect_sock)
    with pytest.raises(ConnectorConnectionError):
        conn_fail.connect()
    assert conn_fail.is_connected is False

    eof_sock = _FakeSocket([b""])
    conn_eof = TwitchIRCConnector("demo", socket_factory=lambda: eof_sock)
    conn_eof.connect()
    with pytest.raises(ConnectorConnectionError):
        conn_eof.poll()
    assert conn_eof.is_connected is False

    err_sock = _FakeSocket([OSError("connection reset")])
    conn_err = TwitchIRCConnector("demo", socket_factory=lambda: err_sock)
    conn_err.connect()
    with pytest.raises(ConnectorConnectionError):
        conn_err.poll()
    assert conn_err.is_connected is False


# ---------------------------------------------------------------------------
# YouTubeLiveConnector (mocked pytchat, zero network access)
# ---------------------------------------------------------------------------


def test_youtube_extract_video_id():
    assert extract_youtube_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://youtu.be/dQw4w9WgXcQ?si=abc") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://www.youtube.com/live/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://www.youtube.com/embed/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    for invalid in ["", "   ", "too_short", "https://example.com/watch?v=dQw4w9WgXcQ"]:
        with pytest.raises(ValueError):
            extract_youtube_video_id(invalid)


def test_youtube_missing_pytchat_raises_dependency_error(monkeypatch):
    real_import = importlib.import_module

    def fake_import(name: str, package=None):
        if name == "pytchat":
            raise ModuleNotFoundError("No module named 'pytchat'")
        return real_import(name, package=package)

    monkeypatch.setattr(importlib, "import_module", fake_import)

    conn = YouTubeLiveConnector("dQw4w9WgXcQ")
    with pytest.raises(ConnectorDependencyError):
        conn.connect()


def test_youtube_connector_with_mock_pytchat_and_overflow(monkeypatch):
    class _FakeChatData:
        def __init__(self, items):
            self._items = items

        def sync_items(self):
            return self._items

    class _FakeClient:
        def __init__(self):
            self.alive = True
            self.terminated = False
            self.get_calls = 0

        def is_alive(self):
            return self.alive

        def get(self):
            self.get_calls += 1
            if self.get_calls > 1:
                return _FakeChatData([])
            return _FakeChatData(
                [
                    SimpleNamespace(
                        message="Первое сообщение",
                        author=SimpleNamespace(name="alice"),
                        datetime="2026-05-15T14:00:01Z",
                    ),
                    SimpleNamespace(
                        message="Второе сообщение",
                        author=SimpleNamespace(name="bob"),
                        datetime="2026-05-15T14:00:02Z",
                    ),
                    SimpleNamespace(
                        message="Третье сообщение",
                        author=SimpleNamespace(name="carol"),
                        datetime="2026-05-15T14:00:03Z",
                    ),
                ]
            )

        def terminate(self):
            self.terminated = True

    created_calls = []
    fake_client = _FakeClient()

    def fake_create(video_id: str, interruptable: bool = True):
        created_calls.append((video_id, interruptable))
        return fake_client

    fake_pytchat = SimpleNamespace(create=fake_create)
    real_import = importlib.import_module

    def fake_import(name: str, package=None):
        if name == "pytchat":
            return fake_pytchat
        return real_import(name, package=package)

    monkeypatch.setattr(importlib, "import_module", fake_import)

    conn = YouTubeLiveConnector("https://www.youtube.com/live/dQw4w9WgXcQ")
    conn.connect()

    assert created_calls == [("dQw4w9WgXcQ", False)]
    assert conn.is_connected is True

    batch1 = conn.poll(max_messages=2)
    assert [m.text for m in batch1] == ["Первое сообщение", "Второе сообщение"]
    assert [m.author for m in batch1] == ["alice", "bob"]
    assert all(m.source == "youtube" for m in batch1)
    assert len(conn._pending_messages) == 1

    # Second poll drains _pending_messages without hitting client.get() when satisfied
    batch2 = conn.poll(max_messages=1)
    assert [m.text for m in batch2] == ["Третье сообщение"]
    assert fake_client.get_calls == 1
    assert conn.poll(max_messages=5) == []

    conn.close()
    assert fake_client.terminated is True
    assert conn.is_connected is False


def test_youtube_connector_offline_and_stream_ended_errors():
    class _DeadClient:
        def __init__(self, alive_sequence, fail_on_get=False):
            self._alive_seq = list(alive_sequence)
            self._fail_on_get = fail_on_get
            self.terminated = False

        def is_alive(self):
            if self._alive_seq:
                return self._alive_seq.pop(0)
            return False

        def get(self):
            if self._fail_on_get:
                raise RuntimeError("network error")
            return SimpleNamespace(sync_items=lambda: [])

        def terminate(self):
            self.terminated = True

    dead_on_connect = _DeadClient([False])
    conn1 = YouTubeLiveConnector("dQw4w9WgXcQ", client_factory=lambda vid: dead_on_connect)
    with pytest.raises(ConnectorConnectionError):
        conn1.connect()
    assert dead_on_connect.terminated is True

    dies_on_poll = _DeadClient([True, False])
    conn2 = YouTubeLiveConnector("dQw4w9WgXcQ", client_factory=lambda vid: dies_on_poll)
    conn2.connect()
    with pytest.raises(ConnectorConnectionError):
        conn2.poll()
    assert conn2.is_connected is False
    assert dies_on_poll.terminated is True

    errors_on_get = _DeadClient([True, True], fail_on_get=True)
    conn3 = YouTubeLiveConnector("dQw4w9WgXcQ", client_factory=lambda vid: errors_on_get)
    conn3.connect()
    with pytest.raises(ConnectorConnectionError):
        conn3.poll()
    assert conn3.is_connected is False
    assert errors_on_get.terminated is True
