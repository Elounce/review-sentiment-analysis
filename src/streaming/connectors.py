from abc import ABC, abstractmethod
from collections import deque
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import importlib
import json
from pathlib import Path
import random
import re
import socket
import time
from typing import Any, Callable, Deque, List, Optional
from urllib.parse import parse_qs, urlparse

from src.core.preprocess import PROJECT_ROOT
from src.streaming.schemas import StreamMessage, ensure_utc

_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_DEFAULT_SYNTHETIC_BASE_TS = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


class ConnectorError(RuntimeError):
    """Базовое исключение коннекторов потоковых чатов."""


class ConnectorDependencyError(ConnectorError):
    """Исключение при отсутствии опциональной зависимости коннектора."""


class ConnectorConnectionError(ConnectorError):
    """Исключение при ошибке подключения, чтения или недоступности источника."""


class ChatConnector(ABC):
    """Абстрактный базовый класс источника потоковых сообщений чата."""

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Идентификатор типа источника сообщений."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Признак активного подключения к источнику."""

    @abstractmethod
    def connect(self) -> None:
        """Устанавливает подключение или инициализирует чтение источника."""

    @abstractmethod
    def poll(self, max_messages: int = 100) -> List[StreamMessage]:
        """Возвращает очередную порцию доступных сообщений (до max_messages)."""

    @abstractmethod
    def close(self) -> None:
        """Корректно закрывает подключение и освобождает ресурсы."""

    def __enter__(self) -> "ChatConnector":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


@dataclass
class _ReplayEntry:
    offset_sec: float
    timestamp: datetime
    author: Optional[str]
    text: str
    source: str


def _parse_iso_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return ensure_utc(value)
    text = str(value).strip()
    if not text:
        raise ValueError("Пустая временная метка")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return ensure_utc(datetime.fromisoformat(text))
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
            try:
                return ensure_utc(datetime.strptime(text, fmt))
            except ValueError:
                continue
        raise


class ReplayConnector(ChatConnector):
    """Оффлайн-коннектор воспроизведения записанного лога чата (.jsonl или .csv)."""

    DEFAULT_DEMO_LOG_PATH: Path = PROJECT_ROOT / "data" / "demo_stream_chat.jsonl"

    def __init__(
        self,
        log_path: Path = DEFAULT_DEMO_LOG_PATH,
        speed: float = 1.0,
        anchor_to_now: bool = False,
        loop: bool = False,
        loop_gap_sec: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if speed <= 0:
            raise ValueError("speed must be greater than 0")
        if loop_gap_sec < 0.0:
            raise ValueError("loop_gap_sec must be greater than or equal to 0.0")

        self.log_path = Path(log_path)
        self.speed = float(speed)
        self.anchor_to_now = bool(anchor_to_now)
        self.loop = bool(loop)
        self.loop_gap_sec = float(loop_gap_sec)
        self._clock = clock

        self._entries: List[_ReplayEntry] = []
        self._cursor: int = 0
        self._loop_count: int = 0
        self._start_clock: Optional[float] = None
        self._anchor_base: Optional[datetime] = None
        self._connected: bool = False
        self._duration_sec: float = 0.0

    @property
    def source_name(self) -> str:
        return "replay"

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def duration_sec(self) -> float:
        return self._duration_sec

    @property
    def progress(self) -> float:
        if not self._entries:
            return 0.0
        return min(1.0, max(0.0, self._cursor / len(self._entries)))

    @property
    def is_finished(self) -> bool:
        if not self._entries:
            return False
        return (not self.loop) and (self._cursor >= len(self._entries))

    def _load_raw_records(self) -> List[dict]:
        if not self.log_path.is_file():
            raise ConnectorConnectionError(f"Файл лога не найден: {self.log_path}")

        suffix = self.log_path.suffix.lower()
        records: List[dict] = []
        try:
            if suffix == ".csv":
                with self.log_path.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.DictReader(handle)
                    if reader.fieldnames is None:
                        raise ConnectorConnectionError(
                            f"CSV-файл лога не содержит заголовков: {self.log_path}"
                        )
                    for row in reader:
                        records.append(dict(row))
            else:
                with self.log_path.open("r", encoding="utf-8") as handle:
                    for line_no, raw_line in enumerate(handle, start=1):
                        stripped = raw_line.strip()
                        if not stripped:
                            continue
                        obj = json.loads(stripped)
                        if not isinstance(obj, dict):
                            raise ConnectorConnectionError(
                                f"Строка {line_no} в {self.log_path} не является JSON-объектом"
                            )
                        records.append(obj)
        except ConnectorConnectionError:
            raise
        except Exception as exc:
            raise ConnectorConnectionError(
                f"Не удалось прочитать лог воспроизведения {self.log_path}: {exc}"
            ) from exc

        if not records:
            raise ConnectorConnectionError(f"Лог воспроизведения пуст: {self.log_path}")
        return records

    def _load_entries(self) -> List[_ReplayEntry]:
        raw_records = self._load_raw_records()
        parsed_rows = []
        present_timestamps: List[datetime] = []

        for idx, row in enumerate(raw_records):
            raw_text = row.get("text")
            if raw_text is None or not str(raw_text).strip():
                raise ConnectorConnectionError(
                    f"Запись #{idx + 1} в {self.log_path} не содержит непустого поля 'text'"
                )
            text = str(raw_text)

            raw_author = row.get("author")
            author = str(raw_author).strip() if raw_author is not None else ""
            norm_author: Optional[str] = author if author else None

            raw_source = row.get("source")
            source = str(raw_source).strip() if raw_source else "replay"

            raw_ts = row.get("timestamp")
            ts: Optional[datetime] = None
            if raw_ts is not None and str(raw_ts).strip() != "":
                try:
                    ts = _parse_iso_datetime(raw_ts)
                except Exception as exc:
                    raise ConnectorConnectionError(
                        f"Некорректная временная метка в записи #{idx + 1}: {raw_ts}"
                    ) from exc
                present_timestamps.append(ts)

            raw_offset = row.get("offset_sec")
            offset: Optional[float] = None
            if raw_offset is not None and str(raw_offset).strip() != "":
                try:
                    offset = float(raw_offset)
                except (TypeError, ValueError) as exc:
                    raise ConnectorConnectionError(
                        f"Некорректный offset_sec в записи #{idx + 1}: {raw_offset}"
                    ) from exc

            if ts is None and offset is None:
                raise ConnectorConnectionError(
                    f"Запись #{idx + 1} в {self.log_path} должна содержать 'timestamp' или 'offset_sec'"
                )

            parsed_rows.append((idx, offset, ts, norm_author, text, source))

        min_ts = min(present_timestamps) if present_timestamps else _DEFAULT_SYNTHETIC_BASE_TS

        entries: List[_ReplayEntry] = []
        for _, offset, ts, norm_author, text, source in parsed_rows:
            if offset is None:
                assert ts is not None
                offset = max(0.0, (ts - min_ts).total_seconds())
            if ts is None:
                ts = min_ts + timedelta(seconds=offset)
            entries.append(
                _ReplayEntry(
                    offset_sec=float(offset),
                    timestamp=ensure_utc(ts),
                    author=norm_author,
                    text=text,
                    source=source,
                )
            )

        entries.sort(key=lambda e: (e.offset_sec, e.timestamp))
        return entries

    def connect(self) -> None:
        self._entries = self._load_entries()
        self._cursor = 0
        self._loop_count = 0
        self._start_clock = self._clock()
        self._anchor_base = datetime.now(timezone.utc) if self.anchor_to_now else None
        self._duration_sec = max((e.offset_sec for e in self._entries), default=0.0)
        self._connected = True

    def _materialize_message(self, entry: _ReplayEntry) -> StreamMessage:
        shift_sec = self._loop_count * (self._duration_sec + self.loop_gap_sec)
        loop_shift = timedelta(seconds=shift_sec)
        if self.anchor_to_now and self._anchor_base is not None:
            ts = self._anchor_base + timedelta(seconds=entry.offset_sec) + loop_shift
        else:
            ts = entry.timestamp + loop_shift

        return StreamMessage(
            text=entry.text,
            timestamp=ts,
            author=entry.author,
            source=entry.source,
            offset_sec=round(entry.offset_sec + shift_sec, 6),
        )

    def _advance_loop_if_needed(self) -> bool:
        if self._cursor < len(self._entries):
            return True
        if not self.loop:
            return False
        self._loop_count += 1
        self._cursor = 0
        self._start_clock = self._clock()
        return True

    def poll(self, max_messages: int = 100) -> List[StreamMessage]:
        if not self._connected:
            raise ConnectorConnectionError("ReplayConnector не подключён. Сначала вызовите connect().")
        if max_messages <= 0 or not self._entries:
            return []
        if not self._advance_loop_if_needed():
            return []

        assert self._start_clock is not None
        elapsed = max(0.0, (self._clock() - self._start_clock) * self.speed)

        emitted: List[StreamMessage] = []
        while self._cursor < len(self._entries) and len(emitted) < max_messages:
            entry = self._entries[self._cursor]
            if entry.offset_sec > elapsed:
                break
            emitted.append(self._materialize_message(entry))
            self._cursor += 1

        return emitted

    def poll_step(self, count: int = 10) -> List[StreamMessage]:
        """Детерминированно возвращает следующие count сообщений без привязки к системному времени."""
        if not self._connected:
            raise ConnectorConnectionError("ReplayConnector не подключён. Сначала вызовите connect().")
        if count <= 0 or not self._entries:
            return []
        if not self._advance_loop_if_needed():
            return []

        emitted: List[StreamMessage] = []
        while self._cursor < len(self._entries) and len(emitted) < count:
            emitted.append(self._materialize_message(self._entries[self._cursor]))
            self._cursor += 1
        return emitted

    def read_all(self) -> List[StreamMessage]:
        """Мгновенно возвращает все оставшиеся сообщения лога (без бесконечного цикла при loop=True)."""
        if not self._connected:
            self.connect()
        emitted: List[StreamMessage] = []
        while self._cursor < len(self._entries):
            emitted.append(self._materialize_message(self._entries[self._cursor]))
            self._cursor += 1
        return emitted

    def close(self) -> None:
        self._connected = False


def normalize_twitch_channel(channel: str) -> str:
    """Нормализует имя канала или URL Twitch к имени канала в нижнем регистре."""
    raw = str(channel).strip()
    if not raw:
        raise ValueError("Имя канала Twitch не должно быть пустым")

    if "://" in raw or "twitch.tv/" in raw.lower():
        candidate_url = raw if "://" in raw else f"https://{raw}"
        parsed = urlparse(candidate_url)
        path_parts = [part for part in parsed.path.split("/") if part]
        if not path_parts:
            raise ValueError(f"Не удалось извлечь канал Twitch из URL: {channel}")
        raw = path_parts[0]

    normalized = raw.lstrip("#").strip().lower()
    if not normalized or any(ch.isspace() for ch in normalized):
        raise ValueError(f"Некорректное имя канала Twitch: {channel}")
    return normalized


def parse_twitch_irc_line(
    line: str,
    received_at: Optional[datetime] = None,
) -> Optional[StreamMessage]:
    """Разбирает одну строку Twitch IRC и возвращает StreamMessage для PRIVMSG или None."""
    cleaned = line.rstrip("\r\n")
    if not cleaned:
        return None

    if cleaned.startswith("@"):
        if " " not in cleaned:
            return None
        _, cleaned = cleaned.split(" ", 1)

    if not cleaned.startswith(":") or " " not in cleaned[1:]:
        return None

    prefix, rest = cleaned[1:].split(" ", 1)
    if " :" not in rest:
        return None

    cmd_part, text = rest.split(" :", 1)
    cmd_tokens = cmd_part.split()
    if len(cmd_tokens) < 2 or cmd_tokens[0].upper() != "PRIVMSG":
        return None

    if not text.strip():
        return None

    author = prefix.split("!", 1)[0].strip() or None
    return StreamMessage(
        text=text,
        timestamp=ensure_utc(received_at),
        author=author,
        source="twitch",
    )


class TwitchIRCConnector(ChatConnector):
    """Анонимный read-only коннектор к Twitch IRC на базе стандартной библиотеки socket."""

    def __init__(
        self,
        channel: str,
        host: str = "irc.chat.twitch.tv",
        port: int = 6667,
        timeout_sec: float = 1.5,
        nick: Optional[str] = None,
        socket_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.channel = normalize_twitch_channel(channel)
        self.host = host
        self.port = int(port)
        self.timeout_sec = float(timeout_sec)
        self.nick = nick or f"justinfan{random.randint(10000, 99999)}"
        self._socket_factory = socket_factory

        self._sock: Optional[Any] = None
        self._connected: bool = False
        self._recv_buffer: bytes = b""
        self._pending_messages: Deque[StreamMessage] = deque()

    @property
    def source_name(self) -> str:
        return "twitch"

    @property
    def is_connected(self) -> bool:
        return self._connected and self._sock is not None

    def connect(self) -> None:
        self.close()
        sock = (
            self._socket_factory()
            if self._socket_factory is not None
            else socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        )
        try:
            sock.settimeout(self.timeout_sec)
            sock.connect((self.host, self.port))
            handshake = (
                f"PASS SCHMOOPIIE\r\n"
                f"NICK {self.nick}\r\n"
                f"JOIN #{self.channel}\r\n"
            ).encode("utf-8")
            sock.sendall(handshake)
        except (OSError, TimeoutError) as exc:
            try:
                sock.close()
            except Exception:
                pass
            self._sock = None
            self._connected = False
            raise ConnectorConnectionError(
                f"Не удалось подключиться к Twitch IRC (#{self.channel}): {exc}"
            ) from exc

        self._sock = sock
        self._connected = True
        self._recv_buffer = b""
        self._pending_messages.clear()

    def poll(self, max_messages: int = 100) -> List[StreamMessage]:
        if not self.is_connected:
            raise ConnectorConnectionError("TwitchIRCConnector не подключён.")
        if max_messages <= 0:
            return []

        results: List[StreamMessage] = []
        while self._pending_messages and len(results) < max_messages:
            results.append(self._pending_messages.popleft())
        if len(results) >= max_messages:
            return results

        assert self._sock is not None
        while len(results) + len(self._pending_messages) < max_messages:
            try:
                chunk = self._sock.recv(4096)
            except (socket.timeout, TimeoutError, BlockingIOError):
                break
            except OSError as exc:
                self.close()
                raise ConnectorConnectionError(f"Ошибка чтения из Twitch IRC: {exc}") from exc

            if not chunk:
                self.close()
                raise ConnectorConnectionError("Соединение с Twitch IRC закрыто удалённой стороной (EOF).")

            self._recv_buffer += chunk
            while b"\n" in self._recv_buffer:
                raw_line, self._recv_buffer = self._recv_buffer.split(b"\n", 1)
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r")
                if line == "PING" or line.startswith("PING "):
                    pong_payload = line[4:]
                    try:
                        self._sock.sendall(f"PONG{pong_payload}\r\n".encode("utf-8"))
                    except OSError as exc:
                        self.close()
                        raise ConnectorConnectionError(
                            f"Ошибка отправки PONG в Twitch IRC: {exc}"
                        ) from exc
                    continue

                msg = parse_twitch_irc_line(line)
                if msg is not None:
                    self._pending_messages.append(msg)

        while self._pending_messages and len(results) < max_messages:
            results.append(self._pending_messages.popleft())
        return results

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.sendall(b"QUIT\r\n")
            except Exception:
                pass
            try:
                self._sock.close()
            except Exception:
                pass
        self._sock = None
        self._connected = False
        self._recv_buffer = b""
        self._pending_messages.clear()


def extract_youtube_video_id(value: str) -> str:
    """Извлекает 11-символьный video_id YouTube из URL или идентификатора."""
    raw = str(value).strip()
    if not raw:
        raise ValueError("Пустой идентификатор или URL видео YouTube")

    if _YOUTUBE_ID_RE.match(raw):
        return raw

    candidate_url = raw if "://" in raw else f"https://{raw}"
    parsed = urlparse(candidate_url)
    host = parsed.netloc.lower()
    path_parts = [part for part in parsed.path.split("/") if part]

    candidate_id: Optional[str] = None
    if host.endswith("youtu.be"):
        if path_parts:
            candidate_id = path_parts[0]
    elif "youtube.com" in host or "youtube-nocookie.com" in host:
        query_v = parse_qs(parsed.query).get("v")
        if query_v:
            candidate_id = query_v[0]
        elif len(path_parts) >= 2 and path_parts[0] in {"live", "embed", "shorts", "v"}:
            candidate_id = path_parts[1]

    if candidate_id and _YOUTUBE_ID_RE.match(candidate_id):
        return candidate_id

    raise ValueError(f"Не удалось извлечь корректный YouTube video_id из: {value}")


def _parse_youtube_datetime(raw_dt: Any) -> datetime:
    if isinstance(raw_dt, datetime):
        return ensure_utc(raw_dt)
    if isinstance(raw_dt, str) and raw_dt.strip():
        try:
            return _parse_iso_datetime(raw_dt)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


class YouTubeLiveConnector(ChatConnector):
    """Коннектор к чату YouTube Live через опциональную библиотеку pytchat."""

    def __init__(
        self,
        video_id_or_url: str,
        client_factory: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.video_id = extract_youtube_video_id(video_id_or_url)
        self._client_factory = client_factory
        self._client: Optional[Any] = None
        self._connected: bool = False
        self._pending_messages: Deque[StreamMessage] = deque()

    @property
    def source_name(self) -> str:
        return "youtube"

    @property
    def is_connected(self) -> bool:
        return self._connected and self._client is not None

    def connect(self) -> None:
        self.close()
        if self._client_factory is not None:
            try:
                client = self._client_factory(self.video_id)
            except ConnectorError:
                raise
            except Exception as exc:
                raise ConnectorConnectionError(
                    f"Ошибка инициализации клиента YouTube Live ({self.video_id}): {exc}"
                ) from exc
        else:
            try:
                pytchat = importlib.import_module("pytchat")
            except ModuleNotFoundError as exc:
                raise ConnectorDependencyError(
                    "Опциональная библиотека 'pytchat' не установлена. "
                    "Установите её командой: pip install pytchat"
                ) from exc

            try:
                client = pytchat.create(video_id=self.video_id, interruptable=False)
            except Exception as exc:
                raise ConnectorConnectionError(
                    f"Не удалось подключиться к чату YouTube Live ({self.video_id}): {exc}"
                ) from exc

        try:
            alive = bool(client.is_alive())
        except Exception as exc:
            try:
                client.terminate()
            except Exception:
                pass
            raise ConnectorConnectionError(
                f"Ошибка проверки состояния чата YouTube Live ({self.video_id}): {exc}"
            ) from exc

        if not alive:
            try:
                client.terminate()
            except Exception:
                pass
            raise ConnectorConnectionError(
                f"Чат трансляции YouTube Live недоступен или уже завершён ({self.video_id})."
            )

        self._client = client
        self._connected = True
        self._pending_messages.clear()

    def poll(self, max_messages: int = 100) -> List[StreamMessage]:
        if not self.is_connected:
            raise ConnectorConnectionError("YouTubeLiveConnector не подключён.")
        if max_messages <= 0:
            return []

        results: List[StreamMessage] = []
        while self._pending_messages and len(results) < max_messages:
            results.append(self._pending_messages.popleft())
        if len(results) >= max_messages:
            return results

        assert self._client is not None
        try:
            if not self._client.is_alive():
                self.close()
                raise ConnectorConnectionError(
                    f"Трансляция YouTube Live ({self.video_id}) завершилась или недоступна."
                )
            chat_data = self._client.get()
            items = chat_data.sync_items() if chat_data is not None else []
        except ConnectorConnectionError:
            raise
        except Exception as exc:
            self.close()
            raise ConnectorConnectionError(
                f"Ошибка получения сообщений YouTube Live ({self.video_id}): {exc}"
            ) from exc

        for item in items or []:
            text = str(getattr(item, "message", "") or "")
            if not text.strip():
                continue
            author_obj = getattr(item, "author", None)
            raw_author = getattr(author_obj, "name", None) if author_obj is not None else None
            author = str(raw_author).strip() if raw_author is not None else ""
            norm_author: Optional[str] = author if author else None
            ts = _parse_youtube_datetime(getattr(item, "datetime", None))

            self._pending_messages.append(
                StreamMessage(
                    text=text,
                    timestamp=ts,
                    author=norm_author,
                    source="youtube",
                )
            )

        while self._pending_messages and len(results) < max_messages:
            results.append(self._pending_messages.popleft())
        return results

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.terminate()
            except Exception:
                pass
        self._client = None
        self._connected = False
        self._pending_messages.clear()
