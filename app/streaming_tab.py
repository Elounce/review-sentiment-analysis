from datetime import datetime, timezone
import html
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.core.engine import SentimentEngine
from src.core.preprocess import PROJECT_ROOT
from src.core.trainer import train_model
from src.streaming import (
    AggregatorConfig,
    ChatConnector,
    ConnectorConnectionError,
    ConnectorDependencyError,
    ConnectorError,
    FloodFilterConfig,
    NonRussianPolicy,
    ReplayConnector,
    ScoredStreamMessage,
    SpikeDetectorConfig,
    SpikeEvent,
    StreamPipeline,
    StreamScoringConfig,
    StreamSnapshot,
    TimelinePoint,
    TwitchIRCConnector,
    YouTubeLiveConnector,
)

SOURCE_REPLAY = "replay"
SOURCE_TWITCH = "twitch"
SOURCE_YOUTUBE = "youtube"

SOURCE_LABELS = {
    SOURCE_REPLAY: "📼 Replay Mode (демо-лог)",
    SOURCE_TWITCH: "🟣 Twitch IRC (live)",
    SOURCE_YOUTUBE: "🔴 YouTube Live (pytchat)",
}

SENTIMENT_LABELS = {
    "positive": "🟢 Позитив",
    "neutral": "🟡 Нейтрал",
    "negative": "🔴 Негатив",
}

SENTIMENT_COLORS = {
    "positive": "#2e7d32",
    "neutral": "#f9a825",
    "negative": "#c62828",
}

SPIKE_KIND_LABELS = {
    "positive_surge": "🟢 Всплеск позитива",
    "negative_surge": "🔴 Волна негатива",
    "volume_surge": "⚡ Скачок активности",
}

SPIKE_MARKER_STYLE = {
    "positive_surge": {"color": "#2e7d32", "marker": "^", "label": "Всплеск позитива"},
    "negative_surge": {"color": "#c62828", "marker": "v", "label": "Волна негатива"},
    "volume_surge": {"color": "#ef6c00", "marker": "D", "label": "Скачок активности"},
}


LOGS_DIR = PROJECT_ROOT / "data" / "logs"
STREAM_CORPUS_PATH = PROJECT_ROOT / "data" / "stream_corpus.csv"
VALID_LABELS = ("positive", "neutral", "negative")


def _close_active_connector() -> None:
    """Безопасно закрывает активный коннектор и останавливает автообновление."""
    connector: Optional[ChatConnector] = st.session_state.get("stream_connector")
    if connector is not None:
        try:
            connector.close()
        except Exception:
            pass
    st.session_state["stream_connector"] = None
    st.session_state["stream_running"] = False


def _create_pipeline(
    engine: SentimentEngine,
    window_seconds: float,
    step_seconds: float,
    flood_config: FloodFilterConfig,
    spike_config: SpikeDetectorConfig,
    scoring_config: StreamScoringConfig,
    recent_limit: int = 100,
    log_path: Optional[Path] = None,
) -> StreamPipeline:
    """Создаёт новый экземпляр StreamPipeline с текущими параметрами окна, фильтра, всплесков и оценки."""
    return StreamPipeline(
        engine=engine,
        filter_config=flood_config,
        aggregator_config=AggregatorConfig(
            window_seconds=float(window_seconds),
            step_seconds=float(step_seconds),
        ),
        spike_config=spike_config,
        scoring_config=scoring_config,
        recent_limit=int(recent_limit),
        log_path=log_path,
    )


def _ensure_session_state(
    engine: SentimentEngine,
    window_seconds: float,
    step_seconds: float,
    flood_config: FloodFilterConfig,
    spike_config: SpikeDetectorConfig,
    scoring_config: StreamScoringConfig,
    recent_limit: int = 100,
) -> StreamPipeline:
    """Инициализирует ключи st.session_state с префиксом stream_ и синхронизирует настройки."""
    if "stream_pipeline" not in st.session_state or st.session_state["stream_pipeline"] is None:
        st.session_state["stream_pipeline"] = _create_pipeline(
            engine=engine,
            window_seconds=window_seconds,
            step_seconds=step_seconds,
            flood_config=flood_config,
            spike_config=spike_config,
            scoring_config=scoring_config,
            recent_limit=recent_limit,
        )
    if "stream_connector" not in st.session_state:
        st.session_state["stream_connector"] = None
    if "stream_snapshot" not in st.session_state:
        st.session_state["stream_snapshot"] = None
    if "stream_running" not in st.session_state:
        st.session_state["stream_running"] = False
    if "stream_source_mode" not in st.session_state:
        st.session_state["stream_source_mode"] = SOURCE_REPLAY
    if "stream_prev_source_mode" not in st.session_state:
        st.session_state["stream_prev_source_mode"] = SOURCE_REPLAY
    if "stream_error" not in st.session_state:
        st.session_state["stream_error"] = None
    if "stream_status_msg" not in st.session_state:
        st.session_state["stream_status_msg"] = None
    if "stream_uploaded_replay_path" not in st.session_state:
        st.session_state["stream_uploaded_replay_path"] = None
    if "stream_uploaded_replay_sig" not in st.session_state:
        st.session_state["stream_uploaded_replay_sig"] = None

    pipeline: StreamPipeline = st.session_state["stream_pipeline"]
    pipeline.flood_filter.config = flood_config
    pipeline.aggregator.config.window_seconds = float(window_seconds)
    pipeline.aggregator.config.step_seconds = float(step_seconds)
    pipeline.spike_detector.config = spike_config
    pipeline.scoring_config = scoring_config
    pipeline.recent_limit = int(recent_limit)
    return pipeline


def _list_saved_replay_logs() -> List[Path]:
    """Возвращает сохранённые .jsonl-логи из data/logs/ в обратном хронологическом порядке."""
    if not LOGS_DIR.is_dir():
        return []
    return sorted(
        (p for p in LOGS_DIR.glob("*.jsonl") if p.is_file() and p.stat().st_size > 0),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def _new_session_log_path(mode: str) -> Path:
    """Формирует путь для автосохранения сырого лога текущей сессии."""
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return LOGS_DIR / f"stream_{mode}_{ts_tag}.jsonl"


def _build_connector(
    mode: str,
    speed: float,
    twitch_channel: str,
    youtube_target: str,
    replay_log_path: Path = ReplayConnector.DEFAULT_DEMO_LOG_PATH,
    replay_loop: bool = False,
    replay_anchor_to_now: bool = False,
) -> ChatConnector:
    """Создаёт и подключает коннектор выбранного источника."""
    if mode == SOURCE_REPLAY:
        connector = ReplayConnector(
            log_path=replay_log_path,
            speed=float(speed),
            anchor_to_now=bool(replay_anchor_to_now),
            loop=bool(replay_loop),
        )
        connector.connect()
        return connector
    if mode == SOURCE_TWITCH:
        connector = TwitchIRCConnector(channel=twitch_channel)
        connector.connect()
        return connector
    if mode == SOURCE_YOUTUBE:
        connector = YouTubeLiveConnector(video_id_or_url=youtube_target)
        connector.connect()
        return connector
    raise ValueError(f"Неизвестный режим источника: {mode}")


def _render_metric_cards(snapshot: StreamSnapshot, dev_mode: bool = False) -> None:
    """Отображает карточки ключевых метрик потока."""
    summary = snapshot.summary
    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "⚡ Скорость",
        f"{summary.latest_messages_per_sec:.2f} сообщ/с",
        delta=f"пик {summary.peak_messages_per_sec:.2f}",
        delta_color="off",
    )
    m2.metric(
        "🎭 Индекс тональности",
        f"{summary.latest_sentiment_index:+.3f}",
        delta=f"ср. {summary.avg_sentiment_index:+.3f}",
        delta_color="off",
    )
    m3.metric(
        "📨 Принято / Отфильтровано",
        f"{summary.accepted_count} / {summary.filtered_count}",
        delta=f"всего {summary.total_received}",
        delta_color="off",
    )
    m4.metric(
        "🚨 Всплески",
        str(summary.spike_count),
    )

    pos = summary.counts.get("positive", 0)
    neu = summary.counts.get("neutral", 0)
    neg = summary.counts.get("negative", 0)
    extra_notes: List[str] = []
    if dev_mode:
        if summary.non_russian_count > 0:
            extra_notes.append(f"без рус. текста: {summary.non_russian_count}")
        if summary.low_confidence_count > 0:
            extra_notes.append(f"низкая уверенность → нейтрал: {summary.low_confidence_count}")
        if summary.filtered_count > 0 and summary.filtered_reasons:
            formatted_reasons = ", ".join(
                f"{k}: {v}" for k, v in sorted(summary.filtered_reasons.items())
            )
            extra_notes.append(f"отфильтровано флуд-фильтром ({formatted_reasons})")
        extra_notes.insert(0, f"Задержка шага: {snapshot.total_latency_ms:.2f} мс")

    notes_suffix = f" | {' · '.join(extra_notes)}" if extra_notes else ""
    st.caption(
        f"Распределение принятых: 🟢 Позитив: {pos} | 🟡 Нейтрал: {neu} | 🔴 Негатив: {neg}"
        f"{notes_suffix}"
    )


def _render_stream_charts(timeline: List[TimelinePoint], spikes: List[SpikeEvent]) -> None:
    """Строит парный график индекса тональности и скорости потока с маркерами всплесков."""
    if not timeline:
        st.info("Недостаточно данных для построения временных графиков.")
        return

    timestamps = [pt.window_end for pt in timeline]
    sentiments = [pt.sentiment_index for pt in timeline]
    velocities = [pt.messages_per_sec for pt in timeline]

    fig, (ax_sent, ax_vel) = plt.subplots(2, 1, figsize=(10.5, 5.8), sharex=True)
    try:
        # 1. График индекса тональности
        ax_sent.plot(
            timestamps,
            sentiments,
            color="#1565c0",
            linewidth=2.0,
            marker="o",
            markersize=3.5,
            label="Индекс тональности",
        )
        ax_sent.axhline(0.0, color="#9e9e9e", linestyle="--", linewidth=1.0)
        ax_sent.fill_between(
            timestamps,
            sentiments,
            0.0,
            where=[s >= 0 for s in sentiments],
            interpolate=True,
            color="#2e7d32",
            alpha=0.12,
        )
        ax_sent.fill_between(
            timestamps,
            sentiments,
            0.0,
            where=[s < 0 for s in sentiments],
            interpolate=True,
            color="#c62828",
            alpha=0.12,
        )
        ax_sent.set_ylim(-1.08, 1.08)
        ax_sent.set_ylabel("Индекс тональности")
        ax_sent.set_title("Динамика эмоциональной окраски и скорости потока (скользящее окно)")
        ax_sent.grid(True, alpha=0.25)

        # 2. График скорости потока
        ax_vel.plot(
            timestamps,
            velocities,
            color="#00897b",
            linewidth=2.0,
            marker="o",
            markersize=3.5,
            label="Скорость (сообщ/с)",
        )
        ax_vel.fill_between(timestamps, velocities, 0.0, color="#00897b", alpha=0.12)
        ax_vel.set_ylim(bottom=0.0)
        ax_vel.set_ylabel("Скорость (сообщ/с)")
        ax_vel.set_xlabel("Время окна (UTC)")
        ax_vel.grid(True, alpha=0.25)

        # Маркеры всплесков на обоих графиках
        seen_kinds = set()
        for spike in spikes:
            style = SPIKE_MARKER_STYLE.get(
                spike.kind,
                {"color": "#6a1b9a", "marker": "o", "label": spike.kind},
            )
            legend_label = style["label"] if spike.kind not in seen_kinds else None
            seen_kinds.add(spike.kind)

            ax_sent.axvline(spike.timestamp, color=style["color"], linestyle=":", alpha=0.5)
            ax_vel.axvline(spike.timestamp, color=style["color"], linestyle=":", alpha=0.5)

            ax_sent.scatter(
                [spike.timestamp],
                [spike.sentiment_index],
                color=style["color"],
                marker=style["marker"],
                s=85,
                zorder=5,
                edgecolors="white",
                linewidths=0.8,
                label=legend_label,
            )
            ax_vel.scatter(
                [spike.timestamp],
                [spike.messages_per_sec],
                color=style["color"],
                marker=style["marker"],
                s=85,
                zorder=5,
                edgecolors="white",
                linewidths=0.8,
                label=legend_label,
            )

        ax_sent.legend(loc="upper left", fontsize=8.5, frameon=True)
        ax_vel.legend(loc="upper left", fontsize=8.5, frameon=True)

        ax_vel.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        fig.autofmt_xdate(rotation=25)
        fig.tight_layout()

        st.pyplot(fig, alt="График динамики индекса тональности и скорости сообщений во времени с отметками всплесков")
    finally:
        plt.close(fig)


def _render_spikes_section(spikes: List[SpikeEvent]) -> None:
    """Отображает таблицу зафиксированных всплесков."""
    st.subheader("🚨 Зафиксированные всплески (Spike Detection)")
    if not spikes:
        st.info(
            "Всплески пока не зафиксированы. Детектор активируется после накопления базового окна наблюдений."
        )
        return

    rows = [
        {
            "Время (UTC)": sp.timestamp.strftime("%H:%M:%S"),
            "Тип всплеска": SPIKE_KIND_LABELS.get(sp.kind, sp.kind),
            "Скорость (сообщ/с)": round(sp.messages_per_sec, 2),
            "Тональность": round(sp.sentiment_index, 3),
            "Сила": round(sp.severity, 2),
            "Триггеры": ", ".join(sp.triggers) if sp.triggers else "—",
            "Описание": sp.summary,
        }
        for sp in spikes
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, alt="Таблица зафиксированных всплесков активности и тональности")


def _render_message_feed(
    recent_messages: List[ScoredStreamMessage],
    feed_filter: str = "all",
    max_visible: int = 100,
) -> None:
    """Отображает живую ленту сообщений с фильтрацией в обратном хронологическом порядке."""
    st.subheader("💬 Лента сообщений (новые сверху)")
    if not recent_messages:
        st.caption("Лента сообщений пока пуста.")
        return

    filtered = list(reversed(recent_messages))
    if feed_filter == "russian_only":
        filtered = [m for m in filtered if m.scoring_note != "non_russian"]
    elif feed_filter in {"positive", "neutral", "negative"}:
        filtered = [m for m in filtered if m.label == feed_filter]

    filtered = filtered[: int(max_visible)]
    if not filtered:
        st.caption("По выбранному фильтру сообщений пока нет.")
        return

    with st.container(height=420):
        for msg in filtered:
            color_hex = SENTIMENT_COLORS.get(msg.label, "#757575")
            label_text = SENTIMENT_LABELS.get(msg.label, msg.label)
            safe_text = html.escape(str(msg.text))
            safe_author = html.escape(str(msg.author or "Аноним"))
            safe_source = html.escape(str(msg.source or "stream"))
            ts_str = msg.timestamp.strftime("%H:%M:%S UTC")

            kw_html = ""
            if msg.triggers:
                badges = " ".join(
                    f"<span style='background:#e0e0e0; color:#333; padding:2px 6px; "
                    f"border-radius:10px; font-size:11px; margin-right:4px;'>"
                    f"{html.escape(str(tok))}</span>"
                    for tok in msg.triggers
                )
                kw_html = f"<div style='margin-top:5px;'><b>Триггеры:</b> {badges}</div>"

            if msg.scoring_note == "non_russian":
                conf_html = "без рус. текста (англ./эмодзи не учитывались)"
            elif msg.scoring_note == "low_confidence":
                conf_html = f"уверенность <b>{msg.confidence:.0%}</b> &lt; порога → нейтрал"
            else:
                conf_html = f"уверенность <b>{msg.confidence:.0%}</b>"

            st.markdown(
                f"<div style='padding:10px; margin-bottom:8px; background:#ffffff; "
                f"border: 1px solid #e0e0e0; border-left: 5px solid {color_hex}; "
                f"border-radius:6px; font-size:14px; color:#212121; line-height:1.4;'>"
                f"<div style='font-size:12px; color:#616161; margin-bottom:4px;'>"
                f"<b>{safe_author}</b> · {ts_str} · <code>{safe_source}</code> · "
                f"<span>{label_text}</span> · {conf_html} "
                f"(score: <b>{msg.sentiment_score:+.2f}</b>)"
                f"</div>"
                f"{safe_text}"
                f"{kw_html}"
                f"</div>",
                unsafe_allow_html=True,
            )


def _render_log_and_retrain_section(
    engine: SentimentEngine,
    pipeline: StreamPipeline,
    recent_messages: List[ScoredStreamMessage],
    train_settings: Optional[Dict[str, Any]] = None,
    dev_mode: bool = False,
) -> None:
    """Отображает экспорт полного сырого лога чата и (в Dev-режиме) разметку ошибок и дообучение."""
    st.subheader("💾 Экспорт лога и результатов" if not dev_mode else "💾 Лог трансляции, разметка и дообучение")

    recorded = pipeline.get_recorded_messages()
    if recorded:
        if dev_mode and pipeline.log_path is not None:
            st.caption(
                f"Записано целых сообщений: **{len(recorded)}** · "
                f"автосохранение в `{pipeline.log_path}`"
            )
        else:
            st.caption(
                f"В памяти сессии сохранено целых сообщений: **{len(recorded)}** "
                "(включая английские эмоуты и необработанный текст)."
            )

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            label="Скачать сырой лог чата (.jsonl)",
            icon=":material/download:",
            data=pipeline.export_raw_jsonl().encode("utf-8"),
            file_name="stream_chat_log.jsonl",
            mime="application/x-ndjson",
            width="stretch",
            key="stream_dl_jsonl",
        )
        dl2.download_button(
            label="Скачать результаты анализа (.csv)",
            icon=":material/table_view:",
            data=pipeline.export_scored_csv(),
            file_name="stream_sentiment_results.csv",
            mime="text/csv",
            width="stretch",
            key="stream_dl_csv",
        )
    else:
        st.caption("После запуска потока здесь появятся кнопки скачивания полного лога (.jsonl и .csv).")

    if not dev_mode:
        return

    with st.expander("🎓 Исправление ошибок и дообучение на логах трансляции"):
        if recent_messages:
            st.markdown("**1. Быстрая разметка сообщения из ленты (в `data/feedback.csv`)**")
            latest_reversed = list(reversed(recent_messages))
            options = list(range(len(latest_reversed)))
            selected_idx = st.selectbox(
                "Выберите сообщение из последних принятых:",
                options=options,
                format_func=lambda idx: (
                    f"[{SENTIMENT_LABELS.get(latest_reversed[idx].label, latest_reversed[idx].label)}] "
                    f"{latest_reversed[idx].text[:90]}"
                ),
                key="stream_fb_select_msg",
            )
            chosen_msg = latest_reversed[selected_idx]
            fb_col1, fb_col2 = st.columns([1.2, 1.0])
            correct_label = fb_col1.selectbox(
                "Верный класс:",
                options=list(VALID_LABELS),
                index=list(VALID_LABELS).index(chosen_msg.label),
                format_func=lambda lbl: SENTIMENT_LABELS.get(lbl, lbl),
                key="stream_fb_correct_label",
            )
            if fb_col2.button("💾 Сохранить исправление", width="stretch", key="stream_fb_save_btn"):
                total_fb = engine.save_feedback(chosen_msg.text, correct_label, chosen_msg.label)
                st.success(f"Сохранено! Всего исправлений в feedback.csv: {total_fb}.")

        st.markdown("**2. Дообучение модели по размеченному CSV или накопленному `feedback.csv`**")
        uploaded_labeled = st.file_uploader(
            "Загрузить размеченный CSV (колонки `text` и `label`: positive / neutral / negative):",
            type=["csv"],
            key="stream_retrain_csv_uploader",
        )
        if st.button("🔄 Дообучить модель сейчас", width="stretch", key="stream_retrain_btn"):
            added_rows = 0
            if uploaded_labeled is not None:
                try:
                    df_new = pd.read_csv(uploaded_labeled)
                    if not {"text", "label"}.issubset(df_new.columns):
                        st.error("В CSV должны присутствовать колонки `text` и `label`.")
                        return
                    df_new = df_new[["text", "label"]].dropna()
                    df_new["text"] = df_new["text"].astype(str).str.strip()
                    df_new["label"] = df_new["label"].astype(str).str.strip().str.lower()
                    df_new = df_new[
                        (df_new["text"].str.len() > 2) & (df_new["label"].isin(VALID_LABELS))
                    ]
                    if df_new.empty:
                        st.warning("Не найдено корректных строк (text > 2 симв. и label в positive/neutral/negative).")
                        return
                    if STREAM_CORPUS_PATH.is_file():
                        df_prev = pd.read_csv(STREAM_CORPUS_PATH)[["text", "label"]]
                        df_merged = pd.concat([df_prev, df_new], ignore_index=True)
                    else:
                        df_merged = df_new
                    df_merged = df_merged.drop_duplicates(subset=["text"], keep="last")
                    STREAM_CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
                    df_merged.to_csv(STREAM_CORPUS_PATH, index=False, encoding="utf-8")
                    added_rows = len(df_new)
                except Exception as exc:
                    st.error(f"Ошибка чтения CSV для дообучения: {exc}")
                    return

            with st.spinner("Переобучение модели с 10-Fold CV..."):
                kwargs = dict(train_settings) if train_settings else {}
                kwargs.setdefault("preprocessing_profile", engine.preprocessing_profile)
                _, _, meta = train_model(
                    models_dir=engine.model_path.parent,
                    **kwargs,
                )
                engine.preprocessing_profile = kwargs["preprocessing_profile"]
                engine.reload()
                msg_prefix = f"Добавлено строк из CSV: {added_rows}. " if added_rows else ""
                st.success(
                    f"{msg_prefix}Модель обновлена ({meta.get('algorithm')})! "
                    f"Корпус: {meta.get('dataset_size')} · CV F1-macro: {meta.get('cv_f1_macro_mean')}"
                )


def render_streaming_tab(
    engine: SentimentEngine,
    train_settings: Optional[Dict[str, Any]] = None,
    dev_mode: bool = False,
) -> None:
    """Рендерит вкладку потокового анализа сообщений в одном процессе с SentimentEngine."""
    if dev_mode:
        st.subheader("📡 Потоковая аналитика и детекция всплесков (in-process)")
        st.caption(
            "Анализ эмоциональной окраски и скорости чата в реальном времени напрямую через "
            "SentimentEngine + StreamPipeline (без отдельного сервера uvicorn)."
        )
    else:
        st.subheader("📡 Мониторинг чата трансляции в реальном времени")
        st.caption(
            "Отслеживание настроения зрителей, скорости сообщений и всплесков активности в эфире или в демо-записи."
        )

    # Значения по умолчанию для пользовательского режима (скрытые инженерные параметры)
    window_seconds = 10.0
    step_seconds = 5.0
    refresh_interval_sec = 0.8
    max_identical_global = 3
    speed = 3.0
    step_count = 12
    ignore_latin_tokens = True
    min_confidence = 0.42
    non_russian_policy: NonRussianPolicy = "neutral"
    feed_filter = "all"
    recent_limit = 100
    poll_max_messages = 100
    rate_z_threshold = 2.0
    rate_ratio_threshold = 1.8
    sentiment_delta_threshold = 0.25
    min_messages_in_window = 5
    cooldown_seconds = 10.0
    min_text_length = 2
    dedup_window_sec = 5.0
    max_messages_per_author_window = 5
    collapse_repeats = True
    replay_loop = False
    replay_anchor_to_now = False

    if dev_mode:
        p_col1, p_col2, p_col3, p_col4 = st.columns([1.2, 1.0, 1.0, 1.15])
    else:
        p_col1, p_col4, p_col_user_opts = st.columns([1.2, 1.4, 1.0])

    with p_col1:
        selected_mode = st.radio(
            "Источник потока:",
            options=[SOURCE_REPLAY, SOURCE_TWITCH, SOURCE_YOUTUBE],
            format_func=lambda key: SOURCE_LABELS[key],
            key="stream_source_mode",
        )

    # Обрабатываем переключение режима источника до создания виджетов записи лога
    if "stream_prev_source_mode" not in st.session_state:
        st.session_state["stream_prev_source_mode"] = selected_mode
    if st.session_state["stream_prev_source_mode"] != selected_mode:
        _close_active_connector()
        st.session_state["stream_prev_source_mode"] = selected_mode
        st.session_state["stream_pipeline"] = None
        st.session_state["stream_snapshot"] = None
        st.session_state["stream_error"] = None
        st.session_state["stream_status_msg"] = f"Выбран источник: {SOURCE_LABELS[selected_mode]}"
        st.session_state["stream_autosave_log"] = selected_mode in {SOURCE_TWITCH, SOURCE_YOUTUBE}

    if dev_mode:
        with p_col2:
            window_seconds = st.number_input(
                "Скользящее окно (сек):",
                min_value=2.0,
                max_value=300.0,
                value=10.0,
                step=1.0,
                key="stream_window_sec",
            )
            step_seconds = st.number_input(
                "Шаг временного ряда (сек):",
                min_value=1.0,
                max_value=60.0,
                value=5.0,
                step=1.0,
                key="stream_step_sec",
            )
        with p_col3:
            refresh_interval_sec = st.slider(
                "Интервал обновления (сек):",
                min_value=0.3,
                max_value=5.0,
                value=0.8,
                step=0.1,
                key="stream_refresh_sec",
            )
            apply_flood_filter = st.toggle(
                "Фильтр флуда и спама",
                value=True,
                key="stream_flood_toggle",
            )
            max_identical_global = int(
                st.number_input(
                    "Макс. повторов за 5с:",
                    min_value=1,
                    max_value=500,
                    value=3,
                    step=1,
                    disabled=not apply_flood_filter,
                    help="Увеличьте до 20–50 на живом Twitch-чате, чтобы не резать массовые реакции.",
                    key="stream_max_identical",
                )
            )
    else:
        with p_col_user_opts:
            apply_flood_filter = st.toggle(
                "Фильтр флуда и спама",
                value=True,
                key="stream_flood_toggle",
            )
            feed_filter = st.selectbox(
                "Фильтр ленты:",
                options=["all", "positive", "neutral", "negative"],
                format_func=lambda v: {
                    "all": "Все сообщения",
                    "positive": "Только позитив",
                    "neutral": "Только нейтрал",
                    "negative": "Только негатив",
                }[v],
                key="stream_user_feed_filter",
            )
            if "stream_autosave_log" not in st.session_state:
                st.session_state["stream_autosave_log"] = False
            autosave_log = st.toggle(
                "Сохранять лог чата",
                key="stream_autosave_log",
                help="Автоматически сохраняет историю входящих сообщений без изменений для скачивания и Replay Mode.",
            )

    with p_col4:
        twitch_channel = ""
        youtube_target = ""
        replay_log_path = ReplayConnector.DEFAULT_DEMO_LOG_PATH

        if selected_mode == SOURCE_REPLAY:
            if dev_mode:
                speed = st.slider(
                    "Скорость Replay:",
                    min_value=0.5,
                    max_value=20.0,
                    value=3.0,
                    step=0.5,
                    key="stream_speed_input",
                )
                step_count = int(
                    st.number_input(
                        "Сообщений за шаг (Step):",
                        min_value=1,
                        max_value=100,
                        value=12,
                        step=1,
                        key="stream_step_count_input",
                    )
                )
            saved_logs = _list_saved_replay_logs()
            replay_choices: List[Path] = [ReplayConnector.DEFAULT_DEMO_LOG_PATH] + saved_logs
            if len(replay_choices) > 1:
                replay_log_path = st.selectbox(
                    "Файл лога Replay:",
                    options=replay_choices,
                    format_func=lambda p: (
                        "Встроенный демо-лог (demo_stream_chat.jsonl)"
                        if p == ReplayConnector.DEFAULT_DEMO_LOG_PATH
                        else f"Сохранённый: {p.name}"
                    ),
                    key="stream_replay_file_select",
                )
            uploaded_replay = st.file_uploader(
                "Или загрузите свой лог (.jsonl / .csv):",
                type=["jsonl", "csv"],
                key="stream_replay_uploader",
            )
            if uploaded_replay is not None:
                sig = (uploaded_replay.name, uploaded_replay.size)
                if st.session_state.get("stream_uploaded_replay_sig") != sig:
                    suffix = Path(uploaded_replay.name).suffix or ".jsonl"
                    tmp_dir = Path(tempfile.gettempdir()) / "rsa_replay_uploads"
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    tmp_file = tmp_dir / f"uploaded_{int(time.time() * 1000)}{suffix}"
                    tmp_file.write_bytes(uploaded_replay.getvalue())
                    st.session_state["stream_uploaded_replay_path"] = str(tmp_file)
                    st.session_state["stream_uploaded_replay_sig"] = sig
                replay_log_path = Path(st.session_state["stream_uploaded_replay_path"])
        elif selected_mode == SOURCE_TWITCH:
            twitch_channel = st.text_input(
                "Канал Twitch (имя или URL):",
                placeholder="например, xqc или https://twitch.tv/...",
                key="stream_twitch_channel",
            )
            st.caption("Анонимное read-only подключение через стандартный `socket` (IRC 6667).")
        else:
            youtube_target = st.text_input(
                "YouTube Live (URL или video_id):",
                placeholder="https://youtube.com/watch?v=... или 11-симв. ID",
                key="stream_youtube_target",
            )
            st.caption("Требует опционального пакета `pytchat` (`pip install pytchat`).")

    if dev_mode:
        # Настройки точности оценки и записи лога (Dev)
        s_col1, s_col2, s_col3 = st.columns([1.2, 1.0, 1.0])
        with s_col1:
            ignore_latin_tokens = st.toggle(
                "Игнорировать англ. слова/эмоуты при оценке",
                value=True,
                help="Удаляет латиницу (KEKW, PogChamp и т.п.) только из копии для ML-ядра; целое сообщение сохраняется без изменений.",
                key="stream_ignore_latin_toggle",
            )
        with s_col2:
            min_confidence = st.slider(
                "Порог уверенности (ниже → Нейтрал):",
                min_value=0.30,
                max_value=0.80,
                value=0.42,
                step=0.02,
                key="stream_min_confidence_slider",
            )
        with s_col3:
            if "stream_autosave_log" not in st.session_state:
                st.session_state["stream_autosave_log"] = False
            autosave_log = st.toggle(
                "Записывать лог на диск (data/logs/)",
                key="stream_autosave_log",
                help="Построчно сохраняет все входящие сообщения без изменений в JSONL для Replay Mode и дообучения.",
            )

        # Расширенные настройки анализа, детектора всплесков, фильтра флуда и Replay
        with st.expander("⚙️ Расширенные настройки потока (всплески, флуд, лента, Replay)"):
            adv_c1, adv_c2, adv_c3, adv_c4 = st.columns(4)
            with adv_c1:
                st.markdown("**Оценка и лента**")
                non_russian_policy = st.radio(
                    "Нерусские сообщения в индексе:",
                    options=["neutral", "exclude_from_sentiment"],
                    format_func=lambda v: (
                        "Как нейтральные (0.0)"
                        if v == "neutral"
                        else "Не учитывать в индексе тональности"
                    ),
                    key="stream_non_russian_policy",
                )
                feed_filter = st.selectbox(
                    "Показывать в ленте:",
                    options=["all", "russian_only", "positive", "neutral", "negative"],
                    format_func=lambda v: {
                        "all": "Все сообщения",
                        "russian_only": "Только с русским текстом",
                        "positive": "🟢 Только позитив",
                        "neutral": "🟡 Только нейтрал",
                        "negative": "🔴 Только негатив",
                    }[v],
                    key="stream_feed_filter",
                )
                recent_limit = int(
                    st.selectbox(
                        "Лимит ленты сообщений:",
                        options=[25, 50, 100, 200],
                        index=2,
                        key="stream_recent_limit",
                    )
                )
                poll_max_messages = int(
                    st.number_input(
                        "Сообщений за авто-тик:",
                        min_value=20,
                        max_value=300,
                        value=100,
                        step=20,
                        key="stream_poll_max_messages",
                    )
                )

            with adv_c2:
                st.markdown("**Детектор всплесков**")
                rate_z_threshold = float(
                    st.slider(
                        "Порог Z-score скорости:",
                        min_value=1.0,
                        max_value=5.0,
                        value=2.0,
                        step=0.2,
                        key="stream_spike_z",
                    )
                )
                rate_ratio_threshold = float(
                    st.slider(
                        "Кратность скачка скорости:",
                        min_value=1.2,
                        max_value=5.0,
                        value=1.8,
                        step=0.1,
                        key="stream_spike_ratio",
                    )
                )
                sentiment_delta_threshold = float(
                    st.slider(
                        "Порог сдвига тональности:",
                        min_value=0.10,
                        max_value=0.80,
                        value=0.25,
                        step=0.05,
                        key="stream_spike_sent_delta",
                    )
                )
                min_messages_in_window = int(
                    st.number_input(
                        "Мин. сообщений в окне:",
                        min_value=1,
                        max_value=30,
                        value=5,
                        step=1,
                        key="stream_spike_min_msgs",
                    )
                )
                cooldown_seconds = float(
                    st.number_input(
                        "Пауза между всплесками (сек):",
                        min_value=0.0,
                        max_value=120.0,
                        value=10.0,
                        step=2.0,
                        key="stream_spike_cooldown",
                    )
                )

            with adv_c3:
                st.markdown("**Фильтр флуда**")
                min_text_length = int(
                    st.number_input(
                        "Мин. длина сообщения:",
                        min_value=1,
                        max_value=10,
                        value=2,
                        step=1,
                        key="stream_flood_min_len",
                    )
                )
                dedup_window_sec = float(
                    st.number_input(
                        "Окно дедупликации (сек):",
                        min_value=1.0,
                        max_value=30.0,
                        value=5.0,
                        step=1.0,
                        key="stream_flood_window",
                    )
                )
                max_messages_per_author_window = int(
                    st.number_input(
                        "Макс. от 1 автора за окно:",
                        min_value=1,
                        max_value=50,
                        value=5,
                        step=1,
                        key="stream_flood_max_author",
                    )
                )
                collapse_repeats = st.toggle(
                    "Схлопывать повторы при поиске дублей",
                    value=True,
                    key="stream_flood_collapse",
                )

            with adv_c4:
                st.markdown("**Replay Mode**")
                replay_loop = st.toggle(
                    "Зациклить воспроизведение (loop)",
                    value=False,
                    key="stream_replay_loop",
                )
                replay_anchor_to_now = st.toggle(
                    "Привязать время к текущему",
                    value=False,
                    key="stream_replay_anchor",
                )

    flood_config = FloodFilterConfig(
        enabled=bool(apply_flood_filter),
        min_text_length=min_text_length,
        dedup_window_sec=dedup_window_sec,
        max_identical_global=max_identical_global,
        max_messages_per_author_window=max_messages_per_author_window,
        collapse_repeated_chars_for_dedup=bool(collapse_repeats),
    )
    spike_config = SpikeDetectorConfig(
        min_messages_in_window=min_messages_in_window,
        rate_z_threshold=rate_z_threshold,
        rate_ratio_threshold=rate_ratio_threshold,
        sentiment_delta_threshold=sentiment_delta_threshold,
        cooldown_seconds=cooldown_seconds,
    )
    scoring_config = StreamScoringConfig(
        ignore_latin_tokens=bool(ignore_latin_tokens),
        min_confidence=float(min_confidence),
        non_russian_policy=non_russian_policy,
    )

    pipeline = _ensure_session_state(
        engine=engine,
        window_seconds=float(window_seconds),
        step_seconds=float(step_seconds),
        flood_config=flood_config,
        spike_config=spike_config,
        scoring_config=scoring_config,
        recent_limit=recent_limit,
    )

    if autosave_log and pipeline.log_path is None and pipeline.get_recorded_messages():
        pipeline.set_log_path(_new_session_log_path(selected_mode), backfill_existing=True)

    # Панель кнопок управления
    if selected_mode == SOURCE_REPLAY:
        b1, b2, b3, b4, b5 = st.columns(5)
        btn_start = b1.button("▶️ Старт", type="primary", width="stretch", key="stream_btn_start")
        btn_pause = b2.button("⏸️ Пауза", width="stretch", key="stream_btn_pause")
        btn_step = b3.button("⏭️ Шаг", width="stretch", key="stream_btn_step")
        btn_run_all = b4.button("⏩ Прогнать весь лог", width="stretch", key="stream_btn_run_all")
        btn_reset = b5.button("🔄 Сброс", width="stretch", key="stream_btn_reset")
    else:
        b1, b2, b3, b4 = st.columns(4)
        btn_start = b1.button("▶️ Старт", type="primary", width="stretch", key="stream_btn_start")
        btn_pause = b2.button("⏸️ Пауза", width="stretch", key="stream_btn_pause")
        btn_step = b3.button("⏭️ Шаг", width="stretch", key="stream_btn_step")
        btn_run_all = False
        btn_reset = b4.button("🔄 Сброс", width="stretch", key="stream_btn_reset")

    target_log_path = _new_session_log_path(selected_mode) if autosave_log else None

    # Обработка управляющих действий
    if btn_reset:
        _close_active_connector()
        pipeline = _create_pipeline(
            engine=engine,
            window_seconds=float(window_seconds),
            step_seconds=float(step_seconds),
            flood_config=flood_config,
            spike_config=spike_config,
            scoring_config=scoring_config,
            recent_limit=recent_limit,
            log_path=None,
        )
        st.session_state["stream_pipeline"] = pipeline
        st.session_state["stream_snapshot"] = None
        st.session_state["stream_error"] = None
        st.session_state["stream_status_msg"] = "Состояние потокового анализатора сброшено."

    elif btn_pause:
        _close_active_connector()
        st.session_state["stream_status_msg"] = "Поток остановлен (пауза)."

    elif btn_run_all and selected_mode == SOURCE_REPLAY:
        _close_active_connector()
        st.session_state["stream_error"] = None
        pipeline = _create_pipeline(
            engine=engine,
            window_seconds=float(window_seconds),
            step_seconds=float(step_seconds),
            flood_config=flood_config,
            spike_config=spike_config,
            scoring_config=scoring_config,
            recent_limit=recent_limit,
            log_path=target_log_path,
        )
        st.session_state["stream_pipeline"] = pipeline
        try:
            snapshot = pipeline.analyze_log(log_path=replay_log_path)
            st.session_state["stream_snapshot"] = snapshot
            st.session_state["stream_status_msg"] = (
                f"Лог полностью проанализирован: {snapshot.summary.total_received} сообщений."
            )
        except ConnectorError as exc:
            _close_active_connector()
            st.session_state["stream_error"] = str(exc)

    elif btn_start:
        _close_active_connector()
        st.session_state["stream_error"] = None
        if selected_mode == SOURCE_REPLAY:
            pipeline = _create_pipeline(
                engine=engine,
                window_seconds=float(window_seconds),
                step_seconds=float(step_seconds),
                flood_config=flood_config,
                spike_config=spike_config,
                scoring_config=scoring_config,
                recent_limit=recent_limit,
                log_path=target_log_path,
            )
            st.session_state["stream_pipeline"] = pipeline
            st.session_state["stream_snapshot"] = None
        elif autosave_log and pipeline.log_path is None:
            pipeline.set_log_path(target_log_path, backfill_existing=True)

        try:
            connector = _build_connector(
                mode=selected_mode,
                speed=float(speed),
                twitch_channel=twitch_channel,
                youtube_target=youtube_target,
                replay_log_path=replay_log_path,
                replay_loop=bool(replay_loop),
                replay_anchor_to_now=bool(replay_anchor_to_now),
            )
            st.session_state["stream_connector"] = connector
            st.session_state["stream_running"] = True
            st.session_state["stream_status_msg"] = (
                f"Поток запущен ({SOURCE_LABELS[selected_mode]})."
            )
        except (ConnectorDependencyError, ConnectorConnectionError, ConnectorError, ValueError) as exc:
            _close_active_connector()
            st.session_state["stream_error"] = str(exc)

    elif btn_step:
        st.session_state["stream_error"] = None
        st.session_state["stream_running"] = False
        connector = st.session_state.get("stream_connector")
        if autosave_log and pipeline.log_path is None:
            pipeline.set_log_path(target_log_path, backfill_existing=True)
        try:
            if selected_mode == SOURCE_REPLAY:
                if not isinstance(connector, ReplayConnector) or not connector.is_connected:
                    _close_active_connector()
                    pipeline = _create_pipeline(
                        engine=engine,
                        window_seconds=float(window_seconds),
                        step_seconds=float(step_seconds),
                        flood_config=flood_config,
                        spike_config=spike_config,
                        scoring_config=scoring_config,
                        recent_limit=recent_limit,
                        log_path=target_log_path,
                    )
                    st.session_state["stream_pipeline"] = pipeline
                    connector = _build_connector(
                        mode=SOURCE_REPLAY,
                        speed=float(speed),
                        twitch_channel=twitch_channel,
                        youtube_target=youtube_target,
                        replay_log_path=replay_log_path,
                        replay_loop=bool(replay_loop),
                        replay_anchor_to_now=bool(replay_anchor_to_now),
                    )
                    st.session_state["stream_connector"] = connector

                msgs = connector.poll_step(count=step_count)
                snapshot = pipeline.ingest(msgs) if msgs else pipeline.snapshot()
                st.session_state["stream_snapshot"] = snapshot
                if connector.is_finished:
                    _close_active_connector()
                    st.session_state["stream_status_msg"] = (
                        "Воспроизведение лога завершено."
                    )
                else:
                    st.session_state["stream_status_msg"] = (
                        f"Обработан шаг ({len(msgs)} сообщ., прогресс {connector.progress:.0%})."
                    )
            else:
                expected_cls = (
                    TwitchIRCConnector if selected_mode == SOURCE_TWITCH else YouTubeLiveConnector
                )
                if not isinstance(connector, expected_cls) or not connector.is_connected:
                    _close_active_connector()
                    connector = _build_connector(
                        mode=selected_mode,
                        speed=float(speed),
                        twitch_channel=twitch_channel,
                        youtube_target=youtube_target,
                        replay_log_path=replay_log_path,
                        replay_loop=bool(replay_loop),
                        replay_anchor_to_now=bool(replay_anchor_to_now),
                    )
                    st.session_state["stream_connector"] = connector

                snapshot = pipeline.step(connector, max_messages=poll_max_messages)
                st.session_state["stream_snapshot"] = snapshot
                st.session_state["stream_status_msg"] = (
                    f"Выполнен опрос источника {SOURCE_LABELS[selected_mode]}."
                )
        except (ConnectorDependencyError, ConnectorConnectionError, ConnectorError, ValueError) as exc:
            _close_active_connector()
            st.session_state["stream_error"] = str(exc)

    # Очередной тик живого автообновления
    if st.session_state.get("stream_running"):
        active_connector: Optional[ChatConnector] = st.session_state.get("stream_connector")
        if active_connector is None or not active_connector.is_connected:
            _close_active_connector()
        else:
            try:
                snapshot = pipeline.step(active_connector, max_messages=poll_max_messages)
                st.session_state["stream_snapshot"] = snapshot
                if isinstance(active_connector, ReplayConnector) and active_connector.is_finished:
                    _close_active_connector()
                    st.session_state["stream_status_msg"] = (
                        "Воспроизведение лога завершено."
                    )
            except (ConnectorDependencyError, ConnectorConnectionError, ConnectorError) as exc:
                _close_active_connector()
                st.session_state["stream_error"] = str(exc)

    # Баннеры ошибок и статусов
    if st.session_state.get("stream_error"):
        st.error(f"⚠️ Ошибка потока: {st.session_state['stream_error']}")
    if st.session_state.get("stream_status_msg"):
        st.info(st.session_state["stream_status_msg"])

    active_connector = st.session_state.get("stream_connector")
    if isinstance(active_connector, ReplayConnector) and active_connector.is_connected:
        st.progress(
            active_connector.progress,
            text=f"Прогресс воспроизведения: {active_connector.progress:.0%}",
        )

    snapshot: Optional[StreamSnapshot] = st.session_state.get("stream_snapshot")
    if snapshot is None:
        st.info(
            "Выберите источник и нажмите **Старт**, **Шаг** или **Прогнать весь лог** (для Replay Mode), "
            "чтобы увидеть кривую тональности, скорость потока, всплески и ленту сообщений."
        )
    else:
        st.markdown("---")
        _render_metric_cards(snapshot, dev_mode=dev_mode)
        st.markdown("---")
        _render_stream_charts(snapshot.timeline, snapshot.spikes)
        st.markdown("---")
        _render_spikes_section(snapshot.spikes)
        st.markdown("---")
        _render_message_feed(
            snapshot.recent_messages,
            feed_filter=feed_filter,
            max_visible=recent_limit,
        )

    st.markdown("---")
    _render_log_and_retrain_section(
        engine=engine,
        pipeline=pipeline,
        recent_messages=snapshot.recent_messages if snapshot is not None else [],
        train_settings=train_settings,
        dev_mode=dev_mode,
    )

    if st.session_state.get("stream_running"):
        time.sleep(float(refresh_interval_sec))
        st.rerun()
