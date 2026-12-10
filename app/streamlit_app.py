import html
import json
import os
from pathlib import Path
import sys

# Добавляем корень проекта в sys.path для запуска через `streamlit run app/streamlit_app.py`
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from app.streaming_tab import render_streaming_tab
from src.core.engine import SentimentEngine
from src.core.trainer import ALGORITHM_LABELS, train_model
from src.youtube_comments import YouTubeCommentsError, fetch_youtube_comments

# ==========================================
# КОНФИГУРАЦИЯ СТРАНИЦЫ
# ==========================================
st.set_page_config(
    page_title="Проектирование высокоскоростной системы анализа тональности текстов для пакетной и потоковой обработки сообщений",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BENCHMARK_PATH = Path(project_root) / "models" / "benchmark.json"

RU_CLASSES = {
    "positive": "🟢 Позитив",
    "neutral": "🟡 Нейтрал",
    "negative": "🔴 Негатив",
}
CLASS_COLORS = {
    "positive": "#2e7d32",
    "neutral": "#f9a825",
    "negative": "#c62828",
}


@st.cache_resource
def get_engine() -> SentimentEngine:
    """Возвращает закэшированный экземпляр ML-ядра."""
    return SentimentEngine()


def load_benchmark_data():
    """Загружает сохранённые результаты научного бенчмарка, если они есть."""
    if not BENCHMARK_PATH.is_file():
        return None
    try:
        return json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def render_confusion_matrix(labels, matrix):
    """Строит тепловую карту матрицы ошибок на Matplotlib без лишних зависимостей."""
    arr = np.array(matrix, dtype=int)
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    im = ax.imshow(arr, cmap="Blues")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title("Матрица ошибок (Out-of-Fold CV)")

    thresh = arr.max() / 2.0 if arr.size else 0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "white" if arr[i, j] > thresh else "black"
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig


def render_benchmark_charts(bench_df: pd.DataFrame):
    """Строит сравнительные графики F1-macro и скорости инференса."""
    sorted_df = bench_df.sort_values("f1_macro_mean", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    y_pos = np.arange(len(sorted_df))
    ax1.barh(y_pos, sorted_df["f1_macro_mean"], color="#1976d2")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(sorted_df["model"], fontsize=9)
    ax1.set_xlabel("F1-macro (5-Fold CV)")
    ax1.set_title("Качество классификации")
    ax1.set_xlim(0, min(1.0, float(sorted_df["f1_macro_mean"].max()) + 0.12))
    for idx, val in enumerate(sorted_df["f1_macro_mean"]):
        ax1.text(val + 0.01, idx, f"{val:.4f}", va="center", fontsize=8.5)

    ax2.barh(y_pos, sorted_df["infer_1000_ms"], color="#388e3c")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(sorted_df))
    ax2.set_xlabel("Время инференса 1000 сообщ. (мс)")
    ax2.set_title("Скорость на CPU (меньше — быстрее)")
    ax2.set_xlim(0, float(sorted_df["infer_1000_ms"].max()) * 1.22)
    for idx, val in enumerate(sorted_df["infer_1000_ms"]):
        ax2.text(val + 1.5, idx, f"{val:.1f} мс", va="center", fontsize=8.5)

    plt.tight_layout()
    return fig


engine = get_engine()
model_info = engine.get_info()

# ==========================================
# БОКОВАЯ ПАНЕЛЬ (SIDEBAR)
# ==========================================
with st.sidebar:
    st.header("Панель управления")
    is_dev_mode = st.toggle(
        "Режим разработчика (Dev)",
        value=False,
        key="ui_dev_mode_toggle",
        help="Открывает настройки ML-ядра, тонкие параметры потока, разметку ошибок, дообучение и научный бенчмарк.",
    )
    st.caption(
        "Активен: **Режим разработчика (Dev)**"
        if is_dev_mode
        else "Активен: **Пользовательский режим**"
    )

    meta_dict = model_info.metadata or {}
    vec_params = meta_dict.get("vectorizer_params") if isinstance(meta_dict.get("vectorizer_params"), dict) else {}
    train_settings = None

    st.markdown("---")
    if not is_dev_mode:
        st.subheader("Состояние системы")
        if model_info.model_loaded:
            st.success("Классификатор готов к работе.")
        else:
            st.error("Модель не загружена.")

        st.markdown(
            "**Доступные разделы:**\n"
            "- **Анализ сообщений** — разметка файлов CSV/TXT или текста вручную.\n"
            "- **Потоковый анализ** — мониторинг чатов трансляций (Replay, Twitch, YouTube) и экспорт логов."
        )
        st.caption("Для настройки алгоритмов, переобучения и просмотра бенчмарка включите «Режим разработчика (Dev)».")
    else:
        features_desc = (
            "TF-IDF Word (1–2) + Char-wb (3–5)"
            if vec_params.get("use_char_ngrams")
            else f"TF-IDF (1–{vec_params.get('ngram_range', [1, 2])[-1]} граммы, sublinear TF)"
        )

        st.markdown("### Характеристики ядра")
        st.markdown(
            f"- **Алгоритм:** {model_info.algorithm or 'MultinomialNB'}\n"
            f"- **Профиль очистки:** `{model_info.preprocessing_profile or 'nb_default'}`\n"
            f"- **Признаки:** {features_desc}\n"
            "- **Предобработка:** Лемматизация (`pymorphy3`), словарь сленга, склейка отрицаний\n"
        )

        if model_info.model_loaded:
            m_col1, m_col2 = st.columns(2)
            f1_text = (
                f"{model_info.cv_f1_macro_mean:.1%}"
                if model_info.cv_f1_macro_mean is not None
                else "—"
            )
            m_col1.metric("CV F1-macro", f1_text)
            m_col2.metric("Словарь", model_info.vocab_size)
            if model_info.dataset_size is not None:
                st.caption(f"Обучающая выборка: {model_info.dataset_size} записей")

        st.metric("Исправлений в Feedback", model_info.feedback_count)

        st.markdown("---")
        st.subheader("Настройки и дообучение")

        algo_keys = list(ALGORITHM_LABELS.keys())
        current_algo_key = meta_dict.get("algorithm_key")
        default_algo_idx = algo_keys.index(current_algo_key) if current_algo_key in algo_keys else 0
        selected_algorithm = st.selectbox(
            "Алгоритм классификации:",
            options=algo_keys,
            index=default_algo_idx,
            format_func=lambda k: ALGORITHM_LABELS[k],
            key="train_algorithm_select",
        )
        use_char_ngrams = st.toggle(
            "Символьные n-граммы (Word + Char-wb 3–5)",
            value=bool(meta_dict.get("use_char_ngrams", True)),
            help="Повышает устойчивость к опечаткам, сленгу и редким формам слов.",
            key="train_char_ngrams_toggle",
        )
        calibrate_probs = st.toggle(
            "Калибровка вероятностей (CalibratedCV)",
            value=bool(meta_dict.get("calibrated", True)),
            help="Выравнивает оценки уверенности для Байесовских моделей и LinearSVC.",
            key="train_calibrate_toggle",
        )

        with st.expander("Тонкие параметры обучения"):
            profile_options = ["nb_default", "minimal"]
            current_prof = model_info.preprocessing_profile or "nb_default"
            train_profile = st.selectbox(
                "Профиль предобработки:",
                options=profile_options,
                index=profile_options.index(current_prof) if current_prof in profile_options else 0,
                key="train_profile_select",
            )
            train_alpha = st.slider(
                "Сглаживание alpha (для NB):",
                min_value=0.05,
                max_value=2.0,
                value=float(meta_dict.get("alpha", 0.1)),
                step=0.05,
                key="train_alpha_slider",
            )
            train_c_value = st.slider(
                "Регуляризация C (для LogReg/SVC):",
                min_value=0.1,
                max_value=5.0,
                value=float(meta_dict.get("c_value", 1.5)),
                step=0.1,
                key="train_c_slider",
            )
            train_max_features = st.select_slider(
                "Размер словесного словаря:",
                options=[10000, 15000, 25000, 35000, 50000],
                value=(
                    int(vec_params.get("max_features", 35000))
                    if int(vec_params.get("max_features", 35000)) in {10000, 15000, 25000, 35000, 50000}
                    else 35000
                ),
                key="train_max_features_slider",
            )
            train_ngram_max = st.radio(
                "Словесные n-граммы:",
                options=[2, 3],
                index=0,
                format_func=lambda n: f"1–{n}",
                horizontal=True,
                key="train_ngram_max_radio",
            )
            train_cv_folds = st.select_slider(
                "Фолды кросс-валидации (CV):",
                options=[3, 5, 10],
                value=int(meta_dict.get("cv_folds", 5)) if int(meta_dict.get("cv_folds", 5)) in {3, 5, 10} else 5,
                key="train_cv_folds_slider",
            )
            use_stopwords_train = st.toggle(
                "Очищать мусорные стоп-слова (кроме 'не/очень')",
                value=bool(meta_dict.get("use_stopwords", False)),
                key="train_stopwords_toggle",
            )
            filter_non_russian_train = st.toggle(
                "Исключать чисто англ. строки из обучения",
                value=bool(meta_dict.get("filter_non_russian", True)),
                key="train_filter_non_ru_toggle",
            )

        train_settings = {
            "algorithm": selected_algorithm,
            "preprocessing_profile": train_profile,
            "use_char_ngrams": bool(use_char_ngrams),
            "use_stopwords": bool(use_stopwords_train),
            "calibrate": bool(calibrate_probs),
            "alpha": float(train_alpha),
            "c_value": float(train_c_value),
            "max_features": int(train_max_features),
            "ngram_max": int(train_ngram_max),
            "n_splits": int(train_cv_folds),
            "filter_non_russian": bool(filter_non_russian_train),
        }

        if st.button(
            "Переобучить модель сейчас",
            icon=":material/model_training:",
            width="stretch",
            type="secondary",
            key="sidebar_retrain_btn",
        ):
            with st.spinner("Обучение пайплайна и расчёт кросс-валидации..."):
                train_model(**train_settings)
                engine.preprocessing_profile = train_profile
                engine.reload()
                st.success("Модель переобучена и обновлена!")
                st.rerun()

    st.markdown("---")
    st.caption("Высокоскоростная система анализа тональности текстов.")


# ==========================================
# ГЛАВНЫЙ ЭКРАН
# ==========================================
st.title("📊 Проектирование высокоскоростной системы анализа тональности текстов для пакетной и потоковой обработки сообщений")
if is_dev_mode:
    st.markdown(
        f"Режим разработчика · Активное ML-ядро: **{model_info.algorithm or 'MultinomialNB'}**, "
        f"корпус: **{model_info.dataset_size or '—'}** записей."
    )
else:
    st.markdown(
        "Автоматическая классификация отзывов и мониторинг эмоциональной окраски сообщений трансляций в реальном времени."
    )

if not model_info.model_loaded:
    st.error(
        "Артефакты модели не найдены. Переключите «Режим разработчика (Dev)» в боковой панели "
        "для обучения или запустите `python src/train.py`."
    )
    st.stop()

if is_dev_mode:
    tab_analyzer, tab_streaming, tab_metrics = st.tabs(
        ["💬 Анализ сообщений", "📡 Потоковый анализ", "📈 Качество модели и бенчмарк"]
    )
else:
    tab_analyzer, tab_streaming = st.tabs(
        ["💬 Анализ сообщений", "📡 Потоковый анализ"]
    )
    tab_metrics = None

def _run_batch_analysis(target_engine: SentimentEngine, texts) -> None:
    """Выполняет пакетный анализ и сохраняет таблицу результатов в session_state."""
    batch_result = target_engine.predict_batch(texts)
    st.session_state["result_df"] = pd.DataFrame(
        [
            {
                "Сообщение": res.text,
                "Очищенный текст": res.clean_text,
                "Класс": res.label,
                "Уверенность": f"{res.confidence:.0%}",
                "Ключевые слова": res.triggers,
            }
            for res in batch_result.results
        ]
    )
    st.session_state["last_latency_ms"] = batch_result.total_latency_ms


# ==========================================
# ВКЛАДКА 1: АНАЛИЗ СООБЩЕНИЙ
# ==========================================
with tab_analyzer:
    col_a, col_b, col_c = st.columns([1.0, 1.15, 1.05])

    with col_a:
        st.subheader("📁 1. Загрузите файл")
        uploaded = st.file_uploader("Поддерживаются форматы CSV или TXT", type=["csv", "txt"])

    with col_b:
        st.subheader("✍️ 2. Или введите текст")
        manual_text = st.text_area(
            "Каждое сообщение — с новой строки:",
            placeholder=(
                "Товар супер, доставили вовремя!\n"
                "Полный кринж, ничего не работает, вернул деньги.\n"
                "Обычная вещь, ожидал большего, но сойдет."
            ),
            height=160,
        )

    with col_c:
        st.subheader("▶️ 3. Или с YouTube")
        yt_url = st.text_input(
            "Ссылка на видео / Shorts / ID:",
            placeholder="https://www.youtube.com/watch?v=... или youtu.be/...",
            key="yt_url_input",
        )
        yt_c1, yt_c2 = st.columns(2)
        yt_limit = int(
            yt_c1.number_input(
                "Лимит:",
                min_value=10,
                max_value=500,
                value=100,
                step=10,
                key="yt_limit_input",
            )
        )
        yt_sort = yt_c2.selectbox(
            "Сортировка:",
            options=["popular", "recent"],
            format_func=lambda v: "Популярные" if v == "popular" else "Сначала новые",
            key="yt_sort_select",
        )
        yt_russian_only = st.toggle(
            "Только с русским текстом",
            value=True,
            key="yt_russian_only_toggle",
        )
        yt_fetch_clicked = st.button(
            "Загрузить и проанализировать",
            icon=":material/cloud_download:",
            width="stretch",
            key="yt_fetch_btn",
        )

    messages = []
    if uploaded is not None:
        if uploaded.name.endswith(".csv"):
            try:
                df_up = pd.read_csv(uploaded)
                messages += df_up.iloc[:, 0].dropna().astype(str).tolist()
            except Exception as exc:
                st.error(f"Ошибка чтения CSV: {exc}")
        else:
            content = uploaded.read().decode("utf-8", errors="ignore")
            messages += [line.strip() for line in content.split("\n") if line.strip()]

    if manual_text:
        messages += [line.strip() for line in manual_text.split("\n") if line.strip()]

    yt_fetch_succeeded = False
    if yt_fetch_clicked:
        if not yt_url.strip():
            st.warning("Укажите ссылку на видео YouTube или его 11-символьный ID.")
        else:
            with st.spinner("Загрузка комментариев с YouTube..."):
                try:
                    yt_items = fetch_youtube_comments(
                        yt_url,
                        limit=yt_limit,
                        sort_by=yt_sort,
                        russian_only=bool(yt_russian_only),
                    )
                    if not yt_items:
                        st.warning(
                            "Комментарии не найдены (возможно, они отключены под видео "
                            "или не прошли фильтр языка)."
                        )
                    else:
                        st.session_state["yt_loaded_messages"] = [item["text"] for item in yt_items]
                        st.session_state["yt_loaded_info"] = (
                            f"YouTube ({yt_items[0]['video_id']}): загружено {len(yt_items)} комм."
                        )
                        yt_fetch_succeeded = True
                except YouTubeCommentsError as exc:
                    st.error(f"Не удалось загрузить комментарии: {exc}")

    yt_messages = st.session_state.get("yt_loaded_messages") or []
    if yt_messages:
        yt_info_col, yt_clear_col = st.columns([3.0, 1.0], vertical_alignment="center")
        yt_info_col.caption(st.session_state.get("yt_loaded_info", f"Загружено с YouTube: {len(yt_messages)}"))
        if yt_clear_col.button("Очистить YouTube", key="yt_clear_btn"):
            st.session_state["yt_loaded_messages"] = []
            st.session_state["yt_loaded_info"] = ""
            st.rerun()
        messages += yt_messages

    messages = [msg for msg in messages if len(msg) > 2]

    if yt_fetch_succeeded and messages:
        with st.spinner("Анализ загруженных комментариев..."):
            _run_batch_analysis(engine, messages)

    if messages:
        st.info(f"Подготовлено сообщений для анализа: **{len(messages)}**")

        if st.button("Выполнить анализ", icon=":material/search:", type="primary", width="stretch", key="analyze_run_btn"):
            with st.spinner("Анализ через SentimentEngine..."):
                _run_batch_analysis(engine, messages)

    if "result_df" in st.session_state:
        result_df = st.session_state["result_df"]
        latency_ms = st.session_state.get("last_latency_ms")

        st.markdown("---")
        st.subheader("Итоговая статистика")
        if is_dev_mode and latency_ms is not None:
            st.caption(f"Время пакетной обработки ({len(result_df)} сообщ.): {latency_ms:.2f} мс")

        counts = result_df["Класс"].value_counts()

        c1, c2, c3 = st.columns(3)
        c1.metric("🟢 Позитив", counts.get("positive", 0))
        c2.metric("🟡 Нейтрал", counts.get("neutral", 0))
        c3.metric("🔴 Негатив", counts.get("negative", 0))

        col_pie, col_bar = st.columns(2)

        with col_pie:
            fig1, ax1 = plt.subplots(figsize=(4, 3.5))
            pie_labels = [RU_CLASSES[k] for k in ["positive", "neutral", "negative"] if k in counts.index]
            pie_sizes = [counts[k] for k in ["positive", "neutral", "negative"] if k in counts.index]
            colors = [CLASS_COLORS[k] for k in ["positive", "neutral", "negative"] if k in counts.index]

            if pie_sizes:
                ax1.pie(pie_sizes, labels=pie_labels, colors=colors, autopct="%1.1f%%", startangle=90)
                ax1.axis("equal")
                st.pyplot(fig1, alt="Круговая диаграмма распределения тональности сообщений")
            plt.close(fig1)

        with col_bar:
            fig2, ax2 = plt.subplots(figsize=(5, 3.5))
            bar_x = ["Позитив", "Нейтрал", "Негатив"]
            bar_y = [counts.get("positive", 0), counts.get("neutral", 0), counts.get("negative", 0)]
            ax2.bar(bar_x, bar_y, color=["#2e7d32", "#f9a825", "#c62828"])
            ax2.set_ylabel("Количество")
            st.pyplot(fig2, alt="Столбчатая диаграмма количества сообщений по классам тональности")
            plt.close(fig2)

        st.markdown("---")
        st.subheader("Распределение по категориям и ключевые слова")
        col_pos, col_neu, col_neg = st.columns(3)

        def render_column(col, label_key, title, color_hex):
            with col:
                subset = result_df[result_df["Класс"] == label_key]
                st.markdown(
                    f"<h3 style='color:{color_hex}; border-bottom: 2px solid {color_hex}; padding-bottom:4px;'>"
                    f"{title} ({len(subset)})</h3>",
                    unsafe_allow_html=True,
                )

                if subset.empty:
                    st.caption("— сообщений этой категории нет —")
                    return

                with st.container(height=520):
                    for idx, row in subset.iterrows():
                        safe_text = html.escape(str(row["Сообщение"]))
                        kw_badges = ""
                        if row["Ключевые слова"]:
                            badges = " ".join(
                                [
                                    f"<span style='background:#e0e0e0; color:#333; padding:2px 6px; "
                                    f"border-radius:10px; font-size:11px; margin-right:4px;'>"
                                    f"{html.escape(str(w))}</span>"
                                    for w in row["Ключевые слова"]
                                ]
                            )
                            kw_badges = f"<div style='margin-top:4px;'><b>Триггеры:</b> {badges}</div>"

                        clean_preview_html = ""
                        if is_dev_mode and row.get("Очищенный текст"):
                            clean_preview_html = (
                                f"<div style='margin-top:4px; font-size:11px; color:#757575;'>"
                                f"<b>Леммы:</b> <code>{html.escape(str(row['Очищенный текст']))}</code></div>"
                            )

                        st.markdown(
                            f"<div style='padding:10px; margin-bottom:8px; background:#ffffff; "
                            f"border: 1px solid #e0e0e0; border-left: 5px solid {color_hex}; "
                            f"border-radius:6px; font-size:14px; color:#212121; line-height:1.4;'>"
                            f"{safe_text}<br>"
                            f"<div style='margin-top:6px; font-size:12px; color:#616161;'>"
                            f"Уверенность модели: <b>{row['Уверенность']}</b></div>"
                            f"{kw_badges}"
                            f"{clean_preview_html}"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                        if is_dev_mode:
                            with st.expander("Модель ошиблась?"):
                                correct = st.selectbox(
                                    "Укажите верный класс:",
                                    ["positive", "neutral", "negative"],
                                    index=["positive", "neutral", "negative"].index(label_key),
                                    format_func=lambda x: RU_CLASSES[x],
                                    key=f"sel_{idx}",
                                )
                                if st.button("Сохранить исправление", key=f"fb_btn_{idx}"):
                                    engine.save_feedback(row["Сообщение"], correct, row["Класс"])
                                    st.success("Спасибо! Исправление сохранено в feedback.csv.")

        render_column(col_pos, "positive", "🟢 Позитив", CLASS_COLORS["positive"])
        render_column(col_neu, "neutral", "🟡 Нейтрал", CLASS_COLORS["neutral"])
        render_column(col_neg, "negative", "🔴 Негатив", CLASS_COLORS["negative"])

        st.markdown("---")
        export_df = result_df[["Сообщение", "Класс", "Уверенность"]].copy()
        export_df["Класс_RU"] = export_df["Класс"].map(lambda x: RU_CLASSES.get(x, x))
        csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            label="Скачать результаты разметки (CSV)",
            icon=":material/download:",
            data=csv_bytes,
            file_name="sentiment_results.csv",
            mime="text/csv",
            width="stretch",
            key="analyzer_dl_csv",
        )

# ==========================================
# ВКЛАДКА 2: ПОТОКОВЫЙ АНАЛИЗ
# ==========================================
with tab_streaming:
    render_streaming_tab(
        engine,
        train_settings=train_settings,
        dev_mode=is_dev_mode,
    )

# ==========================================
# ВКЛАДКА 3: КАЧЕСТВО МОДЕЛИ И БЕНЧМАРК (DEV)
# ==========================================
if tab_metrics is not None:
    with tab_metrics:
        st.subheader("Оценка текущей модели (из models/metadata.json)")
        meta = model_info.metadata or {}

        if not meta:
            st.info("Метаданные обучения пока не сформированы. Запустите `python src/train.py`.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Обучающая выборка", meta.get("dataset_size", "—"))
            k2.metric("Размер словаря", meta.get("vocab_size", "—"))
            f1_mean = meta.get("cv_f1_macro_mean")
            f1_std = meta.get("cv_f1_macro_std")
            k3.metric("CV F1-macro", f"{f1_mean:.4f}" if f1_mean is not None else "—")
            k4.metric("Разброс (± std)", f"{f1_std:.4f}" if f1_std is not None else "—")

            col_table, col_cm = st.columns([1.1, 1.0])

            with col_table:
                per_class = meta.get("per_class_metrics", {})
                if per_class:
                    cv_folds_num = meta.get("cv_folds", 5)
                    st.markdown(f"**Метрики по каждому классу ({cv_folds_num}-Fold Out-of-Fold CV):**")
                    cls_df = pd.DataFrame.from_dict(per_class, orient="index")
                    cls_df.index.name = "Класс"
                    st.dataframe(cls_df, width="stretch", alt="Метрики precision, recall и F1 по классам тональности")

                class_dist = meta.get("class_distribution", {})
                if class_dist:
                    st.markdown("**Баланс классов в обучающем корпусе:**")
                    dist_df = pd.DataFrame(
                        list(class_dist.items()),
                        columns=["Класс", "Количество примеров"],
                    )
                    st.dataframe(dist_df, width="stretch", hide_index=True, alt="Распределение примеров по классам в обучающем корпусе")

            with col_cm:
                cm = meta.get("confusion_matrix")
                cm_labels = meta.get("confusion_matrix_labels")
                if cm and cm_labels:
                    fig_cm = render_confusion_matrix(cm_labels, cm)
                    st.pyplot(fig_cm, alt="Матрица ошибок классификатора по итогам кросс-валидации")
                    plt.close(fig_cm)

        st.markdown("---")
        st.subheader("Сравнительный научный бенчмарк алгоритмов")
        bench = load_benchmark_data()

        if not bench or not bench.get("results"):
            st.info(
                "Результаты бенчмарка не найдены. Запустите в терминале:\n"
                "`python src/experiments/benchmark.py`"
            )
        else:
            st.caption(
                f"Корпус: {bench.get('dataset_size')} сообщений | "
                f"Валидация: {bench.get('cv_folds')}-Fold Stratified CV | "
                f"Профиль очистки: `{bench.get('preprocessing_profile')}`"
            )
            bench_df = pd.DataFrame(bench["results"])
            display_df = bench_df.rename(
                columns={
                    "model": "Модель",
                    "f1_macro_mean": "F1-macro",
                    "f1_macro_std": "Std",
                    "accuracy_mean": "Accuracy",
                    "fit_time_sec": "Обучение (с)",
                    "infer_1000_ms": "Инференс 1k (мс)",
                    "clf_size_kb": "Веса (КБ)",
                }
            )
            st.dataframe(display_df, width="stretch", hide_index=True, alt="Сравнительная таблица метрик качества и скорости 11 моделей")

            fig_bench = render_benchmark_charts(bench_df)
            st.pyplot(fig_bench, alt="Графики сравнения F1-macro и скорости инференса для 11 конфигураций")
            plt.close(fig_bench)
