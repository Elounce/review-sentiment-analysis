import html
import os
import sys

# Добавляем корень проекта в sys.path для запуска через `streamlit run app/streamlit_app.py`
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.core.engine import SentimentEngine
from src.core.trainer import train_model

# ==========================================
# КОНФИГУРАЦИЯ СТРАНИЦЫ
# ==========================================
st.set_page_config(
    page_title="Анализ эмоциональной окраски сообщений",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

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


engine = get_engine()
model_info = engine.get_info()

# ==========================================
# БОКОВАЯ ПАНЕЛЬ (SIDEBAR)
# ==========================================
with st.sidebar:
    st.header("⚙️ Панель управления")

    st.markdown("### Характеристики ядра")
    st.markdown(
        f"- **Алгоритм:** {model_info.algorithm or 'ComplementNB'}\n"
        f"- **Профиль очистки:** `{model_info.preprocessing_profile or 'nb_default'}`\n"
        "- **Признаки:** TF-IDF (1–2 граммы, sublinear TF)\n"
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
    st.subheader("🔄 Активное дообучение")
    st.caption("Переобучение модели с учётом сохранённых исправлений и обновление ядра:")

    if st.button("🚀 Переобучить модель сейчас", use_container_width=True, type="secondary"):
        with st.spinner("Обучение пайплайна и расчёт кросс-валидации..."):
            train_model()
            engine.reload()
            st.success("✅ Модель переобучена и обновлена!")
            st.rerun()

    st.markdown("---")
    st.caption("Исследовательский проект по классификации эмоциональной окраски сообщений.")


# ==========================================
# ГЛАВНЫЙ ЭКРАН
# ==========================================
st.title("📊 Анализ эмоциональной окраски сообщений")
st.markdown(
    "Классификация тональности сообщений и отзывов через универсальное ML-ядро "
    "(**Complement Naive Bayes**)."
)

if not model_info.model_loaded:
    st.error(
        "⚠️ Артефакты модели не найдены! Нажмите 'Переобучить модель сейчас' в боковой панели "
        "или запустите `python src/train.py`."
    )
    st.stop()

# ==========================================
# ВВОД ДАННЫХ
# ==========================================
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("📁 1. Загрузите файл")
    uploaded = st.file_uploader("Поддерживаются форматы CSV или TXT", type=["csv", "txt"])

with col_b:
    st.subheader("✍️ 2. Или введите текст вручную")
    manual_text = st.text_area(
        "Каждое сообщение — с новой строки:",
        placeholder=(
            "Товар супер, доставили вовремя!\n"
            "Полный кринж, ничего не работает, вернул деньги.\n"
            "Обычная вещь, ожидал большего, но сойдет."
        ),
        height=160,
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

messages = [msg for msg in messages if len(msg) > 2]

# ==========================================
# КЛАССИФИКАЦИЯ ЧЕРЕЗ ЯДРО
# ==========================================
if messages:
    st.info(f"Подготовлено сообщений для анализа: **{len(messages)}**")

    if st.button("🔍 Выполнить анализ", type="primary", use_container_width=True):
        with st.spinner("Анализ через SentimentEngine..."):
            batch_result = engine.predict_batch(messages)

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
# ОТОБРАЖЕНИЕ РЕЗУЛЬТАТОВ
# ==========================================
if "result_df" in st.session_state:
    result_df = st.session_state["result_df"]
    latency_ms = st.session_state.get("last_latency_ms")

    # 1. СТАТИСТИКА
    st.markdown("---")
    st.subheader("📈 Итоговая статистика")
    if latency_ms is not None:
        st.caption(f"Время пакетной обработки ({len(result_df)} сообщ.): {latency_ms:.2f} мс")

    counts = result_df["Класс"].value_counts()

    c1, c2, c3 = st.columns(3)
    c1.metric("🟢 Позитив", counts.get("positive", 0))
    c2.metric("🟡 Нейтрал", counts.get("neutral", 0))
    c3.metric("🔴 Негатив", counts.get("negative", 0))

    # 2. ДИАГРАММЫ
    col_pie, col_bar = st.columns(2)

    with col_pie:
        fig1, ax1 = plt.subplots(figsize=(4, 3.5))
        pie_labels = [RU_CLASSES[k] for k in ["positive", "neutral", "negative"] if k in counts.index]
        pie_sizes = [counts[k] for k in ["positive", "neutral", "negative"] if k in counts.index]
        colors = [CLASS_COLORS[k] for k in ["positive", "neutral", "negative"] if k in counts.index]

        if pie_sizes:
            ax1.pie(pie_sizes, labels=pie_labels, colors=colors, autopct="%1.1f%%", startangle=90)
            ax1.axis("equal")
            st.pyplot(fig1)
        plt.close(fig1)

    with col_bar:
        fig2, ax2 = plt.subplots(figsize=(5, 3.5))
        bar_x = ["Позитив", "Нейтрал", "Негатив"]
        bar_y = [counts.get("positive", 0), counts.get("neutral", 0), counts.get("negative", 0)]
        ax2.bar(bar_x, bar_y, color=["#2e7d32", "#f9a825", "#c62828"])
        ax2.set_ylabel("Количество")
        st.pyplot(fig2)
        plt.close(fig2)

    # 3. КАРТОЧКИ С СООБЩЕНИЯМИ И ТРИГГЕРАМИ
    st.markdown("---")
    st.subheader("📋 Распределение по категориям и ключевые слова")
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

                    st.markdown(
                        f"<div style='padding:10px; margin-bottom:8px; background:#ffffff; "
                        f"border: 1px solid #e0e0e0; border-left: 5px solid {color_hex}; "
                        f"border-radius:6px; font-size:14px; color:#212121; line-height:1.4;'>"
                        f"{safe_text}<br>"
                        f"<div style='margin-top:6px; font-size:12px; color:#616161;'>"
                        f"Уверенность модели: <b>{row['Уверенность']}</b></div>"
                        f"{kw_badges}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                    with st.expander("❌ Модель ошиблась?"):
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

    # 4. СКАЧИВАНИЕ РЕЗУЛЬТАТОВ
    st.markdown("---")
    export_df = result_df[["Сообщение", "Класс", "Уверенность"]].copy()
    export_df["Класс_RU"] = export_df["Класс"].map(lambda x: RU_CLASSES.get(x, x))
    csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="📥 Скачать результаты разметки (CSV)",
        data=csv_bytes,
        file_name="sentiment_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
