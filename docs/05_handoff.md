# Контекст проекта для переноса на другой компьютер (Handoff)

Этот файл предназначен для быстрого продолжения работы над проектом в новом чате и на новом компьютере. Он фиксирует текущее состояние репозитория, принятые архитектурные решения, актуальные метрики и следующие шаги.

---

## 1. Общая информация и цель

- **Тема научной работы:** «Разработка веб-сайта для классификации эмоциональной окраски отзывов на основе наивного байесовского классификатора» (более широкое направление — «Классификация эмоциональной окраски сообщений»).
- **Репозиторий:** `https://github.com/Elounce/review-sentiment-analysis.git` (ветка `main`).
- **Деплой:** Streamlit Community Cloud (`https://russian-review-sentiment.streamlit.app/`).
- **Назначение:** демонстрация на научных и студенческих конференциях, а также экспериментальное исследование классических ML-алгоритмов на русском языке.

---

## 2. Текущая архитектура («Ядро + Адаптеры»)

1. **Универсальное ML-ядро (`src/core/`):**
   - `src/core/schemas.py` — Pydantic v2 схемы (`MessageInput`, `PredictionResult`, `BatchPredictRequest`, `BatchPredictResponse`, `FeedbackRequest`, `ModelInfoResponse`, `RetrainResponse`).
   - `src/core/preprocess.py` — предобработка с кэшированием лемматизации `pymorphy3` (`@lru_cache(maxsize=50000)`).
   - `src/core/engine.py` — потокобезопасный `SentimentEngine` (`predict`, `predict_batch`, `explain`, `explain_vector`, `save_feedback`, `reload`, `get_info`).
   - `src/core/trainer.py` — честное обучение через `Pipeline([TfidfVectorizer, ComplementNB])` и `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)` с сохранением `models/metadata.json`.
   - `src/preprocess.py` и `src/train.py` — обратно совместимые обёртки для CLI и скриптов из `src/experiments/`.

2. **REST API (`src/api/main.py`):**
   - FastAPI-сервис поверх `SentimentEngine` с маршрутами: `/health`, `/api/v1/model-info`, `/api/v1/predict`, `/api/v1/predict-batch`, `/api/v1/feedback`, `/api/v1/retrain`.

3. **Веб-адаптер (`app/streamlit_app.py`):**
   - Вкладка 1 («Анализ сообщений»): пакетная загрузка CSV/TXT или ручной ввод, графики распределения, карточки сообщений с триггерами (`feature_log_prob_`), форма обратной связи (`data/feedback.csv`), экспорт CSV (`utf-8-sig`) и кнопка переобучения.
   - Вкладка 2 («Качество модели и бенчмарк»): метрики текущей модели и матрица ошибок из `models/metadata.json`, а также таблица и графики сравнения 7 алгоритмов из `models/benchmark.json`.

4. **База знаний (`docs/`) и трекер развития (`ROADMAP.md`):**
   - `docs/01_sentiment_methods.md` — обзор методов (словари, Байес, линейные, бустинг, FastText, RuBERT, LLM).
   - `docs/02_naive_bayes_and_nlp.md` — разбор пайплайна проекта.
   - `docs/03_architecture_and_streaming.md` — концепция «Ядро + Адаптеры» и потоковый анализ трансляций.
   - `docs/04_datasets.md` — источники русскоязычных датасетов.

---

## 3. Принятые проектные решения (важно сохранять)

1. **Без разрушающего схлопывания букв:** повторы символов (например, `огоооонь`) не схлопываются в `preprocess.py`, чтобы не терять информацию об интенсивности эмоции при дальнейшем сравнении методов.
2. **Профили предобработки:** поддерживаются `"nb_default"` (нижний регистр, очистка `@упоминаний`, нормализация сленга по `data/slang_dict.csv`, удаление шума, лемматизация, склейка отрицаний `не_`, `нет_`, `ни_`) и `"minimal"` (только удаление URL/HTML/email и лишних пробелов). Исходный `text` всегда сохраняется без изменений.
3. **Временные метки:** в `MessageInput` и `PredictionResult` заложено опциональное поле `timestamp: datetime | None = None` со сквозным пробросом (поле `source` сознательно не добавлялось).
4. **Совместимость со Streamlit Cloud:** `app/streamlit_app.py` вызывает `SentimentEngine` напрямую в одном процессе (не требует запущенного `uvicorn`), а FastAPI используется для внешних клиентов и будущих адаптеров.
5. **Стиль документации:** в `README.md`, `ROADMAP.md` и `docs/` не используются эмодзи; изложение ведется в техническом академическом стиле.
6. **Научная строгость:** кросс-валидация выполняется только внутри `Pipeline` (без утечки статистики IDF между фолдами). Авторизация на `/api/v1/retrain` не требуется, пока проект не открыт как публичный сервис записи.

---

## 4. Текущие данные и метрики

- **Корпус обучения (`12 716` уникальных записей):**
  - `data/external_corpus.csv` (`12 000` записей: `7 500` из RuReviews + `4 500` из RuSentiTweet, строго по `4 000` на класс) — скрипт воспроизведения: `src/prepare_data.py`.
  - Локальные наборы: `data/reviews.csv` (`303`), `data/Dataset.csv` (`600`), `data/extra_sentiment.csv` (`60`), `data/feedback.csv` (`4`).
- **Текущая модель (`models/metadata.json`):** `ComplementNB(alpha=0.5)`, `vocab_size = 15000`, `CV F1-macro = 0.6457 ± 0.0138` (`positive`: `0.7476`, `negative`: `0.6655`, `neutral`: `0.5242`).
- **Бенчмарк 7 моделей (`src/experiments/benchmark.py`, `models/benchmark.json`, 5-Fold CV):**
  - `SGDClassifier (log_loss)`: `F1 = 0.6665`, `Infer 1k = 43.86 мс`
  - `LogisticRegression (C=1.0)`: `F1 = 0.6665`, `Infer 1k = 95.86 мс`
  - `MultinomialNB (alpha=0.5)`: `F1 = 0.6583`, `Infer 1k = 46.55 мс`
  - `BernoulliNB (alpha=0.5)`: `F1 = 0.6469`, `Infer 1k = 62.81 мс`
  - `ComplementNB (alpha=1.0)`: `F1 = 0.6468`, `Infer 1k = 45.35 мс`
  - `ComplementNB (alpha=0.5)`: `F1 = 0.6455`, `Infer 1k = 44.59 мс`
  - `LinearSVC (C=1.0)`: `F1 = 0.6436`, `Infer 1k = 45.64 мс`
- **Автотесты (`tests/test_core.py`, `tests/test_api.py`):** 8 тестов (`pytest`).

---

## 5. Развертывание на новом компьютере

```powershell
# 1. Клонировать репозиторий
git clone https://github.com/Elounce/review-sentiment-analysis.git
cd review-sentiment-analysis

# 2. Создать и заполнить виртуальное окружение (рекомендуется Python 3.12)
uv venv .venv --python 3.12
uv pip install -r requirements.txt -r requirements-dev.txt --python .venv
# (либо через стандартный venv: python -m venv .venv && .\.venv\Scripts\pip.exe install -r requirements.txt -r requirements-dev.txt)

# 3. Проверить тесты
.\.venv\Scripts\python.exe -m pytest -v

# 4. Запуск веб-интерфейса или API
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
.\.venv\Scripts\uvicorn.exe src.api.main:app --reload
```

---

## 6. Следующий запланированный этап (Вариант 2)

Реализация первого нового потокового адаптера поверх `src/core/` и `src/api/` — **анализ динамики сообщений трансляций в реальном времени**:
1. Агрегация временных рядов по `timestamp` (скользящее окно настроений + скорость потока сообщений в секунду).
2. Детектор всплесков (Spike Detection) для поиска ключевых моментов эфира (хайлайтов и волн негатива).
3. Подключение к живому чату (например, YouTube Live через `pytchat` / Twitch IRC) + режим оффлайн-симуляции (`Replay Mode` по записанному логу) для надежного показа на конференциях.
4. Отдельная вкладка или страница с живой кривой настроения и лентой сообщений.

---

## 7. Стартовый промпт для нового чата

> Изучи файл `docs/05_handoff.md`, `ROADMAP.md` и структуру проекта. Продолжаем работу с текущего состояния репозитория: ядро (`src/core/`), FastAPI (`src/api/`), корпус на 12 716 сообщений и бенчмарк готовы. Следующий шаг — ...
