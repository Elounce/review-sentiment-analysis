# Контекст проекта для переноса на другой компьютер (Handoff)

Этот файл предназначен для быстрого продолжения работы над проектом в новом чате и на новом компьютере. Он фиксирует текущее состояние репозитория, принятые архитектурные решения, актуальные метрики и следующие шаги.

---

## 1. Общая информация и цель

- **Тема научной работы:** «Проектирование высокоскоростной системы анализа тональности текстов для пакетной и потоковой обработки сообщений».
- **Репозиторий:** `https://github.com/Elounce/review-sentiment-analysis.git` (ветка `main`).
- **Деплой:** Streamlit Community Cloud (`https://russian-review-sentiment.streamlit.app/`).
- **Назначение:** демонстрация на научных и студенческих конференциях, а также экспериментальное исследование классических ML-алгоритмов на русском языке.

---

## 2. Текущая архитектура («Ядро + Адаптеры»)

1. **Универсальное ML-ядро (`src/core/`):**
   - `src/core/schemas.py` — Pydantic v2 схемы (`MessageInput`, `PredictionResult`, `BatchPredictRequest`, `BatchPredictResponse`, `FeedbackRequest`, `ModelInfoResponse`, `RetrainRequest`, `RetrainResponse`).
   - `src/core/preprocess.py` — предобработка с кэшированием лемматизации `pymorphy3` (`@lru_cache(maxsize=50000)`), предкомпилированной нормализацией сленга (`_compile_slang_rules`) и раскрытием сленговых словоформ на уровне лемм (`_expand_slang_lemmas`).
   - `src/core/engine.py` — потокобезопасный `SentimentEngine` (`predict`, `predict_batch`, `explain`, `explain_vector` для `TfidfVectorizer`/`FeatureUnion` и калиброванных/ансамблевых моделей, `save_feedback`, `reload`, `get_info`).
   - `src/core/trainer.py` — честное обучение через `Pipeline` + `StratifiedKFold` (один проход `cross_val_predict` с `n_jobs=4` для крупных корпусов) с выбором алгоритма (`multinomial_nb`, `complement_nb`, `bernoulli_nb`, `logistic_regression`, `linear_svc`, `ensemble_nb_lr`), комбинированными признаками `Word + Char-wb` (`FeatureUnion`), калибровкой `CalibratedClassifierCV`, опциональными безопасными стоп-словами (`SAFE_STOPWORDS` / `use_stopwords`), фильтрацией нерусских строк при обучении (`filter_non_russian=True`), приоритетной загрузкой `unified_corpus.csv` (или `external_corpus.csv`), опциональным `data/stream_corpus.csv` и сохранением `models/metadata.json`.
   - `src/prepare_data.py` — воспроизводимый сбор базового `external_corpus.csv` (`12 000`) и полного объединённого корпуса `--unified` (`470 631` запись из 5 HF-датасетов).
   - `src/preprocess.py` и `src/train.py` — обратно совместимые обёртки для CLI (с поддержкой флагов настройки обучения, включая `--cv-folds`) и скриптов из `src/experiments/`.

2. **Потоковый адаптер (`src/streaming/`):**
   - `src/streaming/schemas.py` — модели и конфигурации потока (`StreamMessage`, `ScoredStreamMessage`, `FloodFilterConfig`, `AggregatorConfig`, `SpikeDetectorConfig`, `StreamScoringConfig`, `TimelinePoint`, `SpikeEvent`, `StreamSummary`, `StreamSnapshot`).
   - `src/streaming/filters.py` — `FloodFilter` (короткие сообщения, авторский флуд, глобальная дедупликация).
   - `src/streaming/aggregator.py` — `SlidingWindowAggregator` (группировка по `timestamp`, скорость потока, `sentiment_index`, поддержка `non_russian_policy`).
   - `src/streaming/spike_detector.py` — каузальный `SpikeDetector` (`positive_surge`, `negative_surge`, `volume_surge`).
   - `src/streaming/connectors.py` — `ReplayConnector` (`.jsonl`/`.csv`, `loop`, `anchor_to_now`), `TwitchIRCConnector` (stdlib `socket`), `YouTubeLiveConnector` (ленивый импорт опционального `pytchat`).
   - `src/streaming/pipeline.py` — `StreamPipeline` (запись полных необработанных логов `.jsonl` на диск и в память, экспорт `.csv`, фильтрация латиницы при оценке без изменения исходного `text`, порог уверенности `min_confidence`).

3. **REST API (`src/api/`):**
   - `src/api/main.py` — FastAPI-сервис поверх `SentimentEngine` с маршрутами: `/health`, `/api/v1/model-info`, `/api/v1/predict`, `/api/v1/predict-batch`, `/api/v1/feedback`, `/api/v1/retrain` (принимает `RetrainRequest`).
   - `src/api/streaming.py` — потокобезопасный `StreamSessionManager` и маршруты `/api/v1/stream/{analyze,replay,status,session/start,session/step,session/stop,log/jsonl,log/csv}`.

4. **Веб-адаптер (`app/streamlit_app.py`, `app/streaming_tab.py`):**
   - Боковое меню: выбор алгоритма, `Word + Char-wb`, `CalibratedCV`, профиля предобработки, `alpha`, `C`, `max_features`, `ngram_range`, фильтра нерусских строк и кнопка переобучения.
   - Вкладка 1 («Анализ сообщений»): пакетная загрузка CSV/TXT или ручной ввод, графики распределения, карточки сообщений с триггерами, форма обратной связи (`data/feedback.csv`), экспорт CSV (`utf-8-sig`).
   - Вкладка 2 («Потоковый анализ», `app/streaming_tab.py`): работа в одном процессе через `SentimentEngine` + `StreamPipeline` без обязательного `uvicorn`; выбор источника (`Replay Mode` с загрузкой/выбором сохранённых логов, `Twitch IRC`, `YouTube Live`), кривая тональности, скорость потока, маркеры всплесков, лента с фильтрами, скачивание логов `.jsonl`/`.csv`, быстрая разметка в `feedback.csv` и дообучение по размеченному CSV (`data/stream_corpus.csv`), расширенные настройки всплесков и флуд-фильтра.
   - Вкладка 3 («Качество модели и бенчмарк»): метрики текущей модели и матрица ошибок из `models/metadata.json`, а также таблица и графики сравнения 11 конфигураций из `models/benchmark.json`.

5. **База знаний (`docs/`) и трекер развития (`ROADMAP.md`):**
   - `docs/01_sentiment_methods.md` — обзор методов (словари, Байес, линейные, бустинг, FastText, RuBERT, LLM).
   - `docs/02_naive_bayes_and_nlp.md` — разбор пайплайна проекта.
   - `docs/03_architecture_and_streaming.md` — концепция «Ядро + Адаптеры» и потоковый анализ трансляций.
   - `docs/04_datasets.md` — источники русскоязычных датасетов.

---

## 3. Принятые проектные решения (важно сохранять)

1. **Без разрушающего схлопывания букв:** повторы символов (например, `огоооонь`) не схлопываются в `preprocess.py`, чтобы не терять информацию об интенсивности эмоции при дальнейшем сравнении методов. Устойчивость к опечаткам и словоформам обеспечивается через символьные n-граммы (`char_wb 3–5`) и фильтрацию латиницы/флуда на уровне потокового адаптера (`src/streaming/`).
2. **Профили предобработки:** поддерживаются `"nb_default"` (нижний регистр, очистка `@упоминаний`, нормализация сленга по `data/slang_dict.csv`, удаление шума, лемматизация, склейка отрицаний `не_`, `нет_`, `ни_`) и `"minimal"` (только удаление URL/HTML/email и лишних пробелов). Исходный `text` всегда сохраняется без изменений, в том числе в сырых логах `.jsonl` и результатах потокового анализа.
3. **Временные метки:** в `MessageInput` и `PredictionResult` заложено опциональное поле `timestamp: datetime | None = None` со сквозным пробросом (поле `source` для потоковых источников хранится в `StreamMessage`).
4. **Совместимость со Streamlit Cloud:** `app/streamlit_app.py` и `app/streaming_tab.py` вызывают `SentimentEngine` и `StreamPipeline` напрямую в одном процессе (не требуют запущенного `uvicorn`), а `pytchat` загружается лениво и не включён в `requirements.txt`.
5. **Стиль документации:** в `README.md`, `ROADMAP.md` и `docs/` не используются эмодзи; изложение ведется в техническом академическом стиле.
6. **Научная строгость:** кросс-валидация выполняется только внутри `Pipeline` (без утечки статистики IDF между фолдами). Авторизация на `/api/v1/retrain` не требуется, пока проект не открыт как публичный сервис записи.

---

## 4. Текущие данные и метрики

- **Корпус обучения (`471 350` уникальных русскоязычных записей; `negative: 157 156`, `neutral: 157 098`, `positive: 157 096`):**
  - `data/unified_corpus.csv` (`470 631` сбалансированная запись из `k1tub/sentiment_dataset`, `MonoHime/ru_sentiment_dataset`, `psytechlab/RuSentiTweet`, `sagteam/cedr_v1`, `mteb/SentiRuEval2016`; `414.6 МБ`, в `.gitignore` вместе с `data/raw_datasets/`) — скрипт воспроизведения: `src/prepare_data.py --unified`.
  - Базовый резервный корпус в Git: `data/external_corpus.csv` (`12 000` записей: `7 500` из RuReviews + `4 500` из RuSentiTweet, строго по `4 000` на класс) — используется автоматически, если `unified_corpus.csv` ещё не сгенерирован.
  - Локальные наборы (приоритет при дедупликации `keep="last"`): `data/reviews.csv` (`303`), `data/Dataset.csv` (`600`), `data/extra_sentiment.csv` (`60`), `data/feedback.csv` (`4`), опциональный `data/stream_corpus.csv`.
  - Демо-лог для `Replay Mode`: `data/demo_stream_chat.jsonl` (`146` записей). Живые пользовательские логи в `data/logs/` исключены из Git через `.gitignore`.
- **Текущая модель (`models/metadata.json`):** `MultinomialNB (Word+Char, Calibrated)` (`alpha=0.1`, `CalibratedClassifierCV(cv=5, method="sigmoid")`, `FeatureUnion` 35k word 1–2 + 45k char_wb 3–5, `vocab_size = 80000`, `nb_model.pkl = 18.32 МБ`, `vectorizer.pkl = 3.31 МБ`), `5-Fold CV F1-macro = 0.6658 ± 0.0017` (`positive`: `0.7142`, `negative`: `0.6741`, `neutral`: `0.6092`; по фолдам `[0.664, 0.668, 0.665, 0.668, 0.664]`). На 84 русских сообщениях живого Twitch-лога средняя уверенность составила `55.91%` (доминирование длинных отзывов в корпусе размывает вероятность коротких фраз; в тесте на 60k срезе `LogisticRegression` показала `63.3%`).
- **Бенчмарк 11 конфигураций (базовый корпус `12k`, `src/experiments/benchmark.py`, `models/benchmark.json`, 5-Fold CV):**
  - `Ensemble MNB+LR (Word+Char)`: `F1 = 0.6818`, `Infer 1k = 77.41 мс`
  - `LogisticRegression (Word+Char)`: `F1 = 0.6786`, `Infer 1k = 77.13 мс`
  - `MultinomialNB (Word+Char, Cal)`: `F1 = 0.6719`, `Infer 1k = 102.13 мс`
  - `ComplementNB (Word+Char, Cal)`: `F1 = 0.6701`, `Infer 1k = 92.49 мс`
  - `SGDClassifier (log_loss)`: `F1 = 0.6663`, `Infer 1k = 11.85 мс`
  - `LogisticRegression (C=1.0)`: `F1 = 0.6657`, `Infer 1k = 12.37 мс`
  - `MultinomialNB (alpha=0.5)`: `F1 = 0.6580`, `Infer 1k = 12.58 мс`
  - `BernoulliNB (alpha=0.5)`: `F1 = 0.6512`, `Infer 1k = 13.35 мс`
  - `ComplementNB (alpha=1.0)`: `F1 = 0.6470`, `Infer 1k = 11.97 мс`
  - `ComplementNB (alpha=0.5)`: `F1 = 0.6435`, `Infer 1k = 11.99 мс`
  - `LinearSVC (C=1.0)`: `F1 = 0.6425`, `Infer 1k = 12.17 мс`
- **Автотесты (`tests/`):** `53` теста (`pytest`) в `test_core.py`, `test_api.py`, `test_streaming.py`, `test_connectors.py`, `test_api_streaming.py`.

---

## 5. Развертывание на новом компьютере

Для быстрого запуска на Windows достаточно клонировать репозиторий и запустить `start.bat` (предложит выбор между `uv` и `pip` при наличии `uv`, скачает `requirements.txt`, `requirements-dev.txt` и `pytchat` и откроет Streamlit; флаг `--reinstall` переустановит зависимости).

Ручной способ:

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

## 6. Следующие возможные шаги развития

Потоковый адаптер (ветка «Анализ динамики сообщений трансляций в реальном времени»), калибровка вероятностей, комбинированные признаки `Word + Char-wb`, запись полных логов и расширенные настройки в UI/API уже реализованы. Дальнейшие направления (по приоритету):
1. Доменная адаптация под живые чаты трансляций поверх собранного корпуса (сравнение/переобучение на `LogisticRegression` либо повышение веса коротких социальных доменов `RuSentiTweet`, `RuSentiment`, `cedr_twitter`, `Dataset.csv` и накопленных логов `data/logs/` → `data/stream_corpus.csv` / `data/feedback.csv`).
2. Полировка UX по `ROADMAP.md` §1 (кнопки готовых тестовых примеров в 1 клик, экспорт в `.xlsx`, защита админ-кнопок переобучения паролем для публичного деплоя).
3. Подключение дополнительных адаптеров поверх `src/api/` (`ROADMAP.md` §4: Telegram-бот, PostgreSQL + Celery) или аспектного анализа (`ROADMAP.md` §3).

---

## 7. Стартовый промпт для нового чата

> Изучи файл `docs/05_handoff.md`, `ROADMAP.md` и структуру проекта. Продолжаем работу с текущего состояния репозитория: ядро (`src/core/`), потоковый адаптер (`src/streaming/`), FastAPI (`src/api/`), UI Streamlit (`app/`), сборщик объединённого корпуса (`src/prepare_data.py --unified`), калиброванная модель `MultinomialNB (Word+Char)` (`471 350` записей, `5-Fold CV F1 = 0.6658`) и 53 автотеста готовы. Следующий шаг — ...
