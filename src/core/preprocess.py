from functools import lru_cache
from pathlib import Path
import re
from typing import Dict, List, Literal, Optional, Tuple

import pandas as pd
import pymorphy3

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SLANG_PATH = PROJECT_ROOT / "data" / "slang_dict.csv"

PreprocessingProfile = Literal["nb_default", "minimal"]

_morph = pymorphy3.MorphAnalyzer()
_slang_dict: Optional[Dict[str, Tuple[str, str]]] = None

_URL_RE = re.compile(r"http\S+|www\.\S+", re.IGNORECASE)
_HTML_RE = re.compile(r"<.*?>")
_EMAIL_RE = re.compile(r"\S+@\S+")
_MENTION_RE = re.compile(r"@\w+")
_NON_ALPHA_RE = re.compile(r"[^а-яёa-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")
_NEGATIONS = {"не", "нет", "ни"}


@lru_cache(maxsize=50000)
def _lemmatize_word(word: str) -> str:
    """Кэшированная лемматизация отдельного слова через pymorphy3."""
    return _morph.parse(word)[0].normal_form


def get_slang_dict(slang_path: Optional[Path] = None) -> Dict[str, Tuple[str, str]]:
    """Загружает и кэширует словарь интернет-сленга из data/slang_dict.csv."""
    global _slang_dict
    if _slang_dict is not None and slang_path is None:
        return _slang_dict

    target_path = Path(slang_path) if slang_path is not None else DEFAULT_SLANG_PATH
    if not target_path.is_file():
        if slang_path is None:
            _slang_dict = {}
        return {}

    try:
        df = pd.read_csv(target_path)
        parsed: Dict[str, Tuple[str, str]] = {}
        for _, row in df.iterrows():
            key = str(row["slang"]).strip().lower()
            norm = str(row["нормализация"]).strip()
            kind = str(row.get("тип", "polarity")).strip()
            parsed[key] = (norm, kind)
        if slang_path is None:
            _slang_dict = parsed
        return parsed
    except Exception:
        if slang_path is None:
            _slang_dict = {}
        return {}


def normalize_slang(text: str, slang_dict: Optional[Dict[str, Tuple[str, str]]] = None) -> str:
    """Заменяет сленговые выражения на их эмоциональные/литературные аналоги."""
    slang = slang_dict if slang_dict is not None else get_slang_dict()
    if not slang:
        return text

    # Шаг 1: устойчивые фразы (от длинных к коротким)
    phrases = {k: v for k, v in slang.items() if v[1] == "phrase"}
    for phrase, (norm, _) in sorted(phrases.items(), key=lambda x: len(x[0]), reverse=True):
        text = text.replace(phrase, norm)

    # Шаг 2: отдельные эмоциональные сленговые слова
    polarities = {k: v for k, v in slang.items() if v[1] == "polarity"}
    for word, (norm, _) in polarities.items():
        text = re.sub(r"\b" + re.escape(word) + r"\b", norm, text)

    # Шаг 3: усилители
    intensifiers = {k: v for k, v in slang.items() if v[1] == "intensifier"}
    for word, _ in intensifiers.items():
        text = re.sub(r"\b" + re.escape(word) + r"\b", "очень", text)

    return text


def _expand_slang_lemmas(
    lemmas: List[str],
    slang_dict: Optional[Dict[str, Tuple[str, str]]] = None,
) -> List[str]:
    """Дополнительно раскрывает сленг на уровне лемм (покрывает словоформы вроде 'чилим' -> 'чилить')."""
    slang = slang_dict if slang_dict is not None else get_slang_dict()
    if not slang:
        return lemmas

    expanded: List[str] = []
    for tok in lemmas:
        entry = slang.get(tok)
        if entry is None:
            expanded.append(tok)
            continue
        norm, kind = entry
        if kind == "intensifier":
            expanded.append("очень")
        elif kind == "polarity":
            parts = _NON_ALPHA_RE.sub(" ", norm.lower()).split()
            if parts:
                expanded.extend(parts)
            else:
                expanded.append(tok)
        else:
            expanded.append(tok)
    return expanded


def _strip_technical_noise(text: str) -> str:
    """Удаляет ссылки, HTML-теги, email-адреса и схлопывает лишние пробелы."""
    text = _URL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def clean(text: str, profile: PreprocessingProfile = "nb_default") -> str:
    """
    Очищает и нормализует текст согласно выбранному профилю.

    Профили:
    - "minimal": удаляет только URL/HTML/email и лишние пробелы. Сохраняет регистр,
      пунктуацию, эмодзи и повторы букв для моделей с глубоким контекстом.
    - "nb_default": нижний регистр, нормализация сленга, удаление спецсимволов,
      лемматизация (pymorphy3) и склейка отрицаний ('не', 'нет', 'ни').
      Повторы букв не схлопываются, чтобы не терять информацию об интенсивности.
    """
    raw = str(text)

    if profile == "minimal":
        return _strip_technical_noise(raw)

    if profile != "nb_default":
        raise ValueError(f"Неизвестный профиль предобработки: {profile}")

    lowered = raw.lower()
    lowered = _MENTION_RE.sub(" ", lowered)
    with_slang = normalize_slang(lowered)
    cleaned = _strip_technical_noise(with_slang)
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    lemmas = [_lemmatize_word(w) for w in cleaned.split()]
    lemmas = _expand_slang_lemmas(lemmas)

    result = []
    i = 0
    while i < len(lemmas):
        if lemmas[i] in _NEGATIONS and i + 1 < len(lemmas):
            result.append(f"не_{lemmas[i + 1]}")
            i += 2
        else:
            result.append(lemmas[i])
            i += 1

    return " ".join(result)
