import argparse
import io
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence

import httpx
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

DEFAULT_RAW_DIR = _PROJECT_ROOT / "data" / "raw_datasets"
DEFAULT_UNIFIED_PATH = _PROJECT_ROOT / "data" / "unified_corpus.csv"

_CYRILLIC_RE = re.compile(r"[а-яёА-ЯЁ]")
_SOCIAL_NOISE_RE = re.compile(r"@\w+|http\S+|www\.\S+", re.IGNORECASE)

HF_PARQUET_SOURCES: Dict[str, List[tuple[str, str]]] = {
    "k1tub_sentiment": [
        ("train", "https://huggingface.co/api/datasets/k1tub/sentiment_dataset/parquet/default/train/0.parquet"),
    ],
    "monohime_ru_sentiment": [
        ("train", "https://huggingface.co/api/datasets/MonoHime/ru_sentiment_dataset/parquet/default/train/0.parquet"),
        ("validation", "https://huggingface.co/api/datasets/MonoHime/ru_sentiment_dataset/parquet/default/validation/0.parquet"),
    ],
    "rusentitweet": [
        ("train", "https://huggingface.co/api/datasets/psytechlab/RuSentiTweet/parquet/default/train/0.parquet"),
        ("val", "https://huggingface.co/api/datasets/psytechlab/RuSentiTweet/parquet/default/val/0.parquet"),
        ("test", "https://huggingface.co/api/datasets/psytechlab/RuSentiTweet/parquet/default/test/0.parquet"),
    ],
    "cedr_v1": [
        ("train", "https://huggingface.co/api/datasets/sagteam/cedr_v1/parquet/main/train/0.parquet"),
        ("test", "https://huggingface.co/api/datasets/sagteam/cedr_v1/parquet/main/test/0.parquet"),
    ],
    "sentirueval2016": [
        ("train", "https://huggingface.co/api/datasets/mteb/SentiRuEval2016/parquet/default/train/0.parquet"),
        ("test", "https://huggingface.co/api/datasets/mteb/SentiRuEval2016/parquet/default/test/0.parquet"),
    ],
}

_INT_SENTIMENT_MAP = {0: "neutral", 1: "positive", 2: "negative"}
_SENTIRUEVAL_MAP = {-1: "negative", 0: "neutral", 1: "positive"}

RUREVIEWS_URL = (
    "https://raw.githubusercontent.com/sismetanin/rureviews/master/"
    "women-clothing-accessories.3-class.balanced.csv"
)
RUSENTITWEET_SPLITS = [
    "https://huggingface.co/datasets/psytechlab/RuSentiTweet/resolve/main/data/train-00000-of-00001.parquet",
    "https://huggingface.co/datasets/psytechlab/RuSentiTweet/resolve/main/data/val-00000-of-00001.parquet",
    "https://huggingface.co/datasets/psytechlab/RuSentiTweet/resolve/main/data/test-00000-of-00001.parquet",
]

ALLOWED_LABELS = ("negative", "neutral", "positive")


def _stratified_sample(df: pd.DataFrame, per_class: int, seed: int = 42) -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    for label in ALLOWED_LABELS:
        subset = df[df["label"] == label]
        n = min(per_class, len(subset))
        if n > 0:
            parts.append(subset.sample(n=n, random_state=seed))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["text", "label", "domain"])


def fetch_rureviews(per_class: int, seed: int = 42) -> pd.DataFrame:
    print("Загрузка RuReviews (e-commerce отзывы)...")
    resp = httpx.get(RUREVIEWS_URL, follow_redirects=True, timeout=60)
    resp.raise_for_status()

    df = pd.read_csv(io.BytesIO(resp.content), sep="\t")
    df = df.rename(columns={"review": "text", "sentiment": "label"})
    df["label"] = df["label"].replace({"neautral": "neutral"})
    df = df[df["label"].isin(ALLOWED_LABELS)].dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 5].drop_duplicates(subset=["text"])
    df["domain"] = "rureviews"

    sampled = _stratified_sample(df[["text", "label", "domain"]], per_class=per_class, seed=seed)
    print(f"  Отобрано из RuReviews: {len(sampled)} записей")
    return sampled


def fetch_rusentitweet(per_class: int, seed: int = 42) -> pd.DataFrame:
    print("Загрузка RuSentiTweet (сообщения из соцсетей)...")
    frames: List[pd.DataFrame] = []
    for url in RUSENTITWEET_SPLITS:
        resp = httpx.get(url, follow_redirects=True, timeout=60)
        resp.raise_for_status()
        frames.append(pd.read_parquet(io.BytesIO(resp.content))[["text", "label"]])

    df = pd.concat(frames, ignore_index=True)
    df = df[df["label"].isin(ALLOWED_LABELS)].dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip()
    # Отсеиваем сообщения, состоящие только из @упоминаний или ссылок
    df = df[df["text"].str.replace(r"@\w+|http\S+", "", regex=True).str.strip().str.len() > 5]
    df = df.drop_duplicates(subset=["text"])
    df["domain"] = "rusentitweet"

    sampled = _stratified_sample(df[["text", "label", "domain"]], per_class=per_class, seed=seed)
    print(f"  Отобрано из RuSentiTweet: {len(sampled)} записей")
    return sampled


def download_raw_datasets(
    raw_dir: Path = DEFAULT_RAW_DIR,
    force: bool = False,
) -> Dict[str, List[Path]]:
    """Скачивает parquet-файлы всех поддерживаемых русскоязычных датасетов в data/raw_datasets/."""
    raw_path = Path(raw_dir)
    downloaded: Dict[str, List[Path]] = {}

    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        for dataset_name, splits in HF_PARQUET_SOURCES.items():
            target_dir = raw_path / dataset_name
            target_dir.mkdir(parents=True, exist_ok=True)
            paths: List[Path] = []
            for split_name, url in splits:
                out_file = target_dir / f"{split_name}.parquet"
                if force or not out_file.is_file() or out_file.stat().st_size == 0:
                    print(f"Скачивание {dataset_name}/{split_name}.parquet...")
                    with client.stream("GET", url) as resp:
                        resp.raise_for_status()
                        with open(out_file, "wb") as handle:
                            for chunk in resp.iter_bytes(65536):
                                handle.write(chunk)
                paths.append(out_file)
            downloaded[dataset_name] = paths

    return downloaded


def _map_cedr_labels(labels: Sequence[Any]) -> Optional[str]:
    """Преобразует эмоции CEDR (0=joy, 1=sadness, 2=surprise, 3=fear, 4=anger) в 3 класса."""
    emotion_ids = {int(x) for x in labels}
    if not emotion_ids:
        return "neutral"
    has_joy = 0 in emotion_ids
    has_negative = bool(emotion_ids & {1, 3, 4})
    if has_joy and not has_negative:
        return "positive"
    if has_negative and not has_joy:
        return "negative"
    return None


def load_and_normalize_raw_datasets(
    raw_dir: Path = DEFAULT_RAW_DIR,
    filter_non_russian: bool = True,
) -> pd.DataFrame:
    """Объединяет, нормализует, фильтрует и дедуплицирует скачанные датасеты."""
    raw_path = Path(raw_dir)
    frames: List[pd.DataFrame] = []

    k1tub_files = sorted((raw_path / "k1tub_sentiment").glob("*.parquet"))
    if k1tub_files:
        df_k = pd.concat([pd.read_parquet(p) for p in k1tub_files], ignore_index=True)
        df_k["label"] = df_k["label"].map(_INT_SENTIMENT_MAP)
        df_k["domain"] = "k1tub_" + df_k["src"].astype(str)
        frames.append(df_k[["text", "label", "domain"]])

    mono_files = sorted((raw_path / "monohime_ru_sentiment").glob("*.parquet"))
    if mono_files:
        df_m = pd.concat([pd.read_parquet(p) for p in mono_files], ignore_index=True)
        df_m = df_m.rename(columns={"sentiment": "label"})
        df_m["label"] = df_m["label"].map(_INT_SENTIMENT_MAP)
        df_m["domain"] = "monohime"
        frames.append(df_m[["text", "label", "domain"]])

    tweet_files = sorted((raw_path / "rusentitweet").glob("*.parquet"))
    if tweet_files:
        df_t = pd.concat([pd.read_parquet(p) for p in tweet_files], ignore_index=True)
        df_t["domain"] = "rusentitweet"
        frames.append(df_t[["text", "label", "domain"]])

    cedr_files = sorted((raw_path / "cedr_v1").glob("*.parquet"))
    if cedr_files:
        df_c = pd.concat([pd.read_parquet(p) for p in cedr_files], ignore_index=True)
        df_c["label"] = df_c["labels"].apply(_map_cedr_labels)
        df_c["domain"] = "cedr_" + df_c["source"].astype(str)
        frames.append(df_c[["text", "label", "domain"]])

    sru_files = sorted((raw_path / "sentirueval2016").glob("*.parquet"))
    if sru_files:
        df_s = pd.concat([pd.read_parquet(p) for p in sru_files], ignore_index=True)
        df_s["label"] = df_s["label"].map(_SENTIRUEVAL_MAP)
        df_s["domain"] = "sentirueval2016"
        frames.append(df_s[["text", "label", "domain"]])

    if not frames:
        raise FileNotFoundError(f"Не найдены raw-датасеты в {raw_path}")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["text", "label"])
    combined = combined[combined["label"].isin(ALLOWED_LABELS)]
    combined["text"] = combined["text"].astype(str).str.strip()
    combined = combined[
        combined["text"].str.replace(_SOCIAL_NOISE_RE, "", regex=True).str.strip().str.len() > 2
    ]
    if filter_non_russian:
        combined = combined[combined["text"].str.contains(_CYRILLIC_RE, regex=True)]
    combined = combined.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    return combined


def build_unified_corpus(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_path: Path = DEFAULT_UNIFIED_PATH,
    balance: bool = True,
    max_per_class: Optional[int] = None,
    seed: int = 42,
    download: bool = True,
    force_download: bool = False,
) -> pd.DataFrame:
    """Скачивает и собирает единый русскоязычный корпус data/unified_corpus.csv."""
    if download:
        download_raw_datasets(raw_dir=raw_dir, force=force_download)

    combined = load_and_normalize_raw_datasets(raw_dir=raw_dir, filter_non_russian=True)
    counts = combined["label"].value_counts()

    if balance:
        target_per_class = int(counts.min())
        if max_per_class is not None:
            target_per_class = min(target_per_class, int(max_per_class))
        combined = _stratified_sample(combined, per_class=target_per_class, seed=seed)
    elif max_per_class is not None:
        combined = _stratified_sample(combined, per_class=int(max_per_class), seed=seed)

    combined = combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(target_path, index=False, encoding="utf-8")

    print(f"\nСохранен единый корпус: {target_path} ({len(combined)} записей)")
    print("Распределение по классам:")
    print(combined["label"].value_counts())
    print("Топ доменов:")
    print(combined["domain"].value_counts().head(20))
    return combined


def build_external_corpus(
    rureviews_per_class: int = 2500,
    rusentitweet_per_class: int = 1500,
    seed: int = 42,
    output_path: Path = _PROJECT_ROOT / "data" / "external_corpus.csv",
) -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    if rureviews_per_class > 0:
        parts.append(fetch_rureviews(rureviews_per_class, seed=seed))
    if rusentitweet_per_class > 0:
        parts.append(fetch_rusentitweet(rusentitweet_per_class, seed=seed))

    combined = pd.concat(parts, ignore_index=True)
    combined = combined.drop_duplicates(subset=["text"]).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False, encoding="utf-8")

    print(f"\nСохранен объединенный внешний корпус: {output_path} ({len(combined)} записей)")
    print("Распределение по классам:")
    print(combined["label"].value_counts())
    print("Распределение по доменам:")
    print(combined["domain"].value_counts())
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Загрузка и балансировка внешних русскоязычных датасетов")
    parser.add_argument("--unified", action="store_true", help="Собрать полный единый корпус из всех HF-источников")
    parser.add_argument("--no-balance", action="store_true", help="Не выравнивать классы 1:1:1 в едином корпусе")
    parser.add_argument("--max-per-class", type=int, default=None, help="Ограничить число записей на класс")
    parser.add_argument("--force-download", action="store_true", help="Перекачать parquet-файлы заново")
    parser.add_argument("--rureviews-per-class", type=int, default=2500)
    parser.add_argument("--rusentitweet-per-class", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.unified:
        build_unified_corpus(
            balance=not args.no_balance,
            max_per_class=args.max_per_class,
            seed=args.seed,
            force_download=args.force_download,
        )
    else:
        build_external_corpus(
            rureviews_per_class=args.rureviews_per_class,
            rusentitweet_per_class=args.rusentitweet_per_class,
            seed=args.seed,
        )
