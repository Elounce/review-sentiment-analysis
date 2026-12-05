import argparse
import io
from pathlib import Path
import sys
from typing import List

import httpx
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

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
    parser.add_argument("--rureviews-per-class", type=int, default=2500)
    parser.add_argument("--rusentitweet-per-class", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_external_corpus(
        rureviews_per_class=args.rureviews_per_class,
        rusentitweet_per_class=args.rusentitweet_per_class,
        seed=args.seed,
    )
