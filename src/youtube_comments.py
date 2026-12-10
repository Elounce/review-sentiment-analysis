import re
from typing import Any, Dict, List, Literal, Optional

from src.streaming.connectors import extract_youtube_video_id

_CYRILLIC_RE = re.compile(r"[а-яёА-ЯЁ]")


class YouTubeCommentsError(RuntimeError):
    """Ошибка загрузки или разбора комментариев под видео YouTube."""


def fetch_youtube_comments(
    video_url_or_id: str,
    limit: int = 100,
    sort_by: Literal["popular", "recent"] = "popular",
    russian_only: bool = True,
    downloader: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """
    Загружает публичные комментарии под видео YouTube без API-ключа.

    Поддерживает обычные ссылки `watch?v=`, короткие `youtu.be/`, `shorts/`,
    `live/`, `embed/` и прямой 11-символьный идентификатор видео.
    """
    try:
        video_id = extract_youtube_video_id(video_url_or_id)
    except ValueError as exc:
        raise YouTubeCommentsError(str(exc)) from exc

    resolved_limit = max(1, min(int(limit), 1000))
    if sort_by not in {"popular", "recent"}:
        raise YouTubeCommentsError(f"Неизвестный режим сортировки: {sort_by}")

    if downloader is None:
        try:
            from youtube_comment_downloader import (
                SORT_BY_POPULAR,
                SORT_BY_RECENT,
                YoutubeCommentDownloader,
            )
        except ImportError as exc:
            raise YouTubeCommentsError(
                "Библиотека youtube-comment-downloader не установлена. "
                "Установите зависимости из requirements.txt."
            ) from exc

        downloader = YoutubeCommentDownloader()
        sort_const = SORT_BY_POPULAR if sort_by == "popular" else SORT_BY_RECENT
    else:
        sort_const = 0 if sort_by == "popular" else 1

    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        stream = downloader.get_comments_from_url(canonical_url, sort_by=sort_const)
    except Exception as exc:
        raise YouTubeCommentsError(
            f"Не удалось получить комментарии к видео {video_id}: {exc}"
        ) from exc

    results: List[Dict[str, Any]] = []
    seen_texts = set()
    # Ограничиваем общее число просматриваемых записей при включённом фильтре языка
    max_scanned = resolved_limit * 5 if russian_only else resolved_limit * 2
    scanned = 0

    try:
        for item in stream:
            scanned += 1
            if not isinstance(item, dict):
                if scanned >= max_scanned:
                    break
                continue

            raw_text = str(item.get("text", "")).strip()
            if len(raw_text) <= 2:
                if scanned >= max_scanned:
                    break
                continue
            if russian_only and not _CYRILLIC_RE.search(raw_text):
                if scanned >= max_scanned:
                    break
                continue
            if raw_text in seen_texts:
                if scanned >= max_scanned:
                    break
                continue

            seen_texts.add(raw_text)
            results.append(
                {
                    "text": raw_text,
                    "author": str(item.get("author", "") or "").strip(),
                    "time": str(item.get("time", "") or "").strip(),
                    "likes": item.get("votes") or item.get("likes") or "0",
                    "video_id": video_id,
                }
            )
            if len(results) >= resolved_limit or scanned >= max_scanned:
                break
    except Exception as exc:
        if not results:
            raise YouTubeCommentsError(
                f"Ошибка чтения комментариев видео {video_id}: {exc}"
            ) from exc

    return results
