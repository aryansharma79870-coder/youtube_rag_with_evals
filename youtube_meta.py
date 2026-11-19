"""Real YouTube titles/thumbnails via the public oEmbed endpoint (no API key, no scraping).

Failure is expected and non-fatal (offline, private video, blocked IP): we fall back to a
placeholder title and the deterministic thumbnail URL, and mark the result ``verified=False`` so
the UI never presents a guessed title as real.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class VideoInfo:
    video_id: str
    title: str
    channel: str
    thumbnail_url: str
    verified: bool          # True only when the title came from YouTube


def thumbnail_url(video_id: str) -> str:
    return f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"


def fallback_info(video_id: str) -> VideoInfo:
    return VideoInfo(video_id, f"YouTube video {video_id}", "", thumbnail_url(video_id), False)


def fetch_video_info(video_id: str, timeout: float = 6.0) -> VideoInfo:
    watch = f"https://www.youtube.com/watch?v={video_id}"
    url = "https://www.youtube.com/oembed?format=json&url=" + urllib.parse.quote(watch, safe="")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - fixed https host
            data = json.loads(resp.read().decode("utf-8"))
        title = str(data.get("title") or "").strip()
        if not title:
            return fallback_info(video_id)
        return VideoInfo(video_id, title, str(data.get("author_name") or ""),
                         str(data.get("thumbnail_url") or thumbnail_url(video_id)), True)
    except Exception:  # noqa: BLE001 - metadata is a nicety, never a reason to fail an add
        return fallback_info(video_id)
