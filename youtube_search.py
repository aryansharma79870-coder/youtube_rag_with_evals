"""Find related YouTube videos with the official YouTube Data API v3 (free daily quota).

Optional: without ``YOUTUBE_API_KEY`` the finder is simply unavailable and escalation skips the
"related videos" tier (recorded as skipped, never faked). A search costs ~100 quota units, so the
free ~10,000 units/day allow roughly 100 searches. Only videos with closed captions are requested,
because the pipeline needs a transcript.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass

from errors import UserFacingError

API_URL = "https://www.googleapis.com/youtube/v3/search"


class YouTubeSearchError(UserFacingError):
    pass


@dataclass(frozen=True)
class RelatedVideo:
    video_id: str
    title: str
    channel: str


def api_key() -> str:
    return os.getenv("YOUTUBE_API_KEY", "").strip()


def available() -> bool:
    return bool(api_key())


def search_videos(query: str, max_results: int = 3, exclude: set[str] | None = None,
                  timeout: float = 10.0, opener=urllib.request.urlopen) -> list[RelatedVideo]:
    key = api_key()
    if not key:
        raise YouTubeSearchError("Related-video search needs YOUTUBE_API_KEY in .env.")
    params = {"part": "snippet", "type": "video", "videoCaption": "closedCaption",
              "maxResults": str(max(1, min(int(max_results) + len(exclude or ()), 10))),
              "q": query, "key": key}
    url = API_URL + "?" + urllib.parse.urlencode(params)
    try:
        with opener(url, timeout=timeout) as resp:          # noqa: S310 - fixed https host
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        # never echo the URL: it contains the API key
        raise YouTubeSearchError(f"YouTube search failed ({type(exc).__name__}).") from exc
    out = []
    for item in data.get("items", []):
        vid = (item.get("id") or {}).get("videoId")
        if not vid or vid in (exclude or set()):
            continue
        snip = item.get("snippet") or {}
        out.append(RelatedVideo(vid, str(snip.get("title", vid)), str(snip.get("channelTitle", ""))))
        if len(out) >= max_results:
            break
    return out
