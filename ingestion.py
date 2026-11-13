"""Step 1 - get the transcript, with timestamps, and cache it as JSON.

Why JSON and not just .txt?
  - YouTube transcripts are naturally a list of timed snippets. Keeping start/duration lets us
    build time-window chunks and answer with clickable [mm:ss] citations.
  - It also makes evals fully reproducible: no network call on every run.

Backward compatible: if an old data/transcripts/<id>.txt exists it is still used as a fallback,
but the loader first tries to upgrade it to a timestamped JSON cache.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document

TRANSCRIPT_DIR = Path(__file__).resolve().parent / "data" / "transcripts"
_ID_RE = re.compile(r"(?:v=|youtu\.be/|embed/|shorts/)([A-Za-z0-9_-]{11})")

# A sentence-ish splitter used only when we have raw text and no YouTube timestamps.
_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]?")


def extract_video_id(url_or_id: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url_or_id):
        return url_or_id
    m = _ID_RE.search(url_or_id)
    if not m:
        raise ValueError(f"Could not find a YouTube video id in: {url_or_id}")
    return m.group(1)


def canonical_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def _json_cache_path(video_id: str) -> Path:
    return TRANSCRIPT_DIR / f"{video_id}.json"


def _txt_cache_path(video_id: str) -> Path:
    return TRANSCRIPT_DIR / f"{video_id}.txt"


def _build_document(video_id: str, url: str, snippets: list[dict], has_timestamps: bool) -> Document:
    """Join timed snippets into one text and keep char-offset -> time mapping."""
    texts, segments, cursor = [], [], 0
    for snip in snippets:
        text = re.sub(r"\s+", " ", str(snip.get("text", ""))).strip()
        if not text:
            continue
        start = cursor
        end = start + len(text)
        seg = {"start": start, "end": end, "text": text}
        if has_timestamps:
            start_s = float(snip.get("start_s", snip.get("start", 0.0)) or 0.0)
            duration_s = float(snip.get("duration_s", snip.get("duration", 0.0)) or 0.0)
            seg.update({"start_s": start_s, "end_s": start_s + duration_s})
        segments.append(seg)
        texts.append(text)
        cursor = end + 1  # the space we join with

    full_text = " ".join(texts)
    return Document(
        page_content=full_text,
        metadata={
            "source": video_id,
            "video_id": video_id,
            "url": url,
            "has_timestamps": has_timestamps,
            "segments": segments,
        },
    )


def _pseudo_segments(text: str) -> list[dict]:
    """Fallback for old .txt caches: sentence segments, no timestamps."""
    out = []
    for m in _SENTENCE_RE.finditer(text):
        piece = m.group(0).strip()
        if piece:
            out.append({"text": piece})
    return out or [{"text": text}]


def _fetch_snippets(video_id: str) -> list[dict]:
    """Fetch a timestamped transcript from YouTube (network)."""
    from youtube_transcript_api import YouTubeTranscriptApi

    fetched = YouTubeTranscriptApi().fetch(video_id)
    return [
        {"text": s.text, "start_s": float(s.start), "duration_s": float(s.duration)}
        for s in fetched
    ]


def _read_json_cache(path: Path) -> Document | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not data.get("segments"):
        return None
    doc = _build_document(
        data.get("video_id", ""),
        data.get("url", ""),
        data["segments"],
        bool(data.get("has_timestamps", any("start_s" in s for s in data["segments"]))),
    )
    return doc


def _write_json_cache(path: Path, doc: Document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "video_id": doc.metadata.get("video_id"),
        "url": doc.metadata.get("url"),
        "has_timestamps": doc.metadata.get("has_timestamps", False),
        "segments": doc.metadata.get("segments", []),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def get_transcript(url: str, use_cache: bool = True, refresh: bool = False) -> list[Document]:
    """Return [Document] with page_content = full transcript and metadata['segments'].

    Order of preference:
      1. JSON cache (timestamps preserved)              -> offline + reproducible
      2. YouTube fetch (writes JSON cache)              -> first run / refresh=True
      3. Old .txt cache (no timestamps, still works)    -> graceful fallback
    """
    video_id = extract_video_id(url)
    url = canonical_url(video_id)
    json_path, txt_path = _json_cache_path(video_id), _txt_cache_path(video_id)

    if use_cache and not refresh:
        cached = _read_json_cache(json_path)
        if cached is not None:
            cached.metadata["source"] = video_id
            cached.metadata["video_id"] = video_id
            cached.metadata["url"] = url
            return [cached]

    # Try to fetch/upgrade first. If offline, fall back to the old text cache.
    try:
        snippets = _fetch_snippets(video_id)
        doc = _build_document(video_id, url, snippets, has_timestamps=True)
        _write_json_cache(json_path, doc)
        return [doc]
    except Exception as exc:  # noqa: BLE001 - network/API failures are expected sometimes
        if use_cache and txt_path.exists():
            text = txt_path.read_text(encoding="utf-8")
            doc = _build_document(video_id, url, _pseudo_segments(text), has_timestamps=False)
            _write_json_cache(json_path, doc)
            return [doc]
        raise RuntimeError(
            f"Could not fetch a transcript for {video_id} and no cache exists at {json_path}. "
            f"Connect to the internet once (or place a .txt/.json transcript in {TRANSCRIPT_DIR})."
        ) from exc


def get_segments(url: str, use_cache: bool = True, refresh: bool = False) -> list[dict]:
    """Convenience accessor for the timed segments (empty list if the cache has no timestamps)."""
    doc = get_transcript(url, use_cache=use_cache, refresh=refresh)[0]
    return [s for s in doc.metadata.get("segments", []) if "start_s" in s]


if __name__ == "__main__":
    target = input("Enter YouTube URL: ")
    documents = get_transcript(target)
    doc = documents[0]
    print(f"video_id={doc.metadata['video_id']} chars={len(doc.page_content)} "
          f"segments={len(doc.metadata.get('segments', []))} "
          f"timestamps={doc.metadata.get('has_timestamps')}")
    print(doc.page_content[:500])
