"""Whisper fallback: transcribe a video's audio when YouTube has no usable caption track.

``ingestion.get_transcript`` only calls this after the caption API reports ``disabled`` or
``not_found`` - a blocked IP or a private video is not fixed by downloading harder.

Returned snippets have the same shape as ``ingestion._fetch_snippets``
(``{"text", "start_s", "duration_s"}``), so timestamps, time-window chunking and ``[mm:ss]``
citations keep working unchanged.

The dependencies are optional (``requirements-asr.txt``) and imported lazily: without them the
caption path still works and ``available()`` returns False.
"""
from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path

DEFAULT_MODEL = "base"          # tiny | base | small | medium | large-v3
DEFAULT_MAX_MINUTES = 30        # a visitor is waiting: ~1-2 min of CPU per 30 min of audio


class ASRUnavailable(RuntimeError):
    """The fallback cannot run: missing packages, or nothing usable to transcribe."""


_model_lock = threading.Lock()
_models: dict[str, object] = {}


def model_size() -> str:
    return os.getenv("RAG_ASR_MODEL", "").strip() or DEFAULT_MODEL


def max_minutes() -> int:
    raw = os.getenv("RAG_ASR_MAX_MINUTES", "").strip()
    try:
        return int(raw) if raw else DEFAULT_MAX_MINUTES
    except ValueError:
        return DEFAULT_MAX_MINUTES


def missing_dependencies() -> list[str]:
    missing = []
    for module, package in (("yt_dlp", "yt-dlp"), ("faster_whisper", "faster-whisper")):
        try:
            __import__(module)
        except Exception:  # noqa: BLE001 - any import failure means "not installed"
            missing.append(package)
    return missing


def available() -> bool:
    return not missing_dependencies()


def _load_model(size: str):
    """One model per process: loading it costs a few seconds and ~75 MB (base, int8)."""
    from faster_whisper import WhisperModel

    with _model_lock:
        model = _models.get(size)
        if model is None:
            model = WhisperModel(size, device="cpu", compute_type="int8")
            _models[size] = model
        return model


def _download_audio(video_id: str, directory: str) -> tuple[Path, float]:
    """Download the audio-only stream, checking the duration before spending bandwidth."""
    import yt_dlp

    url = f"https://www.youtube.com/watch?v={video_id}"
    limit = max_minutes()
    opts = {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "outtmpl": str(Path(directory) / f"{video_id}.%(ext)s"),
        "quiet": True,
        "noprogress": True,
        "no_warnings": True,
        "noplaylist": True,
        "socket_timeout": 30,
        "retries": 2,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False) or {}
        duration = float(info.get("duration") or 0.0)
        if limit and duration and duration > limit * 60:
            raise ASRUnavailable(
                f"the video is {duration / 60:.0f} minutes; RAG_ASR_MAX_MINUTES is {limit}"
            )
        ydl.download([url])

    files = [p for p in Path(directory).glob(f"{video_id}.*") if p.is_file()]
    if not files:
        raise ASRUnavailable("the audio download produced no file")
    return files[0], duration


def transcribe(video_id: str) -> list[dict]:
    """Audio -> timestamped snippets. Raises ``ASRUnavailable`` when it cannot deliver."""
    missing = missing_dependencies()
    if missing:
        raise ASRUnavailable("missing packages: " + ", ".join(missing))

    with tempfile.TemporaryDirectory(prefix="rag-asr-") as tmp:
        audio, _duration = _download_audio(video_id, tmp)
        model = _load_model(model_size())
        segments, _info = model.transcribe(
            str(audio),
            task=os.getenv("RAG_ASR_TASK", "translate"),   # same English-first policy as captions
            vad_filter=True,                               # skip silence, which Whisper invents text for
            condition_on_previous_text=False,              # stops repetition loops
            beam_size=1,
        )
        out: list[dict] = []
        for seg in segments:
            text = " ".join(str(getattr(seg, "text", "") or "").split())
            if not text:
                continue
            if float(getattr(seg, "no_speech_prob", 0.0) or 0.0) > 0.85:
                continue
            start = float(getattr(seg, "start", 0.0) or 0.0)
            end = max(start, float(getattr(seg, "end", start) or start))
            out.append({"text": text, "start_s": start, "duration_s": end - start})
    if not out:
        raise ASRUnavailable("no speech was recognised in the audio")
    return out
