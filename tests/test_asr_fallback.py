"""A transcript still arrives when YouTube has no captions: retry, ASR fallback, no cache downgrade.

Offline: the caption API and the transcriber are both injected.
"""
import json

import pytest

import asr
import ingestion
from ingestion import TranscriptError

VID = "AAAAAAAAAAA"


def caption_error(category="disabled", message="Captions are turned off for this video."):
    def fetch(video_id):
        raise TranscriptError(message, category)
    return fetch


def snippets(*texts):
    return [{"text": t, "start_s": i * 6.0, "duration_s": 6.0} for i, t in enumerate(texts)]


@pytest.fixture
def transcript_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "TRANSCRIPT_DIR", tmp_path)
    return tmp_path


def test_missing_captions_are_transcribed_and_cached_with_timestamps(transcript_dir, monkeypatch):
    monkeypatch.setenv("RAG_ASR", "auto")
    monkeypatch.setattr(ingestion, "_fetch_snippets", caption_error("disabled"))
    monkeypatch.setattr(asr, "available", lambda: True)
    monkeypatch.setattr(asr, "transcribe", lambda video_id: snippets("words from the audio", "more words"))

    doc = ingestion.get_transcript(VID)[0]

    assert doc.metadata["provider"] == "asr"
    assert doc.metadata["has_timestamps"] is True
    assert [s["start_s"] for s in doc.metadata["segments"]] == [0.0, 6.0]
    cached = json.loads((transcript_dir / f"{VID}.json").read_text(encoding="utf-8"))
    assert cached["provider"] == "asr"
    assert cached["segments"][1]["start_s"] == 6.0


def test_asr_is_skipped_when_switched_off(transcript_dir, monkeypatch):
    monkeypatch.setenv("RAG_ASR", "off")
    calls = []
    monkeypatch.setattr(ingestion, "_fetch_snippets", caption_error("disabled"))
    monkeypatch.setattr(asr, "transcribe", lambda video_id: calls.append(video_id) or snippets("x"))

    with pytest.raises(TranscriptError):
        ingestion.get_transcript(VID)
    assert calls == []


def test_a_blocked_ip_is_not_retried_with_asr(transcript_dir, monkeypatch):
    monkeypatch.setenv("RAG_ASR", "auto")
    calls = []
    monkeypatch.setattr(ingestion, "_fetch_snippets",
                        caption_error("blocked", "YouTube is blocking transcript requests."))
    monkeypatch.setattr(asr, "transcribe", lambda video_id: calls.append(video_id) or snippets("x"))

    with pytest.raises(TranscriptError) as err:
        ingestion.get_transcript(VID)
    assert err.value.category == "blocked"
    assert calls == []


def test_failed_asr_keeps_the_caption_error_and_writes_nothing(transcript_dir, monkeypatch):
    monkeypatch.setenv("RAG_ASR", "auto")
    monkeypatch.setattr(ingestion, "_fetch_snippets",
                        caption_error("not_found", "This video has no captions to read."))
    monkeypatch.setattr(asr, "available", lambda: True)

    def boom(video_id):
        raise asr.ASRUnavailable("the audio download produced no file")
    monkeypatch.setattr(asr, "transcribe", boom)

    with pytest.raises(TranscriptError) as err:
        ingestion.get_transcript(VID)
    assert "no captions" in str(err.value)
    assert not (transcript_dir / f"{VID}.json").exists()


def test_network_failures_are_retried_then_succeed(transcript_dir, monkeypatch):
    monkeypatch.setenv("RAG_TRANSCRIPT_RETRIES", "2")
    monkeypatch.setenv("RAG_TRANSCRIPT_RETRY_DELAY_S", "0")
    calls = []

    def flaky(video_id):
        calls.append(video_id)
        if len(calls) < 3:
            raise TranscriptError("Could not read this video's captions right now.", "network")
        return snippets("third time works")
    monkeypatch.setattr(ingestion, "_fetch_snippets", flaky)

    doc = ingestion.get_transcript(VID)[0]

    assert len(calls) == 3
    assert doc.page_content == "third time works"


def test_terminal_failures_are_not_retried(transcript_dir, monkeypatch):
    monkeypatch.setenv("RAG_TRANSCRIPT_RETRIES", "3")
    calls = []

    def blocked(video_id):
        calls.append(video_id)
        raise TranscriptError("YouTube is blocking transcript requests.", "blocked")
    monkeypatch.setattr(ingestion, "_fetch_snippets", blocked)

    with pytest.raises(TranscriptError):
        ingestion.get_transcript(VID)
    assert len(calls) == 1


def test_txt_fallback_never_overwrites_a_timestamped_cache(transcript_dir, monkeypatch):
    (transcript_dir / f"{VID}.txt").write_text("old text only, no timing", encoding="utf-8")
    payload = {"video_id": VID, "url": f"https://www.youtube.com/watch?v={VID}",
               "has_timestamps": True,
               "segments": [{"text": "cached with times", "start_s": 3.0, "duration_s": 2.0}]}
    (transcript_dir / f"{VID}.json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(ingestion, "_fetch_snippets", caption_error("blocked", "blocked"))

    with pytest.raises(TranscriptError):
        ingestion.get_transcript(VID, refresh=True)

    cached = json.loads((transcript_dir / f"{VID}.json").read_text(encoding="utf-8"))
    assert cached["segments"][0]["start_s"] == 3.0          # timestamps survived the failure


def test_txt_fallback_still_works_without_a_json_cache(transcript_dir, monkeypatch):
    (transcript_dir / f"{VID}.txt").write_text("old text only. second sentence.", encoding="utf-8")
    monkeypatch.setattr(ingestion, "_fetch_snippets", caption_error("blocked", "blocked"))

    doc = ingestion.get_transcript(VID)[0]

    assert doc.metadata["provider"] == "text"
    assert doc.metadata["has_timestamps"] is False
    assert "old text only" in doc.page_content
