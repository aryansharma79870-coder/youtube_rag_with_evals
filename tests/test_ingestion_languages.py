"""M11: transcript language fallback and safe, specific errors (fake transcript API, no network)."""
from types import SimpleNamespace

import pytest
import youtube_transcript_api as yta

import ingestion
from errors import UserFacingError
from ingestion import TranscriptError


def snip(text, start):
    return SimpleNamespace(text=text, start=start, duration=2.0)


class Track:
    def __init__(self, code, generated, translatable=True):
        self.language_code, self.is_generated, self.is_translatable = code, generated, translatable
        self.translated_to = None

    def translate(self, code):
        t = Track(code, self.is_generated, False)
        t.translated_to = code
        return t

    def fetch(self):
        return [snip(f"text in {self.language_code}", 0.0)]


class FakeApi:
    def __init__(self, fetch_exc=None, tracks=(), list_exc=None):
        self.fetch_exc, self.tracks, self.list_exc = fetch_exc, list(tracks), list_exc
        self.languages = None

    def fetch(self, video_id, languages=("en",)):
        self.languages = list(languages)
        if self.fetch_exc:
            raise self.fetch_exc
        return [snip("english text", 0.0)]

    def list(self, video_id):
        if self.list_exc:
            raise self.list_exc
        return self.tracks


def use(monkeypatch, api):
    monkeypatch.setattr(ingestion, "_api", lambda: api)
    return api


def no_transcript():
    return yta.NoTranscriptFound("vid", ["en"], None)


def test_english_is_requested_first(monkeypatch):
    api = use(monkeypatch, FakeApi())
    assert ingestion._fetch_snippets("AAAAAAAAAAA")[0]["text"] == "english text"
    assert api.languages[0] == "en"


def test_language_preference_is_configurable(monkeypatch):
    monkeypatch.setenv("RAG_TRANSCRIPT_LANGS", "hi, en")
    api = use(monkeypatch, FakeApi())
    ingestion._fetch_snippets("AAAAAAAAAAA")
    assert api.languages == ["hi", "en"]


def test_falls_back_to_a_manual_track_and_translates_it(monkeypatch):
    use(monkeypatch, FakeApi(fetch_exc=no_transcript(),
                             tracks=[Track("hi", generated=True), Track("es", generated=False)]))
    out = ingestion._fetch_snippets("AAAAAAAAAAA")
    assert out[0]["text"] == "text in en"           # manual 'es' track preferred, then translated


def test_untranslatable_track_is_used_in_its_own_language(monkeypatch):
    use(monkeypatch, FakeApi(fetch_exc=no_transcript(), tracks=[Track("fr", True, translatable=False)]))
    assert ingestion._fetch_snippets("AAAAAAAAAAA")[0]["text"] == "text in fr"


@pytest.mark.parametrize("exc,category", [
    (yta.TranscriptsDisabled("QQQQQQQQQQQ"), "disabled"),
    (yta.VideoUnavailable("QQQQQQQQQQQ"), "unavailable"),
    (yta.RequestBlocked("QQQQQQQQQQQ"), "blocked"),
    (yta.IpBlocked("QQQQQQQQQQQ"), "blocked"),
])
def test_failures_have_a_category_and_a_safe_message(monkeypatch, exc, category):
    use(monkeypatch, FakeApi(fetch_exc=exc))
    with pytest.raises(TranscriptError) as err:
        ingestion._fetch_snippets("AAAAAAAAAAA")
    assert err.value.category == category
    assert isinstance(err.value, UserFacingError)
    # the library's raw error text (which names the video id and URLs) is not leaked
    assert "Traceback" not in str(err.value) and "QQQQQQQQQQQ" not in str(err.value)


def test_no_tracks_at_all_is_not_found(monkeypatch):
    use(monkeypatch, FakeApi(fetch_exc=no_transcript(), tracks=[]))
    with pytest.raises(TranscriptError) as err:
        ingestion._fetch_snippets("AAAAAAAAAAA")
    assert err.value.category == "not_found"


def test_get_transcript_surfaces_the_specific_reason(monkeypatch, tmp_path):
    monkeypatch.setattr(ingestion, "TRANSCRIPT_DIR", tmp_path)
    use(monkeypatch, FakeApi(fetch_exc=yta.TranscriptsDisabled("vid")))
    with pytest.raises(TranscriptError) as err:
        ingestion.get_transcript("AAAAAAAAAAA")
    assert "Captions are turned off" in str(err.value)


def test_library_add_shows_the_specific_reason(monkeypatch, db, make_corpus, two_users):
    from library import LibraryService
    alice, _ = two_users

    def disabled(video_id):
        raise TranscriptError("Captions are turned off for this video.", "disabled")
    monkeypatch.setattr(ingestion, "_fetch_snippets", disabled)
    lib = LibraryService(db, make_corpus())
    with pytest.raises(UserFacingError) as err:
        lib.add_video(alice, "https://youtu.be/ZZZZZZZZZZZ")
    assert "Captions are turned off" in str(err.value)
