"""Offline tests for the product layer (session cache, limits, rendering, app wiring)."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from service import (
    AppConfig,
    DemoQuestionLimit,
    InvalidVideoURL,
    QuestionLimit,
    SessionCache,
    SessionNotFound,
    TranscriptTooLong,
    UserFacingError,
    conversation_history,
    format_clock,
    friendly_error,
    missing_api_key,
    render_answer,
    render_sources,
    timestamp_url,
    transcript_duration_s,
)

URL = "https://www.youtube.com/watch?v=C0gErQtnNFE"
VIDEO_ID = "C0gErQtnNFE"


def transcript_doc(chars: int = 200, duration_s: int = 600) -> Document:
    return Document(
        "x" * chars,
        metadata={"segments": [{"start_s": 0, "end_s": duration_s}]},
    )


def source_doc(text: str, start_s: float) -> Document:
    return Document(text, metadata={"start_s": start_s, "end_s": start_s + 30})


def result(answer: str, docs=None, markers=None, abstained: bool = False):
    return SimpleNamespace(
        question="q",
        answer=answer,
        docs=list(docs or []),
        latency_s=1.5,
        retrieve_s=0.4,
        input_tokens=100,
        output_tokens=20,
        cost_usd=0.000123,
        config="test",
        citations={
            "ok": True,
            "markers": list(markers or []),
            "invalid_markers": [],
            "abstained": abstained,
        },
        retrieval_degraded=False,
    )


class FakeRAG:
    def __init__(self, response=None):
        self.response = response or result("An answer [1]", [source_doc("evidence", 5)], [1])
        self.calls = []

    def ask(self, question, history=None):
        self.calls.append((question, history))
        return self.response


class CountingFactory:
    def __init__(self):
        self.urls = []
        self.rags = []

    def __call__(self, url):
        self.urls.append(url)
        rag = FakeRAG()
        self.rags.append(rag)
        return rag


def make_cache(**overrides):
    factory = CountingFactory()
    config = AppConfig(**overrides)
    cache = SessionCache(
        config=config,
        factory=factory,
        transcript_loader=lambda url: [transcript_doc()],
    )
    return cache, factory


# ---------------------------------------------------------------- URL / cache

def test_invalid_url_is_rejected_before_any_work():
    loaded, built = [], []
    cache = SessionCache(
        config=AppConfig(),
        factory=lambda url: built.append(url) or FakeRAG(),
        transcript_loader=lambda url: loaded.append(url) or [transcript_doc()],
    )
    with pytest.raises(InvalidVideoURL):
        cache.get("this is not a youtube link")
    assert loaded == [] and built == []


def test_cache_reuses_one_index_for_url_variants():
    cache, factory = make_cache()
    first = cache.get("https://youtu.be/C0gErQtnNFE?t=42")
    second = cache.get(VIDEO_ID)
    assert first is second
    assert first.transcript_chars == 200
    assert first.duration_s == 600
    assert factory.urls == [URL]
    assert len(cache) == 1


def test_transcript_limit_is_checked_before_indexing():
    factory = CountingFactory()
    cache = SessionCache(
        config=AppConfig(max_transcript_chars=50),
        factory=factory,
        transcript_loader=lambda url: [transcript_doc(chars=51)],
    )
    with pytest.raises(TranscriptTooLong):
        cache.get(URL)
    assert factory.urls == []


def test_lru_evicts_the_least_recently_used_video():
    cache, _ = make_cache(max_sessions=2)
    a = "aaaaaaaaaaa"
    b = "bbbbbbbbbbb"
    c = "ccccccccccc"
    cache.get(a)
    cache.get(b)
    cache.get(a)              # a is now the most recently used
    cache.get(c)
    assert cache.active_ids() == [a, c]
    with pytest.raises(SessionNotFound):
        cache.get_by_id(b)


def test_concurrent_requests_for_one_video_build_it_once():
    import time

    calls = []
    lock = __import__("threading").Lock()

    def slow_factory(url):
        with lock:
            calls.append(url)
        time.sleep(0.05)
        return FakeRAG()

    cache = SessionCache(
        config=AppConfig(),
        factory=slow_factory,
        transcript_loader=lambda url: [transcript_doc()],
    )
    with ThreadPoolExecutor(max_workers=5) as pool:
        sessions = list(pool.map(cache.get, [URL] * 5))
    assert len(calls) == 1
    assert all(s is sessions[0] for s in sessions)


# ---------------------------------------------------------------- ask / limits

def test_ask_passes_question_and_history_to_the_pipeline():
    cache, factory = make_cache()
    session = cache.get(URL)
    returned_session, response = cache.ask(VIDEO_ID, "What is AlphaFold?", ["User: hi"])
    assert returned_session is session
    assert response.answer
    assert factory.rags[0].calls == [("What is AlphaFold?", ["User: hi"])]
    assert session.questions_used == 1
    assert cache.total_questions == 1


def test_per_session_question_cap_is_per_browser():
    cache, factory = make_cache(max_questions_per_session=1)
    cache.get(URL)
    cache.ask(VIDEO_ID, "first", client_id="alice")
    cache.ask(VIDEO_ID, "first", client_id="bob")      # a different visitor has their own cap
    with pytest.raises(QuestionLimit):
        cache.ask(VIDEO_ID, "second", client_id="alice")
    assert len(factory.rags[0].calls) == 2
    assert cache.total_questions == 2


def test_process_wide_question_budget():
    cache, _ = make_cache(max_questions_total=1)
    cache.get(URL)
    cache.ask(VIDEO_ID, "first")
    with pytest.raises(DemoQuestionLimit):
        cache.ask(VIDEO_ID, "second")


def test_blank_question_is_rejected_without_spending_budget():
    cache, factory = make_cache()
    cache.get(URL)
    with pytest.raises(UserFacingError, match="Type a question"):
        cache.ask(VIDEO_ID, "   ")
    assert cache.total_questions == 0


def test_unknown_session_is_friendly():
    cache, _ = make_cache()
    with pytest.raises(SessionNotFound, match="expired"):
        cache.ask(VIDEO_ID, "hello")


# ---------------------------------------------------------------- history / links

def test_conversation_history_is_plain_text_and_limited():
    messages = [
        {"role": "user", "content": "Who founded it?"},
        {
            "role": "assistant",
            "content": "Demis Hassabis [1](https://youtu.be/C0gErQtnNFE?t=3).\n\n"
                       "**Sources**\n1. [00:03](https://youtu.be/C0gErQtnNFE?t=3) — excerpt",
        },
        {"role": "user", "content": "And who funds it?"},
    ]
    assert conversation_history(messages) == [
        "User: Who founded it?",
        "Assistant: Demis Hassabis [1].",
        "User: And who funds it?",
    ]
    assert conversation_history(messages, max_messages=1) == ["User: And who funds it?"]


def test_timestamp_helpers():
    assert format_clock(83) == "01:23"
    assert format_clock(3730) == "1:02:10"
    assert format_clock(None) == ""
    assert timestamp_url(VIDEO_ID, 83) == f"https://youtu.be/{VIDEO_ID}?t=83"
    assert timestamp_url(VIDEO_ID, None) == f"https://youtu.be/{VIDEO_ID}"


def test_transcript_duration_uses_last_segment():
    doc = Document("text", metadata={"segments": [{"end_s": 10}, {"end_s": "42.5"}, {}]})
    assert transcript_duration_s(doc) == 42.5


def test_render_answer_turns_citations_into_timestamp_links():
    docs = [source_doc("AlphaFold predicts protein structures.", 83),
            source_doc("It was created by DeepMind.", 200)]
    rendered = render_answer(result("AlphaFold predicts structures [1]. DeepMind made it [2].", docs, [1, 2]), VIDEO_ID)
    assert "[\\[1\\]](https://youtu.be/" + VIDEO_ID + "?t=83)" in rendered
    assert "[\\[2\\]](https://youtu.be/" + VIDEO_ID + "?t=200)" in rendered
    assert "**Sources**" in rendered
    assert f"[01:23](https://youtu.be/{VIDEO_ID}?t=83)" in rendered
    assert "AlphaFold predicts protein structures." in rendered


def test_render_sources_omits_the_source_block_on_abstention():
    docs = [source_doc("unrelated", 10)]
    rendered = render_answer(result("I don't know based on the video.", docs, [], abstained=True), VIDEO_ID)
    assert "Sources" not in rendered
    assert "I don't know" in rendered


def test_metrics_footer_is_optional():
    docs = [source_doc("evidence", 5)]
    hidden = render_answer(result("answer [1]", docs, [1]), VIDEO_ID)
    shown = render_answer(result("answer [1]", docs, [1]), VIDEO_ID, show_metrics=True)
    assert "tokens" not in hidden
    assert "1.5s" in shown and "100 in / 20 out tokens" in shown and "$0.000123" in shown


def test_invalid_citation_marker_is_left_alone():
    docs = [source_doc("evidence", 5)]
    rendered = render_answer(result("bad [9]", docs, []), VIDEO_ID)
    assert "[9]" in rendered
    assert f"[9](https://youtu.be/{VIDEO_ID}?t=5)" not in rendered


# ---------------------------------------------------------------- errors / app

def test_friendly_errors_hide_internals_but_keep_quota_context():
    assert "quota" in friendly_error(RuntimeError("429 RESOURCE_EXHAUSTED")).lower()
    assert "request took too long" in friendly_error(TimeoutError("timed out")).lower()
    assert friendly_error(InvalidVideoURL("paste a link")) == "paste a link"


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert missing_api_key()
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    assert not missing_api_key()


def test_gradio_app_builds_without_network(monkeypatch):
    pytest.importorskip("gradio")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    import app

    cache = SessionCache(
        config=AppConfig(),
        factory=CountingFactory(),
        transcript_loader=lambda url: [transcript_doc()],
    )
    demo = app.build_demo(cache)
    assert demo is not None
    assert len(demo.blocks) > 0


def test_gradio_handlers_load_ask_and_clear(monkeypatch):
    pytest.importorskip("gradio")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    import app

    cache = SessionCache(
        config=AppConfig(),
        factory=CountingFactory(),
        transcript_loader=lambda url: [transcript_doc()],
    )
    demo = app.build_demo(cache)
    handlers = {}
    for function in demo.fns.values():
        handlers.setdefault(function.name, function.fn)

    url, status, chat, question, _, _, video_id, client_id = handlers["load_video"](URL, "")
    assert url == URL and video_id == VIDEO_ID and client_id
    assert "Ready" in status and chat == []
    assert question["interactive"] is True      # C1: the box must be enabled by a gr.update

    chat, question, status = handlers["ask_video"](
        "What is this about?", [], video_id, client_id
    )
    assert question == ""
    assert [m["role"] for m in chat] == ["user", "assistant"]
    assert "**Sources**" in chat[-1]["content"]
    assert f"https://youtu.be/{VIDEO_ID}?t=5" in chat[-1]["content"]
    assert "29 questions left" in status

    url, status, chat, _, _, _, video_id, same_client = handlers["new_video"](video_id, client_id)
    assert url == "" and chat == [] and video_id == ""
    assert same_client == client_id
    assert len(cache) == 1          # the shared index is not dropped for other visitors


def test_questions_about_one_video_run_concurrently_but_stay_counted():
    """M3: the per-video lock must not be held across the (slow) LLM call."""
    import threading
    started, release = threading.Event(), threading.Event()
    inside = []

    class SlowRAG(FakeRAG):
        def ask(self, question, history=None):
            inside.append(question)
            if len(inside) == 2:
                started.set()
            release.wait(5)
            return super().ask(question, history)

    cache = SessionCache(config=AppConfig(), factory=lambda url: SlowRAG(),
                         transcript_loader=lambda url: [transcript_doc()])
    cache.get(URL)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(cache.ask, VIDEO_ID, f"q{i}", client_id=f"c{i}") for i in range(2)]
        assert started.wait(5), "second question was serialized behind the first"
        release.set()
        [f.result() for f in futures]
    assert cache.total_questions == 2
    assert cache.get_by_id(VIDEO_ID).questions_used == 2


def test_browser_client_id_is_persisted_across_refresh(monkeypatch):
    pytest.importorskip("gradio")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    import gradio as gr
    import app
    demo = app.build_demo(SessionCache(config=AppConfig(), factory=lambda u: FakeRAG(),
                                       transcript_loader=lambda u: [transcript_doc()]))
    assert any(isinstance(b, gr.BrowserState) for b in demo.blocks.values())
