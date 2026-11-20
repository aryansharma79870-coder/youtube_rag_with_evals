"""H2/H3: Study Guide + Quiz use the whole transcript and never cache failures; all agent tools."""
import sys
import types
import urllib.request

import pytest

import agent_tools as tools
from agent_tools import (ToolError, generate_quiz, generate_study_guide_tool, parse_quiz,
                         quiz_from_json, quiz_to_json, render_quiz, split_transcript)
from errors import UserFacingError
from library import LibraryService, NotInLibrary
from tests.conftest import TOPICS, VID_A, VID_B, FnLLM, write_transcript

URL_A = f"https://www.youtube.com/watch?v={VID_A}"
MARKER = "ZEBRA_TAIL_MARKER"

GOOD_QUIZ = """Q1: What does AlphaTensor improve?
A) Matrix multiplication
B) Weather forecasts
C) Image captions
D) Chess openings
Correct: A
Explanation: It finds faster algorithms [00:06].
"""


@pytest.fixture
def long_video(transcripts):
    write_transcript(transcripts, VID_A, TOPICS[VID_A], repeat=250, tail_marker=MARKER)


# ------------------------------------------------------------------ H3: whole transcript
def test_split_transcript_covers_every_line_within_the_section_cap():
    lines = [f"[00:{i:02d}] " + "x" * 90 for i in range(400)]
    sections = split_transcript(lines)
    assert 1 < len(sections) <= 8
    assert "\n".join(sections).splitlines() == lines          # nothing dropped, order kept


def test_study_guide_sees_the_end_of_a_long_video(long_video, make_corpus):
    corpus = make_corpus()
    corpus.add_video(VID_A)
    assert len(corpus._rag(VID_A).doc.page_content) > 40_000   # far beyond the old 8,000-char cap
    llm = FnLLM(lambda p: "notes: " + (MARKER if MARKER in p else "x"))
    guide = generate_study_guide_tool(corpus, VID_A, llm=llm, video_ids=[VID_A])
    assert any(MARKER in p for p in llm.prompts), "tail of the transcript never reached the model"
    assert "Study Guide" in llm.prompts[-1] and MARKER in llm.prompts[-1]   # reduce step saw its notes
    assert guide.startswith("notes:")
    assert len(llm.prompts) <= 9                                 # 8 map calls + 1 reduce, bounded


def test_short_video_uses_a_single_call(transcripts, make_corpus):
    corpus = make_corpus()
    corpus.add_video(VID_B)
    llm = FnLLM(lambda p: "guide")
    generate_study_guide_tool(corpus, VID_B, llm=llm)
    assert len(llm.prompts) == 1


def test_quiz_samples_the_whole_video_not_just_the_start(long_video, make_corpus):
    corpus = make_corpus()
    corpus.add_video(VID_A)
    llm = FnLLM(lambda p: GOOD_QUIZ)
    qs = generate_quiz(corpus, VID_A, n_questions=3, llm=llm, video_ids=[VID_A])
    assert len(qs) == 3
    assert any(MARKER in p for p in llm.prompts), "last section was never used for a question"


# ------------------------------------------------------------------ H2: failures are not content
def test_failed_study_guide_is_not_cached(library, long_video):
    library.add_video(_uid(library), URL_A)
    uid = _uid(library)

    boom = FnLLM(lambda p: (_ for _ in ()).throw(RuntimeError("model exploded: secret-detail")))
    library._llm = boom
    with pytest.raises(UserFacingError) as err:
        library.study_guide(uid, VID_A)
    assert "secret-detail" not in str(err.value)
    assert library.db.get_study_guide(uid, VID_A) is None

    library._llm = FnLLM(lambda p: "   ")                       # empty answer is a failure too
    with pytest.raises(ToolError):
        library.study_guide(uid, VID_A)
    assert library.db.get_study_guide(uid, VID_A) is None

    library._llm = FnLLM(lambda p: "# Real guide")
    text, cached = library.study_guide(uid, VID_A)
    assert (text, cached) == ("# Real guide", False)
    assert library.study_guide(uid, VID_A) == ("# Real guide", True)
    assert library.study_guide(uid, VID_A, refresh=True)[1] is False


def _uid(library):
    row = library.db._fetch("SELECT id FROM users ORDER BY created_at LIMIT 1", one=True)
    if row is None:
        return library.db.create_user("u@example.com", "u", "password-123")["id"]
    return row["id"]


def test_quiz_returns_only_valid_mcqs_and_never_error_text(transcripts, make_corpus):
    corpus = make_corpus()
    corpus.add_video(VID_B)
    garbage = FnLLM(lambda p: "Sorry, I cannot help with that.")
    with pytest.raises(ToolError):
        generate_quiz(corpus, VID_B, n_questions=2, llm=garbage)
    assert len(garbage.prompts) == 2                              # one stricter retry, then fail

    calls = iter(["garbage", GOOD_QUIZ])
    retry = FnLLM(lambda p: next(calls))
    qs = generate_quiz(corpus, VID_B, n_questions=1, llm=retry)
    assert qs and qs[0].correct == "A" and qs[0].valid()


def test_parse_quiz_rejects_malformed_questions_and_round_trips():
    broken = GOOD_QUIZ.replace("Correct: A", "Correct: Z") + "\nQ2: no options here\nCorrect: A\n"
    assert parse_quiz(broken) == []
    qs = parse_quiz(GOOD_QUIZ + "\n" + GOOD_QUIZ.replace("Q1", "Q2"))
    assert len(qs) == 2 and sorted(qs[0].options) == ["A", "B", "C", "D"]
    assert qs[0].explanation.startswith("It finds faster")
    assert quiz_from_json(quiz_to_json(qs)) == qs
    assert quiz_from_json("not json") == []
    assert "Answer: A" in render_quiz(qs) and "Answer" not in render_quiz(qs, reveal=False)


def test_saved_quiz_round_trips_through_the_database(library):
    uid = _uid(library)
    library.add_video(uid, URL_A)
    library._llm = FnLLM(lambda p: GOOD_QUIZ)
    qs = library.quiz(uid, VID_A, n=1)
    qid = library.save_quiz(uid, VID_A, "", qs)
    stored = library.db.get_quiz(qid, uid)
    assert quiz_from_json(stored["questions"]) == qs and stored["total"] == 1
    with pytest.raises(UserFacingError):
        library.save_quiz(uid, VID_A, "", [])


# ------------------------------------------------------------------ agent tools
class CorpusStub:
    def __init__(self, hits=None, window="spoken words", fail=None):
        self.hits, self.window, self.fail = hits or [], window, fail
        self.last = None

    def search(self, query, k=6, video_ids=None):
        self.last = (query, k, video_ids)
        if self.fail:
            raise RuntimeError(self.fail)
        return self.hits

    def get_window(self, video_id, start_s, end_s):
        if self.fail:
            raise KeyError(video_id)
        return self.window


def hit(vid, title, text, start):
    from corpus import CorpusHit
    from langchain_core.documents import Document
    return CorpusHit(vid, title, Document(page_content=text, metadata={"start_s": start}), 1.0, 1)


def test_search_tool_formats_attributable_results_and_requires_scope():
    corpus = CorpusStub([hit(VID_A, "Alpha", "alphatensor text", 75)])
    out = tools.search_corpus_tool(corpus, "alphatensor", k=3, video_ids=[VID_A])
    assert f"[Video: Alpha - 01:15 | {VID_A}]" in out and corpus.last == ("alphatensor", 3, [VID_A])
    with pytest.raises(ToolError):
        tools.search_corpus_tool(corpus, "q", video_ids=None)
    with pytest.raises(ToolError):
        tools.search_corpus_tool(CorpusStub(fail="index offline"), "q", video_ids=[VID_A])
    assert "No results" in tools.search_corpus_tool(CorpusStub(), "q", video_ids=[])


def test_window_tool_checks_scope_and_reports_errors():
    assert "spoken words" in tools.get_transcript_window_tool(CorpusStub(), VID_A, 0, 60, video_ids=[VID_A])
    with pytest.raises(ToolError):
        tools.get_transcript_window_tool(CorpusStub(), VID_B, 0, 60, video_ids=[VID_A])
    with pytest.raises(ToolError):
        tools.get_transcript_window_tool(CorpusStub(window="  "), VID_A, 0, 60)
    with pytest.raises(ToolError):
        tools.get_transcript_window_tool(CorpusStub(fail="x"), VID_A, 0, 60)


def test_web_search_tool_uses_whichever_ddgs_package_exists(monkeypatch):
    class FakeDDGS:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def text(self, q, max_results=3):
            return [{"title": "T", "body": "snippet", "href": "https://example.org/x"}]
    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=FakeDDGS))
    out = tools.web_search_tool("rag", 2)
    assert "[Web: https://example.org/x]" in out

    class Failing(FakeDDGS):
        def text(self, q, max_results=3):
            raise ConnectionError("blocked")
    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=Failing))
    with pytest.raises(ToolError):
        tools.web_search_tool("rag")
    with pytest.raises(ToolError):
        tools.web_search_tool("  ")


def test_arxiv_tool_parses_atom_and_reports_network_failure(monkeypatch):
    atom = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/1</id>
    <title> RAG  Survey </title><summary>About retrieval.</summary>
    <author><name>A. Author</name></author>
    <link rel="alternate" href="http://arxiv.org/abs/1"/></entry></feed>"""

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return atom
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=0: Resp())
    out = tools.arxiv_search_tool("rag")
    assert "[ArXiv: RAG Survey]" in out and "A. Author" in out

    def down(url, timeout=0):
        raise OSError("offline")
    monkeypatch.setattr(urllib.request, "urlopen", down)
    with pytest.raises(ToolError):
        tools.arxiv_search_tool("rag")


def test_compare_tool_needs_two_distinct_videos_with_evidence_in_both():
    corpus = CorpusStub([hit(VID_A, "Alpha", "evidence", 5)])
    llm = FnLLM(lambda p: "**Agreements** both [A 00:05] [B 00:05]")
    out = tools.compare_videos_tool(corpus, "topic", VID_A, VID_B, llm=llm, scope=[VID_A, VID_B])
    assert "Agreements" in out and "[A 00:05]" in llm.prompts[0]
    with pytest.raises(ToolError):
        tools.compare_videos_tool(corpus, "topic", VID_A, VID_A, llm=llm)
    with pytest.raises(ToolError):
        tools.compare_videos_tool(corpus, "topic", VID_A, VID_B, llm=llm, scope=[VID_A])
    with pytest.raises(ToolError):
        tools.compare_videos_tool(CorpusStub([]), "topic", VID_A, VID_B, llm=llm)


def test_compare_through_the_library_cites_both_videos(library):
    uid = _uid(library)
    library.add_video(uid, URL_A)
    library.add_video(uid, f"https://youtu.be/{VID_B}")
    library._llm = FnLLM(lambda p: "**Agreements** none found")
    out = library.compare(uid, "matrix multiplication sourdough", VID_A, VID_B)
    prompt = library._llm.prompts[0]
    assert "[A " in prompt and "[B " in prompt and "Agreements" in out
    with pytest.raises(NotInLibrary):
        library.compare(uid, "t", VID_A, "ZZZZZZZZZZZ")


def test_web_search_retries_once_after_a_throttling_error(monkeypatch):
    attempts = []

    class Flaky:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def text(self, q, max_results=3):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("Ratelimit")
            return [{"title": "T", "body": "snippet", "href": "https://example.org"}]
    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=Flaky))
    out = tools.web_search_results("q", 2, retry_delay_s=0)
    assert len(attempts) == 2 and out[0]["url"] == "https://example.org"

    class Down(Flaky):
        def text(self, q, max_results=3):
            attempts.append(1)
            raise RuntimeError("Ratelimit")
    attempts.clear()
    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=Down))
    with pytest.raises(ToolError):
        tools.web_search_results("q", 2, retry_delay_s=0)
    assert len(attempts) == 2                      # bounded: exactly one retry
