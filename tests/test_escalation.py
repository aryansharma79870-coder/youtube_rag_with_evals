"""Escalating answers: video -> library -> related -> web -> not found, with tier-labelled sources."""
import re

import pytest

from escalation import EscalatingAnswerer, is_multi_video_question, supported
from library import LibraryService, NotInLibrary
from prompts import NOT_FOUND
from tests.conftest import VID_A, VID_B, VID_C, FnLLM


def keyword_llm(*keywords):
    """Cites every excerpt that contains one of ``keywords``; abstains when none does.

    That is exactly the behaviour escalation relies on: an honest model abstains when its context
    lacks the answer.
    """
    def respond(prompt):
        if "Rewrite the follow-up" in prompt:
            return prompt.split("Follow-up:")[-1].split("\n")[0].strip()
        body = prompt.split("Excerpts:")[-1].split("Question:")[0]
        hits = [n for n, text in re.findall(r"^\[(\d+)\](.*)$", body, flags=re.M)
                if any(k.lower() in text.lower() for k in keywords)]
        if not hits:
            return "I don't know based on the video."
        source = "web" if "web search results" in prompt else "videos"
        return f"Answer from {source} " + "".join(f"[{n}]" for n in hits) + "."
    return FnLLM(respond)


def web(results):
    calls = []

    def search(query, n):
        calls.append(query)
        return results
    search.calls = calls
    return search


WEB_HIT = [{"title": "Encyclopedia", "url": "https://example.org/casp", "snippet": "AlphaFold 2 won CASP14 in 2020."}]


@pytest.fixture
def corpus3(make_corpus):
    def build(llm):
        corpus = make_corpus(llm=llm)
        for vid in (VID_A, VID_B, VID_C):
            corpus.add_video(vid)
        return corpus
    return build


def test_answer_in_the_selected_video_stops_at_tier_one(corpus3):
    llm = keyword_llm("AlphaTensor")
    searcher = web(WEB_HIT)
    esc = EscalatingAnswerer(corpus3(llm), llm=llm, web_search=searcher)
    ans = esc.answer("What does AlphaTensor do?", [VID_A], [VID_A, VID_B, VID_C])
    assert ans.tier == "video" and ans.found
    assert [a.tier for a in ans.attempts] == ["video"]          # never escalated
    assert searcher.calls == []                                  # no web spend
    assert all(s["tier"] == "video" and s["video_id"] == VID_A for s in ans.sources)


def test_answer_in_another_library_video_escalates_once(corpus3):
    llm = keyword_llm("sourdough")
    esc = EscalatingAnswerer(corpus3(llm), llm=llm, web_search=web(WEB_HIT))
    ans = esc.answer("How long should sourdough ferment?", [VID_A], [VID_A, VID_B, VID_C])
    assert ans.tier == "library"
    assert [(a.tier, a.status) for a in ans.attempts] == [("video", "not_supported"), ("library", "answered")]
    cited = {ans.sources[n - 1]["video_id"] for n in ans.citations["markers"]}
    assert cited == {VID_B} and all(ans.sources[n - 1]["tier"] == "library" for n in ans.citations["markers"])


def test_falls_back_to_the_web_and_labels_web_sources(corpus3):
    llm = keyword_llm("CASP14")
    searcher = web(WEB_HIT)
    esc = EscalatingAnswerer(corpus3(llm), llm=llm, web_search=searcher)
    ans = esc.answer("In which year did AlphaFold 2 win CASP14?", [VID_A], [VID_A, VID_B, VID_C])
    assert ans.tier == "web" and searcher.calls
    assert ans.sources[0]["kind"] == "web" and ans.sources[0]["url"] == "https://example.org/casp"
    assert ans.citations["markers"] == [1] and not ans.citations["invalid_markers"]
    assert [a.tier for a in ans.attempts] == ["video", "library", "related", "web"]
    assert ans.attempts[2].status == "skipped"                  # no YouTube key in tests


def test_nothing_anywhere_is_an_honest_not_found(corpus3):
    llm = keyword_llm("zzz-never-present")
    esc = EscalatingAnswerer(corpus3(llm), llm=llm, web_search=web([]))
    ans = esc.answer("What did Emily eat for breakfast?", [VID_A], [VID_A, VID_B, VID_C])
    assert ans.tier == "none" and not ans.found and ans.answer == NOT_FOUND
    assert ans.sources == [] and ans.citations["abstained"]


def test_web_disabled_never_calls_the_web(corpus3):
    llm = keyword_llm("CASP14")
    esc = EscalatingAnswerer(corpus3(llm), llm=llm, web_search=None)
    ans = esc.answer("In which year did AlphaFold 2 win CASP14?", [VID_A], [VID_A, VID_B, VID_C])
    assert ans.tier == "none" and ans.attempts[-1].status == "skipped"


def test_comparison_questions_go_straight_to_the_library_and_cite_both(corpus3):
    llm = keyword_llm("AlphaTensor", "sourdough")
    esc = EscalatingAnswerer(corpus3(llm), llm=llm, web_search=web([]))
    ans = esc.answer("Compare what each video says about AlphaTensor and sourdough", [VID_A],
                     [VID_A, VID_B, VID_C])
    assert ans.attempts[0].tier == "video" and ans.attempts[0].status == "skipped"
    assert ans.tier == "both"
    cited = {ans.sources[n - 1]["video_id"] for n in ans.citations["markers"]}
    assert {VID_A, VID_B} <= cited


def test_related_videos_tier_uses_videos_outside_the_library(make_corpus):
    llm = keyword_llm("kubernetes")
    corpus = make_corpus(llm=llm)
    corpus.add_video(VID_A)
    found = []

    def related(query, n, exclude):
        found.append(exclude)
        return [VID_C]
    esc = EscalatingAnswerer(corpus, llm=llm, web_search=web(WEB_HIT), related_search=related)
    ans = esc.answer("How does kubernetes keep replicas running?", [VID_A], [VID_A])
    assert ans.tier == "related" and found == [{VID_A}]          # the library is excluded from search
    assert all(ans.sources[n - 1]["tier"] == "related" for n in ans.citations["markers"])


def test_unsupported_answers_never_stop_the_escalation():
    assert not supported("I don't know based on the video.", {"markers": [], "abstained": True})
    assert not supported("Claim without citation.", {"markers": [], "invalid_markers": []})
    assert not supported("Claim [9].", {"markers": [9], "invalid_markers": [9]})
    assert supported("Claim [1].", {"markers": [1], "invalid_markers": []})


def test_multi_video_question_detection():
    assert is_multi_video_question("Do both interviews agree about AI?")
    assert is_multi_video_question("Which of my videos talks about listening?")
    assert not is_multi_video_question("What does AlphaTensor do?")


# ------------------------------------------------------------------ through the library (isolation)
def test_escalation_through_the_library_respects_user_isolation(db, make_corpus, two_users):
    alice, bob = two_users
    llm = keyword_llm("sourdough")
    lib = LibraryService(db, make_corpus(llm=llm), llm=llm)
    lib.add_video(alice, VID_B)                        # alice owns the sourdough video
    lib.add_video(bob, VID_A)
    searcher = web([])
    esc = EscalatingAnswerer(lib.corpus, llm=llm, web_search=searcher)
    conv, ans = lib.ask_escalating(bob, "How long should sourdough ferment?", answerer=esc)
    assert ans.tier == "none"                          # alice's video is never consulted for bob
    assert all(s.get("video_id") != VID_B for s in ans.sources)
    with pytest.raises(NotInLibrary):
        lib.ask_escalating(bob, "q", requested_ids=[VID_B], answerer=esc)
    conv2, ans2 = lib.ask_escalating(alice, "How long should sourdough ferment?", answerer=esc)
    saved = lib.get_conversation(alice, conv2)["messages"][-1]
    assert saved["sources"][0]["tier"] == "video" and lib.get_conversation(bob, conv2) is None
