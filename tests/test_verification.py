"""Claim-level verification: splitting, model verdicts, honest fallbacks, and the badge."""
from langchain_core.documents import Document

from tests.conftest import FnLLM
from verification import (Verification, badge, lexical_status, split_claims, verify_answer)

SOURCES = [
    {"n": 1, "excerpt": "AlphaTensor discovers faster algorithms for matrix multiplication."},
    {"n": 2, "excerpt": "AlphaFold predicted the structures of two hundred million proteins."},
]
ANSWER = ("AlphaTensor finds faster matrix multiplication algorithms [1]. "
          "AlphaFold predicted two hundred million protein structures [2]. "
          "It was released in 1995 by IBM [2]. "
          "This is widely considered important.")


def test_split_claims_keeps_markers_and_drops_fragments():
    claims = split_claims(ANSWER + " Yes.")
    assert [c.markers for c in claims] == [[1], [2], [2], []]
    assert claims[0].text.startswith("AlphaTensor finds faster matrix multiplication algorithms")
    assert claims[3].text == "This is widely considered important."
    assert all("[" not in c.text for c in claims)


def test_model_verdicts_are_applied_per_claim():
    seen = []

    def respond(prompt):
        seen.append(prompt)
        return "C1: supported | stated\nC2: supported | stated\nC3: unsupported | excerpt says nothing about 1995"
    v = verify_answer(ANSWER, SOURCES, llm=FnLLM(respond))
    assert v.method == "llm"
    assert [c.status for c in v.claims] == ["supported", "supported", "unsupported", "uncited"]
    assert v.support_rate == 0.5
    # each claim is checked only against ITS cited excerpt
    prompt = seen[0]
    c3 = prompt.split("C3:")[1]
    assert "two hundred million proteins" in c3 and "matrix multiplication." not in c3.split("C4")[0]
    assert "C4:" not in prompt                         # uncited claim costs no model call


def test_badge_lists_problem_claims():
    v = verify_answer(ANSWER, SOURCES, llm=FnLLM(
        lambda p: "C1: supported | x\nC2: partial | x\nC3: unsupported | x"))
    text = badge(v)
    assert text.startswith("⚠️") and "1/4 claims fully supported" in text and "1 partly" in text
    assert "not supported by its source" in text and "1995" in text
    assert "no citation" in text and "widely considered important" in text


def test_fully_supported_answer_gets_a_green_badge():
    v = verify_answer("AlphaTensor finds faster matrix multiplication algorithms [1].", SOURCES,
                      llm=FnLLM(lambda p: "C1: supported | stated"))
    assert badge(v) == "✅ **1/1 claims supported** by the cited excerpts"


def test_unparseable_or_failing_model_falls_back_to_a_labelled_lexical_check():
    garbage = verify_answer(ANSWER, SOURCES, llm=FnLLM(lambda p: "I think they are fine."))
    assert garbage.method == "lexical"

    def boom(prompt):
        raise RuntimeError("model down")
    down = verify_answer(ANSWER, SOURCES, llm=FnLLM(boom))
    assert down.method == "lexical"
    assert [c.status for c in down.claims][:3] == ["supported", "supported", "unsupported"]
    assert "word-overlap" in badge(down)


def test_abstentions_and_empty_answers_are_not_scored():
    assert verify_answer("I don't know based on the video.", SOURCES).skipped == "abstention"
    assert verify_answer("I couldn't find this in your videos or on the web.", SOURCES).skipped == "abstention"
    assert verify_answer("Yes.", SOURCES).skipped == "no claims"
    assert badge(Verification(method="none")) == ""


def test_markers_pointing_nowhere_count_as_uncited():
    v = verify_answer("AlphaTensor finds faster algorithms for multiplication [7].", SOURCES,
                      llm=FnLLM(lambda p: "should not be called"))
    assert v.claims[0].status == "uncited" and v.skipped == "no cited claims"


def test_documents_work_as_sources_too():
    docs = [Document(page_content="AlphaTensor discovers faster algorithms for matrix multiplication.")]
    v = verify_answer("AlphaTensor discovers faster multiplication algorithms [1].", docs, llm=None)
    assert v.method == "lexical" and v.claims[0].status == "supported"


def test_lexical_thresholds():
    ex = ["AlphaFold predicted the structures of two hundred million proteins."]
    assert lexical_status("AlphaFold predicted two hundred million protein structures", ex) == "supported"
    assert lexical_status("Rome was founded by twin brothers", ex) == "unsupported"


# ------------------------------------------------------------------ wired into the dashboard
def test_dashboard_chat_shows_the_badge_when_enabled(library):
    from auth import AuthManager
    from dashboard import DashboardApp
    from tests.conftest import VID_A
    app = DashboardApp(db=library.db, corpus=library.corpus, library=library, auth=AuthManager(),
                       warm_on_login=False)
    token = app.register("v@example.com", "v", "correct-horse-1", "correct-horse-1")[0]
    app.add_video(f"https://youtu.be/{VID_A}", token)

    def respond(prompt):
        if "You check whether claims" in prompt:
            return "C1: supported | stated"
        return "AlphaTensor discovers faster matrix multiplication algorithms [1]."
    app.library._llm = app.library.corpus._llm = FnLLM(respond)
    off = app.send_chat("what is alphatensor?", [], None, token, None, {}, False, False)[0][-1]["content"]
    on = app.send_chat("what is alphatensor?", [], None, token, None, {}, False, True)[0][-1]["content"]
    assert "claims supported" not in off
    assert "1/1 claims supported" in on
