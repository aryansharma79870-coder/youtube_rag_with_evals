"""C4 (restart), C5 (user isolation), H1 (history + sources), H5 (citation provenance)."""
import pytest

from corpus import VideoCorpus
from errors import UserFacingError
from library import EmptyLibrary, LibraryService, NotInLibrary
from tests.conftest import VID_A, VID_B, VID_C, FnLLM, make_rag, meta_fetcher

URL_A = f"https://www.youtube.com/watch?v={VID_A}"
URL_B = f"https://www.youtube.com/watch?v={VID_B}"


# ------------------------------------------------------------------ C4: restart
def test_library_survives_a_restart(db, make_corpus, two_users):
    alice, _ = two_users
    first = LibraryService(db, make_corpus(), llm=FnLLM())
    first.add_video(alice, URL_A)
    first.add_video(alice, URL_B)

    # "Restart": brand-new empty corpus, same SQLite file.
    llm = FnLLM(lambda p: "Alpha tensor is about matrix multiplication [1].")
    restarted = LibraryService(db, make_corpus(llm=llm), llm=llm)
    assert restarted.corpus.loaded_ids() == []
    turn = restarted.ask(alice, "What does AlphaTensor do?")
    assert "matrix multiplication" in turn.answer.answer
    assert set(restarted.corpus.loaded_ids()) == {VID_A, VID_B}
    assert turn.answer.abstained is False


def test_rehydrate_uses_stored_titles_without_network(db, make_corpus, two_users):
    alice, _ = two_users
    LibraryService(db, make_corpus(), llm=FnLLM()).add_video(alice, URL_A)

    def boom(video_id):
        raise AssertionError("metadata must come from SQLite after a restart")
    corpus = VideoCorpus(rag_factory=make_rag, meta_fetcher=boom, llm=FnLLM(),
                         embed=None)
    lib = LibraryService(db, corpus, llm=FnLLM())
    assert lib.rehydrate(alice) == {VID_A: None}
    assert corpus.get_meta(VID_A).title == f"Title of {VID_A}"


def test_rehydrate_reports_a_broken_video_without_hiding_the_others(db, make_corpus, two_users, transcripts):
    alice, _ = two_users
    lib = LibraryService(db, make_corpus(), llm=FnLLM())
    lib.add_video(alice, URL_A)
    lib.add_video(alice, URL_B)
    (transcripts / f"{VID_B}.json").unlink()                 # cache corrupted/missing, no network
    fresh = LibraryService(db, make_corpus(), llm=FnLLM())
    # ingestion falls back to a network fetch, which the fixture forbids -> failure is reported
    status = fresh.rehydrate(alice)
    assert status[VID_A] is None and status[VID_B]
    indexed = {r["video_id"]: r["indexed"] for r in fresh.list_videos(alice)}
    assert indexed == {VID_A: True, VID_B: False}              # the UI can show per-video status


# ------------------------------------------------------------------ C5: isolation
def test_empty_library_never_searches_other_users(library, two_users):
    alice, bob = two_users
    library.add_video(alice, URL_A)
    with pytest.raises(EmptyLibrary):
        library.ask(bob, "what is in the videos?")
    with pytest.raises(EmptyLibrary):
        library.search_moments(bob, "alphatensor")
    assert library.scope(bob) == []
    assert library.scope(bob, [VID_A]) == []


def test_requested_ids_can_only_narrow_never_widen(library, two_users):
    alice, bob = two_users
    library.add_video(alice, URL_A)
    library.add_video(bob, URL_B)
    assert library.scope(bob, [VID_A, VID_B]) == [VID_B]
    with pytest.raises(NotInLibrary):
        library.ask(bob, "tell me about alphatensor", requested_ids=[VID_A])
    turn = library.ask(bob, "how long to ferment sourdough?", requested_ids=[VID_A, VID_B])
    assert {s.video_id for s in turn.answer.sources} == {VID_B}


def test_corpus_search_requires_an_explicit_scope(make_corpus):
    corpus = make_corpus()
    corpus.add_video(URL_A)
    with pytest.raises(ValueError):
        corpus.search("alphatensor", video_ids=None)
    assert corpus.search("alphatensor", video_ids=[]) == []


def test_removing_a_shared_video_keeps_the_other_users_entry(library, two_users):
    alice, bob = two_users
    library.add_video(alice, URL_A)
    library.add_video(bob, URL_A)
    assert library.remove_video(alice, VID_A) is True
    assert library.video_ids(bob) == [VID_A]
    assert library.corpus.is_loaded(VID_A)                    # bob still needs the index
    assert library.remove_video(alice, VID_A) is False        # not hers any more
    assert library.remove_video(bob, VID_A) is True
    assert not library.corpus.is_loaded(VID_A)                # last owner gone -> freed


def test_conversations_are_private(library, two_users):
    alice, bob = two_users
    library.add_video(alice, URL_A)
    library.add_video(bob, URL_B)
    turn = library.ask(alice, "what is alphatensor?")
    cid = turn.conversation_id
    assert library.get_conversation(bob, cid) is None
    assert library.db.append_message(cid, bob, "user", "injected") is False
    assert library.db.delete_conversation(cid, bob) is False
    with pytest.raises(NotInLibrary):
        library.ask(bob, "continue", conversation_id=cid)
    assert len(library.get_conversation(alice, cid)["messages"]) == 2


def test_study_guide_quiz_research_records_are_private(library, two_users):
    alice, bob = two_users
    library.add_video(alice, URL_A)
    guide, _ = library.study_guide(alice, VID_A)
    assert library.db.get_study_guide(bob, VID_A) is None
    with pytest.raises(NotInLibrary):
        library.study_guide(bob, VID_A)
    with pytest.raises(NotInLibrary):
        library.quiz(bob, VID_A)
    with pytest.raises(NotInLibrary):
        library.compare(bob, "topic", VID_A, VID_B)
    rid = library.db.save_research(alice, "q", "a", [], [])
    assert library.db.get_research(rid, bob) is None
    assert library.db.get_research(rid, alice)["answer"] == "a"
    qid = library.db.save_quiz(alice, VID_A, "t", "[]x")
    assert library.db.get_quiz(qid, bob) is None
    stats = library.db.user_stats(bob)
    assert stats == {"videos": 0, "conversations": 0, "research": 0, "quizzes": 0, "study_guides": 0,
                     "artifacts": 0}


def test_research_agent_is_scoped_to_the_users_library(db, make_corpus, two_users):
    alice, bob = two_users
    seen = []
    llm = FnLLM(lambda p: "1. look it up" if "planner" in p
                else ('TOOL: search_corpus\nARGS: {"query": "alphatensor", "video_ids": ["%s"]}' % VID_A
                      if "Pick the best tool" in p else "Synthesised answer."))
    lib = LibraryService(db, make_corpus(llm=llm), llm=llm)
    lib.add_video(alice, URL_A)
    lib.add_video(bob, URL_B)
    result, rid = lib.research(bob, "tell me about alphatensor", use_web=False, use_arxiv=False)
    call = result.tool_calls[0]
    assert call.ok and VID_A not in call.result           # bob never sees alice's video
    assert db.get_research(rid, bob) is not None and db.get_research(rid, alice) is None


# ------------------------------------------------------------------ H1 / H5
def test_chat_uses_history_and_returns_sources(db, make_corpus, two_users):
    alice, _ = two_users
    prompts = []

    def respond(prompt):
        prompts.append(prompt)
        if "Rewrite the follow-up" in prompt:
            return "AlphaTensor matrix multiplication"
        return "It speeds up matrix multiplication [1]."

    llm = FnLLM(respond)
    lib = LibraryService(db, make_corpus(llm=llm), llm=llm)
    lib.add_video(alice, URL_A)
    history = ["User: What is AlphaTensor?", "Assistant: A system by DeepMind."]
    turn = lib.ask(alice, "and why does it matter?", history=history)
    assert turn.answer.rewritten_query == "AlphaTensor matrix multiplication"
    assert any("Conversation so far" in p and "What is AlphaTensor" in p for p in prompts)
    src = turn.answer.sources[0]
    assert src.video_id == VID_A and src.url.startswith(f"https://youtu.be/{VID_A}?t=")
    saved = lib.get_conversation(alice, turn.conversation_id)["messages"]
    assert saved[-1]["sources"][0]["video_id"] == VID_A


def test_citations_resolve_to_excerpt_numbers_and_dangling_ones_are_stripped(db, make_corpus, two_users):
    alice, _ = two_users
    llm = FnLLM(lambda p: "Matrix multiplication got faster [1]. Bread needs a starter [2]. Made up [9].")
    lib = LibraryService(db, make_corpus(llm=llm), llm=llm)
    lib.add_video(alice, URL_A)
    lib.add_video(alice, URL_B)
    ans = lib.ask(alice, "alphatensor and sourdough starter").answer
    assert "[9]" not in ans.answer and ans.citations["stripped"] == 1
    assert ans.citations["invalid_markers"] == []
    assert set(ans.citations_by_video) <= {VID_A, VID_B}
    for n in ans.citations["markers"]:
        assert ans.sources[n - 1].n == n                       # marker == excerpt index, not video number
    prompt = llm.prompts[-1]
    assert "Cite excerpt numbers only" in prompt and "Video 1" not in prompt


def test_model_abstention_is_recognised(db, make_corpus, two_users):
    alice, _ = two_users
    llm = FnLLM(lambda p: "I don't know based on the video.")
    lib = LibraryService(db, make_corpus(llm=llm), llm=llm)
    lib.add_video(alice, URL_A)
    ans = lib.ask(alice, "what is the capital of France?").answer
    assert ans.abstained is True and ans.citations["abstained"] is True


def test_no_loaded_video_in_scope_abstains_without_calling_the_model(make_corpus):
    llm = FnLLM()
    corpus = make_corpus(llm=llm)
    ans = corpus.ask_corpus("anything", video_ids=[])
    assert ans.abstained and ans.answer == "I don't know based on the video."
    assert llm.prompts == []


def test_failed_add_stores_nothing(db, make_corpus, two_users, transcripts):
    alice, _ = two_users
    (transcripts / f"{VID_C}.json").unlink(missing_ok=True)
    lib = LibraryService(db, make_corpus(), llm=FnLLM())
    lib.add_video(alice, URL_A)
    with pytest.raises(UserFacingError):
        lib.add_video(alice, f"https://youtu.be/{VID_C}")      # no cache, network forbidden
    assert lib.video_ids(alice) == [VID_A]
    with pytest.raises(UserFacingError):
        lib.add_video(alice, "not a url")
