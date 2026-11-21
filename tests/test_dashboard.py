"""Dashboard handlers end-to-end on fakes: auth, library, chat, studio, research, history, logout."""
import json
from types import SimpleNamespace

import gradio as gr
import pytest

import dashboard
from auth import AuthManager
from dashboard import ENTER_COMPONENTS, HISTORY_COMPONENTS, LIB_COMPONENTS, RESET_VALUES, DashboardApp
from tests.conftest import VID_A, VID_B, FnLLM
from tests.test_studio_tools import GOOD_QUIZ

URL_A = f"https://www.youtube.com/watch?v={VID_A}"
URL_B = f"https://www.youtube.com/watch?v={VID_B}"
PW = "correct-horse-1"


@pytest.fixture
def app(library):
    # warm_on_login=False: no background threads leaking into later tests (shared in-memory Chroma)
    return DashboardApp(db=library.db, corpus=library.corpus, library=library, auth=AuthManager(),
                        warm_on_login=False)


def login(app, email="alice@example.com", name="alice"):
    out = app.register(email, name, PW, PW)
    token = out[0]
    assert token, out
    return token, app.auth.get_user(token)["user_id"]


# ------------------------------------------------------------------ wiring
def test_every_handler_returns_as_many_values_as_it_has_outputs(app):
    demo = app.build()
    outputs = {f.name: len(f.outputs) for f in demo.fns.values()}
    token, uid = login(app)
    app.library.add_video(uid, URL_A)
    calls = {
        "login": lambda: app.login("alice@example.com", PW),
        "register": lambda: app.register("n@example.com", "n", PW, PW),
        "restore": lambda: app.restore(token),
        "logout": lambda: app.logout("x"),
        "show_page": lambda: app.show_page("Ask"),
        "add_video": lambda: app.add_video(URL_B, token),
        "remove_video": lambda: app.remove_video(VID_B, token),
        "refresh_library": lambda: app.refresh_library(token),
        "send_chat": lambda: app.send_chat("what is alphatensor?", [], None, token, None, {}),
        "clear_chat": app.clear_chat,
        "run_research": lambda: app.run_research("alphatensor", False, False, token),
        "make_guide": lambda: app.make_guide(VID_A, False, token),
        "make_quiz": lambda: app.make_quiz(VID_A, "", 3, True, token),
        "save_quiz": lambda: app.save_quiz(VID_A, "", app.library.quiz(uid, VID_A, n=1), token),
        "load_history": lambda: app.load_history(token),
        "open_guide": lambda: app.open_guide(VID_A, token),
    }
    app.library._llm = FnLLM(lambda p: GOOD_QUIZ if "multiple-choice" in p else "1. t" if "planner" in p
                             else "TOOL: search_corpus\nARGS: {\"query\": \"alphatensor\"}" if "Pick the best" in p
                             else "ok [1]")
    for name, call in calls.items():
        got = call()
        assert len(got) == outputs[name], f"{name}: returned {len(got)}, wired to {outputs[name]} outputs"


def test_reset_and_enter_tables_reference_real_components(app):
    app.build()
    for name, _ in RESET_VALUES:
        assert name in app.c, name
    for name in ENTER_COMPONENTS + LIB_COMPONENTS + HISTORY_COMPONENTS:
        assert name in app.c, name


# ------------------------------------------------------------------ auth
def test_login_failure_never_opens_the_app(app):
    app.register("a@example.com", "a", PW, PW)
    out = app.login("a@example.com", "wrong-password")
    assert out[0] == "" and out[1]["visible"] is True and out[2]["visible"] is False
    assert "Invalid email or password" in out[4]


def test_session_restore_and_expired_token(app):
    token, _ = login(app)
    ok = app.restore(token)
    assert ok[0] == token and ok[2]["visible"] is True
    app.auth.logout(token)
    gone = app.restore(token)
    assert gone[1]["visible"] is True and gone[2]["visible"] is False
    with pytest.raises(gr.Error):
        app.add_video(URL_A, token)                      # a dead token can do nothing


def test_logout_clears_all_user_state_and_the_server_session(app):
    token, uid = login(app)
    out = app.logout(token)
    assert app.auth.get_user(token) is None
    state = dict(zip([n for n, _ in RESET_VALUES], out))
    assert state["chatbot"] == [] and state["active_conv"] is None and state["iids"] == {}
    assert state["last_quiz"] is None and state["research_out"] == "" and state["quiz_out"] == ""
    assert state["chat_scope"]["value"] == [] and state["sg_video"]["value"] is None
    assert state["main_section"]["visible"] is False and state["auth_section"]["visible"] is True
    assert state["token"] == ""


def test_next_login_cannot_inherit_a_previous_conversation(app):
    t1, u1 = login(app)
    app.library.add_video(u1, URL_A)
    conv = app.send_chat("what is alphatensor?", [], None, t1, None, {})[4]
    app.logout(t1)
    t2, _ = login(app, "bob@example.com", "bob")
    # even if a stale conversation id is replayed by the browser, it is not bob's
    app.library.add_video(app.auth.get_user(t2)["user_id"], URL_B)
    history = app.send_chat("how long to ferment?", [], None, t2, conv, {})[0]
    assert "Could not answer" in history[-1]["content"]
    assert len(app.db.get_conversation(conv, u1)["messages"]) == 2     # alice's thread untouched


# ------------------------------------------------------------------ library
def test_add_video_failure_changes_nothing_and_raises_a_toast(app, transcripts):
    token, uid = login(app)
    app.add_video(URL_A, token)
    before = app.library.list_videos(uid)
    with pytest.raises(gr.Error):
        app.add_video("https://youtu.be/ZZZZZZZZZZZ", token)         # no transcript anywhere
    with pytest.raises(gr.Error):
        app.add_video("not a link", token)
    assert app.library.list_videos(uid) == before


def test_library_cards_show_real_title_thumbnail_and_status(app):
    token, uid = login(app)
    out = app.add_video(URL_A, token)
    html = out[2]                                         # library_html is the first LIB output
    assert f"Title of {VID_A}" in html and f"{VID_A}.jpg" in html and "Indexed" in html
    assert "Added" in out[0]


def test_remove_only_touches_the_callers_library(app):
    ta, ua = login(app)
    tb, ub = login(app, "bob@example.com", "bob")
    app.add_video(URL_A, ta)
    app.add_video(URL_A, tb)
    app.remove_video(VID_A, ta)
    assert app.library.video_ids(ub) == [VID_A] and app.library.video_ids(ua) == []
    with pytest.raises(gr.Error):
        app.remove_video(VID_A, ta)


# ------------------------------------------------------------------ chat
def test_chat_returns_clickable_sources_and_persists(app):
    token, uid = login(app)
    app.add_video(URL_A, token)
    app.library.corpus._llm = FnLLM(lambda p: "AlphaTensor speeds up matrix multiplication [1].")
    history, box, status, panel, conv, iids = app.send_chat("what is alphatensor?", [], None, token, None, {})
    assert box == "" and [m["role"] for m in history] == ["user", "assistant"]
    reply = history[-1]["content"]
    assert f"](https://youtu.be/{VID_A}?t=" in reply and "**Sources**" in reply
    assert f'href="https://youtu.be/{VID_A}?t=' in panel and status.startswith("1 cited")
    assert len(app.db.get_conversation(conv, uid)["messages"]) == 2


def test_followup_sends_prior_turns_as_history(app):
    token, _ = login(app)
    app.add_video(URL_A, token)
    llm = FnLLM(lambda p: "alphatensor matrix" if "Rewrite the follow-up" in p else "Answer [1].")
    app.library.corpus._llm = llm
    h1, _, _, _, conv, _ = app.send_chat("what is alphatensor?", [], None, token, None, {})
    app.send_chat("why does it matter?", h1, None, token, conv, {})
    assert any("Rewrite the follow-up" in p and "alphatensor" in p.lower() for p in llm.prompts)


def test_empty_library_chat_is_a_friendly_message_and_keeps_the_question(app):
    token, _ = login(app)
    history, box, *_ = app.send_chat("hello?", [], None, token, None, {})
    assert "library is empty" in history[-1]["content"] and box == "hello?"


def test_chat_cannot_be_scoped_to_someone_elses_video(app):
    ta, ua = login(app)
    tb, ub = login(app, "bob@example.com", "bob")
    app.add_video(URL_A, ta)
    app.add_video(URL_B, tb)
    history, *_ = app.send_chat("alphatensor?", [], [VID_A], tb, None, {})
    assert "None of the selected videos" in history[-1]["content"]


def test_unexpected_errors_are_not_leaked_into_the_chat(app, capsys):
    token, _ = login(app)
    app.add_video(URL_A, token)

    def boom(prompt):
        raise RuntimeError("SECRET-KEY-abc123 internal failure")
    app.library.corpus._llm = FnLLM(boom)
    history, *_ = app.send_chat("what is alphatensor?", [], None, token, None, {})
    assert "SECRET-KEY" not in history[-1]["content"] and "Could not answer" in history[-1]["content"]


def test_open_conversation_rerenders_sources_and_rejects_foreign_ids(app):
    ta, ua = login(app)
    tb, ub = login(app, "bob@example.com", "bob")
    app.add_video(URL_A, ta)
    app.library.corpus._llm = FnLLM(lambda p: "It is about matrix multiplication [1].")
    conv = app.send_chat("what is alphatensor?", [], None, ta, None, {})[4]
    history, cid, *_ = app.open_conversation(conv, ta)
    assert cid == conv and f"https://youtu.be/{VID_A}" in history[-1]["content"]
    with pytest.raises(gr.Error):
        app.open_conversation(conv, tb)


def test_feedback_is_logged_when_an_interaction_id_exists(app, tmp_path, monkeypatch):
    import monitor
    monkeypatch.setattr(monitor, "LOG_PATH", tmp_path / "logs" / "interactions.jsonl")
    app.record_feedback({"1": "abc123"}, SimpleNamespace(index=1, liked=False))
    app.record_feedback({}, SimpleNamespace(index=3, liked=True))          # no id -> nothing logged
    rows = [json.loads(l) for l in (tmp_path / "logs" / "interactions.jsonl").read_text().splitlines()]
    assert rows == [{**rows[0], "type": "feedback", "id": "abc123", "thumbs": -1}]


# ------------------------------------------------------------------ studio / research / history
def test_study_guide_caches_success_only(app):
    token, uid = login(app)
    app.add_video(URL_A, token)
    app.library._llm = FnLLM(lambda p: "")                      # empty model output = failure
    with pytest.raises(gr.Error):
        app.make_guide(VID_A, False, token)
    assert app.db.get_study_guide(uid, VID_A) is None
    app.library._llm = FnLLM(lambda p: "# Guide")
    assert app.make_guide(VID_A, False, token)[:2] == ("# Guide", "*Freshly generated and saved.*")
    assert "saved" in app.make_guide(VID_A, False, token)[1]


def test_quiz_generate_save_and_reopen(app):
    token, uid = login(app)
    app.add_video(URL_A, token)
    app.library._llm = FnLLM(lambda p: GOOD_QUIZ)
    md, questions, msg = app.make_quiz(VID_A, "", 3, True, token)
    assert "Answer: A" in md and questions
    assert "Answer" not in app.rerender_quiz(questions, False)
    app.save_quiz(VID_A, "", questions, token)
    quiz_id = app.db.get_user_quizzes(uid)[0]["id"]
    reopened = app.open_quiz(quiz_id, token)
    assert reopened[1] == questions
    with pytest.raises(gr.Error):
        app.save_quiz(VID_A, "", [], token)                      # nothing to save -> no fake success


def test_compare_and_moments_use_only_the_callers_library(app):
    ta, ua = login(app)
    tb, ub = login(app, "bob@example.com", "bob")
    app.add_video(URL_A, ta)
    app.add_video(URL_B, ta)
    app.library._llm = FnLLM(lambda p: "**Agreements** none found")
    assert "Agreements" in app.compare("matrix multiplication sourdough", VID_A, VID_B, ta)
    with pytest.raises(gr.Error):
        app.compare("topic", VID_A, VID_B, tb)
    md = app.find_moments("alphatensor matrix multiplication", None, ta)
    assert f"https://youtu.be/{VID_A}?t=" in md
    with pytest.raises(gr.Error):
        app.find_moments("alphatensor", None, tb)               # bob's library is empty


def test_research_runs_saves_and_is_viewable_only_by_its_owner(app):
    ta, ua = login(app)
    tb, ub = login(app, "bob@example.com", "bob")
    app.add_video(URL_A, ta)
    app.library._llm = FnLLM(
        lambda p: "1. find it" if "research planner" in p
        else 'TOOL: search_corpus\nARGS: {"query": "alphatensor"}' if "Pick the best tool" in p
        else "AlphaTensor is about matrix multiplication.")
    answer, trace, sources, _ = app.run_research("what is alphatensor?", False, False, ta)
    assert "AlphaTensor" in answer and "search_corpus" in trace and "✓" in trace
    rid = app.db.get_user_research(ua)[0]["id"]
    assert "AlphaTensor" in app.open_research(rid, ta)
    with pytest.raises(gr.Error):
        app.open_research(rid, tb)


def test_research_failure_is_a_toast_and_saves_nothing(app):
    token, uid = login(app)
    app.library._llm = FnLLM(lambda p: "")                      # empty synthesis
    with pytest.raises(gr.Error):
        app.run_research("anything", False, False, token)
    assert app.db.get_user_research(uid) == []


def test_history_stats_are_per_user(app):
    ta, ua = login(app)
    tb, ub = login(app, "bob@example.com", "bob")
    app.add_video(URL_A, ta)
    app.send_chat("what is alphatensor?", [], None, ta, None, {})
    assert 'data-stat="videos">1<' in app.load_history(ta)[0] and 'data-stat="conversations">1<' in app.load_history(ta)[0]
    assert 'data-stat="videos">0<' in app.load_history(tb)[0] and 'data-stat="conversations">0<' in app.load_history(tb)[0]
    assert app.load_history("dead-token")[0] is not None        # quiet skip, no exception


def test_never_raise_keeps_the_event_chain_alive_after_a_user_error():
    """A raised gr.Error aborts Gradio's chain, leaving the busy button disabled forever."""
    from dashboard import never_raise

    def fails(x):
        raise gr.Error("Choose a video first.")

    multi = never_raise(fails, 3)("x")
    assert len(multi) == 3 and all(v is not None for v in multi)       # gr.skip() placeholders
    assert never_raise(fails, 1)("x") is not None
    assert never_raise(lambda x: ("a", "b"), 2)("x") == ("a", "b")     # success is passed through
    with pytest.raises(RuntimeError):                                   # real bugs are not hidden
        never_raise(lambda x: (_ for _ in ()).throw(RuntimeError("bug")), 1)("x")


def test_login_warmup_thread_runs_only_when_enabled(library, monkeypatch):
    started = []
    monkeypatch.setattr(dashboard.threading, "Thread",
                        lambda **kw: SimpleNamespace(start=lambda: started.append(kw["args"])))
    off = DashboardApp(db=library.db, corpus=library.corpus, library=library, auth=AuthManager(),
                       warm_on_login=False)
    login(off)
    assert started == []
    on = DashboardApp(db=library.db, corpus=library.corpus, library=library, auth=AuthManager())
    login(on, "carol@example.com", "carol")
    assert len(started) == 1


# ------------------------------------------------------------------ notes / lesson plan / flashcards
def _studio_llm():
    import re as _re

    def respond(prompt):
        stamps = _re.findall(r"^\[(\d{1,2}:\d{2})\]", prompt.split("Transcript part:")[-1], flags=_re.M)
        if "lesson plan" in prompt:
            return ("OBJECTIVES:\n- Learn the basics\nSTEPS:\n"
                    "1. [00:00-00:30] Start | Activity: watch | Check: What is it?\n"
                    "2. [00:30-01:00] Next | Activity: note | Check: Why?")
        if "flashcards" in prompt:
            return "\n".join(f"Q: Card at {s}? | A: Answer | [{s}]" for s in stamps[:2])
        return "\n".join(f"- [{s}] note at {s}" for s in stamps[:3])
    return FnLLM(respond)


def test_learning_handlers_return_files_quality_and_are_wired(app):
    demo = app.build()
    outputs = {f.name: len(f.outputs) for f in demo.fns.values()}
    token, uid = login(app)
    app.add_video(URL_A, token)
    app.library._llm = _studio_llm()

    md, line, file_upd = app.make_notes(VID_A, token)
    assert len((md, line, file_upd)) == outputs["make_notes"]
    assert md.startswith("# Notes:") and "notes" in line and file_upd["visible"] is True
    assert open(file_upd["value"], encoding="utf-8").read() == md

    plan = app.make_plan(VID_A, token)
    assert len(plan) == outputs["make_plan"] and "Learning objectives" in plan[0] and "in order: yes" in plan[1]

    cards = app.make_cards(VID_A, token)
    assert len(cards) == outputs["make_cards"]
    tsv = open(cards[2]["value"], encoding="utf-8").read()
    assert tsv.count("\t") >= 2 and f"https://youtu.be/{VID_A}?t=" in tsv

    kinds = sorted(a["kind"] for a in app.db.list_artifacts(uid))
    assert kinds == ["flashcards", "lesson_plan", "notes"]
    assert 'data-stat="artifacts">3<' in app.load_history(token)[0]


def test_learning_features_respect_isolation_and_fail_honestly(app):
    ta, ua = login(app)
    tb, ub = login(app, "bob@example.com", "bob")
    app.add_video(URL_A, ta)
    app.library._llm = _studio_llm()
    for handler in (app.make_notes, app.make_plan, app.make_cards):
        with pytest.raises(gr.Error):
            handler(VID_A, tb)                       # not bob's video
        with pytest.raises(gr.Error):
            handler("", ta)                          # nothing selected
    app.library._llm = FnLLM(lambda p: "no structured output")
    with pytest.raises(gr.Error):
        app.make_notes(VID_A, ta)
    assert app.db.list_artifacts(ua) == [] and app.db.list_artifacts(ub) == []
    aid = app.db.save_artifact(ua, VID_A, "notes", "# n")
    assert app.db.get_artifact(aid, ub) is None and app.db.get_artifact(aid, ua)["content"] == "# n"


def test_chat_escalation_switch_labels_the_answer_tier(app):
    token, _ = login(app)
    app.add_video(URL_A, token)
    app.library.corpus._llm = FnLLM(lambda p: "AlphaTensor speeds up matrix multiplication [1].")
    history, _, status, panel, conv, _ = app.send_chat("what is alphatensor?", [], None, token, None, {}, True)
    assert "From your video library" in history[-1]["content"]      # no scope chosen
    scoped = app.send_chat("what is alphatensor?", [], [VID_A], token, None, {}, True)[0]
    assert "From your selected video" in scoped[-1]["content"]
    assert "Answered from **video**" in status and conv
