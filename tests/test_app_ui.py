"""C1 regression: the public app's question box must follow the video-load outcome."""
import pytest

gr = pytest.importorskip("gradio")

from service import AppConfig, SessionCache
from tests.test_service import FakeRAG, URL, transcript_doc


def _build(monkeypatch, loader=None):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    import app

    cache = SessionCache(
        config=AppConfig(),
        factory=lambda url: FakeRAG(),
        transcript_loader=loader or (lambda url: [transcript_doc()]),
    )
    demo = app.build_demo(cache)
    return demo, {f.name: f for f in demo.fns.values()}


def _by_label(fn, label):
    for i, comp in enumerate(fn.outputs):
        if getattr(comp, "label", None) == label:
            return i
    raise AssertionError(f"no output labelled {label!r}")


def _interactive(update):
    assert isinstance(update, dict) and update.get("__type__") == "update", (
        f"expected a gr.update(...) for this component, got {update!r}")
    return update.get("interactive")


def test_question_box_starts_disabled(monkeypatch):
    demo, fns = _build(monkeypatch)
    comp = fns["load_video"].outputs[_by_label(fns["load_video"], "Your question")]
    assert comp.interactive is False


def test_successful_load_enables_question_box(monkeypatch):
    demo, fns = _build(monkeypatch)
    load = fns["load_video"]
    out = load.fn(URL, "")
    assert _interactive(out[_by_label(load, "Your question")]) is True


def test_failed_load_keeps_question_box_disabled(monkeypatch):
    def boom(url):
        raise RuntimeError("no captions")

    demo, fns = _build(monkeypatch, loader=boom)
    load = fns["load_video"]
    out = load.fn(URL, "")
    assert _interactive(out[_by_label(load, "Your question")]) is False


def test_new_video_disables_question_box_again(monkeypatch):
    demo, fns = _build(monkeypatch)
    load, new = fns["load_video"], fns["new_video"]
    out = new.fn("vid", "client")
    assert _interactive(out[_by_label(new, "Your question")]) is False


def test_load_and_send_have_busy_states_and_feedback_is_wired(monkeypatch):
    demo, fns = _build(monkeypatch)
    names = [f.name for f in demo.fns.values()]
    assert "load_video" in names and "ask_video" in names and "record_feedback" in names
    # the chain around load_video: disable step before, re-enable step after
    lambdas = [f for f in demo.fns.values() if f.name == "<lambda>"]
    assert len(lambdas) >= 4


def test_feedback_is_logged_for_answers_with_an_interaction_id(monkeypatch, tmp_path):
    import monitor
    from types import SimpleNamespace
    from tests.test_service import result, source_doc
    monkeypatch.setattr(monitor, "LOG_PATH", tmp_path / "interactions.jsonl")
    response = result("An answer [1]", [source_doc("evidence", 5)], [1])
    response.interaction_id = "iid-123"
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    import app
    cache = SessionCache(config=AppConfig(), factory=lambda url: FakeRAG(response),
                         transcript_loader=lambda url: [transcript_doc()])
    demo = app.build_demo(cache)
    fns = {f.name: f for f in demo.fns.values()}
    *_, video_id, client_id = fns["load_video"].fn(URL, "")
    chat, _, _ = fns["ask_video"].fn("q?", [], video_id, client_id)
    fns["record_feedback"].fn(client_id, SimpleNamespace(index=len(chat) - 1, liked=False))
    import json
    row = json.loads((tmp_path / "interactions.jsonl").read_text().splitlines()[-1])
    assert row["type"] == "feedback" and row["id"] == "iid-123" and row["thumbs"] == -1
