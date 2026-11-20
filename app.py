"""Public Gradio demo: paste a YouTube link, chat with the video, click the citations.

Run locally:
    python app.py

Deploy on Hugging Face Spaces with ``GOOGLE_API_KEY`` as a repository secret. The API key is
never sent to the browser; the browser only sees answers, sources, and friendly errors.
"""
from __future__ import annotations

import os
import sys
import uuid
from collections import OrderedDict

import gradio as gr

from service import (
    AppConfig,
    SessionCache,
    conversation_history,
    friendly_error,
    missing_api_key,
    render_answer,
    session_status,
)

MAX_FEEDBACK_IDS = 5_000
# Claim-level faithfulness badge: one extra Gemini call per answer, so OFF by default on the
# public demo (free-tier quota). Set RAG_VERIFY_CLAIMS=1 to turn it on.
VERIFY_CLAIMS = os.getenv("RAG_VERIFY_CLAIMS", "0") == "1"


def claim_badge(result, session) -> str:
    import time
    from verification import badge, verify_answer
    try:
        llm = getattr(session.rag, "llm", None)
        v = verify_answer(result.answer, list(getattr(result, "docs", []) or []), llm=llm,
                          deadline=time.monotonic() + 30)
        note = badge(v)
        return f"\n\n{note}" if note else ""
    except Exception as exc:  # noqa: BLE001 - never break the answer over the badge
        print(f"[app] verification failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return ""

WELCOME = (
    "Paste a public YouTube link above, then ask anything about the video.\n\n"
    "Answers cite the transcript, and every source links to the exact moment in the video."
)

MISSING_KEY = (
    "**The demo is not configured yet.** The server needs a `GOOGLE_API_KEY` secret. "
    "Add one in the Space settings, then restart the app."
)


def _disabled(interactive: bool = False):
    return gr.update(interactive=interactive)


# Output order shared by load_video / new_video:
#   url, status, chatbot, question, send, new, video_id state, client id state
def _chat_enabled(enabled: bool):
    """Enable/disable question box, Send and New-video together (one source of truth)."""
    return _disabled(enabled), _disabled(enabled), _disabled(enabled)


def _status_or_welcome(cache: SessionCache, video_id: str, client_id: str) -> str:
    if not video_id:
        return WELCOME
    try:
        return session_status(cache.get_by_id(video_id), cache.cfg, client_id)
    except Exception:  # noqa: BLE001 - session may have expired
        return WELCOME


def build_demo(cache: SessionCache | None = None) -> gr.Blocks:
    if cache is None:
        cache = SessionCache()
    config: AppConfig = cache.cfg
    startup_status = MISSING_KEY if missing_api_key() else WELCOME
    # (client_id, chat message index) -> monitor interaction id, for thumbs feedback (M8).
    feedback_ids: "OrderedDict[tuple[str, int], str]" = OrderedDict()

    def load_video(url: str, client_id: str):
        client_id = client_id or uuid.uuid4().hex
        if missing_api_key():
            return (url, MISSING_KEY, [], *_chat_enabled(False), "", client_id)
        try:
            session = cache.get(url)
        except Exception as exc:  # noqa: BLE001 - show a safe message, log the real error
            print(f"[app] load failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return (url, f"**Could not load the video.**\n\n{friendly_error(exc)}", [],
                    *_chat_enabled(False), "", client_id)
        return (session.url, session_status(session, config, client_id), [],
                *_chat_enabled(True), session.video_id, client_id)

    def ask_video(question: str, history: list[dict] | None, video_id: str, client_id: str):
        history = list(history or [])
        if not video_id:
            history.append({"role": "assistant", "content": "Load a video first."})
            return history, question, WELCOME
        if not (question or "").strip():
            return history, question, _status_or_welcome(cache, video_id, client_id)

        clean = question.strip()
        history.append({"role": "user", "content": clean})
        try:
            session, result = cache.ask(
                video_id,
                clean,
                history=conversation_history(history[:-1]),
                client_id=client_id,
            )
            content = render_answer(result, session.video_id, show_metrics=config.show_metrics)
            if VERIFY_CLAIMS and not (getattr(result, "citations", None) or {}).get("abstained"):
                content += claim_badge(result, session)
            history.append({"role": "assistant", "content": content})
            if getattr(result, "interaction_id", None):          # only set when RAG_LOG=1
                feedback_ids[(client_id, len(history) - 1)] = result.interaction_id
                while len(feedback_ids) > MAX_FEEDBACK_IDS:
                    feedback_ids.popitem(last=False)
            return history, "", session_status(session, config, client_id)
        except Exception as exc:  # noqa: BLE001
            print(f"[app] ask failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            history.append({
                "role": "assistant",
                "content": f"**Could not answer that.**\n\n{friendly_error(exc)}",
            })
            return history, question, _status_or_welcome(cache, video_id, client_id)

    def record_feedback(client_id: str, evt: gr.LikeData):
        index = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        iid = feedback_ids.get((client_id, index))
        if iid:
            from monitor import log_feedback
            log_feedback(iid, 1 if evt.liked else -1)
            gr.Info("Thanks - feedback recorded.")

    def new_video(video_id: str, client_id: str):
        # Do not drop the shared index: another visitor may be chatting with the same video.
        return "", startup_status, [], *_chat_enabled(False), "", client_id

    with gr.Blocks(title="Chat with a YouTube video", fill_width=True) as demo:
        gr.Markdown(
            "# Chat with a YouTube video\n"
            "Ask questions about one video. Answers use only its transcript and cite the moments "
            "they came from. **One video per session · no account needed.**"
        )

        with gr.Row():
            url = gr.Textbox(
                label="YouTube link",
                placeholder="https://www.youtube.com/watch?v=...",
                scale=5,
                autofocus=True,
            )
            load = gr.Button("Load video", variant="primary", scale=1)

        status = gr.Markdown(startup_status)

        chatbot = gr.Chatbot(
            value=[],
            label="Conversation",
            height=520,
            buttons=["copy"],
            feedback_options=["Like", "Dislike"],
            sanitize_html=True,
        )

        with gr.Row():
            question = gr.Textbox(
                label="Your question",
                placeholder="Load a video, then ask something…",
                scale=5,
                interactive=False,
                submit_btn=False,
            )
            send = gr.Button("Send", variant="primary", scale=1, interactive=False)

        with gr.Row():
            new = gr.Button("New video", scale=1, interactive=False)

        with gr.Accordion("How it works · limits · privacy", open=False):
            gr.Markdown(
                "**How it works.** The transcript is indexed once per video (dense + BM25 "
                "retrieval, cross-encoder reranking, adaptive parent selection). Answers are "
                "generated from the retrieved excerpts only and checked for dangling citations.\n\n"
                "**Limits.** One video per session, a maximum transcript length, and a question "
                "budget so the demo cannot spend an unlimited Gemini quota. Videos must have "
                "public captions; some videos block cloud servers.\n\n"
                "**Privacy.** The server holds the API key. Retrieved transcript text is not "
                "logged by default. Nothing here is a substitute for watching the source."
            )

        state = gr.State("")
        client = gr.BrowserState("", storage_key="yt_rag_client_id")   # M2: survives a page refresh

        # Busy states (M5): disable the button while the slow step runs. load_video/ask_video never
        # raise (they return friendly messages), so the re-enable step in the chain always runs.
        load.click(lambda: gr.update(value="Indexing…", interactive=False), None, [load], queue=False
                   ).then(
            fn=load_video,
            inputs=[url, client],
            outputs=[url, status, chatbot, question, send, new, state, client],
            api_name="load_video",
        ).then(lambda: gr.update(value="Load video", interactive=True), None, [load], queue=False)
        question.submit(
            fn=ask_video,
            inputs=[question, chatbot, state, client],
            outputs=[chatbot, question, status],
            api_name="ask",
        )
        send.click(lambda: gr.update(value="Thinking…", interactive=False), None, [send], queue=False
                   ).then(
            fn=ask_video,
            inputs=[question, chatbot, state, client],
            outputs=[chatbot, question, status],
            api_name=False,
        ).then(lambda vid: gr.update(value="Send", interactive=bool(vid)), [state], [send], queue=False)
        chatbot.like(record_feedback, [client], None)
        new.click(
            fn=new_video,
            inputs=[state, client],
            outputs=[url, status, chatbot, question, send, new, state, client],
            api_name=False,
        )
    return demo


def warm_up_models() -> None:
    """Load the embedding model and the cross-encoder in the background at startup.

    On a fresh Space the first visitor would otherwise pay for both model downloads inside their
    request budget. Failures are only logged: the app still works (rerank degrades visibly).
    """
    def _load():
        try:
            from embeddings import embeddings  # noqa: F401 - import triggers the model load
            from retriever import CrossEncoderReranker
            if os.getenv("RAG_RETRIEVAL_MODE", "hybrid_rerank") == "hybrid_rerank":
                CrossEncoderReranker().ensure_loaded()
            print("[app] models warmed up", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            print(f"[app] warm-up failed: {type(exc).__name__}: {exc}", file=sys.stderr)

    import threading
    threading.Thread(target=_load, daemon=True).start()


if __name__ == "__main__":
    if os.getenv("RAG_WARMUP", "1") == "1":
        warm_up_models()
    app = build_demo()
    app.queue(default_concurrency_limit=2, max_size=16).launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        theme=gr.themes.Soft(),
        show_error=False,
    )
