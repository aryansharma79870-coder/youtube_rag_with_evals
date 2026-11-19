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
            history.append({
                "role": "assistant",
                "content": render_answer(result, session.video_id,
                                         show_metrics=config.show_metrics),
            })
            return history, "", session_status(session, config, client_id)
        except Exception as exc:  # noqa: BLE001
            print(f"[app] ask failed: {type(exc).__name__}: {exc}")
            history.append({
                "role": "assistant",
                "content": f"**Could not answer that.**\n\n{friendly_error(exc)}",
            })
            return history, question, _status_or_welcome(cache, video_id, client_id)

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
            feedback_options=None,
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

        load.click(
            fn=load_video,
            inputs=[url, client],
            outputs=[url, status, chatbot, question, send, new, state, client],
            api_name="load_video",
        )
        question.submit(
            fn=ask_video,
            inputs=[question, chatbot, state, client],
            outputs=[chatbot, question, status],
            api_name="ask",
        )
        send.click(
            fn=ask_video,
            inputs=[question, chatbot, state, client],
            outputs=[chatbot, question, status],
            api_name=False,
        )
        new.click(
            fn=new_video,
            inputs=[state, client],
            outputs=[url, status, chatbot, question, send, new, state, client],
            api_name=False,
        )
    return demo


if __name__ == "__main__":
    app = build_demo()
    app.queue(default_concurrency_limit=2, max_size=16).launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        theme=gr.themes.Soft(),
        show_error=False,
    )
