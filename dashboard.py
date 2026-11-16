"""dashboard.py — Full Gradio dashboard for the YouTube AI Learning Assistant.

Features
--------
* Authentication  — login / register with hashed passwords (bcrypt via database.py)
* 📚 My Library   — add / remove YouTube videos, per-user corpus
* 💬 Ask & Chat   — multi-turn RAG chat over the user's videos
* 🔬 Research     — agentic deep-research with web + ArXiv tools
* 📖 Study Guide  — auto-generated study guides with caching
* 🧠 Quiz         — AI-generated quizzes, saveable to history
* ⚖️  Compare     — side-by-side comparison of two videos on a topic
* 🔍 Moments      — semantic search for timestamps across the library
* 🌐 Web & ArXiv  — standalone external search tools
* 📊 History      — user stats + recent conversations / research / quizzes

Run::

    python dashboard.py          # → http://localhost:7861
"""
from __future__ import annotations

import gradio as gr

from agent import AgentConfig, LearningAgent
from agent_tools import (
    arxiv_search_tool,
    compare_videos_tool,
    generate_quiz_tool,
    generate_study_guide_tool,
    search_corpus_tool,
    web_search_tool,
)
from auth import get_user, login, logout, register
from corpus import VideoCorpus
from database import DB

# ---------------------------------------------------------------------------
# Global singletons
# ---------------------------------------------------------------------------

db = DB()
corpus = VideoCorpus()


# ---------------------------------------------------------------------------
# Auth handlers
# ---------------------------------------------------------------------------

def handle_login(email: str, password: str):
    token, err = login(email, password, db)
    if not token:
        return (
            None, None,
            gr.update(visible=True), gr.update(visible=False),
            "", f"❌ {err}", [],
        )
    user = get_user(token)
    rows = _library_rows(user["user_id"])
    return (
        token, user,
        gr.update(visible=False), gr.update(visible=True),
        f"Welcome back, **{user['username']}**! 👋", "", rows,
    )


def handle_register(email: str, username: str, password: str, confirm: str):
    token, err = register(email, username, password, confirm, db)
    if not token:
        return (
            None, None,
            gr.update(visible=True), gr.update(visible=False),
            "", f"❌ {err}", [],
        )
    user = get_user(token)
    return (
        token, user,
        gr.update(visible=False), gr.update(visible=True),
        f"🎉 Welcome, **{user['username']}**! Your account is ready.", "", [],
    )


def handle_logout(token: str):
    logout(token)
    return None, None, gr.update(visible=True), gr.update(visible=False), []


# ---------------------------------------------------------------------------
# Library handlers
# ---------------------------------------------------------------------------

def _library_rows(user_id: str):
    videos = db.get_user_videos(user_id)
    out = []
    for v in videos:
        dur = float(v.get("duration_s") or 0)
        dur_str = f"{int(dur // 60)}m {int(dur % 60):02d}s"
        added = str(v.get("added_at") or "")[:10]
        out.append([v.get("video_id", ""), v.get("title") or "(no title)", dur_str, added])
    return out


def handle_add_video(url: str, user: dict | None):
    if not user:
        return "❌ Not logged in", [], url
    url = (url or "").strip()
    if not url:
        return "⚠️ Please enter a YouTube URL", [], url
    try:
        meta = corpus.add_video(url)
        db.add_user_video(
            user["user_id"], meta.video_id,
            getattr(meta, "title", ""),
            getattr(meta, "duration_s", 0),
            url,
        )
        rows = _library_rows(user["user_id"])
        return f"✅ Added **{meta.video_id}**", rows, ""
    except Exception as exc:  # noqa: BLE001
        return f"❌ {exc}", [], url


def handle_remove_video(video_id: str, user: dict | None):
    if not user:
        return "❌ Not logged in", [], video_id
    video_id = (video_id or "").strip()
    if not video_id:
        return "⚠️ Enter a Video ID to remove", [], ""
    db.remove_user_video(user["user_id"], video_id)
    try:
        corpus.remove_video(video_id)
    except KeyError:
        pass
    rows = _library_rows(user["user_id"])
    return f"🗑️ Removed **{video_id}**", rows, ""


def handle_refresh_library(user: dict | None):
    if not user:
        return []
    return _library_rows(user["user_id"])


# ---------------------------------------------------------------------------
# Chat handlers
# ---------------------------------------------------------------------------

def handle_chat(
    question: str,
    history: list,
    vid_filter: str,
    user: dict | None,
    conv_id: str | None,
):
    if not user:
        return history, question, "❌ Not logged in", conv_id
    question = (question or "").strip()
    if not question:
        return history, "", "", conv_id

    history = list(history or [])
    history.append({"role": "user", "content": question})

    # Determine which video IDs to scope the search to
    video_ids: list[str] | None = None
    if vid_filter and vid_filter.strip():
        video_ids = [v.strip() for v in vid_filter.split(",") if v.strip()]
    else:
        ids = db.get_user_video_ids(user["user_id"])
        video_ids = ids if ids else None

    # Check if there are any videos in corpus
    if not video_ids and not corpus.list_videos():
        reply = (
            "⚠️ Your library is currently empty!\n\n"
            "Please navigate to the **📚 My Library** tab and add at least one YouTube video."
        )
        history.append({"role": "assistant", "content": reply})
        return history, "", "No videos in library", conv_id

    try:
        ans = corpus.ask_corpus(question, k=6, video_ids=video_ids)
        reply = ans.answer
        status = f"⏱️ {ans.latency_s:.2f}s | 💰 ${ans.cost_usd:.5f}"
    except Exception as exc:  # noqa: BLE001
        reply = f"❌ Error: {exc}"
        status = "An error occurred"

    history.append({"role": "assistant", "content": reply})

    # Persist conversation
    if conv_id is None:
        conv = db.create_conversation(user["user_id"], video_ids or [], title=question[:60])
        conv_id = conv["id"]
    db.append_message(conv_id, "user", question)
    db.append_message(conv_id, "assistant", reply)

    return history, "", status, conv_id


def handle_clear_chat():
    return [], "", None


# ---------------------------------------------------------------------------
# Research handlers
# ---------------------------------------------------------------------------

def handle_research(question: str, use_web: bool, use_arxiv: bool, user: dict | None):
    if not user:
        return "❌ Not logged in", ""
    question = (question or "").strip()
    if not question:
        return "⚠️ Enter a research question", ""
    agent = LearningAgent(
        corpus,
        AgentConfig(enable_web_search=use_web, enable_arxiv=use_arxiv, verbose=False),
    )
    try:
        result = agent.run(question)
        db.save_research(
            user["user_id"], question, result.answer,
            result.sources,
            [{"tool": tc.tool_name, "args": tc.args} for tc in result.tool_calls],
            result.total_latency_s, result.cost_usd,
        )
        tools_md = (
            f"**Tools used:** {', '.join(tc.tool_name for tc in result.tool_calls)} "
            f"| ⏱️ {result.total_latency_s:.1f}s | 💰 ${result.cost_usd:.5f}"
        )
        return result.answer, tools_md
    except Exception as exc:  # noqa: BLE001
        return f"❌ Research failed: {exc}", ""


# ---------------------------------------------------------------------------
# Study Guide handlers
# ---------------------------------------------------------------------------

def handle_study_guide(video_id: str, user: dict | None):
    if not user:
        return "❌ Not logged in", ""
    video_id = (video_id or "").strip()
    if not video_id:
        return "⚠️ Enter a Video ID", ""
    cached = db.get_study_guide(user["user_id"], video_id)
    if cached:
        return cached, "*(loaded from cache)*"
    try:
        guide = generate_study_guide_tool(corpus, video_id)
        db.save_study_guide(user["user_id"], video_id, guide)
        return guide, "*(freshly generated and cached)*"
    except Exception as exc:  # noqa: BLE001
        return f"❌ Error: {exc}", ""


# ---------------------------------------------------------------------------
# Quiz handlers
# ---------------------------------------------------------------------------

def handle_quiz(video_id: str, topic: str, n: int, user: dict | None):
    if not user:
        return "❌ Not logged in", ""
    video_id = (video_id or "").strip()
    if not video_id:
        return "⚠️ Enter a Video ID", ""
    try:
        q = generate_quiz_tool(corpus, video_id, topic or "", int(n))
        return q, q
    except Exception as exc:  # noqa: BLE001
        return f"❌ Error: {exc}", ""


def handle_save_quiz(video_id: str, topic: str, quiz_text: str, user: dict | None):
    if not user:
        return "❌ Not logged in"
    if not quiz_text or not quiz_text.strip():
        return "⚠️ Generate a quiz first"
    db.save_quiz(user["user_id"], (video_id or "").strip(), topic or "", quiz_text)
    return "✅ Quiz saved to history!"


# ---------------------------------------------------------------------------
# Compare handler
# ---------------------------------------------------------------------------

def handle_compare(topic: str, vid_a: str, vid_b: str, user: dict | None):
    if not user:
        return "❌ Not logged in"
    if not topic or not vid_a or not vid_b:
        return "⚠️ Please fill in topic and both video IDs"
    try:
        return compare_videos_tool(corpus, topic.strip(), vid_a.strip(), vid_b.strip())
    except Exception as exc:  # noqa: BLE001
        return f"❌ Error: {exc}"


# ---------------------------------------------------------------------------
# Moment Search handler
# ---------------------------------------------------------------------------

def handle_moments(query: str, vid_filter: str, user: dict | None):
    if not user:
        return "❌ Not logged in"
    query = (query or "").strip()
    if not query:
        return "⚠️ Enter a search query"
    video_ids: list[str] | None = None
    if vid_filter and vid_filter.strip():
        video_ids = [v.strip() for v in vid_filter.split(",") if v.strip()]
    else:
        ids = db.get_user_video_ids(user["user_id"])
        video_ids = ids if ids else None
    try:
        return search_corpus_tool(corpus, query, k=10, video_ids=video_ids)
    except Exception as exc:  # noqa: BLE001
        return f"❌ Error: {exc}"


# ---------------------------------------------------------------------------
# Web / ArXiv handlers
# ---------------------------------------------------------------------------

def handle_web_search(query: str):
    query = (query or "").strip()
    if not query:
        return "⚠️ Enter a search query"
    try:
        return web_search_tool(query)
    except Exception as exc:  # noqa: BLE001
        return f"❌ Error: {exc}"


def handle_arxiv(query: str):
    query = (query or "").strip()
    if not query:
        return "⚠️ Enter a search query"
    try:
        return arxiv_search_tool(query)
    except Exception as exc:  # noqa: BLE001
        return f"❌ Error: {exc}"


# ---------------------------------------------------------------------------
# History handler
# ---------------------------------------------------------------------------

def handle_load_history(user: dict | None):
    if not user:
        return "Not logged in", [], [], []
    stats = db.user_stats(user["user_id"])
    stats_md = (
        f"### 📊 Your Learning Stats\n\n"
        f"| 📚 Videos | 💬 Conversations | 🔬 Research | 🧠 Quizzes |\n"
        f"|:---------:|:----------------:|:-----------:|:---------:|\n"
        f"| **{stats['videos']}** | **{stats['conversations']}** "
        f"| **{stats['research']}** | **{stats['quizzes']}** |"
    )
    convs = [
        [c["id"][:8] + "…", c["title"][:50], c["updated_at"][:16]]
        for c in db.get_user_conversations(user["user_id"])
    ]
    res = [
        [r["question"][:60], r["created_at"][:10], f"${r['cost_usd']:.5f}"]
        for r in db.get_user_research(user["user_id"])
    ]
    quizzes = [
        [q["video_id"], q["topic"] or "(general)", q["created_at"][:10]]
        for q in db.get_user_quizzes(user["user_id"])
    ]
    return stats_md, convs, res, quizzes


# ---------------------------------------------------------------------------
# Dashboard layout
# ---------------------------------------------------------------------------

def build_dashboard() -> gr.Blocks:  # noqa: PLR0915 (many UI elements)
    with gr.Blocks(title="🎓 YouTube AI Learning Assistant") as demo:

        # ── Persistent state ──────────────────────────────────────────────
        auth_token  = gr.State(None)   # session token or None
        user_state  = gr.State(None)   # {"user_id", "username", "email"} or None
        active_conv = gr.State(None)   # current conversation id
        last_quiz   = gr.State("")     # quiz text for save button

        # ══════════════════════════════════════════════════════════════════
        # AUTH SECTION  (shown when logged out)
        # ══════════════════════════════════════════════════════════════════
        with gr.Group(visible=True, elem_classes="auth-card") as auth_section:
            gr.Markdown(
                "# 🎓 YouTube AI Learning Assistant\n"
                "> **Learn smarter** — add any YouTube video and ask AI anything about it."
            )
            with gr.Tabs():
                # ── Login tab ──
                with gr.Tab("🔐 Login"):
                    login_email    = gr.Textbox(label="Email", placeholder="you@example.com")
                    login_password = gr.Textbox(label="Password", type="password")
                    login_btn      = gr.Button("Login", variant="primary", size="lg")
                    login_msg      = gr.Markdown("")

                # ── Register tab ──
                with gr.Tab("📝 Register"):
                    reg_email    = gr.Textbox(label="Email", placeholder="you@example.com")
                    reg_username = gr.Textbox(label="Username")
                    reg_password = gr.Textbox(label="Password", type="password")
                    reg_confirm  = gr.Textbox(label="Confirm Password", type="password")
                    reg_btn      = gr.Button("Create Account", variant="primary", size="lg")
                    reg_msg      = gr.Markdown("")

        # ══════════════════════════════════════════════════════════════════
        # MAIN DASHBOARD  (shown when logged in)
        # ══════════════════════════════════════════════════════════════════
        with gr.Group(visible=False) as main_section:

            # ── Top bar ──
            with gr.Row(equal_height=True):
                gr.Markdown("# 🎓 YouTube AI Learning Assistant")
                welcome_msg = gr.Markdown("", scale=3)
                logout_btn  = gr.Button("🚪 Logout", size="sm", scale=0)

            with gr.Tabs() as tabs:

                # ─────────────────────────────────────────────────────────
                # TAB 1 — My Library
                # ─────────────────────────────────────────────────────────
                with gr.Tab("📚 My Library"):
                    gr.Markdown("### Add YouTube videos to your personal library")
                    with gr.Row():
                        video_url_input = gr.Textbox(
                            label="YouTube URL",
                            placeholder="https://www.youtube.com/watch?v=...",
                            scale=5,
                        )
                        add_video_btn = gr.Button("➕ Add Video", variant="primary", scale=1)
                    add_status = gr.Markdown("")

                    gr.Markdown("### Your Video Library")
                    video_table = gr.Dataframe(
                        headers=["Video ID", "Title", "Duration", "Added"],
                        datatype=["str", "str", "str", "str"],
                        interactive=False,
                        wrap=True,
                    )
                    with gr.Row():
                        remove_video_id = gr.Textbox(
                            label="Video ID to remove", scale=4,
                            placeholder="e.g. dQw4w9WgXcQ",
                        )
                        remove_btn      = gr.Button("🗑️ Remove", variant="stop", scale=1)
                    refresh_lib_btn = gr.Button("🔄 Refresh Library")

                # ─────────────────────────────────────────────────────────
                # TAB 2 — Ask & Chat
                # ─────────────────────────────────────────────────────────
                with gr.Tab("💬 Ask & Chat"):
                    gr.Markdown(
                        "Chat with AI about your videos. "
                        "Leave the filter blank to search **all your videos**."
                    )
                    chat_video_filter = gr.Textbox(
                        label="🎯 Scope to video IDs (comma-separated, leave blank for all)",
                        placeholder="dQw4w9WgXcQ, abc123, ...",
                    )
                    chatbot = gr.Chatbot(
                        label="Conversation",
                        height=440,
                        layout="bubble",
                    )
                    with gr.Row():
                        chat_input = gr.Textbox(
                            label="Your question",
                            placeholder="Ask anything about your videos…",
                            scale=5,
                            lines=1,
                        )
                        chat_send = gr.Button("Send ▶", variant="primary", scale=1)
                    with gr.Row():
                        chat_clear = gr.Button("🗑️ Clear chat")
                        chat_status = gr.Markdown("", scale=5)

                # ─────────────────────────────────────────────────────────
                # TAB 3 — Deep Research
                # ─────────────────────────────────────────────────────────
                with gr.Tab("🔬 Deep Research"):
                    gr.Markdown(
                        "### Agentic Research Mode\n"
                        "The AI agent decomposes your question, calls multiple tools "
                        "(corpus, web, ArXiv), and synthesises a comprehensive answer."
                    )
                    research_q = gr.Textbox(
                        label="Research Question",
                        lines=3,
                        placeholder=(
                            "e.g. Compare how AlphaFold works across both videos "
                            "and verify with the original paper"
                        ),
                    )
                    with gr.Row():
                        use_web   = gr.Checkbox(label="🌐 Web Search", value=True)
                        use_arxiv = gr.Checkbox(label="📄 ArXiv Papers", value=True)
                    research_btn = gr.Button("🔬 Run Research", variant="primary")
                    research_tools_used = gr.Markdown("")
                    research_output     = gr.Markdown("", label="Research Result")

                # ─────────────────────────────────────────────────────────
                # TAB 4 — Study Guide
                # ─────────────────────────────────────────────────────────
                with gr.Tab("📖 Study Guide"):
                    gr.Markdown(
                        "### Auto-generated Study Guide\n"
                        "Generates a structured study guide for a video and caches it "
                        "so subsequent loads are instant."
                    )
                    sg_video_id = gr.Textbox(
                        label="Video ID",
                        placeholder="e.g. dQw4w9WgXcQ",
                    )
                    sg_btn      = gr.Button("📖 Generate Study Guide", variant="primary")
                    sg_cache_note = gr.Markdown("")
                    sg_output     = gr.Markdown("")

                # ─────────────────────────────────────────────────────────
                # TAB 5 — Quiz
                # ─────────────────────────────────────────────────────────
                with gr.Tab("🧠 Quiz"):
                    gr.Markdown("### AI-Generated Quiz\nTest your knowledge on any video.")
                    quiz_video_id = gr.Textbox(
                        label="Video ID",
                        placeholder="e.g. dQw4w9WgXcQ",
                    )
                    quiz_topic = gr.Textbox(
                        label="Topic (optional)",
                        placeholder="Leave blank for a general quiz",
                    )
                    quiz_n   = gr.Slider(minimum=3, maximum=15, value=5, step=1,
                                         label="Number of Questions")
                    quiz_btn = gr.Button("🧠 Generate Quiz", variant="primary")
                    quiz_output   = gr.Markdown("")
                    with gr.Row():
                        quiz_save_btn = gr.Button("💾 Save Quiz to History")
                        quiz_save_msg = gr.Markdown("")

                # ─────────────────────────────────────────────────────────
                # TAB 6 — Compare Videos
                # ─────────────────────────────────────────────────────────
                with gr.Tab("⚖️ Compare"):
                    gr.Markdown(
                        "### Side-by-Side Video Comparison\n"
                        "Pick a topic and two video IDs — the AI explains what each "
                        "video says and highlights differences."
                    )
                    cmp_topic = gr.Textbox(
                        label="Topic to Compare",
                        placeholder="e.g. gradient descent",
                    )
                    with gr.Row():
                        cmp_vid_a = gr.Textbox(label="Video ID A", placeholder="dQw4w9WgXcQ")
                        cmp_vid_b = gr.Textbox(label="Video ID B", placeholder="abc123xyz")
                    cmp_btn    = gr.Button("⚖️ Compare Videos", variant="primary")
                    cmp_output = gr.Markdown("")

                # ─────────────────────────────────────────────────────────
                # TAB 7 — Moment Search
                # ─────────────────────────────────────────────────────────
                with gr.Tab("🔍 Moment Search"):
                    gr.Markdown(
                        "### Find Exact Moments\n"
                        "Semantic search across your library to surface the timestamps "
                        "where a concept is discussed."
                    )
                    moment_query      = gr.Textbox(
                        label="What do you want to find?",
                        placeholder="e.g. backpropagation explained from scratch",
                    )
                    moment_vid_filter = gr.Textbox(
                        label="Scope to video IDs (optional, comma-separated)",
                        placeholder="Leave blank to search all your videos",
                    )
                    moment_btn    = gr.Button("🔍 Find Moments", variant="primary")
                    moment_output = gr.Markdown("")

                # ─────────────────────────────────────────────────────────
                # TAB 8 — Web & ArXiv
                # ─────────────────────────────────────────────────────────
                with gr.Tab("🌐 Web & ArXiv"):
                    gr.Markdown(
                        "### External Knowledge Search\n"
                        "Search the web or ArXiv independently of your video library."
                    )
                    ext_query = gr.Textbox(
                        label="Search Query",
                        placeholder="e.g. transformer attention mechanism survey",
                    )
                    with gr.Row():
                        web_search_btn = gr.Button("🌐 Web Search", variant="primary")
                        arxiv_btn      = gr.Button("📄 ArXiv Papers", variant="secondary")
                    ext_output = gr.Markdown("")

                # ─────────────────────────────────────────────────────────
                # TAB 9 — History & Stats
                # ─────────────────────────────────────────────────────────
                with gr.Tab("📊 History"):
                    refresh_stats_btn = gr.Button("🔄 Refresh")
                    stats_panel       = gr.Markdown("")

                    gr.Markdown("### 💬 Recent Conversations")
                    conv_list = gr.Dataframe(
                        headers=["ID", "Title", "Updated"],
                        datatype=["str", "str", "str"],
                        interactive=False, wrap=True,
                    )
                    gr.Markdown("### 🔬 Recent Research")
                    research_list = gr.Dataframe(
                        headers=["Question", "Date", "Cost"],
                        datatype=["str", "str", "str"],
                        interactive=False, wrap=True,
                    )
                    gr.Markdown("### 🧠 Quiz History")
                    quiz_list = gr.Dataframe(
                        headers=["Video", "Topic", "Date"],
                        datatype=["str", "str", "str"],
                        interactive=False, wrap=True,
                    )

        # ══════════════════════════════════════════════════════════════════
        # EVENT WIRING
        # ══════════════════════════════════════════════════════════════════

        # Auth ─────────────────────────────────────────────────────────────
        login_btn.click(
            fn=handle_login,
            inputs=[login_email, login_password],
            outputs=[auth_token, user_state, auth_section, main_section,
                     welcome_msg, login_msg, video_table],
        )
        login_password.submit(
            fn=handle_login,
            inputs=[login_email, login_password],
            outputs=[auth_token, user_state, auth_section, main_section,
                     welcome_msg, login_msg, video_table],
        )

        reg_btn.click(
            fn=handle_register,
            inputs=[reg_email, reg_username, reg_password, reg_confirm],
            outputs=[auth_token, user_state, auth_section, main_section,
                     welcome_msg, reg_msg, video_table],
        )
        reg_confirm.submit(
            fn=handle_register,
            inputs=[reg_email, reg_username, reg_password, reg_confirm],
            outputs=[auth_token, user_state, auth_section, main_section,
                     welcome_msg, reg_msg, video_table],
        )

        logout_btn.click(
            fn=handle_logout,
            inputs=[auth_token],
            outputs=[auth_token, user_state, auth_section, main_section, video_table],
        )

        # Library ──────────────────────────────────────────────────────────
        add_video_btn.click(
            fn=handle_add_video,
            inputs=[video_url_input, user_state],
            outputs=[add_status, video_table, video_url_input],
        )
        video_url_input.submit(
            fn=handle_add_video,
            inputs=[video_url_input, user_state],
            outputs=[add_status, video_table, video_url_input],
        )
        remove_btn.click(
            fn=handle_remove_video,
            inputs=[remove_video_id, user_state],
            outputs=[add_status, video_table, remove_video_id],
        )
        refresh_lib_btn.click(
            fn=handle_refresh_library,
            inputs=[user_state],
            outputs=[video_table],
        )

        # Chat ─────────────────────────────────────────────────────────────
        chat_send.click(
            fn=handle_chat,
            inputs=[chat_input, chatbot, chat_video_filter, user_state, active_conv],
            outputs=[chatbot, chat_input, chat_status, active_conv],
        )
        chat_input.submit(
            fn=handle_chat,
            inputs=[chat_input, chatbot, chat_video_filter, user_state, active_conv],
            outputs=[chatbot, chat_input, chat_status, active_conv],
        )
        chat_clear.click(
            fn=handle_clear_chat,
            outputs=[chatbot, chat_status, active_conv],
        )

        # Research ─────────────────────────────────────────────────────────
        research_btn.click(
            fn=handle_research,
            inputs=[research_q, use_web, use_arxiv, user_state],
            outputs=[research_output, research_tools_used],
        )

        # Study Guide ──────────────────────────────────────────────────────
        sg_btn.click(
            fn=handle_study_guide,
            inputs=[sg_video_id, user_state],
            outputs=[sg_output, sg_cache_note],
        )

        # Quiz ─────────────────────────────────────────────────────────────
        quiz_btn.click(
            fn=handle_quiz,
            inputs=[quiz_video_id, quiz_topic, quiz_n, user_state],
            outputs=[quiz_output, last_quiz],
        )
        quiz_save_btn.click(
            fn=handle_save_quiz,
            inputs=[quiz_video_id, quiz_topic, last_quiz, user_state],
            outputs=[quiz_save_msg],
        )

        # Compare ──────────────────────────────────────────────────────────
        cmp_btn.click(
            fn=handle_compare,
            inputs=[cmp_topic, cmp_vid_a, cmp_vid_b, user_state],
            outputs=[cmp_output],
        )

        # Moments ──────────────────────────────────────────────────────────
        moment_btn.click(
            fn=handle_moments,
            inputs=[moment_query, moment_vid_filter, user_state],
            outputs=[moment_output],
        )

        # Web / ArXiv ──────────────────────────────────────────────────────
        web_search_btn.click(
            fn=handle_web_search,
            inputs=[ext_query],
            outputs=[ext_output],
        )
        arxiv_btn.click(
            fn=handle_arxiv,
            inputs=[ext_query],
            outputs=[ext_output],
        )

        # History ──────────────────────────────────────────────────────────
        refresh_stats_btn.click(
            fn=handle_load_history,
            inputs=[user_state],
            outputs=[stats_panel, conv_list, research_list, quiz_list],
        )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo = build_dashboard()
    theme = gr.themes.Soft(
        primary_hue="violet",
        secondary_hue="blue",
        neutral_hue="slate",
    )
    custom_css = """
    .tab-nav button { font-size: 15px !important; }
    .auth-card { max-width: 480px; margin: 60px auto; }
    footer { display: none !important; }
    """
    demo.queue(default_concurrency_limit=4).launch(
        server_name="0.0.0.0",
        server_port=7861,
        theme=theme,
        css=custom_css,
        show_error=True,
        inbrowser=True,
    )
