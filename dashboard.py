"""dashboard.py - the local Learning Assistant (Library, Chat, Research, Studio, Insights).

Layering: this file is only the UI. Every action goes through ``library.LibraryService``, which
derives the caller's authorised videos from SQLite, drives the shared RAG core and persists
results. Handlers resolve the user from the session *token* on every call (never from a value the
browser could tamper with), and failures are raised as ``gr.Error`` toasts so a failed action can
never replace good data on screen with an empty table or a fake success message.

Run::

    python dashboard.py          # -> http://127.0.0.1:7861   (GRADIO_SERVER_NAME to expose it)
"""
from __future__ import annotations

import functools
import os
import re
import sys
import threading
from typing import Any

import gradio as gr

from auth import AuthManager
from config import chroma_dir, env_bool
from corpus import VideoCorpus
from database import DB
from errors import UserFacingError
from library import LibraryService
from agent_tools import QuizQuestion, quiz_from_json, render_quiz
from rendering import (link_citations, moments_md, render_chat_answer, render_sources_md,
                       research_sources_md, sources_panel_html, trace_md, video_cards_html)
from service import conversation_history, friendly_error

PAGES = ["Library", "Chat", "Research", "Studio", "Insights"]
_MARKER = re.compile(r"\[(\d+)\]")
EMPTY_SOURCES = sources_panel_html([])


# One table drives both the logout reset and its wiring, so they can never drift apart.
RESET_VALUES: list[tuple[str, Any]] = [
    ("token", ""), ("auth_section", gr.update(visible=True)), ("main_section", gr.update(visible=False)),
    ("welcome", ""), ("auth_msg", ""), ("nav", gr.update(value="Library")),
    ("chatbot", []), ("active_conv", None), ("iids", {}), ("chat_scope", gr.update(choices=[], value=[])),
    ("chat_status", ""), ("chat_input", ""), ("sources_html", EMPTY_SOURCES),
    ("research_q", ""), ("research_out", ""), ("research_trace", ""), ("research_sources", ""),
    ("sg_video", gr.update(choices=[], value=None)), ("sg_note", ""), ("sg_out", ""),
    ("quiz_video", gr.update(choices=[], value=None)), ("quiz_out", ""), ("last_quiz", None), ("quiz_msg", ""),
    ("cmp_a", gr.update(choices=[], value=None)), ("cmp_b", gr.update(choices=[], value=None)), ("cmp_out", ""),
    ("moment_scope", gr.update(choices=[], value=[])), ("moment_out", ""),
    ("library_html", ""), ("add_status", ""), ("url_input", ""), ("remove_dd", gr.update(choices=[], value=None)),
    ("stats", ""), ("conv_dd", gr.update(choices=[], value=None)), ("research_dd", gr.update(choices=[], value=None)),
    ("quiz_dd", gr.update(choices=[], value=None)), ("guide_dd", gr.update(choices=[], value=None)),
    ("history_view", ""),
    ("notes_video", gr.update(choices=[], value=None)), ("notes_out", ""), ("notes_q", ""),
    ("notes_file", gr.update(value=None, visible=False)),
    ("plan_video", gr.update(choices=[], value=None)), ("plan_out", ""), ("plan_q", ""),
    ("plan_file", gr.update(value=None, visible=False)),
    ("cards_video", gr.update(choices=[], value=None)), ("cards_out", ""), ("cards_q", ""),
    ("cards_file", gr.update(value=None, visible=False)), ("cards_md_file", gr.update(value=None, visible=False)),
]

LIB_COMPONENTS = ["library_html", "remove_dd", "chat_scope", "sg_video", "quiz_video",
                  "cmp_a", "cmp_b", "moment_scope", "notes_video", "plan_video", "cards_video"]
ENTER_COMPONENTS = ["token", "auth_section", "main_section", "welcome", "auth_msg"] + LIB_COMPONENTS
HISTORY_COMPONENTS = ["stats", "conv_dd", "research_dd", "quiz_dd", "guide_dd"]


def never_raise(fn, n_outputs: int):
    """Wrap a handler so user-facing failures become a warning toast plus "no change".

    A handler that raises ``gr.Error`` aborts Gradio's event chain, so the "re-enable the button"
    step after it never runs and the button stays stuck on "Working…". Returning normally keeps
    the chain alive; the toast still tells the user what went wrong and no output is overwritten.
    """
    @functools.wraps(fn)
    def wrapper(*args):
        try:
            return fn(*args)
        except gr.Error as exc:
            gr.Warning(str(getattr(exc, "message", exc)))
            return tuple(gr.skip() for _ in range(n_outputs)) if n_outputs != 1 else gr.skip()
    return wrapper


class DashboardApp:
    def __init__(self, db: DB | None = None, corpus: VideoCorpus | None = None,
                 auth: AuthManager | None = None, library: LibraryService | None = None,
                 warm_on_login: bool = True) -> None:
        self.warm_on_login = warm_on_login
        self.db = db or (library.db if library else DB())
        self.corpus = corpus or (library.corpus if library else VideoCorpus(persist_directory=chroma_dir()))
        self.auth = auth or AuthManager()
        self.library = library or LibraryService(self.db, self.corpus)
        self.show_metrics = env_bool("RAG_SHOW_METRICS", False)
        self.c: dict[str, Any] = {}

    # ================================================================== helpers
    def _user(self, token: str | None) -> dict:
        user = self.auth.get_user(token)
        if not user:
            raise gr.Error("Your session expired. Please log in again.")
        return user

    @staticmethod
    def _toast(exc: BaseException):
        """Log internals to stderr, show only a safe message."""
        if not isinstance(exc, UserFacingError):
            print(f"[dashboard] {type(exc).__name__}: {exc}", file=sys.stderr)
        return gr.Error(friendly_error(exc))

    def _choices(self, user_id: str) -> list[tuple[str, str]]:
        return [((r.get("title") or r["video_id"])[:70], r["video_id"])
                for r in self.library.list_videos(user_id)]

    def _lib_updates(self, user_id: str) -> tuple:
        rows = self.library.list_videos(user_id)
        choices = [((r.get("title") or r["video_id"])[:70], r["video_id"]) for r in rows]
        out = []
        for name in LIB_COMPONENTS:            # one entry per LIB_COMPONENTS name, in order
            if name == "library_html":
                out.append(video_cards_html(rows))
            elif name == "remove_dd":
                out.append(gr.update(choices=choices, value=None))
            else:
                out.append(gr.update(choices=choices))
        return tuple(out)

    # ================================================================== auth / session
    def _enter(self, token: str, user: dict) -> tuple:
        # Warm this user's indexes in the background; asking also rehydrates lazily, so this is
        # only a latency optimisation, never a correctness requirement.
        if self.warm_on_login:
            threading.Thread(target=self.library.rehydrate, args=(user["user_id"],), daemon=True).start()
        return (token, gr.update(visible=False), gr.update(visible=True),
                f"**{user['username']}**", "", *self._lib_updates(user["user_id"]))

    def _auth_failed(self, message: str) -> tuple:
        return ("", gr.update(visible=True), gr.update(visible=False), "", f"❌ {message}",
                *[gr.skip() for _ in LIB_COMPONENTS])

    def login(self, email: str, password: str) -> tuple:
        token, err = self.auth.login(email, password, self.db)
        if not token:
            return self._auth_failed(err)
        return self._enter(token, self.auth.get_user(token))

    def register(self, email: str, username: str, password: str, confirm: str) -> tuple:
        token, err = self.auth.register(email, username, password, confirm, self.db)
        if not token:
            return self._auth_failed(err)
        return self._enter(token, self.auth.get_user(token))

    def restore(self, token: str) -> tuple:
        """Page load / refresh: resume a still-valid session, otherwise show the login card."""
        user = self.auth.get_user(token)
        if not user:
            return ("", gr.update(visible=True), gr.update(visible=False), "", "",
                    *[gr.skip() for _ in LIB_COMPONENTS])
        return self._enter(token, user)

    def logout(self, token: str) -> tuple:
        """H6: drop the server session and clear every piece of user-specific UI state."""
        self.auth.logout(token)
        return tuple(value for _, value in RESET_VALUES)

    def show_page(self, page: str) -> tuple:
        return tuple(gr.update(visible=(page == p)) for p in PAGES)

    # ================================================================== library
    def add_video(self, url: str, token: str) -> tuple:
        user = self._user(token)
        try:
            row = self.library.add_video(user["user_id"], url)
        except Exception as exc:  # noqa: BLE001
            raise self._toast(exc) from exc
        return (f"✅ Added **{row['title']}**", "", *self._lib_updates(user["user_id"]))

    def remove_video(self, video_id: str, token: str) -> tuple:
        user = self._user(token)
        if not video_id:
            raise gr.Error("Choose a video to remove.")
        if not self.library.remove_video(user["user_id"], video_id):
            raise gr.Error("That video is not in your library.")
        return (f"🗑️ Removed `{video_id}`", *self._lib_updates(user["user_id"]))

    def refresh_library(self, token: str) -> tuple:
        user = self._user(token)
        status = self.library.rehydrate(user["user_id"])
        problems = [f"`{v}`: {m}" for v, m in status.items() if m]
        note = "All videos are indexed." if not problems else "⚠️ Some videos could not be indexed:\n\n" + "\n".join(problems)
        return (note, *self._lib_updates(user["user_id"]))

    # ================================================================== chat
    def _metrics(self, ans) -> str:
        if not self.show_metrics:
            return ""
        return f"{ans.latency_s:.1f}s · {ans.input_tokens} in / {ans.output_tokens} out tokens · ${ans.cost_usd:.6f}"

    def _verify_badge(self, answer: str, sources) -> str:
        """Claim-level faithfulness badge (one extra model call per answer)."""
        import time
        from verification import badge, verify_answer
        llm = self.library._llm
        if llm is None:
            from llm import get_llm
            llm = get_llm(max_output_tokens=400, timeout=30)
        try:
            return badge(verify_answer(answer, sources, llm=llm, deadline=time.monotonic() + 30))
        except Exception as exc:  # noqa: BLE001 - the badge must never break the answer
            print(f"[dashboard] verification failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return ""

    def send_chat(self, question: str, history: list | None, scope: list | None,
                  token: str, conv_id: str | None, iids: dict | None, escalate: bool = False,
                  verify: bool = False) -> tuple:
        user = self._user(token)
        question = (question or "").strip()
        history = list(history or [])
        iids = dict(iids or {})
        if not question:
            return history, "", "", gr.skip(), conv_id, iids
        prior = conversation_history(history)
        history.append({"role": "user", "content": question})
        try:
            if escalate:
                return self._send_escalating(user, question, history, scope, conv_id, iids, prior, verify)
            turn = self.library.ask(user["user_id"], question, conv_id, scope or None, prior)
        except Exception as exc:  # noqa: BLE001 - shown in the thread, input kept for a retry
            history.append({"role": "assistant", "content": f"**Could not answer that.**\n\n{friendly_error(exc)}"})
            if not isinstance(exc, UserFacingError):
                print(f"[dashboard] chat failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return history, question, "", gr.skip(), conv_id, iids
        ans = turn.answer
        content = render_chat_answer(ans.answer, ans.sources, ans.citations, self._metrics(ans))
        if verify and not ans.abstained:
            note = self._verify_badge(ans.answer, ans.sources)
            content += f"\n\n{note}" if note else ""
        history.append({"role": "assistant", "content": content})
        if getattr(ans, "interaction_id", None):
            iids[str(len(history) - 1)] = ans.interaction_id
        cited = (ans.citations or {}).get("markers") or None
        panel = sources_panel_html([] if ans.abstained else ans.sources, cited)
        n_cited = len(set(cited)) if cited else 0
        status = (f"{n_cited} cited · {len(ans.sources)} retrieved · {ans.latency_s:.1f}s"
                  if not ans.abstained else f"No supporting excerpt found · {ans.latency_s:.1f}s")
        return history, "", status, panel, turn.conversation_id, iids

    def _send_escalating(self, user, question, history, scope, conv_id, iids, prior, verify=False) -> tuple:
        conv_id, ans = self.library.ask_escalating(user["user_id"], question, conv_id, scope or None, prior)
        # with no scope chosen, tier 1 already searched the whole library: say so honestly
        label = "video_all" if (ans.tier == "video" and not scope) else ans.tier
        content = render_chat_answer(ans.answer, ans.sources, ans.citations, tier=label)
        if verify and ans.tier != "none":
            note = self._verify_badge(ans.answer, ans.sources)
            content += f"\n\n{note}" if note else ""
        history.append({"role": "assistant", "content": content})
        cited = (ans.citations or {}).get("markers") or None
        panel = sources_panel_html([] if ans.tier == "none" else ans.sources, cited)
        path = " > ".join(f"{a.tier}:{a.status}" for a in ans.attempts)
        return history, "", f"Answered from **{ans.tier}** · {ans.latency_s:.1f}s · {path}", panel, conv_id, iids

    def clear_chat(self) -> tuple:
        return [], "", None, {}, EMPTY_SOURCES, ""

    def open_conversation(self, conv_id: str, token: str) -> tuple:
        user = self._user(token)
        conv = self.library.get_conversation(user["user_id"], conv_id) if conv_id else None
        if conv is None:
            raise gr.Error("That conversation was not found.")
        history = []
        for m in conv["messages"]:
            content = m["content"]
            if m["role"] == "assistant":
                cited = [int(n) for n in _MARKER.findall(content)]
                content = render_chat_answer(content, m.get("sources", []),
                                             {"markers": cited,
                                              "abstained": "i don't know based on the video" in content.lower()})
            history.append({"role": m["role"], "content": content})
        last = next((m for m in reversed(conv["messages"])
                     if m["role"] == "assistant" and m.get("sources")), None)
        panel = (sources_panel_html(last["sources"], [int(n) for n in _MARKER.findall(last["content"])] or None)
                 if last else EMPTY_SOURCES)
        return history, conv["id"], f"Reopened “{conv['title']}”", panel, gr.update(value="Chat"), {}

    def record_feedback(self, iids: dict | None, evt: gr.LikeData):
        """M8: thumbs on a chat answer -> Level-4 feedback log (needs RAG_LOG=1 to have an id)."""
        index = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        iid = (iids or {}).get(str(index))
        if iid:
            from monitor import log_feedback
            log_feedback(iid, 1 if evt.liked else -1)
            gr.Info("Thanks - feedback recorded.")

    # ================================================================== research
    def run_research(self, question: str, use_web: bool, use_arxiv: bool, token: str) -> tuple:
        user = self._user(token)
        if not (question or "").strip():
            raise gr.Error("Enter a research question.")
        try:
            result, _ = self.library.research(user["user_id"], question, bool(use_web), bool(use_arxiv))
        except Exception as exc:  # noqa: BLE001
            raise self._toast(exc) from exc
        sources = research_sources_md(result.sources)
        return (result.answer, trace_md(result), sources or "_No external or video sources were cited._",
                *self._history_dropdowns(user["user_id"])[2:3])

    # ================================================================== studio
    def make_guide(self, video_id: str, refresh: bool, token: str) -> tuple:
        user = self._user(token)
        if not video_id:
            raise gr.Error("Choose a video first.")
        try:
            guide, cached = self.library.study_guide(user["user_id"], video_id, refresh=bool(refresh))
        except Exception as exc:  # noqa: BLE001
            raise self._toast(exc) from exc
        note = "*Loaded from your saved guides.*" if cached else "*Freshly generated and saved.*"
        return guide, note, self._history_dropdowns(user["user_id"])[4]

    def make_quiz(self, video_id: str, topic: str, n: int, reveal: bool, token: str) -> tuple:
        user = self._user(token)
        if not video_id:
            raise gr.Error("Choose a video first.")
        try:
            questions = self.library.quiz(user["user_id"], video_id, topic or "", int(n))
        except Exception as exc:  # noqa: BLE001
            raise self._toast(exc) from exc
        return render_quiz(questions, reveal=bool(reveal)), questions, f"{len(questions)} question(s) generated."

    def rerender_quiz(self, questions: list | None, reveal: bool) -> str:
        return render_quiz(questions, reveal=bool(reveal)) if questions else ""

    def save_quiz(self, video_id: str, topic: str, questions: list | None, token: str) -> tuple:
        user = self._user(token)
        try:
            self.library.save_quiz(user["user_id"], video_id or "", topic or "", questions or [])
        except Exception as exc:  # noqa: BLE001
            raise self._toast(exc) from exc
        return "✅ Quiz saved to your history.", self._history_dropdowns(user["user_id"])[3]

    def compare(self, topic: str, a: str, b: str, token: str) -> str:
        user = self._user(token)
        if not (topic or "").strip() or not a or not b:
            raise gr.Error("Pick two videos and enter a topic.")
        try:
            return self.library.compare(user["user_id"], topic.strip(), a, b)
        except Exception as exc:  # noqa: BLE001
            raise self._toast(exc) from exc

    def find_moments(self, query: str, scope: list | None, token: str) -> str:
        user = self._user(token)
        if not (query or "").strip():
            raise gr.Error("Enter something to search for.")
        try:
            return moments_md(self.library.search_moments(user["user_id"], query, 10, scope or None))
        except Exception as exc:  # noqa: BLE001
            raise self._toast(exc) from exc

    # ================================================================== learning artifacts
    def _export(self, filename: str, content: str) -> str:
        if not getattr(self, "_export_dir", None):
            import tempfile
            self._export_dir = tempfile.mkdtemp(prefix="ytrc_exports_")
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", filename)
        path = os.path.join(self._export_dir, safe)
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        return path

    def make_notes(self, video_id: str, token: str) -> tuple:
        from learning import notes_quality
        user = self._user(token)
        if not video_id:
            raise gr.Error("Choose a video first.")
        try:
            notes, _ = self.library.notes(user["user_id"], video_id)
        except Exception as exc:  # noqa: BLE001
            raise self._toast(exc) from exc
        q = notes_quality(notes)
        line = (f"{q['items']} notes · {q['timestamp_validity']:.0%} of timestamps valid · "
                f"covers {q['coverage@10']:.0%} of the video · {notes.dropped} invalid dropped")
        path = self._export(f"notes_{video_id}.md", notes.to_markdown())
        return notes.to_markdown(), line, gr.update(value=path, visible=True)

    def make_plan(self, video_id: str, token: str) -> tuple:
        from learning import plan_quality
        user = self._user(token)
        if not video_id:
            raise gr.Error("Choose a video first.")
        try:
            plan, _ = self.library.lesson_plan(user["user_id"], video_id)
        except Exception as exc:  # noqa: BLE001
            raise self._toast(exc) from exc
        q = plan_quality(plan)
        line = (f"{q['steps']} steps · {q['objectives']} objectives · ~{plan.minutes} min · "
                f"in order: {'yes' if q['in_order'] else 'no'} · {plan.dropped} invalid steps dropped")
        path = self._export(f"lesson_plan_{video_id}.md", plan.to_markdown())
        return plan.to_markdown(), line, gr.update(value=path, visible=True)

    def make_cards(self, video_id: str, token: str) -> tuple:
        from learning import deck_quality
        user = self._user(token)
        if not video_id:
            raise gr.Error("Choose a video first.")
        try:
            deck, _ = self.library.flashcards(user["user_id"], video_id)
        except Exception as exc:  # noqa: BLE001
            raise self._toast(exc) from exc
        q = deck_quality(deck)
        line = (f"{q['cards']} cards · {deck.dropped} invalid and {deck.duplicates} duplicates dropped · "
                f"covers {q['coverage@10']:.0%} of the video")
        tsv = self._export(f"anki_{video_id}.tsv", deck.to_anki_tsv())
        md = self._export(f"flashcards_{video_id}.md", deck.to_markdown())
        return (deck.to_markdown(), line, gr.update(value=tsv, visible=True),
                gr.update(value=md, visible=True))

    # ================================================================== insights / history
    def _history_dropdowns(self, user_id: str) -> tuple:
        convs = [(f"{c['title'][:50]} · {c['updated_at'][:16]}", c["id"])
                 for c in self.db.get_user_conversations(user_id)]
        research = [(f"{r['question'][:50]} · {r['created_at'][:10]}", r["id"])
                    for r in self.db.get_user_research(user_id)]
        quizzes = [(f"{q['video_id']} · {q['topic'] or 'general'} · {q['created_at'][:10]}", q["id"])
                   for q in self.db.get_user_quizzes(user_id)]
        guides = [(f"{g['video_id']} · {g['created_at'][:10]}", g["video_id"])
                  for g in self.db.get_user_study_guides(user_id)]
        return (gr.update(choices=convs), gr.update(choices=research), gr.update(choices=research),
                gr.update(choices=quizzes), gr.update(choices=guides))

    def load_history(self, token: str) -> tuple:
        user = self.auth.get_user(token)
        if not user:                       # e.g. right after logout: stay quiet, nothing to load
            return tuple(gr.skip() for _ in HISTORY_COMPONENTS)
        s = self.db.user_stats(user["user_id"])
        stats = ("| Videos | Conversations | Research | Quizzes | Study guides | Notes, plans & cards |\n"
                 "|:--:|:--:|:--:|:--:|:--:|:--:|\n"
                 f"| **{s['videos']}** | **{s['conversations']}** | **{s['research']}** "
                 f"| **{s['quizzes']}** | **{s['study_guides']}** | **{s['artifacts']}** |")
        dd = self._history_dropdowns(user["user_id"])
        return stats, dd[0], dd[1], dd[3], dd[4]

    def open_research(self, research_id: str, token: str) -> str:
        user = self._user(token)
        row = self.db.get_research(research_id, user["user_id"]) if research_id else None
        if row is None:
            raise gr.Error("That research session was not found.")
        calls = "\n".join(f"{i}. {'✓' if c.get('ok', True) else '✗'} `{c.get('tool')}`"
                          for i, c in enumerate(row["tool_calls"], 1))
        return (f"### {row['question']}\n\n{row['answer']}\n\n**Sources**\n{research_sources_md(row['sources']) or '_none_'}"
                f"\n\n**Steps**\n{calls or '_none_'}\n\n*{row['latency_s']:.1f}s · ${row['cost_usd']:.5f}*")

    def open_quiz(self, quiz_id: str, token: str) -> tuple:
        user = self._user(token)
        row = self.db.get_quiz(quiz_id, user["user_id"]) if quiz_id else None
        if row is None:
            raise gr.Error("That quiz was not found.")
        questions = quiz_from_json(row["questions"])
        if not questions:
            raise gr.Error("This saved quiz is in an older format and cannot be shown.")
        return render_quiz(questions), questions, gr.update(value=row["video_id"]), "Saved quiz loaded."

    def open_guide(self, video_id: str, token: str) -> tuple:
        user = self._user(token)
        guide = self.db.get_study_guide(user["user_id"], video_id) if video_id else None
        if guide is None:
            raise gr.Error("That study guide was not found.")
        return guide, "*Loaded from your saved guides.*", gr.update(value=video_id)

    # ================================================================== layout
    def build(self) -> gr.Blocks:
        c = self.c
        with gr.Blocks(title="YouTube Research Copilot", fill_width=True) as demo:
            c["token"] = gr.BrowserState("", storage_key="ytrc_session")
            c["active_conv"] = gr.State(None)
            c["iids"] = gr.State({})
            c["last_quiz"] = gr.State(None)

            # ------------------------------------------------ auth card
            with gr.Group(visible=True, elem_classes="auth-card") as c["auth_section"]:
                gr.HTML('<div class="brand"><span class="logo">▶</span> YouTube Research Copilot</div>'
                        '<p class="tagline">Ask your videos anything - with citations you can click.</p>')
                c["auth_msg"] = gr.Markdown("")
                with gr.Tabs():
                    with gr.Tab("Log in"):
                        login_email = gr.Textbox(label="Email", placeholder="you@example.com")
                        login_pw = gr.Textbox(label="Password", type="password")
                        login_btn = gr.Button("Log in", variant="primary")
                    with gr.Tab("Create account"):
                        reg_email = gr.Textbox(label="Email", placeholder="you@example.com")
                        reg_user = gr.Textbox(label="Username")
                        reg_pw = gr.Textbox(label="Password (8+ characters)", type="password")
                        reg_confirm = gr.Textbox(label="Confirm password", type="password")
                        reg_btn = gr.Button("Create account", variant="primary")

            # ------------------------------------------------ app shell
            with gr.Row(visible=False, elem_classes="shell") as c["main_section"]:
                with gr.Column(scale=1, min_width=210, elem_classes="sidenav"):
                    gr.HTML('<div class="brand sm"><span class="logo">▶</span> Research Copilot</div>')
                    c["nav"] = gr.Radio(PAGES, value="Library", show_label=False, container=False,
                                        elem_classes="nav-radio")
                    c["welcome"] = gr.Markdown("", elem_classes="who")
                    logout_btn = gr.Button("Log out", size="sm", variant="secondary")

                with gr.Column(scale=5, elem_classes="content"):
                    # ---- Library
                    with gr.Group(visible=True) as page_library:
                        gr.Markdown("## Library\nVideos you add are indexed once and stay available after restarts.")
                        with gr.Row():
                            c["url_input"] = gr.Textbox(label="YouTube link", scale=5,
                                                        placeholder="https://www.youtube.com/watch?v=…")
                            add_btn = gr.Button("Add video", variant="primary", scale=1)
                        c["add_status"] = gr.Markdown("")
                        c["library_html"] = gr.HTML("")
                        with gr.Row():
                            c["remove_dd"] = gr.Dropdown(label="Remove a video", choices=[], scale=4)
                            remove_btn = gr.Button("Remove", variant="stop", scale=1)
                            refresh_btn = gr.Button("Check indexes", scale=1)

                    # ---- Chat
                    with gr.Group(visible=False) as page_chat:
                        gr.Markdown("## Chat\nAsk across your library. Leave the scope empty to use all your videos.")
                        with gr.Row():
                            c["chat_scope"] = gr.Dropdown(label="Scope", multiselect=True, choices=[], scale=4,
                                                          info="Optional: limit the question to specific videos")
                            c["escalate"] = gr.Checkbox(label="Search wider if needed", value=True, scale=1,
                                                        info="Other videos, then related videos, then the web")
                            c["verify"] = gr.Checkbox(label="Check claims", value=True, scale=1,
                                                      info="Verify each sentence against its cited excerpt")
                        with gr.Row():
                            with gr.Column(scale=3):
                                c["chatbot"] = gr.Chatbot(label="Conversation", height=400, layout="bubble",
                                                          feedback_options=["Like", "Dislike"],
                                                          buttons=["copy"], sanitize_html=True,
                                                          placeholder="Your conversation will appear here.")
                            with gr.Column(scale=2):
                                gr.Markdown("**Sources**")
                                c["sources_html"] = gr.HTML(EMPTY_SOURCES)
                        with gr.Row():
                            c["chat_input"] = gr.Textbox(label="Your question", scale=5, lines=1,
                                                         placeholder="Ask anything about your videos…")
                            send_btn = gr.Button("Send", variant="primary", scale=1)
                        with gr.Row():
                            clear_btn = gr.Button("New conversation", size="sm")
                            c["chat_status"] = gr.Markdown("")

                    # ---- Research
                    with gr.Group(visible=False) as page_research:
                        gr.Markdown("## Deep research\nA bounded agent plans, calls tools (your library, web, ArXiv) and synthesises a cited answer.")
                        c["research_q"] = gr.Textbox(label="Research question", lines=3)
                        with gr.Row():
                            use_web = gr.Checkbox(label="Web search", value=True)
                            use_arxiv = gr.Checkbox(label="ArXiv", value=True)
                            research_btn = gr.Button("Run research", variant="primary")
                        c["research_out"] = gr.Markdown("")
                        with gr.Accordion("How I answered (steps, cost)", open=False):
                            c["research_trace"] = gr.Markdown("")
                        with gr.Accordion("Sources", open=True):
                            c["research_sources"] = gr.Markdown("")

                    # ---- Studio
                    with gr.Group(visible=False) as page_studio:
                        gr.Markdown("## Studio")
                        with gr.Tabs():
                            with gr.Tab("Study guide"):
                                c["sg_video"] = gr.Dropdown(label="Video", choices=[])
                                with gr.Row():
                                    sg_btn = gr.Button("Generate / load guide", variant="primary")
                                    sg_refresh = gr.Checkbox(label="Regenerate even if saved", value=False)
                                c["sg_note"] = gr.Markdown("")
                                c["sg_out"] = gr.Markdown("")
                            with gr.Tab("Quiz"):
                                c["quiz_video"] = gr.Dropdown(label="Video", choices=[])
                                quiz_topic = gr.Textbox(label="Topic (optional)")
                                with gr.Row():
                                    quiz_n = gr.Slider(3, 15, value=5, step=1, label="Questions")
                                    quiz_reveal = gr.Checkbox(label="Show answers", value=True)
                                with gr.Row():
                                    quiz_btn = gr.Button("Generate quiz", variant="primary")
                                    quiz_save = gr.Button("Save quiz")
                                c["quiz_msg"] = gr.Markdown("")
                                c["quiz_out"] = gr.Markdown("")
                            with gr.Tab("Compare"):
                                cmp_topic = gr.Textbox(label="Topic")
                                with gr.Row():
                                    c["cmp_a"] = gr.Dropdown(label="Video A", choices=[])
                                    c["cmp_b"] = gr.Dropdown(label="Video B", choices=[])
                                cmp_btn = gr.Button("Compare", variant="primary")
                                c["cmp_out"] = gr.Markdown("")
                            with gr.Tab("Moment search"):
                                moment_q = gr.Textbox(label="What are you looking for?")
                                c["moment_scope"] = gr.Dropdown(label="Scope", multiselect=True, choices=[])
                                moment_btn = gr.Button("Find moments", variant="primary")
                                c["moment_out"] = gr.Markdown("")
                            with gr.Tab("Notes"):
                                c["notes_video"] = gr.Dropdown(label="Video", choices=[])
                                notes_btn = gr.Button("Generate notes", variant="primary")
                                c["notes_q"] = gr.Markdown("")
                                c["notes_file"] = gr.DownloadButton("Download .md", visible=False)
                                c["notes_out"] = gr.Markdown("")
                            with gr.Tab("Lesson plan"):
                                c["plan_video"] = gr.Dropdown(label="Video", choices=[])
                                plan_btn = gr.Button("Build lesson plan", variant="primary")
                                c["plan_q"] = gr.Markdown("")
                                c["plan_file"] = gr.DownloadButton("Download .md", visible=False)
                                c["plan_out"] = gr.Markdown("")
                            with gr.Tab("Flashcards"):
                                c["cards_video"] = gr.Dropdown(label="Video", choices=[])
                                cards_btn = gr.Button("Make flashcards", variant="primary")
                                c["cards_q"] = gr.Markdown("")
                                with gr.Row():
                                    c["cards_file"] = gr.DownloadButton("Download for Anki (.tsv)", visible=False)
                                    c["cards_md_file"] = gr.DownloadButton("Download .md", visible=False)
                                c["cards_out"] = gr.Markdown("")

                    # ---- Insights
                    with gr.Group(visible=False) as page_insights:
                        gr.Markdown("## Insights")
                        c["stats"] = gr.Markdown("")
                        with gr.Row():
                            with gr.Column():
                                c["conv_dd"] = gr.Dropdown(label="Conversations", choices=[])
                                open_conv_btn = gr.Button("Reopen in Chat", size="sm")
                            with gr.Column():
                                c["research_dd"] = gr.Dropdown(label="Research sessions", choices=[])
                                open_research_btn = gr.Button("View", size="sm")
                            with gr.Column():
                                c["quiz_dd"] = gr.Dropdown(label="Saved quizzes", choices=[])
                                open_quiz_btn = gr.Button("Open in Studio", size="sm")
                            with gr.Column():
                                c["guide_dd"] = gr.Dropdown(label="Study guides", choices=[])
                                open_guide_btn = gr.Button("Open in Studio", size="sm")
                        c["history_view"] = gr.Markdown("")

            pages = [page_library, page_chat, page_research, page_studio, page_insights]
            t = c["token"]

            def pick(*names):
                return [c[n] for n in names]

            def guarded(button, fn, inputs, outputs, label="Working…", **kw):
                """Disable ``button`` while ``fn`` runs and always re-enable it (even if fn errors)."""
                original = button.value
                fn = never_raise(fn, len(outputs))
                button.click(lambda: gr.update(value=label, interactive=False), None, [button], queue=False
                             ).then(fn, inputs, outputs, **kw
                                    ).then(lambda: gr.update(value=original, interactive=True), None, [button],
                                           queue=False)

            # ---- auth wiring
            enter = pick(*ENTER_COMPONENTS)
            login_btn.click(self.login, [login_email, login_pw], enter)
            login_pw.submit(self.login, [login_email, login_pw], enter)
            reg_btn.click(self.register, [reg_email, reg_user, reg_pw, reg_confirm], enter)
            reg_confirm.submit(self.register, [reg_email, reg_user, reg_pw, reg_confirm], enter)
            demo.load(self.restore, [t], enter,
                      js="(t) => { document.body.classList.add('dark'); return [t]; }")
            logout_btn.click(self.logout, [t], pick(*[n for n, _ in RESET_VALUES]))
            c["nav"].change(self.show_page, [c["nav"]], pages).then(
                self.load_history, [t], pick(*HISTORY_COMPONENTS), show_progress="hidden")

            # ---- library
            lib = pick(*LIB_COMPONENTS)
            guarded(add_btn, self.add_video, [c["url_input"], t], pick("add_status", "url_input") + lib,
                    "Indexing…")
            c["url_input"].submit(self.add_video, [c["url_input"], t], pick("add_status", "url_input") + lib)
            guarded(remove_btn, self.remove_video, [c["remove_dd"], t], pick("add_status") + lib)
            guarded(refresh_btn, self.refresh_library, [t], pick("add_status") + lib, "Checking…")

            # ---- chat
            chat_in = [c["chat_input"], c["chatbot"], c["chat_scope"], t, c["active_conv"], c["iids"],
                       c["escalate"], c["verify"]]
            chat_out = pick("chatbot", "chat_input", "chat_status", "sources_html", "active_conv", "iids")
            guarded(send_btn, self.send_chat, chat_in, chat_out, "Thinking…")
            c["chat_input"].submit(self.send_chat, chat_in, chat_out)
            clear_btn.click(self.clear_chat, None,
                            pick("chatbot", "chat_input", "active_conv", "iids", "sources_html", "chat_status"))
            c["chatbot"].like(self.record_feedback, [c["iids"]], None)

            # ---- research
            guarded(research_btn, self.run_research, [c["research_q"], use_web, use_arxiv, t],
                    pick("research_out", "research_trace", "research_sources", "research_dd"), "Researching…")

            # ---- studio
            guarded(sg_btn, self.make_guide, [c["sg_video"], sg_refresh, t],
                    pick("sg_out", "sg_note", "guide_dd"), "Generating…")
            guarded(quiz_btn, self.make_quiz, [c["quiz_video"], quiz_topic, quiz_n, quiz_reveal, t],
                    pick("quiz_out", "last_quiz", "quiz_msg"), "Generating…")
            quiz_reveal.change(self.rerender_quiz, [c["last_quiz"], quiz_reveal], [c["quiz_out"]])
            quiz_save.click(self.save_quiz, [c["quiz_video"], quiz_topic, c["last_quiz"], t],
                            pick("quiz_msg", "quiz_dd"))
            guarded(cmp_btn, self.compare, [cmp_topic, c["cmp_a"], c["cmp_b"], t], [c["cmp_out"]], "Comparing…")
            guarded(moment_btn, self.find_moments, [moment_q, c["moment_scope"], t], [c["moment_out"]],
                    "Searching…")
            guarded(notes_btn, self.make_notes, [c["notes_video"], t],
                    pick("notes_out", "notes_q", "notes_file"), "Writing notes…")
            guarded(plan_btn, self.make_plan, [c["plan_video"], t],
                    pick("plan_out", "plan_q", "plan_file"), "Planning…")
            guarded(cards_btn, self.make_cards, [c["cards_video"], t],
                    pick("cards_out", "cards_q", "cards_file", "cards_md_file"), "Making cards…")

            # ---- insights
            open_conv_btn.click(self.open_conversation, [c["conv_dd"], t],
                                pick("chatbot", "active_conv", "chat_status", "sources_html", "nav", "iids"))
            open_research_btn.click(self.open_research, [c["research_dd"], t], [c["history_view"]])
            open_quiz_btn.click(self.open_quiz, [c["quiz_dd"], t],
                                pick("quiz_out", "last_quiz", "quiz_video", "quiz_msg"))
            open_guide_btn.click(self.open_guide, [c["guide_dd"], t], pick("sg_out", "sg_note", "sg_video"))
        return demo


def build_dashboard(app: DashboardApp | None = None) -> gr.Blocks:
    return (app or DashboardApp()).build()


THEME = gr.themes.Base(
    primary_hue="indigo", neutral_hue="zinc", radius_size="md",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
)

CSS = """
:root { --bg:#0b0b0f; --panel:#12121a; --line:#23232f; --text:#e7e7ee; --muted:#8b8b9e; --accent:#7c83ff; }
body, .gradio-container { background: var(--bg) !important; color: var(--text); }
footer { display: none !important; }
.auth-card { max-width: 440px; margin: 7vh auto; padding: 0 !important; background: transparent !important;
  border: 0 !important; box-shadow: none !important; }
.auth-card > * { border-radius: 14px; }
.content a, .prose a, .message a, .md a { color: #a5acff !important; text-decoration: underline; }
.brand { font-weight: 650; font-size: 20px; letter-spacing: -.01em; }
.brand.sm { font-size: 15px; margin-bottom: 14px; }
.logo { display:inline-flex; width:26px; height:26px; align-items:center; justify-content:center;
  background: var(--accent); color:#fff; border-radius:7px; font-size:12px; margin-right:6px; }
.tagline { color: var(--muted); margin: 6px 0 16px; }
.shell { gap: 0; min-height: 92vh; flex-wrap: nowrap; }
.sidenav { position: sticky; top: 0; align-self: flex-start; height: 100vh; padding: 18px 12px;
  border-right: 1px solid var(--line); background: var(--panel); }
.content { padding: 22px 28px; max-width: 1180px; width: 100%; }
.nav-radio label { width: 100%; padding: 8px 12px; border-radius: 8px; border: 0 !important;
  background: transparent !important; color: var(--muted); cursor: pointer; }
.nav-radio label:hover { background: #1b1b27 !important; color: var(--text); }
.nav-radio label.selected { background: #1f2040 !important; color: #fff; }
.nav-radio input { display: none; }
.who { color: var(--muted); font-size: 13px; margin-top: 10px; }
.vgrid { display:grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap:14px; margin: 8px 0 14px; }
.vcard { background: var(--panel); border:1px solid var(--line); border-radius:12px; overflow:hidden; }
.vcard img, .thumb-ph { width:100%; aspect-ratio:16/9; object-fit:cover; background:#1b1b27; display:block; }
.vmeta { padding:10px 12px; display:flex; flex-direction:column; gap:5px; font-size:13px; }
.vmeta b { font-size:14px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.vmeta span { color: var(--muted); }
.vmeta a { color: var(--muted); font-family: var(--font-mono); font-size:11px; }
.chip { display:inline-block; width:fit-content; padding:2px 8px; border-radius:999px; font-size:11px; }
.chip.ok { background:#10301f; color:#5be39b; } .chip.idle { background:#2a2a38; color:var(--muted); }
.src-list { display:flex; flex-direction:column; gap:8px; max-height:480px; overflow:auto; }
.src-card { display:flex; gap:10px; padding:10px; background:var(--panel); border:1px solid var(--line);
  border-radius:10px; color:var(--text); text-decoration:none; }
.src-card:hover { border-color: var(--accent); }
.src-n { flex:none; width:22px; height:22px; border-radius:6px; background:#1f2040; color:#aab0ff;
  display:flex; align-items:center; justify-content:center; font-size:12px; }
.src-body { display:flex; flex-direction:column; font-size:12.5px; gap:2px; }
.src-body em { color: var(--accent); font-style: normal; } .src-body span { color: var(--muted); }
.empty-state { padding: 28px; text-align:center; color: var(--muted); border:1px dashed var(--line);
  border-radius: 12px; }
ul.options, .options { background: var(--panel) !important; border: 1px solid var(--line) !important;
  border-radius: 10px; z-index: 1000 !important; box-shadow: 0 10px 30px rgba(0,0,0,.5); }
ul.options li:hover, ul.options li.active { background: #1f2040 !important; }
/* The open menu is position:fixed inside its block; later blocks (e.g. the button below) paint on
   top unless the block holding an open dropdown is lifted into a higher stacking layer. */
.block:has(div.options), .form:has(div.options) { z-index: 1000 !important; position: relative;
  overflow: visible !important; }
ul.option-list li.item:hover, ul.option-list li.item.active { background: #1f2040 !important; }
@media (max-width: 800px) { .shell { flex-wrap: wrap; } .sidenav { height:auto; position:static; width:100%; }
  .content { padding: 14px; } }
"""


if __name__ == "__main__":
    demo = build_dashboard()
    demo.queue(default_concurrency_limit=4, max_size=32).launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("DASHBOARD_PORT", "7861")),
        theme=THEME, css=CSS, show_error=False,
        inbrowser=env_bool("DASHBOARD_OPEN_BROWSER", True),
    )
