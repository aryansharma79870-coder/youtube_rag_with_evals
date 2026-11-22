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

PAGES = ["Library", "Ask", "Study", "Explore", "Research", "Progress"]


def guide_html(title: str, what: str, steps: list[str], tip: str = "") -> str:
    """The short 'what is this / how do I use it' panel at the top of every page."""
    items = "".join(f"<li>{st}</li>" for st in steps)
    tip_html = f'<p class="guide-tip"><b>Tip</b> {tip}</p>' if tip else ""
    return (f'<section class="guide"><h2>{title}</h2><p class="guide-what">{what}</p>'
            f'<ol class="guide-steps">{items}</ol>{tip_html}</section>')


def help_html(text: str) -> str:
    return f'<p class="tab-help">{text}</p>'


def stats_html(s: dict) -> str:
    cards = [("videos", "Videos", "in your library"), ("conversations", "Conversations", "questions asked"),
             ("study_guides", "Study guides", "one-page summaries"),
             ("artifacts", "Notes, plans & cards", "study material made"),
             ("quizzes", "Quizzes", "saved for practice"), ("research", "Research", "in-depth answers")]
    body = "".join(f'<div class="stat"><span class="stat-n" data-stat="{k}">{s.get(k, 0)}</span>'
                   f'<span class="stat-label">{label}</span><span class="stat-sub">{sub}</span></div>'
                   for k, label, sub in cards)
    return f'<div class="stats">{body}</div>'


def hero_html() -> str:
    return ('<div class="hero"><div class="mark">YR</div><h1>YouTube Research Copilot</h1>'
            '<p class="hero-sub">Turn any YouTube video into a study companion.</p>'
            '<ul class="hero-points">'
            '<li><b>Ask</b> questions and get answers that link to the exact moment in the video.</li>'
            '<li><b>Study</b> with notes, lesson plans, flashcards and quizzes made from the whole video.</li>'
            '<li><b>Trust</b> what you read: every sentence is checked against its source.</li>'
            '</ul></div>')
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
        return history, conv["id"], f"Reopened “{conv['title']}”", panel, gr.update(value="Ask"), {}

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
        stats = stats_html(s)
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

            # ------------------------------------------------ welcome / sign in
            with gr.Column(visible=True, elem_classes="auth-wrap") as c["auth_section"]:
                gr.HTML(hero_html())
                with gr.Group(elem_classes="auth-card"):
                    c["auth_msg"] = gr.Markdown("")
                    with gr.Tabs():
                        with gr.Tab("Sign in"):
                            login_email = gr.Textbox(label="Email", placeholder="you@example.com")
                            login_pw = gr.Textbox(label="Password", type="password")
                            login_btn = gr.Button("Sign in", variant="primary")
                        with gr.Tab("Create account"):
                            reg_email = gr.Textbox(label="Email", placeholder="you@example.com")
                            reg_user = gr.Textbox(label="Your name")
                            reg_pw = gr.Textbox(label="Password (at least 8 characters)", type="password")
                            reg_confirm = gr.Textbox(label="Type the password again", type="password")
                            reg_btn = gr.Button("Create account", variant="primary")

            # ------------------------------------------------ app
            with gr.Column(visible=False, elem_classes="app-shell") as c["main_section"]:
                with gr.Row(elem_classes="topbar", equal_height=True):
                    gr.HTML('<div class="brand"><span class="mark sm">YR</span>'
                            '<span>YouTube Research Copilot</span></div>', elem_classes="brand-wrap")
                    c["welcome"] = gr.Markdown("", elem_classes="who")
                    logout_btn = gr.Button("Sign out", size="sm", variant="secondary", elem_classes="signout",
                                           scale=0, min_width=96)
                c["nav"] = gr.Radio(PAGES, value="Library", show_label=False, container=False,
                                    elem_classes="nav")

                with gr.Column(elem_classes="page"):
                    # ---- Library
                    with gr.Group(visible=True, elem_classes="pane") as page_library:
                        gr.HTML(guide_html(
                            "Your library",
                            "Add the YouTube videos you want to learn from. Each video is prepared once "
                            "and then stays here, ready for asking questions and making study material.",
                            ["Paste a YouTube link. The video needs captions (most do).",
                             "Click <b>Add video</b>. The first time takes about half a minute.",
                             "Open <b>Ask</b>, <b>Study</b> or <b>Explore</b> to use it."],
                            "Your videos stay in your library after you close the app."))
                        with gr.Row(elem_classes="add-row"):
                            c["url_input"] = gr.Textbox(label="YouTube link", scale=5,
                                                        placeholder="https://www.youtube.com/watch?v=…")
                            add_btn = gr.Button("Add video", variant="primary", scale=1, min_width=140)
                        c["add_status"] = gr.Markdown("")
                        gr.HTML('<h3 class="section-title">Videos in your library</h3>')
                        c["library_html"] = gr.HTML("")
                        with gr.Accordion("Manage videos", open=False):
                            with gr.Row():
                                c["remove_dd"] = gr.Dropdown(label="Remove a video", choices=[], scale=4)
                                remove_btn = gr.Button("Remove", variant="stop", scale=1)
                                refresh_btn = gr.Button("Check all videos are ready", scale=2)

                    # ---- Ask
                    with gr.Group(visible=False, elem_classes="pane") as page_chat:
                        gr.HTML(guide_html(
                            "Ask your videos",
                            "Ask a question in your own words. Answers use only what is said in your videos, "
                            "and every sentence links to the exact moment it comes from.",
                            ["Optional: choose which videos to search. Leave it empty to search all of them.",
                             "Type your question and press <b>Enter</b>.",
                             "Click a number such as <b>[1]</b> to jump to that moment in the video."],
                            "<b>Search wider</b> looks in your other videos, related YouTube videos and then the "
                            "web if your videos don't cover the question. <b>Check claims</b> verifies each "
                            "sentence against the part of the video it cites."))
                        with gr.Row(elem_classes="options-row"):
                            c["chat_scope"] = gr.Dropdown(label="Videos to search", multiselect=True,
                                                          choices=[], scale=3,
                                                          info="Leave empty to search your whole library")
                            with gr.Column(scale=2, min_width=240, elem_classes="toggles"):
                                c["escalate"] = gr.Checkbox(label="Search wider if my videos don't answer",
                                                            value=True)
                                c["verify"] = gr.Checkbox(label="Check every claim against its source",
                                                          value=True)
                        with gr.Row(elem_classes="chat-row"):
                            with gr.Column(scale=3):
                                c["chatbot"] = gr.Chatbot(label="Conversation", height=460, layout="panel",
                                                          feedback_options=["Like", "Dislike"],
                                                          buttons=["copy"], sanitize_html=True,
                                                          placeholder="Your answers will appear here, "
                                                                      "with links to the exact moments.")
                            with gr.Column(scale=2, elem_classes="sources-col"):
                                gr.HTML('<h3 class="section-title">Where the answer comes from</h3>')
                                c["sources_html"] = gr.HTML(EMPTY_SOURCES)
                        with gr.Row(elem_classes="ask-row"):
                            c["chat_input"] = gr.Textbox(label="Your question", scale=5, lines=1,
                                                         placeholder="For example: What is the main idea of this video?")
                            send_btn = gr.Button("Ask", variant="primary", scale=1, min_width=120)
                        with gr.Row():
                            clear_btn = gr.Button("Start a new conversation", size="sm", variant="secondary")
                            c["chat_status"] = gr.Markdown("", elem_classes="status")

                    # ---- Study
                    with gr.Group(visible=False, elem_classes="pane") as page_studio:
                        gr.HTML(guide_html(
                            "Study a video",
                            "Turn one video into study material. Everything covers the whole video, not just "
                            "the beginning, and every point links back to the moment it comes from.",
                            ["Choose a tool: study guide, notes, lesson plan, flashcards or quiz.",
                             "Pick a video from your library.",
                             "Create it, read it here, and download it if you want to keep a copy."],
                            "Start with <b>Notes</b> or a <b>Study guide</b>, then test yourself with "
                            "<b>Flashcards</b> or a <b>Quiz</b>."))
                        with gr.Tabs(elem_classes="tool-tabs"):
                            with gr.Tab("Study guide"):
                                gr.HTML(help_html("A one-page summary of the whole video: the main ideas, "
                                                  "key terms, the steps explained and likely exam questions. "
                                                  "It is saved, so opening it again is instant."))
                                c["sg_video"] = gr.Dropdown(label="Video", choices=[])
                                with gr.Row():
                                    sg_btn = gr.Button("Create study guide", variant="primary")
                                    sg_refresh = gr.Checkbox(label="Make a fresh one even if saved", value=False)
                                c["sg_note"] = gr.Markdown("")
                                c["sg_out"] = gr.Markdown("", elem_classes="doc")
                            with gr.Tab("Notes"):
                                gr.HTML(help_html("Short notes for the whole video, each with a clickable "
                                                  "timestamp. Download them as a Markdown file for Obsidian, "
                                                  "Notion or Word."))
                                c["notes_video"] = gr.Dropdown(label="Video", choices=[])
                                notes_btn = gr.Button("Create notes", variant="primary")
                                c["notes_q"] = gr.Markdown("", elem_classes="status")
                                c["notes_file"] = gr.DownloadButton("Download notes (.md)", visible=False)
                                c["notes_out"] = gr.Markdown("", elem_classes="doc")
                            with gr.Tab("Lesson plan"):
                                gr.HTML(help_html("A step-by-step plan for learning from the video: what you "
                                                  "will learn, which part to watch, what to do and a question "
                                                  "to check yourself."))
                                c["plan_video"] = gr.Dropdown(label="Video", choices=[])
                                plan_btn = gr.Button("Create lesson plan", variant="primary")
                                c["plan_q"] = gr.Markdown("", elem_classes="status")
                                c["plan_file"] = gr.DownloadButton("Download lesson plan (.md)", visible=False)
                                c["plan_out"] = gr.Markdown("", elem_classes="doc")
                            with gr.Tab("Flashcards"):
                                gr.HTML(help_html("Question-and-answer cards for revision. To use them in Anki, "
                                                  "download the .tsv file and choose File → Import in Anki."))
                                c["cards_video"] = gr.Dropdown(label="Video", choices=[])
                                cards_btn = gr.Button("Create flashcards", variant="primary")
                                c["cards_q"] = gr.Markdown("", elem_classes="status")
                                with gr.Row():
                                    c["cards_file"] = gr.DownloadButton("Download for Anki (.tsv)", visible=False)
                                    c["cards_md_file"] = gr.DownloadButton("Download as text (.md)", visible=False)
                                c["cards_out"] = gr.Markdown("", elem_classes="doc")
                            with gr.Tab("Quiz"):
                                gr.HTML(help_html("Multiple-choice questions spread across the whole video, with "
                                                  "answers and explanations. Untick <b>Show answers</b> to test "
                                                  "yourself first."))
                                c["quiz_video"] = gr.Dropdown(label="Video", choices=[])
                                quiz_topic = gr.Textbox(label="Topic (optional)",
                                                        placeholder="Leave empty for the whole video")
                                with gr.Row():
                                    quiz_n = gr.Slider(3, 15, value=5, step=1, label="Number of questions")
                                    quiz_reveal = gr.Checkbox(label="Show answers", value=True)
                                with gr.Row():
                                    quiz_btn = gr.Button("Create quiz", variant="primary")
                                    quiz_save = gr.Button("Save quiz", variant="secondary")
                                c["quiz_msg"] = gr.Markdown("", elem_classes="status")
                                c["quiz_out"] = gr.Markdown("", elem_classes="doc")

                    # ---- Explore
                    with gr.Group(visible=False, elem_classes="pane") as page_explore:
                        gr.HTML(guide_html(
                            "Explore across videos",
                            "Look across several videos at once: find where a topic is discussed, or see how "
                            "two videos explain the same thing.",
                            ["Choose <b>Find a moment</b> or <b>Compare two videos</b>.",
                             "Type a topic and pick the videos.",
                             "Click any timestamp to watch that part."]))
                        with gr.Tabs(elem_classes="tool-tabs"):
                            with gr.Tab("Find a moment"):
                                gr.HTML(help_html("Type a topic to find exactly where it is discussed. Each "
                                                  "result links to that second of the video."))
                                moment_q = gr.Textbox(label="What are you looking for?",
                                                      placeholder="For example: how the model is trained")
                                c["moment_scope"] = gr.Dropdown(label="Videos to search (optional)",
                                                                multiselect=True, choices=[])
                                moment_btn = gr.Button("Find moments", variant="primary")
                                c["moment_out"] = gr.Markdown("", elem_classes="doc")
                            with gr.Tab("Compare two videos"):
                                gr.HTML(help_html("Pick two videos and a topic to see where they agree, where "
                                                  "they differ and whether they contradict each other, with "
                                                  "timestamps from both."))
                                cmp_topic = gr.Textbox(label="Topic", placeholder="For example: the future of AI")
                                with gr.Row():
                                    c["cmp_a"] = gr.Dropdown(label="First video", choices=[])
                                    c["cmp_b"] = gr.Dropdown(label="Second video", choices=[])
                                cmp_btn = gr.Button("Compare", variant="primary")
                                c["cmp_out"] = gr.Markdown("", elem_classes="doc")

                    # ---- Research
                    with gr.Group(visible=False, elem_classes="pane") as page_research:
                        gr.HTML(guide_html(
                            "Research a question",
                            "For bigger questions. The assistant breaks your question into steps, searches "
                            "your videos first, then the web and research papers, and writes an answer with "
                            "sources.",
                            ["Write your question in full.",
                             "Choose whether it may also use the web and research papers (ArXiv).",
                             "Click <b>Start research</b>. It can take up to a minute."],
                            "Open <b>How this answer was found</b> to see every step it took."))
                        c["research_q"] = gr.Textbox(label="Your research question", lines=3,
                                                     placeholder="For example: What do my videos say about AlphaFold, "
                                                                 "and how does it compare with the original paper?")
                        with gr.Row(elem_classes="options-row"):
                            use_web = gr.Checkbox(label="Also search the web", value=True)
                            use_arxiv = gr.Checkbox(label="Also search research papers (ArXiv)", value=True)
                            research_btn = gr.Button("Start research", variant="primary", min_width=160)
                        c["research_out"] = gr.Markdown("", elem_classes="doc")
                        with gr.Accordion("How this answer was found", open=False):
                            c["research_trace"] = gr.Markdown("")
                        with gr.Accordion("Sources", open=True):
                            c["research_sources"] = gr.Markdown("")

                    # ---- Progress
                    with gr.Group(visible=False, elem_classes="pane") as page_insights:
                        gr.HTML(guide_html(
                            "Your progress",
                            "See what you have studied and pick up where you left off.",
                            ["Check your totals below.",
                             "Choose something you made before.",
                             "Open it again with the button underneath."]))
                        c["stats"] = gr.HTML("")
                        gr.HTML('<h3 class="section-title">Open something you made before</h3>')
                        with gr.Row():
                            with gr.Column():
                                c["conv_dd"] = gr.Dropdown(label="Conversations", choices=[])
                                open_conv_btn = gr.Button("Continue this conversation", size="sm",
                                                          variant="secondary")
                            with gr.Column():
                                c["guide_dd"] = gr.Dropdown(label="Study guides", choices=[])
                                open_guide_btn = gr.Button("Open study guide", size="sm", variant="secondary")
                        with gr.Row():
                            with gr.Column():
                                c["quiz_dd"] = gr.Dropdown(label="Saved quizzes", choices=[])
                                open_quiz_btn = gr.Button("Open quiz", size="sm", variant="secondary")
                            with gr.Column():
                                c["research_dd"] = gr.Dropdown(label="Research", choices=[])
                                open_research_btn = gr.Button("Read research", size="sm", variant="secondary")
                        c["history_view"] = gr.Markdown("", elem_classes="doc")

            pages = [page_library, page_chat, page_studio, page_explore, page_research, page_insights]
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
            # classic light design everywhere, even when the computer is in dark mode
            demo.load(self.restore, [t], enter,
                      js="(t) => { document.body.classList.remove('dark'); return [t]; }")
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
                                pick("quiz_out", "last_quiz", "quiz_video", "quiz_msg")).then(
                lambda: gr.update(value="Study"), None, [c["nav"]])
            open_guide_btn.click(self.open_guide, [c["guide_dd"], t], pick("sg_out", "sg_note", "sg_video")).then(
                lambda: gr.update(value="Study"), None, [c["nav"]])
        return demo


def build_dashboard(app: DashboardApp | None = None) -> gr.Blocks:
    return (app or DashboardApp()).build()


PAPER, CARD, INK, MUTED, LINE = "#F6F3EC", "#FFFFFF", "#1F2A37", "#5A6573", "#E3DDD1"
ACCENT, ACCENT_DARK, ACCENT_SOFT = "#0F6B63", "#0B534D", "#E5F1EF"

_theme_vars = dict(
    body_background_fill=PAPER, body_text_color=INK, body_text_color_subdued=MUTED,
    background_fill_primary=CARD, background_fill_secondary=PAPER,
    block_background_fill=CARD, block_border_color=LINE, block_border_width="1px",
    block_label_text_color=MUTED, block_title_text_color=INK, block_info_text_color=MUTED,
    border_color_primary=LINE, border_color_accent=ACCENT,
    input_background_fill=CARD, input_border_color=LINE, input_border_color_focus=ACCENT,
    input_placeholder_color="#9AA3AE",
    button_primary_background_fill=ACCENT, button_primary_background_fill_hover=ACCENT_DARK,
    button_primary_text_color="#FFFFFF", button_primary_border_color=ACCENT,
    button_secondary_background_fill=CARD, button_secondary_background_fill_hover=PAPER,
    button_secondary_text_color=INK, button_secondary_border_color=LINE,
    color_accent=ACCENT, color_accent_soft=ACCENT_SOFT, checkbox_background_color_selected=ACCENT,
    checkbox_border_color_selected=ACCENT, slider_color=ACCENT, link_text_color=ACCENT,
    link_text_color_hover=ACCENT_DARK, link_text_color_visited=ACCENT,
    table_border_color=LINE, panel_background_fill=CARD, panel_border_color=LINE,
)
# Same values for dark mode, so the classic look never flips to a dark "AI dashboard".
import inspect as _inspect
_allowed = set(_inspect.signature(gr.themes.Base.set).parameters)
_theme_vars.update({f"{k}_dark": v for k, v in list(_theme_vars.items()) if f"{k}_dark" in _allowed})
_theme_vars = {k: v for k, v in _theme_vars.items() if k in _allowed}

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal, neutral_hue=gr.themes.colors.stone, radius_size="sm",
    font=[gr.themes.GoogleFont("Source Sans 3"), "Segoe UI", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
).set(**_theme_vars)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');
:root { --paper:#F6F3EC; --card:#FFFFFF; --ink:#1F2A37; --muted:#5A6573; --line:#E3DDD1;
        --accent:#0F6B63; --accent-dark:#0B534D; --accent-soft:#E5F1EF; --tip:#FBF4E2; --tip-line:#E8D6A6;
        --serif:'Source Serif 4', Georgia, 'Times New Roman', serif; }
body, .gradio-container { background: var(--paper) !important; color: var(--ink) !important; }
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
footer { display: none !important; }
h1, h2, h3, .prose h1, .prose h2, .prose h3 { font-family: var(--serif) !important; color: var(--ink) !important;
  letter-spacing: -0.005em; }
a, .prose a, .md a, .message a { color: var(--accent) !important; }
a:hover { color: var(--accent-dark) !important; }

/* ---------- sign-in */
.auth-wrap { max-width: 980px; margin: 6vh auto 0 !important; display: grid !important;
  grid-template-columns: 1.1fr 1fr; gap: 40px; align-items: start; }
.hero { padding: 8px 4px; }
.hero h1 { font-size: 34px; line-height: 1.15; margin: 18px 0 8px; }
.hero-sub { font-size: 18px; color: var(--muted); margin: 0 0 22px; }
.hero-points { list-style: none; padding: 0; margin: 0; display: grid; gap: 12px; }
.hero-points li { padding: 12px 14px; background: var(--card); border: 1px solid var(--line); border-radius: 6px;
  color: var(--ink); line-height: 1.45; }
.hero-points b { color: var(--accent); }
.mark { width: 44px; height: 44px; border-radius: 6px; background: var(--accent); color: #fff;
  display: inline-flex; align-items: center; justify-content: center; font-family: var(--serif);
  font-weight: 600; font-size: 17px; letter-spacing: .02em; }
.mark.sm { width: 32px; height: 32px; font-size: 13px; margin-right: 10px; }
.auth-card { background: var(--card) !important; border: 1px solid var(--line) !important; border-radius: 8px !important;
  padding: 18px !important; box-shadow: 0 1px 2px rgba(31,42,55,.04), 0 8px 24px rgba(31,42,55,.06) !important; }

/* ---------- app frame */
.app-shell { gap: 0 !important; min-width: 0; }
.topbar { align-items: center !important; padding: 14px 4px 10px; border-bottom: 1px solid var(--line);
  background: transparent !important; flex-wrap: nowrap !important; }
.brand { display: flex; align-items: center; font-family: var(--serif); font-weight: 600; font-size: 19px;
  color: var(--ink); white-space: nowrap; }
/* Gradio blocks default to width:100%; in the header the brand takes the free space, the name
   stays compact and the button sits at the end. */
.topbar > .block { width: auto !important; }
.brand-wrap { flex: 1 1 auto !important; min-width: 280px !important; }
.who { flex: 0 1 auto !important; max-width: 260px; color: var(--muted); text-align: right; margin-right: 8px;
  padding: 0 !important; background: transparent !important; border: 0 !important; }
.who p { margin: 0 !important; }
.signout { flex: 0 0 auto !important; min-width: 96px !important; max-width: 120px; min-height: 34px; }
.topbar > * { min-width: 0; }

/* top menu */
.nav { padding: 6px 0 0; border-bottom: 1px solid var(--line); background: transparent !important; }
.nav .wrap { gap: 2px !important; flex-wrap: wrap; }
.nav label { background: transparent !important; border: 0 !important; border-bottom: 3px solid transparent !important;
  border-radius: 0 !important; padding: 10px 16px !important; color: var(--muted) !important; font-weight: 600;
  font-size: 15.5px; cursor: pointer; box-shadow: none !important; }
.nav label:hover { color: var(--ink) !important; }
.nav label.selected { color: var(--accent) !important; border-bottom-color: var(--accent) !important; }
.nav input { display: none !important; }

.page { padding: 22px 0 40px; }
.pane { background: transparent !important; border: 0 !important; box-shadow: none !important; gap: 14px !important; }
/* Gradio paints a group's inner "styler" with the border colour (to draw separators). For whole
   pages and the sign-in card that reads as a second, darker sheet - make it transparent. */
.pane > .styler, .pane .styler, .auth-card .styler { background: transparent !important; gap: 14px !important; }
.auth-card .block, .auth-card .form { border: 0 !important; box-shadow: none !important; }

/* ---------- page guide */
.guide { background: var(--card); border: 1px solid var(--line); border-left: 4px solid var(--accent);
  border-radius: 6px; padding: 18px 22px 14px; }
.guide h2 { margin: 0 0 6px !important; font-size: 26px; }
.guide-what { color: var(--muted); font-size: 16px; margin: 0 0 12px; max-width: 760px; line-height: 1.5; }
.guide-steps { margin: 0 0 6px; padding-left: 0; list-style: none; counter-reset: step; display: grid;
  grid-template-columns: repeat(3, 1fr); gap: 10px; }
.guide-steps li { counter-increment: step; position: relative; padding: 10px 12px 10px 44px; background: var(--paper);
  border-radius: 6px; line-height: 1.4; font-size: 14.5px; }
.guide-steps li::before { content: counter(step); position: absolute; left: 12px; top: 10px; width: 22px; height: 22px;
  border-radius: 50%; background: var(--accent); color: #fff; font-size: 12.5px; font-weight: 700;
  display: flex; align-items: center; justify-content: center; }
.guide-tip { margin: 10px 0 2px; padding: 9px 12px; background: var(--tip); border: 1px solid var(--tip-line);
  border-radius: 6px; font-size: 14px; line-height: 1.45; }
.guide-tip b:first-child { color: #8A6A16; margin-right: 6px; text-transform: uppercase; font-size: 12px;
  letter-spacing: .06em; }
.tab-help { margin: 4px 0 10px; color: var(--muted); font-size: 15px; line-height: 1.5; max-width: 780px; }
.section-title { font-size: 19px !important; margin: 10px 0 4px !important; }
.status, .status p { color: var(--muted) !important; font-size: 14px !important; }
.doc { background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 4px 22px; }
/* hide result areas until there is something in them (no empty bars on fresh pages) */
.doc:not(:has(p, li, h1, h2, h3, h4, table, pre, blockquote)) { display: none !important; }
/* secondary buttons need a visible outline on white panels */
.pane button.secondary, .app-shell button.secondary { border: 1px solid var(--line) !important;
  background: var(--card) !important; color: var(--ink) !important; }
.pane button.secondary:hover, .app-shell button.secondary:hover { border-color: var(--accent) !important;
  color: var(--accent) !important; }

/* tool tabs inside a page. Gradio keeps an invisible measuring copy of the tab bar; clip it
   horizontally so it cannot widen the page on phones (extra tabs go into Gradio's "more" menu). */
.tabs { overflow-x: clip !important; }
.tool-tabs > .tab-wrapper button, .tool-tabs button[role=tab] { font-weight: 600 !important; font-size: 15px !important; }
.tool-tabs button[role=tab][aria-selected=true] { color: var(--accent) !important; }

/* ---------- library cards */
.vgrid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 16px; margin: 4px 0 8px; }
.vcard { background: var(--card); border: 1px solid var(--line); border-radius: 6px; overflow: hidden;
  transition: box-shadow .15s; }
.vcard:hover { box-shadow: 0 6px 18px rgba(31,42,55,.08); }
.vcard img, .thumb-ph { width: 100%; aspect-ratio: 16/9; object-fit: cover; background: #ECE7DC; display: block; }
.vmeta { padding: 12px 14px 14px; display: flex; flex-direction: column; gap: 6px; font-size: 13.5px; }
.vmeta b { font-size: 15px; line-height: 1.3; color: var(--ink); display: -webkit-box; -webkit-line-clamp: 2;
  -webkit-box-orient: vertical; overflow: hidden; }
.vmeta span { color: var(--muted); }
.vmeta a { color: var(--muted) !important; font-family: var(--font-mono); font-size: 11.5px; }
.chip { display: inline-block; width: fit-content; padding: 2px 9px; border-radius: 3px; font-size: 12px; font-weight: 600; }
.chip.ok { background: var(--accent-soft); color: var(--accent); }
.chip.idle { background: #F0ECE3; color: var(--muted); }

/* ---------- sources */
.src-list { display: flex; flex-direction: column; gap: 10px; max-height: 470px; overflow: auto; }
.src-card { display: flex; gap: 12px; padding: 12px; background: var(--card); border: 1px solid var(--line);
  border-radius: 6px; color: var(--ink) !important; text-decoration: none; }
.src-card:hover { border-color: var(--accent); }
.src-n { flex: none; width: 24px; height: 24px; border-radius: 4px; background: var(--accent-soft); color: var(--accent);
  display: flex; align-items: center; justify-content: center; font-size: 12.5px; font-weight: 700; }
.src-body { display: flex; flex-direction: column; font-size: 13.5px; gap: 3px; line-height: 1.4; }
.src-body em { color: var(--accent); font-style: normal; font-weight: 600; }
.src-body span { color: var(--muted); }
.empty-state { padding: 26px 18px; text-align: center; color: var(--muted); background: var(--card);
  border: 1px dashed var(--line); border-radius: 6px; line-height: 1.5; }

/* ---------- progress */
.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.stat { background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 14px 16px;
  display: flex; flex-direction: column; }
.stat-n { font-family: var(--serif); font-size: 32px; font-weight: 600; color: var(--accent); line-height: 1.1; }
.stat-label { font-weight: 600; margin-top: 4px; }
.stat-sub { color: var(--muted); font-size: 13px; }

/* ---------- chat */
.toggles { gap: 6px !important; justify-content: center; }
.chat-row { gap: 16px !important; }
.message.bot, .bot { background: var(--card) !important; }
.message.user, .user { background: var(--accent-soft) !important; }

/* ---------- dropdown menus (open menu must sit above later blocks) */
ul.options, .options { background: var(--card) !important; border: 1px solid var(--line) !important;
  border-radius: 6px; z-index: 1000 !important; box-shadow: 0 10px 28px rgba(31,42,55,.14); }
ul.option-list li.item { color: var(--ink) !important; }
ul.option-list li.item:hover, ul.option-list li.item.active { background: var(--accent-soft) !important; }
.block:has(div.options), .form:has(div.options) { z-index: 1000 !important; position: relative; overflow: visible !important; }

/* ---------- small screens */
@media (max-width: 860px) {
  .auth-wrap { grid-template-columns: 1fr; gap: 18px; margin-top: 3vh !important; }
  .hero h1 { font-size: 27px; }
  .guide-steps { grid-template-columns: 1fr; }
  .stats { grid-template-columns: repeat(2, 1fr); }
  /* six menu items do not fit one phone line: wrap them (all stay visible, no sideways page) */
  .nav, .nav .wrap { min-width: 0 !important; max-width: 100%; }
  .nav .wrap { flex-wrap: wrap !important; }
  .nav label { padding: 8px 10px !important; font-size: 14.5px; white-space: nowrap; }
  .who { display: none !important; }
  .brand { font-size: 15px; white-space: normal; line-height: 1.2; }
  .brand-wrap { min-width: 0 !important; }
  .signout { min-width: 76px !important; }
  .topbar { gap: 8px !important; }
  .gradio-container { padding-left: 12px !important; padding-right: 12px !important; }
  .guide { padding: 14px 14px 10px; }
  .guide h2 { font-size: 22px; }
  .page { padding-top: 14px; }
}
"""


if __name__ == "__main__":
    demo = build_dashboard()
    demo.queue(default_concurrency_limit=4, max_size=32).launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("DASHBOARD_PORT", "7861")),
        theme=THEME, css=CSS, show_error=False,
        inbrowser=env_bool("DASHBOARD_OPEN_BROWSER", True),
    )
