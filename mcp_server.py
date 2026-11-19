"""MCP server for the Learning Assistant (stdio transport).

Written against the installed ``mcp`` SDK (``mcp.server.MCPServer`` with ``@server.tool()``).

* stdout belongs to the MCP protocol: this module and everything it calls log to stderr only;
* one ``LibraryService`` (and so one corpus, one LLM client, one reranker) is built lazily and
  reused by every tool call;
* tools use a dedicated local MCP account in the same SQLite library, so videos persist across
  sessions and never mix with dashboard users' libraries (the same isolation rules apply);
* failures are raised, so the client sees a real tool error instead of a "successful" message.

Run:  python mcp_server.py        (see mcp_config.json for a client entry)
"""
from __future__ import annotations

import secrets
import sys
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as McpToolError

from errors import UserFacingError

MCP_EMAIL = "mcp-local@localhost.invalid"
_service = None


def _log(msg: str) -> None:
    print(f"[mcp] {msg}", file=sys.stderr, flush=True)


def get_service():
    """Build the shared service once (lazy: listing tools needs no API key or model)."""
    global _service
    if _service is None:
        from config import chroma_dir
        from corpus import VideoCorpus
        from database import DB
        from library import LibraryService

        db = DB()
        _service = LibraryService(db, VideoCorpus(persist_directory=chroma_dir()))
    return _service


def _user_id(svc) -> str:
    user = svc.db.get_user_by_email(MCP_EMAIL)
    if user is None:
        user = svc.db.create_user(MCP_EMAIL, "mcp", secrets.token_urlsafe(24))
    return user["id"]


def _run(fn):
    """Surface safe messages as tool errors; log anything unexpected and hide the details."""
    try:
        return fn()
    except UserFacingError as exc:
        raise McpToolError(str(exc)) from exc       # anticipated: message reaches the client
    except Exception as exc:  # noqa: BLE001
        _log(f"{type(exc).__name__}: {exc}")
        raise McpToolError("The tool failed unexpectedly; see the server log.") from exc


def build_server(service=None) -> MCPServer:
    server = MCPServer("youtube-learning-assistant")

    def svc():
        return service or get_service()

    def uid():
        return _user_id(svc())

    @server.tool(description="Add a YouTube video (URL or 11-character id) to the MCP library and index it.")
    def add_video(url: str) -> str:
        def go():
            row = svc().add_video(uid(), url)
            return f"Added {row['video_id']}: {row['title']} ({int(row['duration_s'] // 60)} min)"
        return _run(go)

    @server.tool(description="List the videos in the MCP library.")
    def list_videos() -> str:
        rows = svc().list_videos(uid())
        if not rows:
            return "No videos yet. Use add_video first."
        return "\n".join(f"{i}. [{r['video_id']}] {r['title']}" for i, r in enumerate(rows, 1))

    @server.tool(description="Ask a question across the library. Returns an answer with [n] citations and a source list with timestamp links.")
    def ask(question: str, video_ids: list[str] | None = None) -> str:
        from rendering import render_chat_answer
        turn = _run(lambda: svc().ask(uid(), question, requested_ids=video_ids))
        a = turn.answer
        return render_chat_answer(a.answer, a.sources, a.citations)

    @server.tool(description="Bounded agentic research over the library, the web and ArXiv.")
    def research(question: str, use_web: bool = True, use_arxiv: bool = True) -> str:
        from rendering import research_sources_md
        result, _ = _run(lambda: svc().research(uid(), question, use_web, use_arxiv))
        return f"{result.answer}\n\nSources:\n{research_sources_md(result.sources)}"

    @server.tool(description="Study guide covering the whole video.")
    def study_guide(video_id: str) -> str:
        return _run(lambda: svc().study_guide(uid(), video_id)[0])

    @server.tool(description="Multiple-choice quiz with answers and timestamped explanations.")
    def quiz(video_id: str, topic: str = "", n_questions: int = 5) -> str:
        from agent_tools import render_quiz
        return render_quiz(_run(lambda: svc().quiz(uid(), video_id, topic, n_questions)))

    @server.tool(description="Compare how two library videos discuss a topic.")
    def compare(topic: str, video_id_a: str, video_id_b: str) -> str:
        return _run(lambda: svc().compare(uid(), topic, video_id_a, video_id_b))

    @server.tool(description="Find the moments (video + timestamp link) where a topic is discussed.")
    def search_moments(query: str, video_id: str | None = None) -> str:
        from rendering import moments_md
        return moments_md(_run(lambda: svc().search_moments(
            uid(), query, 8, [video_id] if video_id else None)))

    @server.tool(description="Raw transcript text between two timestamps (seconds) of a library video.")
    def get_window(video_id: str, start_s: float, end_s: float) -> str:
        from agent_tools import get_transcript_window_tool

        def go():
            s = svc()
            s.rehydrate(uid(), only={video_id})
            return get_transcript_window_tool(s.corpus, video_id, start_s, end_s,
                                              video_ids=s.video_ids(uid()))
        return _run(go)

    @server.tool(description="Search the web (DuckDuckGo).")
    def web_search(query: str, max_results: int = 3) -> str:
        from agent_tools import web_search_tool
        return _run(lambda: web_search_tool(query, max_results))

    return server


if __name__ == "__main__":
    build_server().run("stdio")
