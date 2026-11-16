"""MCP server for the YouTube AI Learning Assistant.

Exposes the full agentic learning system as an MCP (Model Context Protocol)
server so any MCP-compatible client (Antigravity, Claude Desktop, Cursor, etc.)
can use your YouTube knowledge base as a set of native tools.

Run:
    python mcp_server.py

The server communicates over stdio (stdin/stdout) using the MCP protocol.
Clients connect to it via the ``mcp_config.json`` configuration file.
"""
from __future__ import annotations

import asyncio
import json
import os
import traceback
from typing import Any

import mcp.server.stdio
import mcp.types as types
from mcp.server import Server

from dotenv import load_dotenv
load_dotenv()

# ---------------------------------------------------------------------------
# Lazy global state
# ---------------------------------------------------------------------------

_corpus: Any = None   # VideoCorpus instance
_agent: Any = None    # LearningAgent instance


def _get_corpus():
    global _corpus
    if _corpus is None:
        from corpus import VideoCorpus
        _corpus = VideoCorpus()
    return _corpus


def _get_agent():
    global _agent
    if _agent is None:
        from agent import LearningAgent, AgentConfig
        _agent = LearningAgent(
            corpus=_get_corpus(),
            config=AgentConfig(verbose=True),
        )
    return _agent


# ---------------------------------------------------------------------------
# MCP server definition
# ---------------------------------------------------------------------------

app = Server("youtube-learning-assistant")


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    """Return all tools this MCP server exposes."""
    return [
        types.Tool(
            name="add_video",
            description=(
                "Add a YouTube video to the learning corpus. "
                "Fetches the transcript, indexes it with hybrid retrieval (dense + BM25), "
                "and makes it available for all other tools."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "YouTube URL (e.g. https://www.youtube.com/watch?v=...) or bare video ID.",
                    }
                },
                "required": ["url"],
            },
        ),
        types.Tool(
            name="list_videos",
            description="List all videos currently indexed in the learning corpus.",
            inputSchema={"type": "object", "properties": {}},
        ),
        types.Tool(
            name="ask",
            description=(
                "Ask a question across indexed videos using hybrid retrieval. "
                "Returns a cited answer with [Video N - mm:ss] timestamp references."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The learning question to answer."},
                    "video_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of video IDs to restrict the search to. Omit to search all.",
                    },
                },
                "required": ["question"],
            },
        ),
        types.Tool(
            name="research",
            description=(
                "Full agentic research: decomposes a complex question into sub-tasks, "
                "searches the video corpus, optionally queries the web and ArXiv, "
                "then synthesizes a comprehensive verified answer with multi-source citations."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The research question."},
                    "use_web": {
                        "type": "boolean",
                        "description": "Whether to search the web for external sources (default true).",
                        "default": True,
                    },
                    "use_arxiv": {
                        "type": "boolean",
                        "description": "Whether to search ArXiv for academic papers (default true).",
                        "default": True,
                    },
                },
                "required": ["question"],
            },
        ),
        types.Tool(
            name="study_guide",
            description=(
                "Generate a structured study guide for a video. "
                "Sections: TL;DR, Core Concepts, Methodology, Formulas/Code, Exam Questions."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "video_id": {"type": "string", "description": "The 11-character YouTube video ID."}
                },
                "required": ["video_id"],
            },
        ),
        types.Tool(
            name="quiz",
            description=(
                "Generate active-recall multiple-choice quiz questions from a video's transcript. "
                "Each question includes the correct answer and an explanation with timestamps."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "video_id": {"type": "string", "description": "The YouTube video ID."},
                    "topic": {
                        "type": "string",
                        "description": "Optional topic to focus the questions on.",
                        "default": "",
                    },
                    "n_questions": {
                        "type": "integer",
                        "description": "Number of questions to generate (default 5).",
                        "default": 5,
                    },
                },
                "required": ["video_id"],
            },
        ),
        types.Tool(
            name="compare",
            description=(
                "Compare how two videos explain a topic. "
                "Returns sections: Agreements, Differences, Unique Insights, Conflicts."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "The concept or topic to compare."},
                    "video_id_a": {"type": "string", "description": "YouTube video ID of the first video."},
                    "video_id_b": {"type": "string", "description": "YouTube video ID of the second video."},
                },
                "required": ["topic", "video_id_a", "video_id_b"],
            },
        ),
        types.Tool(
            name="search_moments",
            description=(
                "Find the exact timestamp ranges where a topic is discussed in a video. "
                "Returns ranked transcript excerpts with [mm:ss] timestamps."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The topic or concept to search for."},
                    "video_id": {
                        "type": "string",
                        "description": "Optional: restrict search to this video ID. Omit to search all.",
                    },
                },
                "required": ["query"],
            },
        ),
        types.Tool(
            name="get_window",
            description=(
                "Return the raw transcript text spoken between two timestamps. "
                "Useful for verifying citations or reading a specific segment in full."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "video_id": {"type": "string", "description": "The YouTube video ID."},
                    "start_s": {"type": "number", "description": "Window start time in seconds."},
                    "end_s": {"type": "number", "description": "Window end time in seconds."},
                },
                "required": ["video_id", "start_s", "end_s"],
            },
        ),
        types.Tool(
            name="web_search",
            description=(
                "Search the web using DuckDuckGo and return the top results. "
                "Returns title, snippet, and URL for each result."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."},
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum results to return (1-3, default 3).",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(
    name: str, arguments: dict
) -> list[types.TextContent]:
    """Dispatch tool calls and return results as TextContent."""
    try:
        result = await asyncio.get_event_loop().run_in_executor(
            None, _dispatch_tool, name, arguments
        )
    except Exception as exc:  # noqa: BLE001
        result = f"[MCP Error] Tool '{name}' raised an unexpected error:\n{traceback.format_exc()}"

    return [types.TextContent(type="text", text=str(result))]


# ---------------------------------------------------------------------------
# Synchronous dispatch (runs in a thread pool, not the event loop)
# ---------------------------------------------------------------------------

def _dispatch_tool(name: str, args: dict) -> str:
    """Route *name* to the correct backend function and return a string result."""

    corpus = _get_corpus()
    agent = _get_agent()

    # ---- add_video --------------------------------------------------------
    if name == "add_video":
        url = args.get("url", "")
        if not url:
            return "Error: 'url' argument is required."
        try:
            meta = corpus.add_video(url)
            dur_min = int(meta.duration_s // 60)
            dur_sec = int(meta.duration_s % 60)
            return (
                f"✅ Added: {meta.video_id}\n"
                f"Title (approx): {meta.title}\n"
                f"Duration: {dur_min}m {dur_sec}s\n"
                f"URL: {meta.url}"
            )
        except Exception as exc:  # noqa: BLE001
            return f"Error adding video: {exc}"

    # ---- list_videos ------------------------------------------------------
    if name == "list_videos":
        videos = corpus.list_videos()
        if not videos:
            return "No videos indexed yet. Use 'add_video' to add one."
        lines = ["Indexed videos:", ""]
        for i, m in enumerate(videos, 1):
            dur = f"{int(m.duration_s//60)}m {int(m.duration_s%60)}s"
            lines.append(f"{i}. [{m.video_id}] {m.title}  ({dur})")
        return "\n".join(lines)

    # ---- ask --------------------------------------------------------------
    if name == "ask":
        question = args.get("question", "")
        if not question:
            return "Error: 'question' argument is required."
        video_ids = args.get("video_ids") or None
        try:
            answer_obj = corpus.ask_corpus(question, k=6, video_ids=video_ids)
            lines = [answer_obj.answer, ""]
            if answer_obj.citations_by_video:
                lines.append("**Sources cited:**")
                for vid, markers in answer_obj.citations_by_video.items():
                    if markers:
                        meta_list = [m for m in corpus.list_videos() if m.video_id == vid]
                        title = meta_list[0].title if meta_list else vid
                        lines.append(f"  • {title}: {', '.join(markers)}")
            lines.append(f"\n*(latency: {answer_obj.latency_s:.1f}s | cost: ${answer_obj.cost_usd:.5f})*")
            return "\n".join(lines)
        except Exception as exc:  # noqa: BLE001
            return f"Error answering question: {exc}"

    # ---- research ---------------------------------------------------------
    if name == "research":
        question = args.get("question", "")
        if not question:
            return "Error: 'question' argument is required."
        use_web = bool(args.get("use_web", True))
        use_arxiv = bool(args.get("use_arxiv", True))
        from agent import AgentConfig, LearningAgent
        cfg = AgentConfig(enable_web_search=use_web, enable_arxiv=use_arxiv, verbose=False)
        research_agent = LearningAgent(corpus=corpus, config=cfg)
        try:
            result = research_agent.run(question)
            lines = [result.answer, ""]
            if result.tool_calls:
                lines.append(f"**Tools used:** {', '.join(tc.tool_name for tc in result.tool_calls)}")
            lines.append(f"*(latency: {result.total_latency_s:.1f}s | cost: ${result.cost_usd:.5f})*")
            return "\n".join(lines)
        except Exception as exc:  # noqa: BLE001
            return f"Research failed: {exc}"

    # ---- study_guide ------------------------------------------------------
    if name == "study_guide":
        video_id = args.get("video_id", "")
        if not video_id:
            return "Error: 'video_id' argument is required."
        return agent.study(video_id)

    # ---- quiz -------------------------------------------------------------
    if name == "quiz":
        video_id = args.get("video_id", "")
        if not video_id:
            return "Error: 'video_id' argument is required."
        topic = args.get("topic", "")
        n = int(args.get("n_questions", 5))
        return agent.quiz(video_id=video_id, topic=topic, n=n)

    # ---- compare ----------------------------------------------------------
    if name == "compare":
        topic = args.get("topic", "")
        vid_a = args.get("video_id_a", "")
        vid_b = args.get("video_id_b", "")
        if not all([topic, vid_a, vid_b]):
            return "Error: 'topic', 'video_id_a', and 'video_id_b' are all required."
        from agent_tools import compare_videos_tool
        return compare_videos_tool(corpus, topic=topic, video_id_a=vid_a, video_id_b=vid_b)

    # ---- search_moments ---------------------------------------------------
    if name == "search_moments":
        query = args.get("query", "")
        if not query:
            return "Error: 'query' argument is required."
        video_id = args.get("video_id") or None
        video_ids_filter = [video_id] if video_id else None
        from agent_tools import search_corpus_tool
        return search_corpus_tool(corpus, query=query, k=8, video_ids=video_ids_filter)

    # ---- get_window -------------------------------------------------------
    if name == "get_window":
        video_id = args.get("video_id", "")
        start_s = float(args.get("start_s", 0))
        end_s = float(args.get("end_s", 0))
        if not video_id:
            return "Error: 'video_id' argument is required."
        from agent_tools import get_transcript_window_tool
        return get_transcript_window_tool(corpus, video_id=video_id, start_s=start_s, end_s=end_s)

    # ---- web_search -------------------------------------------------------
    if name == "web_search":
        query = args.get("query", "")
        if not query:
            return "Error: 'query' argument is required."
        max_results = int(args.get("max_results", 3))
        from agent_tools import web_search_tool
        return web_search_tool(query=query, max_results=max_results)

    return f"Unknown tool: '{name}'"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    """Run the MCP server over stdio."""
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
