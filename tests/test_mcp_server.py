"""C3: the MCP server imports on the installed SDK, registers all tools, and invokes them."""
import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp.server")

import mcp_server
from tests.conftest import VID_A, FnLLM

EXPECTED = {"add_video", "list_videos", "ask", "research", "study_guide", "quiz", "compare",
            "search_moments", "get_window", "web_search"}
ROOT = Path(__file__).resolve().parent.parent


def _text(result) -> str:
    content = getattr(result, "content", result)
    if isinstance(content, (list, tuple)):
        return "".join(getattr(c, "text", str(c)) for c in content)
    return str(content)


def test_all_tools_are_registered(library):
    server = mcp_server.build_server(library)
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in getattr(tools, "tools", tools)}
    assert names == EXPECTED


def test_tools_invoke_against_the_shared_library(library):
    library.corpus._llm = FnLLM(lambda p: "AlphaTensor speeds up matrix multiplication [1].")
    server = mcp_server.build_server(library)

    async def go():
        added = await server.call_tool("add_video", {"url": f"https://youtu.be/{VID_A}"})
        listed = await server.call_tool("list_videos", {})
        answer = await server.call_tool("ask", {"question": "what is alphatensor?"})
        moments = await server.call_tool("search_moments", {"query": "alphatensor"})
        window = await server.call_tool("get_window", {"video_id": VID_A, "start_s": 0, "end_s": 20})
        return [_text(r) for r in (added, listed, answer, moments, window)]

    added, listed, answer, moments, window = asyncio.run(go())
    assert VID_A in added and VID_A in listed
    assert "matrix multiplication" in answer and f"https://youtu.be/{VID_A}?t=" in answer
    assert f"https://youtu.be/{VID_A}?t=" in moments and "AlphaTensor" in window


def test_tool_failures_are_errors_not_fake_successes(library):
    server = mcp_server.build_server(library)
    with pytest.raises(Exception) as err:
        asyncio.run(server.call_tool("ask", {"question": "anything"}))      # empty library
    assert "library is empty" in str(err.value).lower()


def test_mcp_library_is_isolated_from_dashboard_users(library, two_users):
    alice, _ = two_users
    library.add_video(alice, f"https://youtu.be/{VID_A}")
    server = mcp_server.build_server(library)
    assert "No videos yet" in _text(asyncio.run(server.call_tool("list_videos", {})))


def test_importing_the_module_writes_nothing_to_stdout():
    code = "import mcp_server, sys; mcp_server.build_server(object())"
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""


def test_the_agent_and_pipeline_never_print_to_stdout():
    import re
    for name in ("agent.py", "agent_tools.py", "library.py", "corpus.py", "multivideo.py", "mcp_server.py"):
        src = (ROOT / name).read_text(encoding="utf-8")
        for m in re.finditer(r"print\((.*)\)", src):
            assert "file=sys.stderr" in m.group(0), f"{name}: print without stderr: {m.group(0)}"
