"""C2 regression + LearningAgent behaviour with a mocked LLM and mocked tools (no network)."""
import json

import pytest
from langchain_core.messages import AIMessage

import agent as agent_mod
from agent import AgentConfig, LearningAgent


class ScriptedLLM:
    """Returns AIMessage objects (what ChatGoogleGenerativeAI really returns), in script order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        reply = self.replies.pop(0) if self.replies else "fallback answer"
        return reply if not isinstance(reply, str) else AIMessage(content=reply)


class FakeCorpus:
    def list_videos(self, video_ids=None):
        return []


def make_agent(replies, **cfg):
    llm = ScriptedLLM(replies)
    agent = LearningAgent(FakeCorpus(), AgentConfig(verbose=False, **cfg), llm=llm)
    return agent, llm


def test_plan_accepts_message_objects():
    agent, _ = make_agent(["1. find the definition\n2. find an example"])
    assert agent._plan("what is x?") == ["find the definition", "find an example"]


def test_plan_accepts_list_content_parts():
    agent, _ = make_agent([AIMessage(content=[{"type": "text", "text": "1. only task"}])])
    assert agent._plan("q") == ["only task"]


def test_plan_falls_back_to_the_question_when_unparseable():
    agent, _ = make_agent(["no numbered list here"])
    assert agent._plan("q?") == ["q?"]


def test_pick_tool_parses_json_args_and_validates_name():
    agent, _ = make_agent(['TOOL: web_search\nARGS: {"query": "rag"}'])
    assert agent._pick_tool("t", ["search_corpus", "web_search"]) == ("web_search", {"query": "rag"})


def test_pick_tool_survives_malformed_json_and_unknown_tool():
    agent, _ = make_agent(["TOOL: web_search\nARGS: {not json", "TOOL: rm_rf\nARGS: {}"])
    name, args = agent._pick_tool("find rag", ["search_corpus", "web_search"])
    assert name == "web_search" and args == {}
    name, args = agent._pick_tool("find rag", ["search_corpus", "web_search"])
    assert name == "search_corpus" and args == {"query": "find rag"}


def test_run_completes_with_mocked_llm_and_tools(monkeypatch):
    calls = []
    monkeypatch.setattr(agent_mod, "search_corpus_tool",
                        lambda corpus, **kw: calls.append(kw) or "[1] (00:05-00:20) rag is retrieval")
    agent, _ = make_agent([
        "1. what is rag",
        'TOOL: search_corpus\nARGS: {"query": "what is rag"}',
        "RAG is retrieval plus generation [1].",
    ])
    result = agent.run("what is rag?")
    assert result.answer.startswith("RAG is retrieval")
    assert [tc.tool_name for tc in result.tool_calls] == ["search_corpus"]
    assert calls and calls[0]["query"] == "what is rag"
    assert all(tc.ok for tc in result.tool_calls)


def test_tool_errors_are_flagged_not_treated_as_content(monkeypatch):
    from agent_tools import ToolError

    def failing(corpus, **kw):
        raise ToolError("index missing")

    monkeypatch.setattr(agent_mod, "search_corpus_tool", failing)
    agent, llm = make_agent(["1. a task", 'TOOL: search_corpus\nARGS: {"query": "x"}', "I could not find evidence."])
    result = agent.run("q")
    assert result.tool_calls[0].ok is False
    assert "index missing" in result.tool_calls[0].result
    assert result.sources == []


def test_budget_caps_tool_calls(monkeypatch):
    monkeypatch.setattr(agent_mod, "search_corpus_tool", lambda corpus, **kw: "hit")
    plan = "\n".join(f"{i}. task {i}" for i in range(1, 5))
    replies = [plan] + ['TOOL: search_corpus\nARGS: {"query": "x"}'] * 4 + ["done"]
    agent, _ = make_agent(replies, max_tool_calls=2)
    assert len(agent.run("q").tool_calls) == 2


def test_scope_is_enforced_on_corpus_tools(monkeypatch):
    seen = {}
    monkeypatch.setattr(agent_mod, "search_corpus_tool",
                        lambda corpus, **kw: seen.update(kw) or "hit")
    llm = ScriptedLLM(["1. t", 'TOOL: search_corpus\nARGS: {"query": "x", "video_ids": ["OTHER_USER_1"]}', "ans"])
    agent = LearningAgent(FakeCorpus(), AgentConfig(verbose=False), llm=llm, allowed_video_ids=["MINE0000001"])
    agent.run("q")
    assert seen["video_ids"] == ["MINE0000001"]


def test_empty_scope_blocks_corpus_tools(monkeypatch):
    called = []
    monkeypatch.setattr(agent_mod, "search_corpus_tool", lambda corpus, **kw: called.append(1) or "hit")
    llm = ScriptedLLM(["1. t", 'TOOL: search_corpus\nARGS: {"query": "x"}', "ans"])
    agent = LearningAgent(FakeCorpus(), AgentConfig(verbose=False), llm=llm, allowed_video_ids=[])
    result = agent.run("q")
    assert not called
    assert result.tool_calls[0].ok is False


def test_library_is_searched_first_even_if_the_planner_picks_the_web(monkeypatch):
    order = []
    monkeypatch.setattr(agent_mod, "search_corpus_tool",
                        lambda corpus, **kw: order.append("corpus") or "[Video: T - 00:05 | MINE0000001]\nevidence")
    monkeypatch.setattr(agent_mod, "web_search_tool", lambda q, n=3: order.append("web") or "[Web: https://x.org]\nhit")
    llm = ScriptedLLM(["1. look online", 'TOOL: web_search\nARGS: {"query": "x"}', "Answer."])
    agent = LearningAgent(FakeCorpus(), AgentConfig(verbose=False), llm=llm, allowed_video_ids=["MINE0000001"])
    result = agent.run("what did the CEO say in the video?")
    assert order == ["corpus", "web"]
    assert result.tool_calls[0].tool_name == "search_corpus" and result.tool_calls[0].ok
    assert any(s["type"] == "video" and s["video_id"] == "MINE0000001" for s in result.sources)


def test_library_first_search_respects_the_tool_budget(monkeypatch):
    monkeypatch.setattr(agent_mod, "search_corpus_tool", lambda corpus, **kw: "hit")
    plan = "\n".join(f"{i}. task {i}" for i in range(1, 5))
    llm = ScriptedLLM([plan] + ['TOOL: search_corpus\nARGS: {"query": "x"}'] * 4 + ["done"])
    agent = LearningAgent(FakeCorpus(), AgentConfig(verbose=False, max_tool_calls=2), llm=llm,
                          allowed_video_ids=["MINE0000001"])
    assert len(agent.run("q").tool_calls) == 2           # priming call counts toward the cap
