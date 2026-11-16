"""
agent.py — Agentic planner & synthesizer (the brain of the YouTube RAG system).

Implements LearningAgent, which plans retrieval tasks, picks and runs tools,
then synthesizes a comprehensive, cited educational answer.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from corpus import VideoCorpus
from agent_tools import (
    search_corpus_tool,
    get_transcript_window_tool,
    web_search_tool,
    arxiv_search_tool,
    generate_study_guide_tool,
    generate_quiz_tool,
    compare_videos_tool,
)
from llm import get_llm, invoke_with_retry


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    """Runtime configuration for LearningAgent."""

    max_tool_calls: int = 8
    max_seconds: float = 90.0
    max_context_chars: int = 20000
    gen_model: str = "gemini-2.0-flash-lite"
    enable_web_search: bool = True
    enable_arxiv: bool = True
    verbose: bool = True


# ---------------------------------------------------------------------------
# Data-transfer objects
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    """Record of a single tool invocation."""

    tool_name: str
    args: dict
    result: str
    latency_s: float


@dataclass
class AgentResult:
    """Final result returned by LearningAgent.run()."""

    question: str
    answer: str
    tool_calls: list[ToolCall]
    total_latency_s: float
    cost_usd: float
    sources: list[dict]   # each: {type, video_id, title, url, timestamp}
    plan: list[str]


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class LearningAgent:
    """
    Agentic planner + synthesizer.

    Given a learning question it:
    1. Decomposes it into sub-tasks (plan).
    2. Picks and runs the best tool for each sub-task.
    3. Synthesises a comprehensive, cited answer from all findings.
    """

    # Tool descriptions shown to the LLM when picking a tool
    _TOOL_DESCRIPTIONS: dict[str, str] = {
        "search_corpus": "Search the video corpus for relevant transcript segments. Args: query (str), k (int, optional), video_ids (list[str], optional).",
        "get_transcript_window": "Retrieve the exact transcript text between two timestamps. Args: video_id (str), start_s (float), end_s (float).",
        "web_search": "Search the web for up-to-date information. Args: query (str), max_results (int, optional).",
        "arxiv_search": "Search ArXiv for academic papers. Args: query (str), max_results (int, optional).",
        "compare_videos": "Compare two or more videos on a topic. Args: video_ids (list[str]), topic (str).",
        "generate_study_guide": "Generate a structured study guide for a video. Args: video_id (str).",
        "generate_quiz": "Generate quiz questions for a video. Args: video_id (str), topic (str, optional), n (int, optional).",
    }

    def __init__(self, corpus: VideoCorpus, config: AgentConfig | None = None) -> None:
        self.corpus = corpus
        self.config = config or AgentConfig()
        self.llm = get_llm(self.config.gen_model)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str) -> None:
        if self.config.verbose:
            print(f"[LearningAgent] {msg}")

    def _plan(self, question: str) -> list[str]:
        """Decompose *question* into 2-4 concrete sub-tasks via LLM."""
        prompt = (
            "You are a research planner. Break the following learning question into "
            "2-4 concrete sub-questions or retrieval tasks that together fully answer it. "
            "Each task should be specific. Output as a numbered list (1. ... 2. ... etc).\n\n"
            f"Question: {question}"
        )
        try:
            raw: str = invoke_with_retry(self.llm, prompt)
        except Exception as exc:
            self._log(f"_plan LLM error: {exc}")
            return [question]

        tasks: list[str] = []
        for line in raw.splitlines():
            line = line.strip()
            m = re.match(r"^\d+[.)]\s*(.+)$", line)
            if m:
                tasks.append(m.group(1).strip())

        if not tasks:
            tasks = [question]

        self._log(f"Plan: {tasks}")
        return tasks

    def _pick_tool(self, task: str, available_tools: list[str]) -> tuple[str, dict]:
        """Ask the LLM to pick the best tool and args for *task*."""
        tools_desc = "\n".join(
            f"- {name}: {self._TOOL_DESCRIPTIONS.get(name, '')}"
            for name in available_tools
        )
        prompt = (
            f"Given this task: '{task}', pick the best tool from: {list(available_tools)}.\n"
            "Reply with EXACTLY:\n"
            "TOOL: <tool_name>\n"
            "ARGS: <json dict of args>\n\n"
            f"Available tools:\n{tools_desc}"
        )
        fallback = ("search_corpus", {"query": task})
        try:
            raw: str = invoke_with_retry(self.llm, prompt)
        except Exception as exc:
            self._log(f"_pick_tool LLM error: {exc}")
            return fallback

        tool_name: str | None = None
        args: dict = {}

        for line in raw.splitlines():
            line = line.strip()
            if line.upper().startswith("TOOL:"):
                tool_name = line.split(":", 1)[1].strip()
            elif line.upper().startswith("ARGS:"):
                raw_args = line.split(":", 1)[1].strip()
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    # Try to find JSON object anywhere in the remaining text
                    m = re.search(r"\{.*\}", raw, re.DOTALL)
                    if m:
                        try:
                            args = json.loads(m.group())
                        except json.JSONDecodeError:
                            args = {}

        if tool_name not in available_tools:
            self._log(f"_pick_tool: '{tool_name}' not in available_tools, falling back")
            return fallback

        self._log(f"Picked tool={tool_name} args={args}")
        return (tool_name, args)

    def _run_tool(self, tool_name: str, args: dict) -> str:
        """Dispatch *tool_name* with *args* and return the string result."""
        dispatch: dict[str, Any] = {
            "search_corpus": lambda a: search_corpus_tool(self.corpus, **a),
            "get_transcript_window": lambda a: get_transcript_window_tool(self.corpus, **a),
            "web_search": lambda a: web_search_tool(**a),
            "arxiv_search": lambda a: arxiv_search_tool(**a),
            "compare_videos": lambda a: compare_videos_tool(self.corpus, llm=self.llm, **a),
            "generate_study_guide": lambda a: generate_study_guide_tool(self.corpus, llm=self.llm, **a),
            "generate_quiz": lambda a: generate_quiz_tool(self.corpus, llm=self.llm, **a),
        }
        fn = dispatch.get(tool_name)
        if fn is None:
            return f"[Error] Unknown tool: {tool_name}"
        try:
            result = fn(args)
            # Truncate to avoid blowing the context window
            if len(result) > self.config.max_context_chars:
                result = result[: self.config.max_context_chars] + "\n...[truncated]"
            return result
        except Exception as exc:
            return f"[Error] Tool '{tool_name}' raised: {exc}"

    def _synthesize(
        self,
        question: str,
        plan: list[str],
        tool_results: list[ToolCall],
    ) -> str:
        """Synthesise a comprehensive, cited answer from all tool findings."""
        formatted = ""
        for i, tc in enumerate(tool_results, 1):
            formatted += (
                f"\n--- Finding {i} (tool={tc.tool_name}, args={tc.args}) ---\n"
                f"{tc.result}\n"
            )

        prompt = (
            "You are an expert educator and research synthesizer. "
            "Answer the following question comprehensively using ONLY the provided research findings. "
            "For each claim, cite the source as [Video: Title - mm:ss] or [Web: URL] or [ArXiv: title]. "
            "If two sources disagree, explicitly note the conflict. "
            "If a source is irrelevant, ignore it.\n\n"
            f"Question: {question}\n\n"
            f"Research Findings:\n{formatted}\n\n"
            "Provide a clear, well-structured educational answer with sections, examples, and citations."
        )
        try:
            answer: str = invoke_with_retry(self.llm, prompt)
        except Exception as exc:
            self._log(f"_synthesize LLM error: {exc}")
            answer = f"[Synthesis failed: {exc}]\n\nRaw findings:\n{formatted}"
        return answer

    # ------------------------------------------------------------------
    # Source extraction
    # ------------------------------------------------------------------

    def _extract_sources(self, tool_calls: list[ToolCall]) -> list[dict]:
        """Parse tool results for citation markers and build source records."""
        sources: list[dict] = []
        seen: set[str] = set()

        for tc in tool_calls:
            text = tc.result

            # Video citations: [Video: Title - mm:ss]
            for m in re.finditer(r"\[Video:\s*([^\]]+?)\s*-\s*(\d+:\d{2})\]", text):
                title, timestamp = m.group(1).strip(), m.group(2).strip()
                key = f"video:{title}:{timestamp}"
                if key not in seen:
                    seen.add(key)
                    sources.append({
                        "type": "video",
                        "video_id": "",
                        "title": title,
                        "url": "",
                        "timestamp": timestamp,
                    })

            # Web citations: [Web: URL]
            for m in re.finditer(r"\[Web:\s*(https?://[^\]]+)\]", text):
                url = m.group(1).strip()
                key = f"web:{url}"
                if key not in seen:
                    seen.add(key)
                    sources.append({
                        "type": "web",
                        "video_id": "",
                        "title": url,
                        "url": url,
                        "timestamp": "",
                    })

            # ArXiv citations: [ArXiv: title]
            for m in re.finditer(r"\[ArXiv:\s*([^\]]+)\]", text):
                title = m.group(1).strip()
                key = f"arxiv:{title}"
                if key not in seen:
                    seen.add(key)
                    sources.append({
                        "type": "arxiv",
                        "video_id": "",
                        "title": title,
                        "url": "",
                        "timestamp": "",
                    })

        return sources

    # ------------------------------------------------------------------
    # Cost estimation
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_cost(all_text: str, answer: str) -> float:
        """Rough token-count cost estimate (Gemini Flash Lite pricing)."""
        input_tokens = len(all_text) / 4
        output_tokens = len(answer) / 4
        cost = (input_tokens / 1_000_000) * 0.075 + (output_tokens / 1_000_000) * 0.30
        return round(cost, 8)

    # ------------------------------------------------------------------
    # Available-tools helper
    # ------------------------------------------------------------------

    def _available_tools(self) -> list[str]:
        tools = ["search_corpus", "get_transcript_window", "compare_videos",
                 "generate_study_guide", "generate_quiz"]
        if self.config.enable_web_search:
            tools.append("web_search")
        if self.config.enable_arxiv:
            tools.append("arxiv_search")
        return tools

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self, question: str) -> AgentResult:
        """
        Main entry point.

        Plans, dispatches tools, and synthesises a cited educational answer.
        """
        t0 = time.perf_counter()
        tool_calls: list[ToolCall] = []
        available = self._available_tools()

        # 1. Plan
        plan = self._plan(question)

        # 2. Execute sub-tasks
        for sub_task in plan:
            if len(tool_calls) >= self.config.max_tool_calls:
                self._log("Reached max_tool_calls limit, stopping early.")
                break

            elapsed = time.perf_counter() - t0
            if elapsed >= self.config.max_seconds:
                self._log(f"Time budget exceeded ({elapsed:.1f}s), stopping early.")
                break

            tool_name, args = self._pick_tool(sub_task, available)

            t_tool = time.perf_counter()
            result = self._run_tool(tool_name, args)
            latency = time.perf_counter() - t_tool

            tool_calls.append(ToolCall(
                tool_name=tool_name,
                args=args,
                result=result,
                latency_s=round(latency, 3),
            ))
            self._log(f"Ran {tool_name} in {latency:.2f}s")

        # 3. Synthesise
        answer = self._synthesize(question, plan, tool_calls)

        # 4. Extract sources
        sources = self._extract_sources(tool_calls)

        # 5. Estimate cost
        all_text = " ".join(tc.result for tc in tool_calls) + " " + question
        cost = self._estimate_cost(all_text, answer)

        total_latency = time.perf_counter() - t0
        self._log(f"Done in {total_latency:.2f}s, cost≈${cost:.6f}")

        return AgentResult(
            question=question,
            answer=answer,
            tool_calls=tool_calls,
            total_latency_s=round(total_latency, 3),
            cost_usd=cost,
            sources=sources,
            plan=plan,
        )

    def study(self, video_id: str) -> str:
        """Generate a structured study guide for *video_id*."""
        return generate_study_guide_tool(self.corpus, video_id=video_id, llm=self.llm)

    def quiz(self, video_id: str, topic: str = "", n: int = 5) -> str:
        """Generate *n* quiz questions for *video_id*, optionally on *topic*."""
        return generate_quiz_tool(self.corpus, video_id=video_id, topic=topic, n_questions=n, llm=self.llm)
