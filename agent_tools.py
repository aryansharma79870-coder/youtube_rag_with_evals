"""Tool palette for the agent and the Studio features (study guide, quiz, compare).

Contract (important): a tool either returns real content or raises :class:`ToolError`.
It never returns an error message disguised as content, so callers can never cache a failure
as if it were a study guide or hand it to the synthesiser as evidence.

All corpus-dependent tools take ``corpus`` first and an explicit ``video_ids`` scope, so access
control stays in the caller (the library service), never in a UI filter.
"""
from __future__ import annotations

import json
import math
import re
import time
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from typing import Sequence

from errors import UserFacingError
from llm import get_llm, invoke_with_retry, message_text

MAX_SECTION_CHARS = 12_000       # ~3k tokens per LLM call
MAX_SECTIONS = 8                 # bounds LLM calls per study guide / quiz


class ToolError(UserFacingError):
    """A tool could not produce a result. The message is safe to show to the user."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt_clock(s: float) -> str:
    s = max(0, int(s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def _llm_or_default(llm):
    if llm is not None:
        return llm
    try:
        return get_llm()
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"The language model is not available: {type(exc).__name__}") from exc


def _ask(llm, prompt: str, deadline: float | None = None) -> str:
    try:
        text = message_text(invoke_with_retry(llm, prompt, deadline=deadline, verbose=False)).strip()
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"The language model call failed ({type(exc).__name__}).") from exc
    if not text:
        raise ToolError("The language model returned an empty response.")
    return text


def split_transcript(lines: Sequence[str], max_chars: int = MAX_SECTION_CHARS,
                     max_sections: int = MAX_SECTIONS) -> list[str]:
    """Group timed transcript lines into <= ``max_sections`` contiguous sections.

    Covers the *whole* transcript: the section size grows when the video is long, instead of
    silently dropping everything after the first few thousand characters.
    """
    lines = [ln for ln in lines if ln and ln.strip()]
    total = sum(len(ln) + 1 for ln in lines)
    if not lines:
        return []
    budget = max(max_chars, math.ceil(total / max_sections))
    sections, cur, size = [], [], 0
    for ln in lines:
        if cur and size + len(ln) + 1 > budget:
            sections.append("\n".join(cur))
            cur, size = [], 0
        cur.append(ln)
        size += len(ln) + 1
    if cur:
        sections.append("\n".join(cur))
    return sections


def _timed_lines(corpus, video_id: str) -> list[str]:
    try:
        blocks = corpus.timed_transcript(video_id)
    except KeyError as exc:
        raise ToolError(f"Video {video_id} is not in your library.") from exc
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Could not load the transcript for {video_id}: {exc}") from exc
    lines = [f"[{_fmt_clock(t)}] {text}" for t, text in blocks if text and text.strip()]
    if not lines:
        raise ToolError(f"The transcript for {video_id} is empty.")
    return lines


# ---------------------------------------------------------------------------
# 1. search_corpus_tool
# ---------------------------------------------------------------------------

def search_corpus_tool(corpus, query: str, k: int = 6,
                       video_ids: Sequence[str] | None = None) -> str:
    """Search the given videos for passages relevant to *query*.

    ``video_ids`` is required: it is the caller's authorised scope. An empty scope yields a
    "no results" message, never an unrestricted search.
    """
    if video_ids is None:
        raise ToolError("search_corpus needs an explicit video scope.")
    if not (query or "").strip():
        raise ToolError("Enter something to search for.")
    try:
        hits = corpus.search(query, k=int(k), video_ids=list(video_ids))
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Search failed: {exc}") from exc
    if not hits:
        return "No results found in your library for that query."

    parts = []
    for hit in hits:
        meta = hit.doc.metadata or {}
        start_s = meta.get("start_s", 0) or 0
        parts.append(
            f"[Video: {hit.video_title} - {_fmt_clock(float(start_s))} | {hit.video_id}]\n"
            f"{hit.doc.page_content.strip()}\n"
        )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 2. get_transcript_window_tool
# ---------------------------------------------------------------------------

def get_transcript_window_tool(corpus, video_id: str, start_s: float, end_s: float,
                               video_ids: Sequence[str] | None = None) -> str:
    if video_ids is not None and video_id not in video_ids:
        raise ToolError(f"Video {video_id} is not in your library.")
    try:
        text = corpus.get_window(video_id, float(start_s), float(end_s))
    except KeyError as exc:
        raise ToolError(f"Video {video_id} is not in your library.") from exc
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Could not read the transcript window: {exc}") from exc
    if not text.strip():
        raise ToolError("No transcript text falls inside that time window.")
    return f"[{video_id} - {_fmt_clock(start_s)} to {_fmt_clock(end_s)}]\n{text}"


# ---------------------------------------------------------------------------
# 3. web_search_tool
# ---------------------------------------------------------------------------

def _ddgs_class():
    try:
        from ddgs import DDGS  # type: ignore[import]  # successor package
        return DDGS
    except ImportError:
        pass
    try:
        from duckduckgo_search import DDGS  # type: ignore[import]  # legacy package
        return DDGS
    except ImportError as exc:
        raise ToolError("Web search is unavailable: install the 'ddgs' package.") from exc


def web_search_results(query: str, max_results: int = 3, retries: int = 1,
                       retry_delay_s: float = 3.0) -> list[dict]:
    """Structured web results ``[{title, url, snippet}]``. Raises ToolError; [] means no results."""
    if not (query or "").strip():
        raise ToolError("Enter something to search for.")
    DDGS = _ddgs_class()
    max_results = max(1, min(int(max_results), 8))
    raw, last = None, None
    for attempt in range(retries + 1):          # search engines throttle bursts: one short retry
        try:
            with DDGS() as ddgs:
                raw = list(ddgs.text(query, max_results=max_results))[:max_results]
            break
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt < retries:
                time.sleep(retry_delay_s)
    if raw is None:
        raise ToolError(f"Web search failed ({type(last).__name__}).") from last
    out = []
    for r in raw:
        url = r.get("href") or r.get("url", "")
        snippet = (r.get("body") or r.get("snippet") or "").strip()
        if url and snippet:
            out.append({"title": (r.get("title") or url).strip(), "url": url, "snippet": snippet[:600]})
    return out


def web_search_tool(query: str, max_results: int = 3) -> str:
    """Search the web (DuckDuckGo). Raises ToolError on failure; an empty result is a valid answer."""
    results = web_search_results(query, max_results)
    if not results:
        return "Web search returned no results."
    return "\n".join(f"[Web: {r['url']}]\n{r['title']}\n{r['snippet'][:400]}\n" for r in results)


# ---------------------------------------------------------------------------
# 4. arxiv_search_tool
# ---------------------------------------------------------------------------

def arxiv_search_tool(query: str, max_results: int = 2) -> str:
    if not (query or "").strip():
        raise ToolError("Enter something to search for.")
    ns = "http://www.w3.org/2005/Atom"
    url = ("https://export.arxiv.org/api/query"
           f"?search_query=all:{urllib.parse.quote(query)}&max_results={max(1, min(int(max_results), 5))}")
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:  # noqa: S310 - fixed https host
            root = ET.fromstring(resp.read())
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"ArXiv search failed ({type(exc).__name__}).") from exc

    entries = root.findall(f"{{{ns}}}entry")
    if not entries:
        return "ArXiv search returned no results."
    parts = []
    for entry in entries:
        def text_of(tag):
            el = entry.find(f"{{{ns}}}{tag}")
            return re.sub(r"\s+", " ", (el.text or "")).strip() if el is not None else ""

        authors = [a.text.strip() for a in entry.findall(f"{{{ns}}}author/{{{ns}}}name") if a.text]
        link = next((l.get("href", "") for l in entry.findall(f"{{{ns}}}link")
                     if l.get("rel") == "alternate"), "") or text_of("id")
        parts.append(f"[ArXiv: {text_of('title')}]\nAuthors: {', '.join(authors) or 'Unknown'}\n"
                     f"Abstract: {text_of('summary')[:500]}\nURL: {link}\n")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 5. Study guide (full transcript, map-reduce)
# ---------------------------------------------------------------------------

def generate_study_guide_tool(corpus, video_id: str, llm=None,
                              video_ids: Sequence[str] | None = None,
                              deadline: float | None = None) -> str:
    """Study guide covering the *entire* transcript. Raises ToolError; never returns an error string."""
    if video_ids is not None and video_id not in video_ids:
        raise ToolError(f"Video {video_id} is not in your library.")
    sections = split_transcript(_timed_lines(corpus, video_id))
    llm = _llm_or_default(llm)

    if len(sections) == 1:
        notes_block = sections[0]
    else:
        notes = []
        for i, section in enumerate(sections, 1):
            notes.append(f"### Part {i}/{len(sections)}\n" + _ask(
                llm,
                "Extract detailed study notes from this part of a video transcript. Keep concepts, "
                "definitions, numbers, formulas and the [mm:ss] timestamp where each appears. "
                "Use only the transcript.\n\nTranscript part:\n" + section, deadline))
        notes_block = "\n\n".join(notes)

    return _ask(
        llm,
        "You are an expert educator. From the material below (a video transcript or notes covering the "
        "WHOLE video) write a Study Guide in Markdown with sections:\n"
        "1) TL;DR (3 sentences)\n2) Core Concepts & Definitions (bullets, with [mm:ss] timestamps)\n"
        "3) Key Methodology / Architecture Steps\n4) Important Formulas / Code Snippets (say 'none' if absent)\n"
        "5) Likely Exam/Interview Questions\nUse only the material; do not invent facts.\n\n"
        f"Material:\n{notes_block}", deadline)


# ---------------------------------------------------------------------------
# 6. Quiz (structured, validated)
# ---------------------------------------------------------------------------

@dataclass
class QuizQuestion:
    question: str
    options: dict[str, str]
    correct: str
    explanation: str

    def valid(self) -> bool:
        return (bool(self.question.strip()) and sorted(self.options) == ["A", "B", "C", "D"]
                and all(v.strip() for v in self.options.values())
                and self.correct in self.options and bool(self.explanation.strip()))


_Q_RE = re.compile(r"^\s*Q\d*[:.)]\s*(.+)$", re.I)
_OPT_RE = re.compile(r"^\s*([A-D])[).:]\s*(.+)$")
_CORRECT_RE = re.compile(r"^\s*Correct(?: answer)?\s*[:\-]\s*\(?([A-D])\)?", re.I)
_EXPL_RE = re.compile(r"^\s*Explanation\s*[:\-]\s*(.*)$", re.I)


def parse_quiz(text: str) -> list[QuizQuestion]:
    """Parse the strict Q/A/B/C/D/Correct/Explanation format; drops malformed questions."""
    out: list[QuizQuestion] = []
    cur: dict | None = None
    last = None

    def flush():
        nonlocal cur
        if cur:
            q = QuizQuestion(cur["q"], cur["opts"], cur.get("correct", ""), cur.get("expl", "").strip())
            if q.valid():
                out.append(q)
        cur = None

    for raw in (text or "").splitlines():
        line = raw.strip().lstrip("*# ").replace("**", "")
        if not line:
            continue
        if (m := _Q_RE.match(line)):
            flush()
            cur, last = {"q": m.group(1).strip(), "opts": {}}, "q"
        elif cur is None:
            continue
        elif (m := _OPT_RE.match(line)):
            cur["opts"][m.group(1)] = m.group(2).strip()
            last = "opt"
        elif (m := _CORRECT_RE.match(line)):
            cur["correct"] = m.group(1).upper()
            last = "correct"
        elif (m := _EXPL_RE.match(line)):
            cur["expl"] = m.group(1)
            last = "expl"
        elif last == "expl":
            cur["expl"] += " " + line
    flush()
    return out


def render_quiz(questions: Sequence[QuizQuestion], reveal: bool = True) -> str:
    blocks = []
    for i, q in enumerate(questions, 1):
        lines = [f"**Q{i}. {q.question}**", ""]
        lines += [f"- **{k})** {v}" for k, v in sorted(q.options.items())]
        if reveal:
            lines += ["", f"**Answer: {q.correct}** — {q.explanation}"]
        blocks.append("\n".join(lines))
    return "\n\n---\n\n".join(blocks)


def quiz_to_json(questions: Sequence[QuizQuestion]) -> str:
    return json.dumps([asdict(q) for q in questions], ensure_ascii=False)


def quiz_from_json(raw: str) -> list[QuizQuestion]:
    try:
        return [QuizQuestion(**d) for d in json.loads(raw)]
    except (TypeError, ValueError, KeyError):
        return []


def generate_quiz(corpus, video_id: str, topic: str = "", n_questions: int = 5, llm=None,
                  video_ids: Sequence[str] | None = None,
                  deadline: float | None = None) -> list[QuizQuestion]:
    """Questions drawn from the whole transcript. Raises ToolError unless valid MCQs were produced."""
    if video_ids is not None and video_id not in video_ids:
        raise ToolError(f"Video {video_id} is not in your library.")
    n_questions = max(1, min(int(n_questions), 20))
    sections = split_transcript(_timed_lines(corpus, video_id))
    llm = _llm_or_default(llm)
    per_section = max(1, math.ceil(n_questions / len(sections)))
    topic_clause = f" Focus on: {topic}." if topic.strip() else ""

    # Spread the questions over the whole video: with fewer questions than sections, take evenly
    # spaced sections (first..last) instead of stopping after the first few.
    if n_questions < len(sections):
        step = (len(sections) - 1) / max(1, n_questions - 1)
        chosen = [sections[round(i * step)] for i in range(n_questions)] if n_questions > 1 else [sections[0]]
    else:
        chosen = sections

    questions: list[QuizQuestion] = []
    for section in chosen:
        if len(questions) >= n_questions:
            break
        prompt = (
            f"Write {per_section} multiple-choice active-recall question(s) from this part of a video "
            f"transcript.{topic_clause} Use only the transcript. Format each EXACTLY as:\n"
            "Q1: <question>\nA) <option>\nB) <option>\nC) <option>\nD) <option>\nCorrect: <letter>\n"
            "Explanation: <why, citing the [mm:ss] timestamp>\n\nTranscript:\n" + section)
        parsed = parse_quiz(_ask(llm, prompt, deadline))
        if not parsed:  # one stricter retry for malformed output
            parsed = parse_quiz(_ask(llm, prompt + "\n\nReturn ONLY questions in the exact format.", deadline))
        questions.extend(parsed)

    if not questions:
        raise ToolError("The model did not return any valid quiz questions. Please try again.")
    return questions[:n_questions]


def generate_quiz_tool(corpus, video_id: str, topic: str = "", n_questions: int = 5, llm=None,
                       video_ids: Sequence[str] | None = None, deadline: float | None = None) -> str:
    return render_quiz(generate_quiz(corpus, video_id, topic, n_questions, llm, video_ids, deadline))


# ---------------------------------------------------------------------------
# 7. Compare
# ---------------------------------------------------------------------------

def compare_videos_tool(corpus, topic: str, video_id_a: str = "", video_id_b: str = "",
                        video_ids: Sequence[str] | None = None, llm=None,
                        scope: Sequence[str] | None = None, deadline: float | None = None) -> str:
    """Compare two videos on a topic, with numbered, attributable evidence from each.

    ``video_ids`` keeps its old meaning (the two videos to compare); ``scope`` is the caller's
    authorised library and is what access is checked against.
    """
    if video_ids and len(video_ids) >= 2:
        video_id_a = video_id_a or video_ids[0]
        video_id_b = video_id_b or video_ids[1]
    if not video_id_a or not video_id_b or video_id_a == video_id_b:
        raise ToolError("Pick two different videos to compare.")
    if not (topic or "").strip():
        raise ToolError("Enter a topic to compare.")
    for vid in (video_id_a, video_id_b):
        if scope is not None and vid not in scope:
            raise ToolError(f"Video {vid} is not in your library.")

    evidence, labels = [], {}
    for tag, vid in (("A", video_id_a), ("B", video_id_b)):
        try:
            hits = corpus.search(topic, k=4, video_ids=[vid])
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"Could not search video {vid}: {exc}") from exc
        if not hits:
            raise ToolError(f"No passages about '{topic}' were found in video {vid}.")
        labels[tag] = hits[0].video_title
        for h in hits:
            start = (h.doc.metadata or {}).get("start_s", 0) or 0
            evidence.append(f"[{tag} {_fmt_clock(float(start))}] {h.doc.page_content.strip()}")

    llm = _llm_or_default(llm)
    return _ask(
        llm,
        f"Compare how Video A (\"{labels['A']}\") and Video B (\"{labels['B']}\") discuss '{topic}'. "
        "Use ONLY the excerpts. Cite each claim with its tag, e.g. [A 03:12] or [B 10:45]. "
        "If the excerpts do not support a point, do not make it.\n\nExcerpts:\n" + "\n\n".join(evidence) +
        "\n\nWrite Markdown with sections: **Agreements**, **Differences**, **Unique insights from each**, "
        "**Conflicts or contradictions** (write 'none found' when there are none).", deadline)
