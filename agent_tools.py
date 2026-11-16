"""
agent_tools.py
==============
Tool palette used by the agentic planner.  Each function is a self-contained
tool whose docstring acts as the tool description fed to the LLM.

All corpus-dependent tools accept `corpus` as the first argument so they
remain stateless and easy to test with any VideoCorpus instance.
"""

from __future__ import annotations

import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING

from llm import get_llm, invoke_with_retry
from ingestion import get_transcript

if TYPE_CHECKING:
    from corpus import VideoCorpus


# ---------------------------------------------------------------------------
# Private helper
# ---------------------------------------------------------------------------

def _fmt_clock(s: float) -> str:
    """Format *s* seconds as ``mm:ss`` or ``h:mm:ss``."""
    s = int(s)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


# ---------------------------------------------------------------------------
# 1. search_corpus_tool
# ---------------------------------------------------------------------------

def search_corpus_tool(
    corpus,
    query: str,
    k: int = 6,
    video_ids: list[str] | None = None,
) -> str:
    """Search the video corpus for passages relevant to *query*.

    Searches all indexed videos (or the subset in *video_ids*) using hybrid
    retrieval + reciprocal rank fusion and returns the top-k diverse excerpts
    formatted with citations.

    Args:
        corpus: A ``VideoCorpus`` instance holding the indexed videos.
        query:  The search query string.
        k:      Maximum number of results to return (default 6).
        video_ids: Optional list of video IDs to restrict the search to.

    Returns:
        A human-readable string with one block per result:
        ``[Video: <title> - <mm:ss>]\\n<excerpt>\\n``
        or an error message if the search fails.
    """
    try:
        hits = corpus.search(query, k=k, video_ids=video_ids)
    except Exception as exc:  # noqa: BLE001
        return f"Corpus search error: {exc}"

    if not hits:
        return "No results found in the corpus for that query."

    parts: list[str] = []
    for hit in hits:
        doc = hit.doc
        meta = doc.metadata or {}
        title = hit.video_title or hit.video_id
        start_s = meta.get("start_s", meta.get("start", 0))
        clock = _fmt_clock(float(start_s))
        excerpt = doc.page_content.strip()
        parts.append(f"[Video: {title} - {clock}]\n{excerpt}\n")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 2. get_transcript_window_tool
# ---------------------------------------------------------------------------

def get_transcript_window_tool(
    corpus,
    video_id: str,
    start_s: float,
    end_s: float,
) -> str:
    """Retrieve the spoken words from a specific time window of a video.

    Uses the corpus's ``get_window`` method to extract the verbatim transcript
    text between *start_s* and *end_s*.

    Args:
        corpus:   A ``VideoCorpus`` instance.
        video_id: The YouTube video ID.
        start_s:  Window start in seconds.
        end_s:    Window end in seconds.

    Returns:
        A string with a header and the transcript text:
        ``[<video_id> - <mm:ss> to <mm:ss>]\\n<text>``
        or an error message.
    """
    try:
        text = corpus.get_window(video_id, start_s, end_s)
    except Exception as exc:  # noqa: BLE001
        return f"Transcript window error: {exc}"

    header = f"[{video_id} - {_fmt_clock(start_s)} to {_fmt_clock(end_s)}]"
    return f"{header}\n{text}"


# ---------------------------------------------------------------------------
# 3. web_search_tool
# ---------------------------------------------------------------------------

def web_search_tool(query: str, max_results: int = 3) -> str:
    """Search the web using DuckDuckGo and return a brief formatted summary.

    Uses the ``duckduckgo_search`` library.  Returns up to 3 results with
    title, snippet (truncated to 400 characters), and URL.

    Args:
        query:       The search query.
        max_results: Maximum results to fetch (capped at 3).

    Returns:
        Formatted results:
        ``[Web: <title>]\\n<snippet>\\nURL: <url>\\n``
        or an error/unavailability message.
    """
    try:
        from duckduckgo_search import DDGS  # type: ignore[import]
    except ImportError:
        return "Web search unavailable: install duckduckgo-search"

    max_results = min(int(max_results), 3)

    try:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(r)
                if len(results) >= max_results:
                    break

        if not results:
            return "Web search returned no results."

        parts: list[str] = []
        for r in results:
            title = r.get("title", "No title")
            snippet = (r.get("body") or r.get("snippet") or "")[:400]
            url = r.get("href") or r.get("url", "")
            parts.append(f"[Web: {title}]\n{snippet}\nURL: {url}\n")
        return "\n".join(parts)

    except Exception as exc:  # noqa: BLE001
        return f"Web search failed: {exc}"


# ---------------------------------------------------------------------------
# 4. arxiv_search_tool
# ---------------------------------------------------------------------------

def arxiv_search_tool(query: str, max_results: int = 2) -> str:
    """Search ArXiv for academic papers matching *query*.

    Queries the ArXiv Atom API and parses the XML response.

    Args:
        query:       The search query (terms are matched against all fields).
        max_results: Maximum number of papers to return (default 2).

    Returns:
        Formatted results:
        ``[ArXiv: <title>]\\nAuthors: <authors>\\nAbstract: <abstract>\\nURL: <link>\\n``
        or an error message.
    """
    _NS = "http://www.w3.org/2005/Atom"

    try:
        encoded_query = urllib.parse.quote(query)
        url = (
            f"http://export.arxiv.org/api/query"
            f"?search_query=all:{encoded_query}"
            f"&max_results={int(max_results)}"
        )
        with urllib.request.urlopen(url, timeout=15) as resp:  # noqa: S310
            xml_bytes = resp.read()

        root = ET.fromstring(xml_bytes)
        entries = root.findall(f"{{{_NS}}}entry")

        if not entries:
            return "ArXiv search returned no results."

        parts: list[str] = []
        for entry in entries:
            title_el = entry.find(f"{{{_NS}}}title")
            title = (title_el.text or "").strip() if title_el is not None else "No title"

            abstract_el = entry.find(f"{{{_NS}}}summary")
            abstract = (abstract_el.text or "").strip() if abstract_el is not None else ""
            abstract = re.sub(r"\s+", " ", abstract)[:500]

            authors = []
            for author_el in entry.findall(f"{{{_NS}}}author"):
                name_el = author_el.find(f"{{{_NS}}}name")
                if name_el is not None and name_el.text:
                    authors.append(name_el.text.strip())
            authors_str = ", ".join(authors) if authors else "Unknown"

            link = ""
            for link_el in entry.findall(f"{{{_NS}}}link"):
                if link_el.get("rel") == "alternate":
                    link = link_el.get("href", "")
                    break
            if not link:
                id_el = entry.find(f"{{{_NS}}}id")
                link = (id_el.text or "").strip() if id_el is not None else ""

            parts.append(
                f"[ArXiv: {title}]\n"
                f"Authors: {authors_str}\n"
                f"Abstract: {abstract}\n"
                f"URL: {link}\n"
            )

        return "\n".join(parts)

    except Exception as exc:  # noqa: BLE001
        return f"ArXiv search failed: {exc}"


# ---------------------------------------------------------------------------
# 5. generate_study_guide_tool
# ---------------------------------------------------------------------------

def generate_study_guide_tool(corpus, video_id: str, llm=None) -> str:
    """Generate a structured study guide for a video.

    Retrieves the full transcript of *video_id* and asks the LLM to produce a
    markdown study guide covering: TL;DR, Core Concepts, Methodology /
    Architecture, Formulas / Code Snippets, and Exam / Interview Questions.

    Args:
        corpus:   A ``VideoCorpus`` instance.
        video_id: The YouTube video ID whose content to summarise.
        llm:      Optional LLM client; a default is loaded via ``get_llm()``
                  if not provided.

    Returns:
        The study guide as a markdown string, or an error message.
    """
    # --- get transcript ---
    try:
        transcript = corpus.get_window(video_id, 0, 999_999)
    except Exception:  # noqa: BLE001
        try:
            meta = get_transcript(video_id)
            if isinstance(meta, dict):
                segs = meta.get("segments", [])
                transcript = " ".join(s.get("text", "") for s in segs)
            else:
                transcript = str(meta)
        except Exception as exc2:  # noqa: BLE001
            return f"Could not retrieve transcript for {video_id}: {exc2}"

    if not transcript or not transcript.strip():
        return f"Transcript for {video_id} is empty; cannot generate study guide."

    if llm is None:
        try:
            llm = get_llm()
        except Exception as exc:  # noqa: BLE001
            return f"LLM initialisation failed: {exc}"

    prompt = (
        "You are an expert educator. Given the YouTube transcript below, generate a "
        "detailed Study Guide with sections:\n"
        "1) TL;DR (3 sentences)\n"
        "2) Core Concepts & Definitions (bullet points with timestamps if present)\n"
        "3) Key Methodology / Architecture Steps\n"
        "4) Important Formulas / Code Snippets\n"
        "5) Likely Exam/Interview Questions\n\n"
        f"Transcript:\n{transcript[:8000]}"
    )

    try:
        response = invoke_with_retry(llm, prompt)
        if hasattr(response, "content"):
            return response.content
        return str(response)
    except Exception as exc:  # noqa: BLE001
        return f"Study guide generation failed: {exc}"


# ---------------------------------------------------------------------------
# 6. generate_quiz_tool
# ---------------------------------------------------------------------------

def generate_quiz_tool(
    corpus,
    video_id: str,
    topic: str = "",
    n_questions: int = 5,
    llm=None,
) -> str:
    """Generate a multiple-choice active recall quiz from a video transcript.

    Args:
        corpus:      A ``VideoCorpus`` instance.
        video_id:    The YouTube video ID.
        topic:       Optional topic to focus the questions on.
        n_questions: Number of questions to generate (default 5).
        llm:         Optional LLM client.

    Returns:
        A string containing the quiz questions in the format:
        ``Q1: ...\\nA) ...\\nB) ...\\nC) ...\\nD) ...\\nCorrect: X\\nExplanation: ...``
        or an error message.
    """
    # --- get transcript ---
    try:
        transcript = corpus.get_window(video_id, 0, 999_999)
    except Exception:  # noqa: BLE001
        try:
            meta = get_transcript(video_id)
            if isinstance(meta, dict):
                segs = meta.get("segments", [])
                transcript = " ".join(s.get("text", "") for s in segs)
            else:
                transcript = str(meta)
        except Exception as exc2:  # noqa: BLE001
            return f"Could not retrieve transcript for {video_id}: {exc2}"

    if not transcript or not transcript.strip():
        return f"Transcript for {video_id} is empty; cannot generate quiz."

    if llm is None:
        try:
            llm = get_llm()
        except Exception as exc:  # noqa: BLE001
            return f"LLM initialisation failed: {exc}"

    topic_clause = f" about: {topic}" if topic else ""
    prompt = (
        f"Generate {n_questions} multiple-choice active recall questions{topic_clause}.\n"
        "Format each question exactly as:\n"
        "Q1: <question>\n"
        "A) <option>\n"
        "B) <option>\n"
        "C) <option>\n"
        "D) <option>\n"
        "Correct: <letter>\n"
        "Explanation: <explanation> (cite timestamp if possible)\n\n"
        f"Transcript:\n{transcript[:8000]}"
    )

    try:
        response = invoke_with_retry(llm, prompt)
        if hasattr(response, "content"):
            return response.content
        return str(response)
    except Exception as exc:  # noqa: BLE001
        return f"Quiz generation failed: {exc}"


# ---------------------------------------------------------------------------
# 7. compare_videos_tool
# ---------------------------------------------------------------------------

def compare_videos_tool(
    corpus,
    topic: str,
    video_id_a: str = "",
    video_id_b: str = "",
    video_ids: list[str] | None = None,
    llm=None,
) -> str:
    """Compare how two videos explain a given topic.

    Retrieves relevant excerpts from each video via corpus search, then asks
    the LLM to produce a structured comparison covering agreements, differences,
    unique insights, and contradictions.

    Args:
        corpus:     A ``VideoCorpus`` instance.
        topic:      The topic or concept to compare.
        video_id_a: YouTube video ID of the first video (optional if video_ids given).
        video_id_b: YouTube video ID of the second video (optional if video_ids given).
        video_ids:  Optional list of video IDs (takes first two).
        llm:        Optional LLM client.

    Returns:
        A markdown string with the comparison, or an error message.
    """
    if video_ids and len(video_ids) >= 2:
        video_id_a = video_id_a or video_ids[0]
        video_id_b = video_id_b or video_ids[1]

    if not video_id_a or not video_id_b:
        return "Comparison requires two video IDs (video_id_a and video_id_b)."
    def _search_one(vid: str) -> tuple[str, list]:
        """Return (title, hits) for a single video."""
        try:
            hits = corpus.search(topic, k=4, video_ids=[vid])
            title = hits[0].video_title if hits else vid
            return title, hits
        except Exception:  # noqa: BLE001
            return vid, []

    title_a, hits_a = _search_one(video_id_a)
    title_b, hits_b = _search_one(video_id_b)

    def _fmt_hits(hits) -> str:
        parts = []
        for h in hits:
            meta = h.doc.metadata or {}
            start_s = meta.get("start_s", meta.get("start", 0))
            clock = _fmt_clock(float(start_s))
            parts.append(f"  [{clock}] {h.doc.page_content.strip()}")
        return "\n".join(parts) if parts else "  (no relevant excerpts found)"

    excerpts_a = _fmt_hits(hits_a)
    excerpts_b = _fmt_hits(hits_b)

    if llm is None:
        try:
            llm = get_llm()
        except Exception as exc:  # noqa: BLE001
            return f"LLM initialisation failed: {exc}"

    prompt = (
        f"Compare how **{title_a}** and **{title_b}** explain '{topic}'.\n\n"
        f"### Excerpts from Video A — {title_a}:\n{excerpts_a}\n\n"
        f"### Excerpts from Video B — {title_b}:\n{excerpts_b}\n\n"
        "Produce a structured markdown comparison with these sections:\n"
        "1. **Agreements** – points both videos agree on\n"
        "2. **Differences** – where their explanations diverge\n"
        "3. **Unique insights from each** – what only Video A or only Video B covers\n"
        "4. **Conflicts or contradictions** – any factual disagreements\n"
    )

    try:
        response = invoke_with_retry(llm, prompt)
        if hasattr(response, "content"):
            return response.content
        return str(response)
    except Exception as exc:  # noqa: BLE001
        return f"Video comparison failed: {exc}"
