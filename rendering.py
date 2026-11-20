"""Presentation helpers for the Learning Assistant (pure functions, no Gradio, no I/O).

Everything user- or model-controlled is escaped before it reaches HTML; citation markers become
links only when they point at a real source.
"""
from __future__ import annotations

import html
import re
from typing import Iterable, Sequence

from service import format_clock

_MARKER = re.compile(r"\[(\d+)\]")


def _esc_md(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return (text.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
                .replace("<", "&lt;").replace(">", "&gt;"))


def _src(s, key, default=None):
    return s.get(key, default) if isinstance(s, dict) else getattr(s, key, default)


def link_citations(answer: str, sources: Sequence) -> str:
    """Turn ``[n]`` into a link to source n's timestamp; leave unknown markers untouched."""
    by_n = {int(_src(s, "n")): s for s in sources}

    def repl(m: re.Match) -> str:
        src = by_n.get(int(m.group(1)))
        url = _src(src, "url") if src is not None else ""
        if not url:
            return m.group(0)
        return "[\\[" + m.group(1) + "\\]](" + url + ")"      # markdown for a clickable "[n]"

    return _MARKER.sub(repl, answer or "")


def render_sources_md(sources: Sequence, only: Iterable[int] | None = None, max_chars: int = 220) -> str:
    """A compact, clickable list: ``n. [Video title · 12:31](url) - excerpt``."""
    wanted = None if only is None else set(only)
    lines = []
    for s in sources:
        n = int(_src(s, "n"))
        if wanted is not None and n not in wanted:
            continue
        kind = _src(s, "kind", "video")
        clock = "web" if kind == "web" else (format_clock(_src(s, "start_s")) or "video")
        title = _esc_md(str(_src(s, "title") or _src(s, "video_id") or "video"))[:80]
        tier = _src(s, "tier")
        if tier in ("library", "related"):
            clock += " · " + ("another video" if tier == "library" else "related video")
        excerpt = _esc_md((_src(s, "excerpt") or "")[:max_chars])
        if len(_src(s, "excerpt") or "") > max_chars:
            excerpt += "…"
        url = _src(s, "url") or ""
        label = f"{title} · {clock}"
        lines.append(f"{n}. [{label}]({url}) — {excerpt}" if url else f"{n}. {label} — {excerpt}")
    return "\n".join(lines)


TIER_BADGES = {"video": "From your selected video(s)", "video_all": "From your video library", "library": "From another video in your library",
               "both": "From your selected video and another in your library",
               "related": "From a related YouTube video (not in your library)",
               "web": "From the web - your videos did not cover this", "none": "Not found"}


def render_chat_answer(answer: str, sources: Sequence, citations: dict | None = None,
                       show_metrics: str = "", tier: str | None = None) -> str:
    """Answer with clickable markers plus a Sources list of the excerpts actually cited."""
    abstained = bool((citations or {}).get("abstained"))
    text = link_citations(answer, sources)
    if tier:
        text = f"*{TIER_BADGES.get(tier, tier)}*\n\n" + text
    cited = (citations or {}).get("markers") or []
    if not abstained and sources:
        body = render_sources_md(sources, only=cited or [int(_src(sources[0], "n"))])
        if body:
            text += "\n\n**Sources**\n" + body
    if show_metrics:
        text += f"\n\n*{show_metrics}*"
    return text


def sources_panel_html(sources: Sequence, cited: Iterable[int] | None = None) -> str:
    """Right-hand source drawer: one card per cited excerpt with video, time and link."""
    wanted = None if cited is None else set(cited)
    cards = []
    for s in sources:
        n = int(_src(s, "n"))
        if wanted is not None and n not in wanted:
            continue
        url = html.escape(_src(s, "url") or "#", quote=True)
        clock = html.escape(format_clock(_src(s, "start_s")) or "video")
        title = html.escape(str(_src(s, "title") or _src(s, "video_id") or "video"))
        excerpt = html.escape((_src(s, "excerpt") or "")[:260])
        cards.append(f'<a class="src-card" href="{url}" target="_blank" rel="noopener noreferrer">'
                     f'<span class="src-n">{n}</span><span class="src-body"><b>{title}</b>'
                     f'<em>{clock}</em><span>{excerpt}</span></span></a>')
    if not cards:
        return '<div class="empty-state">Sources for the latest answer appear here.</div>'
    return '<div class="src-list">' + "".join(cards) + "</div>"


def video_cards_html(rows: Sequence[dict]) -> str:
    if not rows:
        return ('<div class="empty-state"><b>No videos yet</b><br>'
                'Paste a YouTube link above to build your library.</div>')
    cards = []
    for r in rows:
        vid = html.escape(str(r.get("video_id", "")), quote=True)
        title = html.escape(str(r.get("title") or f"YouTube video {vid}"))
        thumb = html.escape(str(r.get("thumbnail_url") or ""), quote=True)
        dur = float(r.get("duration_s") or 0)
        mins = f"{int(dur // 60)}m {int(dur % 60):02d}s" if dur else "—"
        chan = html.escape(str(r.get("channel") or ""))
        status = ('<span class="chip ok">Indexed</span>' if r.get("indexed")
                  else '<span class="chip idle">Will index on first use</span>')
        img = (f'<img src="{thumb}" alt="" loading="lazy" referrerpolicy="no-referrer">' if thumb
               else '<div class="thumb-ph"></div>')
        cards.append(f'<div class="vcard">{img}<div class="vmeta"><b title="{title}">{title}</b>'
                     f'<span>{chan + " · " if chan else ""}{mins}</span>{status}'
                     f'<a href="https://youtu.be/{vid}" target="_blank" rel="noopener noreferrer">'
                     f'{vid}</a></div></div>')
    return '<div class="vgrid">' + "".join(cards) + "</div>"


def moments_md(hits: Sequence) -> str:
    """Moment-search results with clickable timestamps."""
    if not hits:
        return "_No matching moments in your library._"
    out = []
    for i, h in enumerate(hits, 1):
        meta = h.doc.metadata or {}
        start = meta.get("start_s")
        secs = max(0, int(round(float(start)))) if start is not None else None
        url = f"https://youtu.be/{h.video_id}" + (f"?t={secs}" if secs is not None else "")
        clock = format_clock(start) or "video"
        out.append(f"**{i}. [{_esc_md(h.video_title)} · {clock}]({url})**  \n"
                   f"{_esc_md(h.doc.page_content[:300])}…")
    return "\n\n".join(out)


def trace_md(result) -> str:
    """Research progress: plan, each tool call with outcome, cost."""
    lines = ["**Plan**"] + [f"{i}. {_esc_md(t)}" for i, t in enumerate(result.plan, 1)]
    lines += ["", "**Steps**"]
    for i, tc in enumerate(result.tool_calls, 1):
        mark = "✓" if tc.ok else "✗"
        detail = "" if tc.ok else f" — {_esc_md(tc.result)}"
        lines.append(f"{i}. {mark} `{tc.tool_name}` ({tc.latency_s:.1f}s){detail}")
    lines += ["", f"*{result.total_latency_s:.1f}s · {result.input_tokens} in / "
                  f"{result.output_tokens} out tokens · ${result.cost_usd:.5f}*"]
    return "\n".join(lines)


def research_sources_md(sources: Sequence[dict]) -> str:
    out = []
    for s in sources:
        label = _esc_md(str(s.get("title") or s.get("url") or "source"))
        if s.get("type") == "video":
            label += f" · {s.get('timestamp', '')}"
        url = s.get("url") or ""
        out.append(f"- [{label}]({url})" if url else f"- {label}")
    return "\n".join(out)
