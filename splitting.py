"""Step 2 - chunking, now with four strategies + parent/child expansion.

Strategies
----------
recursive    : the old RecursiveCharacterTextSplitter (kept as a baseline)
sentence     : packs whole sentences, never cuts an idea mid-sentence
semantic     : embeds sentences, breaks where adjacent-sentence similarity drops (semantic chunking)
time_window  : groups YouTube transcript snippets into ~N-second windows, preserving [mm:ss]

Parent/child
------------
Small child chunks are embedded and searched (precise matching). The best children are then
expanded to their larger parent chunk before generation (complete context). This directly fixes
the "chunk ends in the middle of the answer" failure mode.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingestion import get_transcript

_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]*")
_WS_RE = re.compile(r"\s+")
STRATEGIES = ("recursive", "sentence", "semantic", "time_window")


def _clean(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:6]


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    for m in _SENTENCE_RE.finditer(text):
        piece = m.group(0)
        if not piece.strip():
            continue
        start = m.start() + len(piece) - len(piece.lstrip())
        end = m.end() - (len(piece) - len(piece.rstrip()))
        if end > start:
            spans.append((start, end))
    return spans or [(0, len(text))]


def _percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    k = (len(ys) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return ys[lo] + (ys[hi] - ys[lo]) * (k - lo)


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _fmt_ts(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    seconds = max(0, int(round(float(seconds))))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _time_for_span(segments: list[dict], start: int, end: int) -> tuple[float | None, float | None]:
    if not segments:
        return None, None
    hits = [s for s in segments
            if s.get("end", 0) > start and s.get("start", 0) < end and "start_s" in s]
    if not hits:
        # A chunk can fall in the whitespace between two snippets; use the nearest snippet.
        hits = [s for s in segments if s.get("start", 0) >= end and "start_s" in s][:1] or \
               [s for s in segments if s.get("end", 0) <= start and "start_s" in s][-1:]
    if not hits:
        return None, None
    return min(float(s["start_s"]) for s in hits), max(float(s["end_s"]) for s in hits)


def _make_chunk(doc: Document, start: int, end: int, ordinal: int, strategy: str,
                collection_source: str | None = None) -> Document | None:
    text = _clean(doc.page_content[start:end])
    if not text:
        return None
    source = collection_source or doc.metadata.get("source", "doc")
    start_s, end_s = _time_for_span(doc.metadata.get("segments", []), start, end)
    meta = {k: v for k, v in doc.metadata.items() if k != "segments"}
    meta.update({
        "source": str(source),
        "chunk_id": f"{source}-{strategy[:3]}-{ordinal:04d}-{_digest(text)}",
        "chunk_strategy": strategy,
        "chunk_ordinal": ordinal,
        "start_index": int(start),
        "end_index": int(end),
    })
    if start_s is not None and end_s is not None:
        meta.update({"start_s": round(start_s, 2), "end_s": round(end_s, 2),
                     "timestamp": _fmt_ts(start_s), "timestamp_end": _fmt_ts(end_s)})
    return Document(page_content=text, metadata=meta)


def _pack_spans(text: str, spans: list[tuple[int, int]], size: int, overlap: int) -> list[tuple[int, int]]:
    """Pack sentence spans into chunks of <= size chars, with overlap."""
    if not spans:
        return []
    out, i = [], 0
    while i < len(spans):
        start = spans[i][0]
        j = i
        while j + 1 < len(spans) and spans[j + 1][1] - start <= size:
            j += 1
        end = spans[j][1]
        out.append((start, end))
        if j + 1 >= len(spans):
            break
        prev_i = i
        i = j + 1
        # rewind into the overlap, but always make progress
        while i - 1 >= prev_i and spans[i - 1][0] >= end - overlap:
            i -= 1
        if i <= prev_i:
            i = prev_i + 1
    return out


def _sentence_chunks(doc: Document, size: int, overlap: int) -> list[Document]:
    spans = _sentence_spans(doc.page_content)
    out = []
    for n, (start, end) in enumerate(_pack_spans(doc.page_content, spans, size, overlap)):
        chunk = _make_chunk(doc, start, end, n, "sentence")
        if chunk:
            out.append(chunk)
    return out


def _time_window_chunks(doc: Document, size: int, overlap: int, max_seconds: float = 60.0) -> list[Document]:
    segments = [s for s in doc.metadata.get("segments", []) if s.get("text")]
    if not any("start_s" in s for s in segments):
        return _sentence_chunks(doc, size, overlap)

    units = [s for s in segments if "start_s" in s]
    out, i = [], 0
    while i < len(units):
        start = units[i]["start"]
        start_s = units[i]["start_s"]
        j = i
        while j + 1 < len(units):
            nxt = units[j + 1]
            if nxt["end"] - start > size or nxt["end_s"] - start_s > max_seconds:
                break
            j += 1
        end = units[j]["end"]
        chunk = _make_chunk(doc, start, end, len(out), "time_window")
        if chunk:
            out.append(chunk)
        if j + 1 >= len(units):
            break
        prev_i = i
        i = j + 1
        while i - 1 >= prev_i and units[i - 1]["start"] >= end - overlap:
            i -= 1
        if i <= prev_i:
            i = prev_i + 1
    return out or _sentence_chunks(doc, size, overlap)


def _semantic_chunks(doc: Document, size: int, overlap: int, embedding=None,
                     breakpoint_percentile: float = 30.0) -> list[Document]:
    spans = _sentence_spans(doc.page_content)
    if len(spans) < 3:
        return _sentence_chunks(doc, size, overlap)
    sentences = [_clean(doc.page_content[s:e]) for s, e in spans]
    if embedding is None:
        from embeddings import embeddings as embedding  # lazy: only semantic chunking needs it
    vectors = embedding.embed_documents(sentences)
    sims = [_cosine(vectors[i], vectors[i + 1]) for i in range(len(vectors) - 1)]
    threshold = _percentile(sims, breakpoint_percentile)

    groups: list[tuple[int, int]] = []
    group_start = spans[0][0]
    for i in range(len(spans) - 1):
        too_big = spans[i + 1][1] - group_start > size
        if sims[i] < threshold or too_big:
            groups.append((group_start, spans[i][1]))
            group_start = spans[i + 1][0]
    groups.append((group_start, spans[-1][1]))

    # Merge very small semantic groups with the next one so we do not create 20-char chunks.
    min_size = max(80, size // 3)
    merged: list[tuple[int, int]] = []
    for g in groups:
        if merged and (merged[-1][1] - merged[-1][0]) < min_size and (g[1] - merged[-1][0]) <= size:
            merged[-1] = (merged[-1][0], g[1])
        else:
            merged.append(g)
    # Re-split any group that is still too large.
    final: list[tuple[int, int]] = []
    for start, end in merged:
        if end - start <= size * 1.25:
            final.append((start, end))
        else:
            inner = [(s, e) for s, e in spans if s >= start and e <= end]
            final.extend(_pack_spans(doc.page_content, inner, size, overlap))
    out = []
    for n, (start, end) in enumerate(final):
        chunk = _make_chunk(doc, start, end, n, "semantic")
        if chunk:
            out.append(chunk)
    return out


def split_documents(documents: Iterable[Document], chunk_size: int = 800, chunk_overlap: int = 150,
                    strategy: str = "recursive", embedding=None, max_seconds: float = 60.0) -> list[Document]:
    """Split transcript documents into chunks. Default remains the old recursive baseline."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunk strategy {strategy!r}. Choose from {STRATEGIES}.")

    docs = list(documents)
    # One YouTube video = one document. If a caller passes many, process each and keep ids unique.
    chunks: list[Document] = []
    for doc in docs:
        if strategy == "recursive":
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True,
                separators=["\n\n", "\n", ". ", " ", ""],
            )
            sub = splitter.split_documents([Document(page_content=doc.page_content,
                                                     metadata={"source": doc.metadata.get("source", "doc")})])
            for i, piece in enumerate(sub):
                start = int(piece.metadata.get("start_index", 0))
                chunk = _make_chunk(doc, start, start + len(piece.page_content), len(chunks) + i, "recursive")
                if chunk:
                    chunks.append(chunk)
            continue

        if strategy == "sentence":
            parts = _sentence_chunks(doc, chunk_size, chunk_overlap)
        elif strategy == "semantic":
            parts = _semantic_chunks(doc, chunk_size, chunk_overlap, embedding=embedding)
        else:
            parts = _time_window_chunks(doc, chunk_size, chunk_overlap, max_seconds=max_seconds)

        # Re-number across documents so chunk_id stays unique.
        for part in parts:
            part.metadata["chunk_ordinal"] = len(chunks)
            part.metadata["chunk_id"] = (f"{part.metadata['source']}-{strategy[:3]}-"
                                         f"{len(chunks):04d}-{_digest(part.page_content)}")
            chunks.append(part)
    return chunks


def build_parent_child_chunks(documents: Iterable[Document], child_size: int = 500,
                              child_overlap: int = 100, parent_size: int = 1500,
                              strategy: str = "time_window", embedding=None,
                              max_seconds: float = 60.0) -> tuple[list[Document], list[Document]]:
    """Return (children, parents). Children are indexed; parents are used for generation."""
    docs = list(documents)
    children = split_documents(docs, chunk_size=child_size, chunk_overlap=child_overlap,
                               strategy=strategy, embedding=embedding, max_seconds=max_seconds)
    if not children:
        return [], []

    parent_size = max(parent_size, child_size * 2)
    text_by_source = {str(d.metadata.get("source", "doc")): d.page_content for d in docs}
    by_source: dict[str, list[Document]] = {}
    for c in children:
        by_source.setdefault(c.metadata["source"], []).append(c)

    parents: list[Document] = []
    for source, kids in by_source.items():
        kids.sort(key=lambda d: d.metadata.get("start_index", 0))
        doc_text = text_by_source.get(source, "")
        group: list[Document] = []

        def emit(group_docs: list[Document]):
            if not group_docs:
                return
            start = min(int(c.metadata.get("start_index", 0)) for c in group_docs)
            end = max(int(c.metadata.get("end_index", start + len(c.page_content))) for c in group_docs)
            text = _clean(doc_text[start:end]) or _clean(" ".join(c.page_content for c in group_docs))
            pid = f"{source}-parent-{len(parents):04d}-{_digest(text)}"
            meta = {k: v for k, v in group_docs[0].metadata.items()
                    if k not in ("chunk_id", "chunk_ordinal", "parent_id", "chunk_strategy")}
            meta.update({"chunk_id": pid, "parent_id": pid, "chunk_strategy": "parent",
                         "child_ids": [c.metadata["chunk_id"] for c in group_docs],
                         "start_index": start, "end_index": end})
            if "start_s" in group_docs[0].metadata:
                meta["start_s"] = min(c.metadata.get("start_s", 0) for c in group_docs)
                meta["end_s"] = max(c.metadata.get("end_s", 0) for c in group_docs)
                meta["timestamp"] = _fmt_ts(meta["start_s"])
                meta["timestamp_end"] = _fmt_ts(meta["end_s"])
            parent = Document(page_content=text, metadata=meta)
            parents.append(parent)
            for c in group_docs:
                c.metadata["parent_id"] = pid

        for child in kids:
            start = int(child.metadata.get("start_index", 0))
            end = int(child.metadata.get("end_index", start + len(child.page_content)))
            if group:
                group_start = int(group[0].metadata.get("start_index", 0))
                time_gap = start - int(group[-1].metadata.get("end_index", start))
                if end - group_start > parent_size or time_gap > 400:
                    emit(group)
                    group = []
            group.append(child)
        emit(group)
    return children, parents


def get_chunks(url: str, chunk_size: int = 500, chunk_overlap: int = 100,
               strategy: str = "time_window") -> list[Document]:
    return split_documents(get_transcript(url), chunk_size, chunk_overlap, strategy=strategy)


if __name__ == "__main__":
    target = input("Enter the YouTube video URL: ")
    chunks = get_chunks(target)
    print("Total chunks:", len(chunks))
    for i, chunk in enumerate(chunks[:5]):
        print(f"\n========== CHUNK {i + 1} ({chunk.metadata['chunk_id']}) "
              f"[{chunk.metadata.get('timestamp', '?')}-{chunk.metadata.get('timestamp_end', '?')}] ==========")
        print(chunk.page_content)
