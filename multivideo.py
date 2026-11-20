"""Shared RAG core for multi-video retrieval.

Single-video retrieval already lives in ``HybridRetriever`` and is evaluated. This module adds the
missing cross-video step *without* a second pipeline:

  * one video in scope  -> delegate to that video's own ``HybridRetriever`` (identical, evaluated path);
  * several videos      -> ONE global candidate pool:
        dense (raw Chroma distances, comparable because every video shares one embedding model)
        + a global BM25 index over all in-scope chunks (so IDF is global, not per video)
        -> RRF over those two *global* rankings
        -> cross-encoder over the whole pool (scores are comparable across videos)
        -> MMR with real embeddings so one long video cannot monopolise the context
        -> the same parent expansion / adaptive selection as the single-video path.

The caller decides which videos are in scope (access control); this module never widens it.
"""
from __future__ import annotations

import math
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Sequence

from langchain_core.documents import Document

from retriever import BM25Index, HybridRetriever, reciprocal_rank_fusion


# --------------------------------------------------------------------------- MMR

def _ngrams(text: str, n: int = 4) -> set[str]:
    t = re.sub(r"\s+", " ", text.lower()).strip()
    return {t[i:i + n] for i in range(len(t) - n + 1)} if len(t) >= n else {t}


def _jaccard(a: str, b: str) -> float:
    sa, sb = _ngrams(a), _ngrams(b)
    union = len(sa | sb)
    return len(sa & sb) / union if union else 1.0


def _unit(v: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v] if norm > 1e-10 else list(v)


def similarity_matrix(docs: Sequence[Document],
                      embed: Callable[[list[str]], list[list[float]]] | None) -> list[list[float]]:
    """Pairwise similarity: real embedding cosine when ``embed`` works, 4-gram Jaccard otherwise."""
    n = len(docs)
    texts = [d.page_content for d in docs]
    if embed is not None:
        try:
            vecs = [_unit(v) for v in embed(texts)]
            if len(vecs) == n:
                return [[sum(a * b for a, b in zip(vecs[i], vecs[j])) for j in range(n)]
                        for i in range(n)]
        except Exception:  # noqa: BLE001 - diversity is a refinement; never fail retrieval over it
            pass
    return [[1.0 if i == j else _jaccard(texts[i], texts[j]) for j in range(n)] for i in range(n)]


def mmr_select(candidates: list[tuple[str, Document, float]], k: int, lambda_param: float = 0.7,
               embed: Callable[[list[str]], list[list[float]]] | None = None
               ) -> list[tuple[str, Document, float]]:
    """Maximal Marginal Relevance over ``(video_id, doc, relevance)`` triples.

    Relevance is min-max normalised (dividing by the max alone made near-flat RRF scores
    irrelevant next to the similarity penalty). ``embed`` should be the index's embedding model.
    """
    if not candidates:
        return []
    k = min(k, len(candidates))
    scores = [s for _, _, s in candidates]
    lo, hi = min(scores), max(scores)
    rel = [1.0 if hi == lo else (s - lo) / (hi - lo) for s in scores]
    sim = similarity_matrix([d for _, d, _ in candidates], embed)

    chosen = [max(range(len(candidates)), key=lambda i: rel[i])]
    remaining = [i for i in range(len(candidates)) if i != chosen[0]]
    while len(chosen) < k and remaining:
        best = max(remaining, key=lambda i: lambda_param * rel[i]
                   - (1 - lambda_param) * max(sim[i][j] for j in chosen))
        chosen.append(best)
        remaining.remove(best)
    return [candidates[i] for i in chosen]


# --------------------------------------------------------------------------- retrieval

class GlobalRetriever:
    """Cross-video retrieval over a live ``{video_id: YouTubeRAG}`` registry."""

    def __init__(self, rags: dict, *, fetch_k: int = 20, mmr_lambda: float = 0.7,
                 embed: Callable[[list[str]], list[list[float]]] | None = None,
                 titles: Callable[[str], str] | None = None, bm25_cache_size: int = 8) -> None:
        self.rags = rags
        self.fetch_k = fetch_k
        self.mmr_lambda = mmr_lambda
        self.embed = embed
        self.titles = titles or (lambda vid: vid)
        self._bm25: "OrderedDict[tuple, BM25Index]" = OrderedDict()
        self._bm25_cap = bm25_cache_size

    # -- helpers
    def _label(self, doc: Document, video_id: str) -> Document:
        meta = dict(doc.metadata)
        meta["video_id"] = video_id
        meta["video_title"] = self.titles(video_id)
        return Document(page_content=doc.page_content, metadata=meta)

    def _bm25_for(self, ids: tuple[str, ...]) -> BM25Index:
        ids = tuple(sorted(ids))                 # same scope in any order -> same cached index
        key = tuple((v, id(self.rags[v])) for v in ids)
        index = self._bm25.get(key)
        if index is None:
            chunks = [c for v in ids for c in self.rags[v].chunks]
            index = BM25Index(chunks)
            self._bm25[key] = index
            while len(self._bm25) > self._bm25_cap:
                self._bm25.popitem(last=False)
        else:
            self._bm25.move_to_end(key)
        return index

    @staticmethod
    def _copy(doc: Document) -> Document:
        return Document(page_content=doc.page_content, metadata=dict(doc.metadata))

    # -- search
    def balanced_search(self, query: str, k: int, ids: Sequence[str]) -> list[Document]:
        """Comparison questions: every video contributes its own best passages.

        A single global ranking lets the most query-similar video take every slot, so "do A and B
        agree?" retrieves only A. Here each video runs its own (evaluated) retriever and the
        results are interleaved, so each video is represented. Measured by evidence_recall@k on
        the multi-video eval (comparison rows).
        """
        per_video = max(2, -(-k // len(ids)))            # ceil(k / n), at least 2 each
        lists = [[self._label(d, vid) for d in self.rags[vid].retrieve(query, k=per_video)] for vid in ids]
        out = []
        for rank in range(per_video):
            for docs in lists:
                if rank < len(docs):
                    out.append(docs[rank])
        return out[:max(k, 2 * len(ids))]

    def search(self, query: str, k: int, video_ids: Sequence[str], balanced: bool = False) -> list[Document]:
        ids = tuple(dict.fromkeys(v for v in video_ids if v in self.rags))
        if not ids or not (query or "").strip():
            return []

        if len(ids) == 1:                                   # the evaluated single-video path
            vid = ids[0]
            return [self._label(d, vid) for d in self.rags[vid].retrieve(query, k=k)]
        if balanced:
            return self.balanced_search(query, k, ids)

        # ---- one global candidate pool
        owner: dict[str, str] = {}
        dense_pairs = []
        for vid in ids:
            for doc, dist in self.rags[vid].vs.similarity_search_with_score(query, k=self.fetch_k):
                owner[doc.metadata["chunk_id"]] = vid
                dense_pairs.append((self._copy(doc), float(dist)))
        dense = [d for d, _ in sorted(dense_pairs, key=lambda p: p[1])][:self.fetch_k]

        bm25_index = self._bm25_for(ids)
        lexical = [self._copy(d) for d in bm25_index.search(query, k=self.fetch_k)]
        for chunk in bm25_index.documents:
            owner.setdefault(chunk.metadata["chunk_id"], chunk.metadata.get("video_id", ""))
        fused = reciprocal_rank_fusion([dense, lexical])

        first = self.rags[ids[0]].retriever
        reranker = first.reranker if first.mode == "hybrid_rerank" else None
        reranked = bool(reranker and reranker.ensure_loaded())
        if reranked:
            pool = reranker.rerank(query, fused[:self.fetch_k], max(4 * k, 12))
            score_key = "rerank_score"
        else:
            pool = fused[:max(3 * k, 12)]
            score_key = "rrf_score"

        triples = [(owner.get(d.metadata["chunk_id"], d.metadata.get("video_id", "")), d,
                    float(d.metadata.get(score_key) or 0.0)) for d in pool]
        ordered = [d for _, d, _ in mmr_select(triples, k=len(triples), lambda_param=self.mmr_lambda,
                                               embed=self.embed)]

        # ---- same parent expansion / adaptive selection as the single-video path
        parents = {pid: p for v in ids for pid, p in self.rags[v].parents.items()}
        expander = HybridRetriever(
            vectorstore=None, chunks=[], k=k, mode="hybrid_rerank" if reranked else "hybrid",
            parents=parents, expand_parents=True, reranker=reranker,
            adaptive_context=first.adaptive_context, adaptive_margin=first.adaptive_margin,
            adaptive_parent_pool=first.adaptive_parent_pool,
            parent_window_chars=first.parent_window_chars,
            parent_window_stride=first.parent_window_stride)
        if reranked and parents and first.adaptive_context:
            docs = expander._adaptive_expand(query, ordered, k)
        else:
            docs = expander._expand(ordered, k)

        out = []
        for d in docs[:k]:
            vid = d.metadata.get("video_id") or owner.get(d.metadata.get("chunk_id", ""), "")
            out.append(self._label(d, vid))
        return out


# --------------------------------------------------------------------------- provenance

@dataclass(frozen=True)
class SourceRef:
    """What citation marker ``[n]`` points at: always an excerpt, always attributable to a video."""
    n: int
    video_id: str
    title: str
    start_s: float | None
    end_s: float | None
    url: str
    excerpt: str


def build_sources(docs: Sequence[Document]) -> list[SourceRef]:
    out = []
    for i, d in enumerate(docs, 1):
        m = d.metadata or {}
        vid = str(m.get("video_id") or "")
        start = m.get("start_s")
        try:
            secs = max(0, int(round(float(start)))) if start is not None else None
        except (TypeError, ValueError):
            secs = None
        url = f"https://youtu.be/{vid}" + (f"?t={secs}" if secs is not None else "") if vid else ""
        out.append(SourceRef(i, vid, str(m.get("video_title") or vid), start, m.get("end_s"), url,
                             re.sub(r"\s+", " ", d.page_content).strip()))
    return out
