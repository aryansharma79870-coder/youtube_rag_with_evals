"""Step 4 - retrieval: dense + BM25 -> reciprocal-rank fusion -> optional cross-encoder rerank.

Why hybrid?
  - Dense (MiniLM) is good at paraphrase ("how many scientists use it?").
  - BM25 is good at exact names/numbers ("AlphaTensor", "SynthID", "10 to the power 170").
  - RRF combines the two rankings without needing calibrated scores.
  - A cross-encoder then reads (query, chunk) together and fixes ranking mistakes.

Everything is dependency-light: BM25 and RRF are implemented here; the reranker uses
sentence-transformers only when enabled.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from langchain_core.documents import Document

_TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset("""
a an and are as at be because been but by can could did do does for from had has have he her
here him his how i if in into is it its just me more most my no not of on or our out she so
some than that the their them then there these they this those to too up us was we were what
when where which who why will with would you your
""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


class BM25Index:
    """Okapi BM25 over a small in-memory chunk collection (no new dependency)."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = list(documents)
        self.k1, self.b = k1, b
        self.tokens = [tokenize(d.page_content) for d in self.documents]
        self.lengths = [len(t) for t in self.tokens]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        for i, toks in enumerate(self.tokens):
            for term, tf in Counter(toks).items():
                self.postings[term][i] = tf
        n = len(self.documents)
        self.idf = {term: math.log(1 + (n - len(post) + 0.5) / (len(post) + 0.5))
                    for term, post in self.postings.items()}

    def search(self, query: str, k: int = 20) -> list[Document]:
        q = tokenize(query)
        if not q or not self.documents:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in q:
            post = self.postings.get(term)
            if not post:
                continue
            idf = self.idf[term]
            for i, tf in post.items():
                dl = self.lengths[i] or 1
                denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                scores[i] += idf * tf * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
        out = []
        for i, score in ranked:
            doc = self.documents[i]
            doc.metadata["bm25_score"] = round(float(score), 6)
            out.append(doc)
        return out


def reciprocal_rank_fusion(rankings: list[list[Document]], k: int = 60,
                           weights: list[float] | None = None) -> list[Document]:
    """RRF: score(doc) = sum(weight_i / (k + rank_i)). No score calibration needed."""
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, float] = defaultdict(float)
    by_key: dict[str, Document] = {}
    for weight, ranking in zip(weights, rankings):
        for rank, doc in enumerate(ranking):
            key = doc.metadata.get("chunk_id") or doc.page_content[:80]
            fused[key] += weight / (k + rank + 1)
            by_key.setdefault(key, doc)
    ordered = sorted(fused.items(), key=lambda x: -x[1])
    out = []
    for key, score in ordered:
        doc = by_key[key]
        doc.metadata["rrf_score"] = round(float(score), 6)
        out.append(doc)
    return out


class CrossEncoderReranker:
    """Lazy cross-encoder. If the model cannot load (offline), we degrade to the fused order."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None
        self._failed = False
        self.status = "unloaded"          # unloaded | ready | unavailable
        self.error: str | None = None

    @property
    def active(self) -> bool:
        return self.status == "ready"

    def ensure_loaded(self) -> bool:
        """Load once and report whether reranking is actually available."""
        self._load()
        return self.active

    def _load(self):
        if self._model is None and not self._failed:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
                self.status = "ready"
            except Exception as exc:  # noqa: BLE001
                self._failed = True
                self.status = "unavailable"
                self.error = str(exc)
                print(f"[retriever] WARNING: rerank requested but model {self.model_name!r} "
                      f"could not load ({exc}); results are HYBRID-ONLY.")
        return self._model

    def rerank(self, query: str, docs: list[Document], top_k: int) -> list[Document]:
        if not docs:
            return []
        model = self._load()
        if model is None:
            return docs[:top_k]
        scores = model.predict([(query, d.page_content) for d in docs])
        ranked = sorted(zip(docs, scores), key=lambda x: -float(x[1]))[:top_k]
        out = []
        for doc, score in ranked:
            doc.metadata["rerank_score"] = round(float(score), 6)
            out.append(doc)
        return out


class HybridRetriever:
    """A small retriever object with the same `.invoke(query)` ergonomics as LangChain."""

    def __init__(self, vectorstore, chunks: list[Document], k: int = 4, fetch_k: int = 20,
                 mode: str = "hybrid", rrf_k: int = 60, dense_weight: float = 1.0,
                 bm25_weight: float = 1.0, parents: dict[str, Document] | None = None,
                 expand_parents: bool = False, reranker: CrossEncoderReranker | None = None,
                 mmr: bool = False):
        if mode not in ("dense", "bm25", "hybrid", "hybrid_rerank", "mmr"):
            raise ValueError(f"Unknown retrieval mode {mode!r}")
        self.vectorstore = vectorstore
        self.chunks = list(chunks)
        self.k = k
        self.fetch_k = max(fetch_k, k)
        self.mode = mode
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.parents = parents or {}
        self.expand_parents = expand_parents
        self.reranker = reranker or CrossEncoderReranker()
        self.mmr = mmr
        self.last_degraded = False
        self.bm25_index = BM25Index(self.chunks) if mode in ("bm25", "hybrid", "hybrid_rerank") else None

    @property
    def rerank_active(self) -> bool:
        """True only when rerank was requested *and* the model actually loaded."""
        return self.mode == "hybrid_rerank" and self.reranker.active

    def _dense(self, query: str, k: int) -> list[Document]:
        if self.mmr or self.mode == "mmr":
            try:
                return self.vectorstore.max_marginal_relevance_search(
                    query, k=k, fetch_k=max(self.fetch_k, k * 3))
            except Exception:  # noqa: BLE001 - fall back to similarity search
                pass
        try:
            return [d for d, _ in self.vectorstore.similarity_search_with_score(query, k=k)]
        except Exception:  # noqa: BLE001 - some vectorstores do not return scores
            return self.vectorstore.similarity_search(query, k=k)

    def _bm25(self, query: str, k: int) -> list[Document]:
        return self.bm25_index.search(query, k=k) if self.bm25_index else []

    def _expand(self, docs: list[Document], k: int) -> list[Document]:
        if not self.parents:
            return docs[:k]
        out, seen = [], set()
        for doc in docs:
            pid = doc.metadata.get("parent_id")
            parent = self.parents.get(pid) if pid else None
            chosen = parent or doc
            key = chosen.metadata.get("parent_id") or chosen.metadata.get("chunk_id") or chosen.page_content[:80]
            if key in seen:
                continue
            seen.add(key)
            out.append(chosen)
            if len(out) >= k:
                break
        return out

    def search(self, query: str, k: int | None = None, expand_parents: bool | None = None) -> list[Document]:
        k = k or self.k
        expand = self.expand_parents if expand_parents is None else expand_parents

        if self.mode == "dense":
            docs = self._dense(query, k)
        elif self.mode == "mmr":
            docs = self._dense(query, k)
        elif self.mode == "bm25":
            docs = self._bm25(query, k)[:k]
        else:
            dense = self._dense(query, self.fetch_k)
            lexical = self._bm25(query, self.fetch_k)
            fused = reciprocal_rank_fusion([dense, lexical], k=self.rrf_k,
                                           weights=[self.dense_weight, self.bm25_weight])
            if self.mode == "hybrid_rerank":
                docs = self.reranker.rerank(query, fused[:self.fetch_k], k)
                if not self.reranker.active:       # model failed to load -> fused order was used
                    self.last_degraded = True
            else:
                docs = fused[:k]

        if expand:
            docs = self._expand(docs, k)
        return docs[:k]

    def invoke(self, query: str, **kwargs) -> list[Document]:
        return self.search(query, **kwargs)


def get_retriever(vectorstore, k: int = 4, chunks: list[Document] | None = None,
                  mode: str = "dense", **kwargs):
    """Backwards compatible factory.

    With no chunks it returns the old LangChain dense retriever. With chunks it returns the
    hybrid/reranking retriever used by the upgraded pipeline.
    """
    if chunks is None:
        return vectorstore.as_retriever(search_kwargs={"k": k})
    return HybridRetriever(vectorstore, chunks, k=k, mode=mode, **kwargs)
