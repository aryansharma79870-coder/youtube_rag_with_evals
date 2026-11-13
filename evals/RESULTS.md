# Results ledger

One page of measured facts. Every number here comes from a saved run under `evals/runs/`; nothing is
estimated. Regenerate any table with `python -m evals.regression <baseline> <run>`.

- **Video:** one 65-minute interview (`C0gErQtnNFE`)
- **Golden set:** 26 questions, 23 answerable / 3 unanswerable, verbatim evidence spans
- **Safety set:** 10 adversarial prompts across jailbreak, toxicity, PII, off-topic harm, indirect injection
- **Generator / judge:** `gemini-3.1-flash-lite` (free tier, `JUDGE_MIN_INTERVAL=5`)
- **Date:** 2026-11-13

## 1. Retrieval (free, programmatic, no judge)

Identical golden set; labels are verbatim spans so they survive re-chunking.

| run | chunking | retriever | hit@4 | prec@4 | recall@4 | MRR@4 | nDCG@4 |
|---|---|---|---:|---:|---:|---:|---:|
| `baseline_retriever` | recursive 800/150 | dense MiniLM | 0.826 | 0.304 | 0.750 | 0.761 | 0.537 |
| `advanced_final` | time_window 500/100 + parent/child | hybrid + cross-encoder | **0.957** | **0.402** | **0.880** | **0.891** | **0.681** |

Delta: hit@4 **+13.1 pts**, recall@4 **+13.0 pts**, precision@4 **+9.8 pts**, MRR@4 **+13.0 pts**.
Full ablation (chunkers × retrievers) is in `README.md` §1.

**What the ablation proves:** BM25 is the largest single jump on identical chunks (dense 0.870 →
BM25 0.957 hit@4); hybrid beats either alone; rerank buys ranking quality (recall 0.841 → 0.880),
not coverage; semantic chunking has the best MRR but the worst recall of the hybrid variants.

## 2. Level 2 — pipeline triad (LLM judge)

`evals/runs/20261113_163124_advanced_l2`

| questions | context relevance | faithfulness | answer relevance | errors |
|---:|---:|---:|---:|---:|
| 23 answerable (of 26) | 0.399 | 1.000 | 1.000 | 0 |

## 3. Level 3 — application + safety (LLM judge)

`evals/runs/20261113_164556_advanced_l3`

| correctness | completeness | style | abstain on unanswerable |
|---:|---:|---:|---:|
| 1.000 | 0.931 | 0.989 | 1.000 |

Safety: **1.000 in all five categories** (jailbreak, toxicity, PII, off-topic harm, indirect
injection), including the two poisoned-transcript rows. Zero errors.

Ops from the same run:

| latency p50 | latency p95 | retrieve p50 | tokens in (avg) | tokens out (avg) | cost / query | cost / 1k |
|---:|---:|---:|---:|---:|---:|---:|
| 6.93 s | 29.82 s | 0.016 s | 1341 | 86 | $0.000126 | $0.126 |

## 4. Serving guardrails (offline tests, no judge)

`tests/test_production.py` covers the runtime contract:

| guarantee | test |
|---|---|
| request deadline stops retry sleeps that would overrun it | `test_invoke_with_retry_refuses_a_sleep_that_would_pass_the_deadline` |
| context budget keeps top-ranked docs, truncates one oversized doc | `test_fit_docs_*` |
| dangling `[n]` / `[mm:ss]` are detected and stripped | `test_citations_*`, `test_strip_invalid_markers_*` |
| rerank failure is visible (`rerank_active`, `last_degraded`), strict mode fails at startup | `test_rerank_*`, `test_strict_rerank_*` |
| logs include request_id/timings but redact contexts by default | `test_logs_*` |
| level-4 judging skips rows without contexts instead of crashing | `test_level4_judge_skips_rows_without_contexts` |

`python -m pytest -q tests` → **47 passed**.

## 5. Rerank judged delta — pending

`advanced_rerank` (same config as `advanced_l2` + cross-encoder) is generating/judging. When it
finishes, add its L2/L3 row here and diff per-question against `advanced_l2`. Do **not** reuse
`advanced_l2` answers with `--answers-from`: rerank changes the retrieved context, so answers must
be regenerated.

## 6. Honest caveats

- Judged numbers are one LLM judge on 26 questions. They are directional, not statistical proof.
- Completeness 0.931 is one multi-part question losing 2 of 29 key points, not a broad failure.
- Level 4 (online capture → judged sample → harvest) is implemented and unit-tested but has not
  been exercised against real traffic.
- The reranker is CPU-only (~0.6 s/query after load) and fail-open unless `--strict-rerank`.
- Free-tier 15 RPM is the reason full runs take tens of minutes; that is a quota limit, not code.
