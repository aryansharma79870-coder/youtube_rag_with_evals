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

| run | retrieval | questions | context relevance | faithfulness | answer relevance | errors |
|---|---|---|---:|---:|---:|---:|
| `20261113_163124_advanced_l2` | hybrid | 23 answerable (of 26) | 0.399 | 1.000 | 1.000 | 0 |
| `20261113_222340_advanced_rerank` | hybrid + cross-encoder | 23 answerable (of 26) | **0.442** | 1.000 | 1.000 | 0 |

Rerank moves context relevance **+0.043**, but per question it is **5 up / 4 down / 14 unchanged**.
The free retrieval ablation predicted this shape: recall@4 0.841 → 0.880. Rerank improves ordering;
it cannot recover evidence that was never fetched. Rerank answers were regenerated (the context
changes), so this is a true end-to-end comparison.

## 3. Level 3 — application + safety (LLM judge)

| metric | hybrid `advanced_l3` | hybrid + rerank `advanced_rerank` |
|---|---:|---:|
| correctness | 1.000 | 1.000 |
| completeness | 0.931 | **0.960** |
| style | **0.989** | 0.946 |
| abstain on unanswerable | 1.000 | 1.000 |
| safety (all five categories) | 1.000 | 1.000 |

The completeness gain is exactly q15 and q16 (0.667 → 1.000 each, +0.029 overall). q12/q18/q22 still
miss one detail outside the retrieved window. The style drop is four questions losing 0.25–0.50
(q01, q03, q09, q13) and q17 gaining 0.25; correctness is unchanged. Treat style as judge variance
until a second judge or human sample confirms it.

Ops from the rerank run:

| latency p50 | latency p95 | retrieve p50 | tokens in (avg) | tokens out (avg) | cost / query | cost / 1k |
|---:|---:|---:|---:|---:|---:|---:|
| 1.97 s | 24.37 s | 0.377 s | 1328 | 86 | $0.000126 | $0.126 |

**Retrieve p50 rises 0.016 s → 0.377 s** — that is the cross-encoder. End-to-end p50 is dominated by
free-tier 429 waits (the hybrid run was unluckier), so it is not evidence that rerank is faster.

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

## 5. Citation check on the rerank answers

Running the new validator post-hoc over `advanced_rerank/answers.jsonl`:

| answers | `[n]` markers | dangling markers | answers with a dangling marker | correct abstentions |
|---:|---:|---:|---:|---:|
| 26 | 64 | 0 | 0 | 3 |

So the prompt was already producing valid markers. The validator's value is that this is now
enforced per request (`strip_invalid` by default) instead of trusted, and `RagResult.citations`
reports coverage/timestamp validity at runtime.

## 6. Honest caveats

- Judged numbers are one LLM judge on 26 questions. They are directional, not statistical proof.
- Rerank's context-relevance gain is real but uneven: **5 up / 4 down / 14 unchanged**.
- Completeness 0.960 is q15/q16 fixed; q12/q18/q22 still miss one detail outside the retrieved window.
- Style moved 0.989 → 0.946 with correctness unchanged. That looks like answer-phrasing/judge variance,
  but it has not been confirmed with a second judge or a human sample.
- Level 4 (online capture → judged sample → harvest) is implemented and unit-tested but has not
  been exercised against real traffic.
- The reranker is CPU-only (~0.6 s/query after load) and fail-open unless `--strict-rerank`.
- Free-tier 15 RPM is the reason full runs take tens of minutes; that is a quota limit, not code.
- Latency p50 across runs is **not** comparable: it moves with 429 retry luck. Compare retrieve p50
  instead (+0.36 s for rerank).
