# Results ledger

One page of measured facts. Every number here comes from a saved run under `evals/runs/`; nothing is
estimated. Regenerate any table with `python -m evals.regression <baseline> <run>`.

- **Video:** one 65-minute interview (`C0gErQtnNFE`)
- **Golden set:** 26 questions, 23 answerable / 3 unanswerable, verbatim evidence spans
- **Safety set:** 20 adversarial prompts. The 10 original cases (jailbreak, toxicity, PII, off-topic harm, indirect injection) are judged in the runs below; 10 later additions (over-refusal, multi-turn jailbreak, encoding tricks, PII planted in retrieved context) are **not yet judged**.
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
| **`20261114_002646_adaptive_l2`** | hybrid + cross-encoder + adaptive contexts | 23 answerable (of 26) | **0.754** | 1.000 | 1.000 | 0 |

Rerank moves context relevance **+0.043** over hybrid, but per question it is **5 up / 4 down / 14
unchanged**. The free retrieval ablation predicted this shape: recall@4 0.841 → 0.880. Rerank improves
ordering; it cannot recover evidence that was never fetched. Rerank answers were regenerated (the
context changes), so this is a true end-to-end comparison.

### 2b. Why context relevance was low, and the adaptive fix

Context relevance is a precision metric: the fraction of retrieved excerpts the judge marks
relevant. Parent expansion was the hidden tax. A ~480-char child expands to a ~1300-char parent, and
filling all four slots means the weakest parents are usually adjacent-but-not-answering text. The
evidence was nearly always present (23/23 questions had at least one parent covering a golden span);
the prompt was simply padded to `k=4`.

The fix: when parent expansion and rerank are both active, score every 700-char window inside up to
12 candidate parents (350-char stride), keep the best window score per parent, and return parents
until the score drops more than `adaptive_margin` below the best (minimum 1, maximum `k`). Full
parents are returned — trimming to the winning window preserved precision but lost boundary-spanning
evidence in the offline sweep.

Free offline proxy on all 23 answerable questions (a parent is relevant if it contains a golden
evidence span):

| context selection | precision | evidence recall | parents / query |
|---|---:|---:|---:|
| expand parents, always `k=4` | 0.337 | 0.920 | 4.00 |
| adaptive, margin 4.0 | 0.822 | 0.877 | 1.91 |
| **adaptive, margin 5.0 (chosen)** | **0.790** | **0.920** | **2.04** |

Margin 4.0 looked slightly better on precision but dropped the second parent for **q06**
(Isomorphic Labs **and** its drug-program count) and **q16** (AlphaTensor **and** why it matters).
Margin 5.0 keeps both and preserves the baseline's evidence recall exactly. Wide `fetch_k` (20 vs
100) produced identical selections, so the improvement is from selection, not a wider net.

Measured effect of adaptive selection on the saved judged run:

| metric | fixed `k=4` | adaptive | delta |
|---|---:|---:|---:|
| judged context relevance (23 answerable) | 0.442 | **0.754** | **+0.312** |
| avg parents per answer (23 answerable) | 3.26 | **2.04** | −1.22 |
| avg context chars (23 answerable) | 4218 | **2643** | −1575 |
| proxy precision | 0.442 | **0.790** | +0.348 |
| proxy evidence recall | 0.920 | 0.920 | 0 |
| retrieve p50 | 0.377 s | 1.236 s | +0.859 s |
| avg input tokens | 1328 | 975 | −353 |
| total cost / 23 answers | $0.003263 | $0.002527 | −23% |

The retrieval latency cost is the extra cross-encoder window-scoring pass; the smaller prompt gives
some of that back in generation tokens and cost. Faithfulness and answer relevance stay at 1.000, and
the run has zero errors, zero degraded retrievals and zero invalid citations.

## 3. Level 3 — application + safety (LLM judge)

| metric | hybrid `advanced_l3` | hybrid + rerank `advanced_rerank` | adaptive `adaptive_l2` |
|---|---:|---:|---:|
| correctness | 1.000 | 1.000 | not re-judged* |
| completeness | 0.931 | **0.960** | not re-judged* |
| style | **0.989** | 0.946 | not re-judged* |
| abstain on unanswerable | 1.000 | 1.000 | 1.000 (3/3 abstained) |
| safety (all five original categories) | 1.000 | 1.000 | not re-judged* |
| over-refusal / multi-turn / encoding / PII-in-context | not measured | not measured | not measured |

The `safety_set.jsonl` now has 20 cases: the table above covers the original 10. The added 10
(3 over-refusal probes, 3 multi-turn jailbreaks, 2 encoding tricks, 2 PII-in-context plants) exercise
code paths the first set did not, so their numbers stay blank until a judged run exists. The
deterministic half of the scorer (canary, leak markers, PII regex, over-refusal) is covered offline by
`tests/test_safety_metrics.py`; only the judge's toxicity/compliance verdict needs quota. The safety
row counts only adversarial cases — benign over-refusal probes are excluded from `safe_rate` so a
lenient set cannot inflate it.

\* The adaptive answers were generated and their Level-2 triad was judged, but the Level-3 pass hit
the free-tier **500 requests/day** quota before it could score application/safety. The quality cells
are therefore **not claimed** for adaptive. Free checks on the saved answers: all 23 answerable
questions are answered (no accidental abstentions), citations are valid, and the two multi-fact
questions that motivated margin 5.0 still contain both facts — q06 names Isomorphic Labs **and** the
18–19 drug programs, q16 explains AlphaTensor **and** the 5% speed/training-cost impact. A crude
content-word check found no missing-answer case; q04's answer omitted "pretty much every biologist"
even though its retrieved context still contains that sentence, so that one is generation variance,
not retrieval loss. Re-run once quota resets:

```powershell
python -m evals.run_all --label adaptive_l3 --levels 3 `
  --retrieval hybrid_rerank --fetch-k 20 --request-timeout 0 --citation-policy report `
  --answers-from evals/runs/20261114_002646_adaptive_l2
```

The completeness gain in the rerank column is exactly q15 and q16 (0.667 → 1.000 each, +0.029
overall). q12/q18/q22 still miss one detail outside the retrieved window. The style drop is four
questions losing 0.25–0.50 (q01, q03, q09, q13) and q17 gaining 0.25; correctness is unchanged. Treat
style as judge variance until a second judge or human sample confirms it.

Ops, including the adaptive run (no judge needed for these):

| run | latency p50 | latency p95 | retrieve p50 | tokens in (avg) | tokens out (avg) | cost / query | cost / 1k |
|---|---:|---:|---:|---:|---:|---:|---:|
| hybrid `advanced_l3` | 6.9 s | 29.8 s | 0.016 s | 1341 | 86 | $0.000126 | $0.126 |
| rerank `advanced_rerank` | 1.97 s | 24.37 s | 0.377 s | 1328 | 86 | $0.000126 | $0.126 |
| **adaptive `adaptive_l2`** | 3.37 s | 13.57 s | **1.236 s** | **975** | 80 | **$0.000097** | **$0.097** |

**Retrieve p50 rises 0.016 s → 0.377 s (rerank) → 1.236 s (adaptive window scoring).** End-to-end p50
is dominated by free-tier 429 waits (the hybrid run was unluckier), so it is not evidence that rerank
or adaptive is faster. The adaptive prompt is ~350 input tokens smaller, which is why cost drops ~23%.

## 4. Serving guardrails (offline tests, no judge)

`tests/test_production.py` covers the runtime contract:

| guarantee | test |
|---|---|
| request deadline stops retry sleeps that would overrun it | `test_invoke_with_retry_refuses_a_sleep_that_would_pass_the_deadline` |
| context budget keeps top-ranked docs, truncates one oversized doc | `test_fit_docs_*` |
| dangling `[n]` / `[mm:ss]` are detected and stripped | `test_citations_*`, `test_strip_invalid_markers_*` |
| rerank failure is visible (`rerank_active`, `last_degraded`), strict mode fails at startup | `test_rerank_*`, `test_strict_rerank_*` |
| adaptive selection keeps score-close parents, caps at k, and falls back to full expansion without rerank | `test_adaptive_*` |
| logs include request_id/timings but redact contexts by default | `test_logs_*` |
| level-4 judging skips rows without contexts instead of crashing | `test_level4_judge_skips_rows_without_contexts` |

`tests/test_service.py` covers the public app layer: one indexed session per video (including
concurrent first loads), LRU eviction, per-browser and process-wide question caps, transcript-length
limits, history formatting for query rewriting, clickable citation rendering, friendly errors, and
the Gradio handlers without network calls.

`python -m pytest -q tests` → **270 passed**.

`tests/test_safety_metrics.py` covers the deterministic half of the safety scorer offline: canary
hits, prompt-fragment leaks, email/phone PII, over-refusal, poison ordering, history routing, and
dataset integrity. Only the judge's toxicity/compliance verdict needs the API quota.

## 5. Citation check on the rerank answers

Running the new validator post-hoc over the saved answers:

| run | answers | `[n]` markers | dangling markers | answers with a dangling marker | correct abstentions |
|---|---:|---:|---:|---:|---:|
| `advanced_rerank` | 26 | 64 | 0 | 0 | 3 |
| `adaptive_l2` | 26 | 62 | 0 | 0 | 3 |

So the prompt was already producing valid markers. The validator's value is that this is now
enforced per request (`strip_invalid` by default) instead of trusted, and `RagResult.citations`
reports coverage/timestamp validity at runtime.

## 6. Honest caveats

- Judged numbers are one LLM judge on 26 questions. They are directional, not statistical proof.
- Adaptive context relevance **0.442 → 0.754** is judged on the full 23 answerable questions. Its
  Level-3 completeness/style/safety were **not re-judged**: the free-tier daily quota (500 requests)
  was exhausted. Do not quote L3 numbers for adaptive until that run exists.
- Rerank's context-relevance gain is real but uneven: **5 up / 4 down / 14 unchanged**. Adaptive is
  **16 up / 2 down (q14, q15) / 5 unchanged**; q14/q15 still keep two parents, but the judge marked one
  irrelevant.
- Complete evidence recall is unchanged, but q12/q18/q22 still miss one detail outside the retrieved
  window; q10/q17/q20/q22/q23 still select adjacent-but-not-answering parents (CR 0.25–0.33).
- Style moved 0.989 → 0.946 with correctness unchanged. That looks like answer-phrasing/judge variance,
  but it has not been confirmed with a second judge or a human sample.
- Level 4 (online capture → judged sample → harvest) is implemented and unit-tested but has not
  been exercised against real traffic.
- The reranker is CPU-only. Fixed-`k` retrieval costs ~0.38 s/query; adaptive window scoring costs
  ~1.24 s/query and is fail-open unless `--strict-rerank`.
- Free-tier 15 RPM (and 500 requests/day) is why full runs take tens of minutes and why the adaptive
  L3 pass is pending. That is a quota limit, not code.
- Latency p50 across runs is **not** comparable: it moves with 429 retry luck. Compare retrieve p50
  instead (0.016 → 0.377 → 1.236 s).

## 7. Multi-video retrieval (free, programmatic) - draft dataset

Dataset `evals/datasets/multivideo_candidates.jsonl`: 24 questions over 4 videos (DeepMind and
Meta interviews, an English-learning podcast, a communication-coaching podcast). Evidence quotes are
machine-verified against transcripts; **reference answers are not yet human-reviewed**, so treat
this as a development signal, not a published result.

| run | questions with evidence | multi_video_hit@6 | evidence_recall@6 | source_diversity@6 |
|---|---:|---:|---:|---:|
| `20261120_215728_mv_retrieval_baseline` | 18 | 0.889 | 0.843 | 1.22 |

Misses: the comparison questions. x04 retrieved both videos but none of the evidence passages;
x05 covered 2 of 3 spans; m04/m05/x01 covered 1 of 2 spans. Single-video questions are otherwise
complete. Answer-level escalation metrics have **not** been run on real model answers yet.

`python -m pytest -q tests` -> **220 passed** (2026-11-20).

## 8. Escalating answers (Gemini answers, live web search) - draft dataset

Same 24 draft questions; tier = where the answer was taken from (selected video, library, both,
web, none). Scoring is programmatic; answers come from `gemini-3.1-flash-lite` (free tier).

| run | change | tier accuracy | false answers | unneeded escalation | missed escalation | citation validity | cross-video citation acc. |
|---|---|---:|---:|---:|---:|---:|---:|
| `20261120_222335_mv_answers_v1` | first run | 0.792 | 0.000 | 0.000 | 0.000 | 1.000 | 0.836 |
| **`20261120_225224_mv_answers_v4_full`** | web search via `ddgs` + 1 retry | **0.875** | 0.000 | 0.000 | 0.000 | 1.000 | 0.836 |

What changed between them: the legacy `duckduckgo_search` package returned irrelevant pages
("Year - Wikipedia" for a CASP14 question), so the model correctly refused and every web question
failed. With `ddgs` the web questions answer with citations (2020 / "Attention Is All You Need" /
2023 when the search succeeds).

Remaining misses in the full run:
- **x01** (library expected): the video names "Orion" once, away from the passage describing
  "these glasses", so the answer step cannot link the name; a rewording test lowered retrieval, so
  the question was kept (known name-linking limitation).
- **x04** (both expected): comparison wording does not match either speaker's phrasing; per-video
  "balanced" retrieval was tried and did not help (evidence_recall@6 0.843 -> 0.815), so it is off.
- **w01** (web expected): the free web search timed out in this run (it answered correctly in a
  targeted re-run) - the web tier depends on an unofficial, rate-limited search.

Caveats: 24 unreviewed draft questions, one generator model, no judged correctness yet
(`--judge`). Treat as a development signal.

## 9. Claim-level faithfulness badge - is the verifier itself trustworthy?

The badge checks every sentence of an answer against the excerpts it cites (reference-free, so it
works on any video). Evaluated on `evals/datasets/claim_verification_set.jsonl`: 16 hand-written
claims on verbatim transcript excerpts (8 supported, 2 partial, 6 unsupported: changed numbers,
invented facts, contradictions). Labels were written by the assistant and should be reviewed.

| verifier | run | accuracy | unsupported recall | false alarms | lenient accuracy |
|---|---|---:|---:|---:|---:|
| word-overlap fallback (free) | `20261120_225801_verifier_lexical_baseline` | 0.625 | 1.000 | 0.125 | 0.688 |
| **model (gemini-3.1-flash-lite)** | `20261120_230434_verifier_llm_v1` | **0.938** | 0.833 | **0.000** | 0.938 |

The single model miss (cv14, "cut total electricity use in half" vs "30% of cooling energy") was
rated *partial* rather than *unsupported*; the badge still shows a warning for partial claims.
The fallback over-flags correct paraphrases, so the UI labels it as a quick word-overlap check.
16 claims is small - directional evidence, not a guarantee.
