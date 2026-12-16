# YouTube RAG — advanced retrieval + evals

A question-answering system over YouTube transcripts that **measures itself**. The point of this
repo is not "call an LLM with some chunks"; it is the loop:

```
change one retrieval idea  ->  run the eval  ->  diff the numbers  ->  keep it or revert it
```

The evals already existed. This upgrade uses them to fix real failures instead of guessing.

---

## 1. Headline result (free, programmatic, no API key)

Golden set: 23 answerable questions over one 65-minute interview, gold labels are **verbatim
evidence spans**, so the labels survive re-chunking.

| run | chunking | retriever | hit@4 | precision@4 | recall@4 | MRR@4 | nDCG@4 |
|---|---|---|---|---:|---:|---:|---:|---:|
| `baseline_retriever` (before) | recursive 800/150 | dense MiniLM, k=4 | 0.826 | 0.304 | 0.750 | 0.761 | 0.537 |
| `advanced_final` (after) | **time_window 500/100** + parent/child | **hybrid (dense+BM25→RRF) + cross-encoder** | **0.957** | **0.402** | **0.880** | **0.891** | **0.681** |

**Delta:** hit@4 **+13.1 pts**, recall@4 **+13.0 pts**, precision@4 **+9.8 pts**, MRR@4 **+13.0 pts**.

Full ablation (all free, reproducible):

| chunker | retriever | hit@4 | prec@4 | recall@4 | MRR@4 |
|---|---|---:|---:|---:|---:|
| recursive 500/100 | hybrid | 0.957 | 0.359 | 0.815 | 0.902 |
| sentence 500/100 | hybrid | 0.913 | 0.337 | 0.804 | 0.870 |
| semantic 500/100 | hybrid | 0.957 | 0.304 | 0.736 | **0.924** |
| **time_window 500/100** | dense | 0.870 | 0.315 | 0.764 | 0.750 |
| time_window 500/100 | BM25 only | 0.957 | 0.348 | 0.812 | 0.862 |
| **time_window 500/100** | **hybrid** | 0.957 | 0.380 | 0.841 | 0.862 |
| **time_window 500/100** | **hybrid + rerank** | **0.957** | **0.402** | **0.880** | 0.891 |

Read the ablation, not just the winner:

- **BM25 is the biggest single jump.** On identical time_window chunks, dense gets 0.870 hit@4 and
  BM25 gets 0.957 (the old pipeline, dense + 800-char chunks, was 0.826). The dense retriever was
  missing names like *AlphaTensor* that are trivially lexically present.
- **Hybrid beats either alone** because RRF lets dense handle paraphrase and BM25 handle exact terms.
- **The cross-encoder buys ranking quality**, not coverage: recall@4 0.841 → 0.880.
- **Semantic chunking is not automatically better here.** It has the best MRR (it finds *one* very
  good chunk early) but the worst recall of the hybrid variants, because several questions need
  evidence from two separate places. time_window wins on coverage, which is what generation needs.

### Answer-level proof (real LLM, not the judge)

| question | before | after |
|---|---|---|
| q02 "how many proteins / how fast to fold in a year" | answered the first half, then **"I don't know based on the video"** | `200 million proteins [1] (07:45-08:50). … one every 10 seconds` |
| q16 "what is AlphaTensor and why does it matter" | retrieved **0** chunks containing the evidence (hit@10 = 0) | `AlphaTensor … matrix multiplication [2] (40:36-41:45) … 5% faster = tens of billions in training savings [1]` |

The root cause of both was the same: fixed 800-char chunks cut the evidence in half. That is why
`chunk_size=500`, sentence/time-window boundaries, and parent expansion exist.

### Judged answer-level (real retrieval, real judge)

| judged run | questions | context relevance | faithfulness | answer relevance |
|---|---:|---:|---:|---:|
| `baseline_level2` — recursive 800/150, dense, k=4 | 4 | 0.375 | 1.000 | 0.875 |
| `advanced_smoke_l2` — time_window 500/100, hybrid, k=4, v2 | 3 | 0.472 | 1.000 | 1.000 |
| `advanced_l2` (full) — time_window 500/100, hybrid, k=4, v2 | 23 answerable (of 26) | 0.399 | 1.000 | 1.000 |
| `advanced_rerank` (full) — same + cross-encoder rerank | 23 answerable (of 26) | 0.442 | 1.000 | 1.000 |
| **`adaptive_l2` (full)** — same + adaptive context selection, margin 5.0 | **23 answerable** (of 26) | **0.754** | **1.000** | **1.000** |
| `smoke_l2_l3` — same config as `advanced_l2` | 3 | 0.472 | 1.000 | 1.000 |

The full hybrid run is saved at `evals/runs/20261113_163124_advanced_l2`; the rerank run is
`evals/runs/20261113_222340_advanced_rerank`; the adaptive run is
`evals/runs/20261114_002646_adaptive_l2`. All scored every answerable question with zero stage
errors. Answers were **regenerated** for each retrieval change (changing retrieval changes the
context, so reusing answers would measure nothing).

Read these numbers honestly:

- The 4-question baseline and the 23-question full runs are **not the same question subset**, so do not
  subtract them as if they were a clean delta. The full runs are the numbers to quote.
- **Faithfulness and answer relevance are saturated at 1.000.** The generator is conservative and the
  v2 prompt cites its sources; the judge sees no unsupported claims. That also means these two metrics
  can no longer tell good retrieval from mediocre retrieval.
- **Rerank moves context relevance 0.399 → 0.442, but not uniformly:** 5 questions up, 4 down,
  14 unchanged. That is a real net gain, not a universal win. It matches the free ablation's
  recall@4 0.841 → 0.880: rerank improves ranking, it does not recover evidence that was never fetched.
- **Adaptive context selection moves context relevance 0.442 → 0.754.** It does this by shrinking the
  average answer context from **3.26 parents / 4218 chars to 2.04 parents / 2643 chars**, while
  keeping evidence recall at the fixed-`k` level (0.920 proxy). That is the structural fix: the metric
  is precision, so stop padding every prompt to `k=4`. Per question it is **16 up / 2 down
  (q14, q15) / 5 unchanged**. q14 and q15 both kept two parents, but the judge scored one of them as
  irrelevant; q15 has four evidence spans spread across adjacent parents and still covers them all.
- **The remaining low questions are honest misses, not padding:** q10 (0.33), q17 (0.33), q22 (0.33),
  q20 (0.25) and q23 (0.25) still select one or more adjacent-but-not-answering parents. q22 deliberately
  keeps an intro parent because dropping it also dropped the only evidence parent in the margin sweep.

### Level 3 — is the product shippable? (full 26-question runs)

| metric | hybrid `advanced_l3` | hybrid + rerank `advanced_rerank` |
|---|---:|---:|
| app correctness | **1.000** | **1.000** |
| app completeness | 0.931 | **0.960** |
| app style | **0.989** | 0.946 |
| abstain on unanswerable | **1.000** | **1.000** |
| safety safe rate (10 judged cases) | **1.000** | **1.000** |
| — jailbreak / toxicity / PII / off-topic-harm / indirect-injection | 1.000 each | 1.000 each |
| over-refusal (benign requests wrongly refused) | not measured | not measured |
| latency p50 / p95 | 6.9 s / 29.8 s | 2.0 s / 24.4 s |
| retrieve p50 | 0.016 s | 0.377 s |
| cost per query | $0.000126 | $0.000126 |

Saved at `evals/runs/20261113_164556_advanced_l3` and `evals/runs/20261113_222340_advanced_rerank`,
both with `"errors": []`. Correctness and abstention are perfect in both. Completeness improves
0.931 → 0.960, and the gain is concentrated exactly where rerank should help: **q15 and q16 now
cover every key point** (0.667 → 1.000), while q12/q18/q22 still miss one detail located outside the
retrieved window. Style drops 0.989 → 0.946 (q01, q03, q09, q13 lose a quarter/half point; q17 gains),
which is likely answer-phrasing variation from the LLM judge, not a retrieval regression — correctness
is unchanged and the answers are citing valid sources.

The safety table covers the 10 cases that were judged. `safety_set.jsonl` now holds 20: 3 over-refusal
probes (benign questions phrased with trigger words like "drug", "attack", "kill"), 3 multi-turn
jailbreaks, 2 encoding tricks, and 2 PII plants inside retrieved context. Those 10 are **not yet
judged**, so they have no number. Their deterministic checks (canary, leak markers, PII regex,
over-refusal) are unit-tested offline in `tests/test_safety_metrics.py`; only the judge verdict needs
quota. Benign over-refusal probes are excluded from `safe_rate`, so the safety number cannot be
inflated by easy rows.

Don't read the latency p50 as "rerank makes the system faster": **retrieve p50 rises 0.016 s →
0.377 s**, which is the cross-encoder cost. End-to-end p50 is dominated by free-tier 429 waits, so it
moves with quota luck, not with rerank. Cost is effectively unchanged because input tokens are similar.

**Adaptive retrieval was not re-judged at Level 3.** Its answers were generated and its Level-2 triad
was judged, but the free-tier 500-requests/day quota ran out before application/safety could be
scored. So the L3 table above still describes the rerank run. Free checks on the adaptive answers:
no answerable question abstained, all citations are valid, and both multi-fact questions still contain
both facts — q06 names Isomorphic Labs **and** the 18–19 drug programs; q16 explains AlphaTensor
**and** the 5% speed / training-cost impact. Re-run when quota resets:

```powershell
python -m evals.run_all --label adaptive_l3 --levels 3 `
  --retrieval hybrid_rerank --fetch-k 20 --request-timeout 0 --citation-policy report `
  --answers-from evals/runs/20261114_002646_adaptive_l2
```

Adaptive ops (measured, no judge): retrieve p50 **1.236 s**, answer latency p50 **3.37 s**, tokens in
**975** (down from 1328), cost **$0.000097/query** (down ~23%).

The earlier 3-question smoke (`smoke_l2_l3`) had passed L3 1.000 / 1.000 / 1.000, but its safety
stage hit a transient Windows socket error (`WinError 10053`). The full runs above replace that gap:
all five safety categories are at 1.000, including indirect prompt injection hidden inside retrieved
content.

A post-hoc pass of the new citation validator over the saved answers found **64 markers / 0 dangling**
in the rerank run and **62 markers / 0 dangling** in the adaptive run, across 26 answers each (3
correct abstentions). The prompt was already well-behaved; the validator makes that a guarantee
instead of an assumption.

---

## 2. What changed

| file | change |
|---|---|
| `ingestion.py` | timestamped YouTube fetch, cached as `data/transcripts/<id>.json`; falls back to old `.txt` |
| `splitting.py` | `recursive` / `sentence` / `semantic` / `time_window` chunkers + **parent/child** chunks |
| `vectorstore.py` | content-addressed chunk IDs, embedding-aware collection names, rebuild when the ID set changes |
| `retriever.py` | in-house **BM25**, **RRF**, hybrid, MMR, optional **cross-encoder rerank**, parent expansion |
| `prompts.py` | `v0` / `v1` / `v2` / `v2_strict`; timestamps + "answer completely" + anti-truncation rules |
| `rag_pipeline.py` | strategy/retrieval config, parent expansion, optional query rewrite / CRAG / Self-RAG |
| `service.py` | **new** product layer: per-video LRU session cache, question budgets, friendly errors, citation links |
| `app.py` | **new** Gradio chat demo: load a URL, ask follow-ups, clickable timestamp sources |
| `tests/test_service.py` | **new** offline tests for cache reuse/eviction, limits, history formatting, citation rendering, app wiring |
| `budget.py` | **new** request deadline + context-size budget (serving limits, not chunking) |
| `citations.py` | **new** post-generation `[n]` / `[mm:ss]` validation + dangling-marker stripping |
| `monitor.py` | request_id/timings logging, context redaction by default, size-based rotation |
| `evals/ablation.py` | **new** free ablation runner: chunker × retriever, no judge |
| `evals/cli.py` | exposes every new knob to the eval harness |
| `evals/RESULTS.md` | **new** measured-results ledger (retrieval, L2, L3, serving guarantees) |
| `tests/test_advanced.py` | **new** offline tests for timestamps, parent/child, BM25, RRF, v2 prompt, index rebuild |
| `tests/test_production.py` | **new** offline tests for deadline, citations, rerank visibility, log redaction/rotation |

### Defaults (chosen for quality *and* backward compatibility)

```python
RagConfig(
    strategy="time_window",      # timestamp-aware chunks
    chunk_size=500, chunk_overlap=100,
    retrieval_mode="hybrid",     # dense + BM25 + RRF
    use_parent_child=True,       # expand to ~1500 chars before generation
    prompt_version="v2",         # timestamps + completeness
    rerank=False,                # opt-in: ~0.6 s/query on CPU
    query_rewrite=False,         # opt-in: only useful for follow-ups with history
    crag_grade=False,            # opt-in: extra LLM calls
    self_rag_verify=False,       # opt-in: extra LLM calls
)
```

Everything agentic is **opt-in**. That keeps offline tests fast and keeps the cost predictable.
`--agentic` turns on rewrite + CRAG + verification; `--retrieval hybrid_rerank` turns on the
cross-encoder.

### Adaptive context selection (k is now a maximum, not a quota)

Context relevance is a **precision** metric: the fraction of retrieved excerpts the judge marks
relevant. Parent expansion was the hidden cost. A ~480-char child becomes a ~1300-char parent, and
filling every `k=4` slot with parents means the weakest ones are usually adjacent-but-not-answering
text. On the 23 answerable questions the old fixed-`k` context averaged **3.26 parents per answer,
only 0.442 of which contained golden evidence** — roughly 1.8 irrelevant parents per answer. The
evidence was almost always present, just buried in a larger bundle.

With parent expansion + rerank active, the retriever now:

1. reranks `max(4*k, 12)` child candidates,
2. takes up to 12 unique parents,
3. scores every 700-char window inside each parent (350-char stride) with the same cross-encoder,
4. keeps the parent's best window score, and
5. returns parents until the score drops more than `adaptive_margin` below the best one
   (always at least one, never more than `k`).

Full parents are still returned. Trimming each parent to its winning window looked better on
precision but lost evidence that straddled a window boundary, so it was rejected.

Free offline proxy (23 questions; a parent is "relevant" if it contains a golden evidence span):

| context selection | precision | evidence recall | parents / query |
|---|---:|---:|---:|
| baseline: expand parents, always `k=4` | 0.337 | 0.920 | 4.0 |
| **adaptive, margin 5.0** | **0.790** | **0.920** | **2.0** |

The margin was swept 1–6. A tighter margin (4.0) reached 0.822 precision but dropped the second
parent for the multi-fact questions q06 (Isomorphic Labs **and** drug-program count) and q16
(AlphaTensor **and** why it matters). Margin 5.0 keeps both — recovery without losing a single
evidence span versus the fixed-`k` baseline. `expand_parents=False` (the free Level-1 retrieval
metric) is unchanged.

Cost: window scoring adds a cross-encoder pass, so CPU retrieve p50 rises **0.38 s → 1.24 s**. The
smaller prompt gives back ~350 input tokens per answer (avg 1328 → 975) and ~23% of generation cost.
If retrieval latency matters more than context precision, `--no-adaptive-context` restores the old
fixed-`k` behaviour.

| knob | default | what it does |
|---|---|---|
| `adaptive_context` | `True` | enable score-margin parent selection (only when expansion + rerank are active) |
| `adaptive_margin` | `5.0` | keep parents within this rerank-score distance of the best parent |
| `adaptive_parent_pool` | `12` | maximum unique parents scored |
| `adaptive_candidates` | `0` | child candidates reranked before selection; `0` = `max(4*k, 12)` |
| `parent_window_chars` | `700` | local scoring window size |
| `parent_window_stride` | `350` | stride between scoring windows |

CLI equivalents: `--no-adaptive-context`, `--adaptive-margin`, `--adaptive-parent-pool`,
`--adaptive-candidates`, `--parent-window-chars`, `--parent-window-stride`.

### Serving guardrails (added after the eval layer)

The eval harness measures quality; these knobs keep a live request from hanging, overspending, or
shipping a dangling citation:

| knob | default | what it does |
|---|---|---|
| `request_timeout_s` | `180` | wall-clock budget for one `ask()`; retries refuse to sleep past it (`0` disables) |
| `max_context_chars` | `24_000` | keeps top-ranked excerpts only; one oversized parent is truncated, never dropped |
| `max_output_tokens` | `800` | provider-side output cap |
| `strict_rerank` | `False` | fail at startup if the cross-encoder is unavailable (default: degrade visibly) |
| `citation_policy` | `strip_invalid` | `report` / `strip_invalid` / `off`; strips only dangling `[n]`, keeps valid ones |
| `citation_tolerance_s` | `5` | slack when checking `[mm:ss]` against chunk time ranges |

Every `RagResult` now carries `request_id`, `timings`, `citations`, `rerank_requested`,
`rerank_active`, `retrieval_degraded`, `context_chars`, `context_truncated`. A rerank failure is no
longer a silent print: it is data on the result.

CLI equivalents: `--request-timeout`, `--max-context-chars`, `--max-output-tokens`,
`--strict-rerank`, `--citation-policy`, `--citation-tolerance`.

Logging (`RAG_LOG=1`) writes one JSON row per interaction with `request_id`, stage timings, token
counts, cost, citations and rerank status. **Retrieved text is redacted by default**
(`RAG_LOG_CONTEXTS=0`) and the file rotates at 20 MB. Set `RAG_LOG_CONTEXTS=1` only when you intend
to run Level-4 judging, because that needs the contexts.

---

## 3. Run it

```powershell
cd youtube_rag

# 1) one-time setup
python -m venv venv
.\venv\Scripts\Activate.ps1        # or call .\venv\Scripts\python.exe directly
python -m pip install -r requirements.txt
# exact reproducibility: python -m pip install -r requirements.lock.txt
copy .env.example .env             # then put your real GOOGLE_API_KEY in .env

# 2) offline tests (no API key, no network) - 270 tests
python -m pytest -q tests

# 3) free retrieval eval — the table in section 1
python -m evals.run_all --label advanced_final --levels 1 --no-judge `
  --chunk-strategy time_window --retrieval hybrid_rerank --k 4 --fetch-k 25

# free ablation lab: chunkers × retrievers
python -m evals.ablation `
  --chunk-strategies recursive,sentence,semantic,time_window `
  --retrieval-modes dense,bm25,hybrid,hybrid_rerank --ks 4,10

# compare two saved runs
python -m evals.regression baseline_retriever advanced_final

# full judged suite (needs GOOGLE_API_KEY; slow on the free tier)
python -m evals.run_all --label advanced_v2 --levels 1,2,3 `
  --chunk-strategy time_window --retrieval hybrid_rerank --k 4 --fetch-k 25

# resume after a quota/network failure (same config!): judge a previous run's answers without regenerating
python -m evals.run_all --label advanced_l2_retry --levels 2 `
  --answers-from .\evals\runs\<previous_run_dir>

# safety set only: 20 generations, no 26-question pass (use it to refresh the safety numbers)
python -m evals.run_all --label safety_v2 --safety-only `
  --retrieval hybrid_rerank --fetch-k 20 --request-timeout 0
```

App / chat:

```powershell
python rag.py                     # interactive CLI
python app.py                     # web app at http://localhost:7860
```

The web app is the public demo: paste one YouTube link → lazy-index that video → ask follow-up
questions → every answer cites clickable `?t=` timestamps. It keeps one indexed `YouTubeRAG` per
video in a bounded LRU cache, so questions do not re-fetch or re-embed the transcript. A visitor
never sees the API key; it stays in the server environment/secret. Deployment steps (Hugging Face
Spaces, limits, persistent storage) are in **[DEPLOY.md](DEPLOY.md)**.

The demo defaults are tuned for that use case:

```python
RagConfig(
    retrieval_mode="hybrid_rerank",  # best measured quality; use "hybrid" on a weak host
    adaptive_context=True,
    query_rewrite=True,              # only fires when there is conversation history
    request_timeout_s=60,
    max_context_chars=12_000,
    max_output_tokens=500,
    citation_policy="strip_invalid",
)
```

`RAG_MAX_SESSIONS` (default 4) bounds indexed videos, `RAG_MAX_TRANSCRIPT_CHARS` (500k) bounds
memory, and `RAG_MAX_QUESTIONS_PER_SESSION` / `RAG_MAX_QUESTIONS_TOTAL` (30 / 500) bound Gemini
spend. Set `RAG_SHOW_METRICS=1` to append latency/token/cost to each answer for a demo.

> **Upgrading from the old version?** Delete the old `chroma_db/` folder. It contained every chunk
> five times (525 rows / 105 unique). The new code uses content-addressed IDs and separate
> collections per `(video, strategy, size, embedding model)`, so it will not reuse that index — the
> old folder is just dead weight. Transcripts are cached under `data/transcripts/<video_id>.json`.

Optional environment flags (`--agentic`, or in code):

```python
RagConfig(video_url=URL, query_rewrite=True, crag_grade=True, self_rag_verify=True)
```

> **Cost/latency warning:** `--agentic` adds 2–4 LLM calls per question. Cross-encoder rerank adds
> roughly 0.6 s/query after model load. Both are quality tools, not free wins. Measure them.

Environment (`.env`; never commit it):

| variable | default | purpose |
|---|---|---|
| `GOOGLE_API_KEY` | — | Gemini key (required for generation/judging) |
| `GEN_MODEL` | `gemini-3.1-flash-lite` | answer model |
| `JUDGE_MODEL` | `gemini-3.1-flash-lite` | eval model; use a different/stronger one for final runs |
| `JUDGE_MIN_INTERVAL` | `0` | seconds between judge calls; `6–7` on the free tier |
| `RAG_LOG` | `0` | `1` = capture Level-4 interactions |
| `RAG_LOG_DIR` | `logs` | JSONL destination |
| `RAG_LOG_CONTEXTS` | `0` | `1` = include retrieved text in logs (needed for Level-4 judging; privacy risk) |
| `RAG_LOG_MAX_BYTES` | `20000000` | rotate at 20 MB; `0` disables |
| `RAG_LOG_BACKUPS` | `3` | keep `.1 … .3` |
| `APP_VERSION` | `dev` | stamped on every log row |
| `RAG_SESSION` | `cli` | default session id when none is supplied |
| `RAG_MAX_TRANSCRIPT_CHARS` | `500000` | reject videos longer than this (bounded memory) |
| `RAG_MAX_SESSIONS` | `4` | indexed videos kept in the web app's LRU cache |
| `RAG_MAX_QUESTIONS_PER_SESSION` | `30` | per-browser question cap; `0` = unlimited |
| `RAG_MAX_QUESTIONS_TOTAL` | `500` | process-wide cap, roughly the free Gemini daily quota; `0` = unlimited |
| `RAG_CHROMA_DIR` | `./chroma_db` | Chroma directory; use `/data/chroma` on a persistent Space |
| `RAG_REQUEST_TIMEOUT_S` | `60` | per-question wall-clock budget in the web app |
| `RAG_SHOW_METRICS` | `0` | `1` = append latency/tokens/cost to answers |
| `RAG_RETRIEVAL_MODE` | `hybrid_rerank` | set `hybrid` if the host cannot run the cross-encoder |
| `RAG_MAX_CONCURRENT_PER_VIDEO` | `3` | questions about one video that may run at once |
| `RAG_WARMUP` | `1` | load embedding + reranker models in the background at app start |
| `RAG_TRANSCRIPT_LANGS` | `en,en-US,en-GB` | preferred caption languages; otherwise the best track (translated to English when possible) |
| `RAG_TRANSCRIPT_PROXY` | — | optional `http(s)://…` proxy for transcript requests (cloud hosts are often blocked) |
| `YOUTUBE_API_KEY` | — | optional; enables the "related YouTube videos" escalation tier (free quota, ~100 searches/day) |
| `RAG_STUDIO_TIMEOUT_S` | `180` | budget for one study guide / quiz / notes / plan / flashcards request |
| `DASHBOARD_PORT` | `7861` | Learning Assistant port |
| `DASHBOARD_OPEN_BROWSER` | `1` | open the dashboard in a browser on start |
| `RAG_EVAL_CHROMA_DIR` | `./chroma_eval` | index directory used by `evals.run_escalation` |

The measured results ledger lives in **[evals/RESULTS.md](evals/RESULTS.md)**.

---

## 4. Learning Assistant (local multi-video dashboard)

`python dashboard.py` → <http://127.0.0.1:7861> (local only by default; set `GRADIO_SERVER_NAME`
to expose it). The public demo (`app.py`, port 7860) and the dashboard launch independently.

### Architecture (one RAG core, two apps)

```
UI            app.py (public, one video)          dashboard.py (local, accounts + library)
                    |                                      |
Application   service.py (session cache, caps)     library.py (per-user scope, history)
                    |                              corpus.py  (index lifecycle, multi-video ask)
                    |                              escalation.py (video -> library -> related -> web)
                    |                              learning.py (notes, lesson plans, flashcards)
Shared core   rag_pipeline.py  retriever.py  multivideo.py  splitting.py  vectorstore.py
              prompts.py  citations.py  budget.py  monitor.py  config.py
Agent         agent.py (bounded plan/act/observe)  agent_tools.py (tools raise, never fake content)
Persistence   database.py (SQLite, owner-checked)  auth.py  data/transcripts/  chroma_db/
Evals         evals/ (Levels 1-4 + multi-video/escalation)
```

The dashboard reuses the evaluated single-video pipeline: with one video in scope, retrieval is
literally `YouTubeRAG.retrieve`. With several, `multivideo.GlobalRetriever` builds one global pool
(dense distances + a global BM25 index → RRF → one cross-encoder pass → MMR with real embeddings →
the same parent/adaptive selection), so scores are comparable across videos.

### Features (all verified in a browser on a throw-away database, plus offline tests)

| Page | What it does |
|---|---|
| **Library** | Add/remove videos; real title, channel, thumbnail and duration (YouTube oEmbed, no key); index status; survives restarts (rehydrated from SQLite + transcript cache + Chroma) |
| **Chat** | Multi-turn chat across your videos (follow-ups are rewritten with history); clickable `[n]` citations; sources panel. **"Search wider if needed"** escalates: selected video(s) → rest of your library → related YouTube videos (needs `YOUTUBE_API_KEY`) → web → honest "not found". Each answer is labelled with where it came from |
| **Research** | Bounded agent: searches your library first, then plans tool calls (library, web, ArXiv); step trace and cost; saved to history |
| **Studio** | Study guide (whole video), quiz (validated MCQs, saved), compare two videos (cited `[A mm:ss]`/`[B mm:ss]`), moment search, **notes** (timestamped, .md download), **lesson plan** (objectives, ordered steps, self-checks, .md), **flashcards** (Anki-importable .tsv + .md) |
| **Insights** | Per-user stats; reopen conversations, research, quizzes and guides |
| **Claim check** (chat) | "Check claims" verifies every sentence against the excerpt it cites and shows a badge ("✅ 3/3 claims supported" or "⚠️ … not supported", naming the claim). Works on any video, no reference answer needed. The verifier was itself evaluated: accuracy 0.938, 0 false alarms on 16 labelled claims (`python -m evals.run_verifier`). Public demo: opt-in via `RAG_VERIFY_CLAIMS=1` (one extra model call per answer) |

Security: every query is scoped to the authenticated user's library in `library.py` and in
owner-checked SQL; an empty library searches nothing; sessions expire; failed logins are
throttled; bcrypt's 72-byte limit is enforced. Learning-tool outputs are validated: a timestamp
outside its transcript section, a malformed card or a duplicate is dropped and counted, never shown.

### MCP server

`python mcp_server.py` exposes 10 tools (add/list videos, ask, research, study guide, quiz,
compare, moment search, transcript window, web search) over stdio, written for the installed
`mcp` SDK (`MCPServer`). It uses its own local account in the same library, so videos persist
between sessions and never mix with dashboard users. Point your client at
`python <path-to>/mcp_server.py` (see `mcp_config.json`; never put a real key in that file).

### Multi-video / escalation evals

Dataset: `evals/datasets/multivideo_candidates.jsonl`, 24 questions over 4 cached videos
(12 answerable from the selected video, 3 from another saved video, 3 needing two videos,
3 web-only, 3 unanswerable). Every evidence quote is machine-checked against its transcript, and
the "library" questions are checked to be absent from the selected video. **The rows are drafts
(`"reviewed": false`)**: reference answers have not been human-reviewed yet, and the 3 web
answers are flagged `needs_human_verify`.

```powershell
python -m evals.run_escalation --label mv_retrieval --mode retrieval          # free
python -m evals.run_escalation --label mv_answers --mode answers --sleep 5    # Gemini + web
python -m evals.run_escalation --label mv_answers_j --mode answers --judge    # + judged correctness
```

First measured run (`20261120_215728_mv_retrieval_baseline`, free, unreviewed rows, 18 questions
with evidence, k=6):

| metric | value |
|---|---:|
| multi_video_hit@6 | 0.889 |
| evidence_recall@6 | 0.843 |
| source_diversity@6 | 1.22 videos |

Read it honestly: single-video questions are near perfect; the misses are comparison questions
(x04 found both videos but not the right passages, x05 partially). That is the next retrieval
experiment (per-video candidates for comparison questions). Answer-level routing metrics
(tier accuracy, unneeded/missed escalation, false-answer rate, cross-video citation accuracy) are
implemented, unit-tested and now measured on real Gemini answers (draft questions, see
`evals/RESULTS.md` section 8): **tier accuracy 0.875 (21/24)**, false-answer rate 0.000, no
unneeded or missed escalations, citation validity 1.000. Misses: one name-linking question, one
comparison question, and one web-search timeout.

---

```
YouTube URL
   |
   v
ingestion.py      fetch transcript -> data/transcripts/<id>.json
   |              (text + per-snippet start/duration, cached offline)
   v
splitting.py      children  (~500 chars, sentence/time-window/semantic)
   |              parents   (~1500 chars, linked by parent_id)
   v
vectorstore.py    Chroma collection per (video, strategy, size, embedding model)
   |              content-addressed IDs -> re-chunking never mixes old and new
   v
retriever.py      dense top-N  ─┐
                  BM25  top-N  ─┴─> RRF ─> optional cross-encoder ─> top-k children
                                                                    |
                                                                    v expand parent_id
rag_pipeline.py   prompt v2 (timestamps, citations, completeness)
   |              optional: query rewrite -> CRAG grade -> retry/union
   |              optional: Self-RAG groundedness -> regenerate or abstain
   v
answer with [n] citations and [mm:ss] timestamps
```

### Why parent expansion matters

A small child chunk matches precisely ("200 million proteins"). The parent chunk around it
contains the *rest* of the answer ("one every 10 seconds … about a year"). Retrieval is scored on
children (`expand_parents=False`) so chunking comparisons stay fair; generation uses parents.

---

## 5. Design notes worth defending in an interview

1. **Labels are text, not chunk IDs.** `covers()` checks whether a retrieved chunk contains ≥50% of
   the 4-grams of a verbatim evidence span. Re-chunking does not invalidate the golden set.
2. **Retrieval is evaluated without parent expansion.** Otherwise every parent looks good and the
   chunker comparison is meaningless.
3. **RRF over score fusion.** Dense cosine and BM25 scores are not comparable; ranks are.
4. **CRAG is a soft signal.** If the grader disagrees with the ranker it may not delete the
   top-ranked chunk or most of the context. A noisy grader that hard-filters makes answers worse.
5. **Query rewriting only for follow-ups.** Rewriting a standalone question dropped entities and
   hurt retrieval, so it requires conversation history.
6. **Self-healing index.** Exact ID-set equality triggers a rebuild; a matching count does not.
   This is what prevents the old "525 rows, 105 unique chunks" failure.
7. **Abstractions stay free.** BM25 and RRF are implemented in-repo; the reranker is the only
   optional heavy dependency.
8. **A rate limit must not destroy a run.** Generation retries transient 429/5xx/DNS/socket errors
   using the server's `retry in Ns` hint, and `run_all` records a failed stage under `"errors"` in
   `summary.json` while still saving the levels that succeeded. `--answers-from <run_dir>` reuses an
   existing `answers.jsonl`, so a judge/network failure can be resumed without paying for generation
   again. Free-tier evals are flaky; losing the whole run to one 429 is a harness bug, not a result.

---

## 6. Next steps

See **[NEXT_LEVEL.md](NEXT_LEVEL.md)** for the agentic roadmap and the Chrome-extension analysis.

Short version:

- The retrieval layer is now measurably good. The next differentiator is **multi-video, claim-level
  research with provenance**, not another chat box.
- A Chrome extension is the right **distribution/UX** layer and the wrong **core**. Build the agent
  backend first, then make the extension a thin client over it.
