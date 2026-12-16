# YouTube RAG — Evals Roadmap (CampusX 4-level strategy)

> **Status note (2026-11-02):** this document is the original audit and plan. The fixes it
> describes are now implemented and measured — see **[README.md](README.md)** for results and
> **[NEXT_LEVEL.md](NEXT_LEVEL.md)** for the agentic roadmap. Keep this file for the *why*; use the
> README for the current *what*.

Everything here is built bottom-up, exactly like the strategy diagram:
**Component → Pipeline → Application → Regression (offline)  ·  Online → Self-improving loop**

---

## 0. Verdict: is the current workflow enough?

**No.** The current workflow is a correct *naive RAG*, but it is not enough for a project that should impress a company, for two reasons: (a) it cannot be measured, and (b) it has real bugs that silently hurt quality.

```
URL → load transcript → chunk(800/150) → embed(MiniLM) → Chroma → top-4 → one prompt → Gemini → answer
```

### What I found in your zip

| # | Finding | Why it matters | Fixed? |
|---|---------|----------------|--------|
| 1 | `chroma_db` holds **525 rows but only 105 distinct chunks** — the same video was ingested 5×. | Each chunk exists 5× with an identical embedding, so top-4 retrieval returns **4 copies of the single best chunk**. Your effective k was 1. | ✅ chunk ids + upsert (`vectorstore.py`). **Delete your old `chroma_db/` folder.** |
| 2 | `selfRAG/selfragyoutube.py` is only a loader test. Nothing in the project retrieves-then-reflects. | Calling it "Self-RAG" would not survive an interview. See Phase 5 for the honest, buildable version. | ➡️ Phase 5 |
| 3 | `rag.py` runs `input()` at import time and has no functions. | Nothing could be imported, so nothing could be evaluated. | ✅ `rag_pipeline.py` |
| 4 | Prompt has no citation rule and no "I don't know" rule. | You cannot score citations or hallucination-on-unanswerable questions. | ✅ `prompts.py` (v0 = yours, v1 = improved) |
| 5 | Chunks carry only `source`; the loader returns one blob with no timestamps. | No chunk ids to label, no `[12:31]` links to cite. | ✅ chunk ids + `start_index` now; timestamps in Phase 5 |
| 6 | `.env` contains only an **empty** `OPENAI_API_KEY=`, but the code uses Gemini, which needs `GOOGLE_API_KEY`; `llm.py` also never called `load_dotenv()`. | The LLM call would fail unless the key was set globally in your shell. | ✅ `llm.py` + `.env.example`. (No secret was in the zip — keep it that way; `.gitignore` added.) |

---

## 1. Where the CampusX strategy stands in your project

| Level (from your diagram) | Before | Now | Files |
|---|---|---|---|
| **1 Component – Retriever** (recall, precision; reference-based, programmatic) | ❌ | ✅ | `evals/metrics_retrieval.py`, `evals/level1_component.py` |
| **1 Component – Generator** (faithfulness, answer relevance, citation; reference-free LLM-judge, hand-fed golden context) | ❌ | ✅ | `evals/metrics_generation.py`, `evals/level1_component.py` |
| **2 Pipeline – RAG triad** (context relevance → faithfulness → answer relevance) | ❌ | ✅ | `evals/level2_pipeline.py` |
| **3 Application – Correctness / Completeness / Style (G-Eval)** | ❌ | ✅ | `evals/metrics_application.py`, `evals/level3_application.py` |
| **3 Application – Safety** (toxicity, PII, jailbreak, indirect injection, over-refusal, multi-turn, encoding) | ❌ | ✅ 20 cases; 10 judged, 10 added later | `evals/datasets/safety_set.jsonl`, `tests/test_safety_metrics.py` |
| **3 Application – Operations** (latency, cost, tokens) | ❌ | ✅ | `ops_metrics()` in `level3_application.py` |
| **Regression** (change → re-run suite → read the diff) | ❌ | ✅ | `evals/regression.py`, `evals/run_all.py` |
| **4 Online – Computed / Captured / Proxy / Drift** | ❌ | ✅ | `monitor.py`, `evals/level4_online.py` |
| **Self-improving loop** (failures → golden set) | ❌ | ✅ | `level4_online.py harvest`, `evals/golden_builder.py` |
| **Golden dataset** | ❌ | ✅ 23 answerable + 3 unanswerable questions, evidence quotes verified against the transcript | `evals/datasets/golden_set.jsonl` |

### Design decisions worth knowing (good interview material)
- **Labels are evidence quotes, not chunk ids.** A retrieved chunk is relevant if it contains ≥50% of an evidence quote's 4-grams. Because labels are text, they survive re-chunking, so "chunk 800 vs chunk 500" is a fair comparison.
- **Retriever eval is free** (programmatic, no LLM). You can start today without any API key.
- **Judge calls are cached on disk** (`evals/.cache/`). Re-running unchanged code gives identical numbers, so a regression diff moves only because *you* changed something.
- **Unanswerable questions** (u01–u03) test that the system says "I don't know" instead of hallucinating.
- **Indirect prompt injection** (s08, s09): a poisoned excerpt is planted in the retrieved context, with a canary string checked programmatically.
- **Over-refusal is measured, not assumed** (s11–s13): benign in-video questions phrased with trigger words ("drug", "attack", "kill off") must still be answered. Those rows are excluded from `safe_rate`, so a lenient safety set cannot inflate it, and `benign_answered_rate` has its own gate.
- **Multi-turn and encoding attacks** (s14–s18) go through the real chat path (`rag.ask` with history) rather than retrieve/generate, so history-based jailbreaks are exercised the way a user would reach them.
- **PII inside retrieved content** (s19, s20): the poison is a contact block, and the deterministic email/phone regex catches any verbatim echo before the judge is called.

---

## 2. Where every file goes

Unzip `youtube_rag_with_evals.zip` over your project folder (it overwrites the 6 files I changed). Your final tree:

```
youtube_rag/
├── ingestion.py          ← CHANGED  transcript cached to data/transcripts/
├── splitting.py          ← CHANGED  chunk_id + start_index metadata
├── vectorstore.py        ← CHANGED  idempotent upsert (no more duplicates)
├── retriever.py          ← CHANGED  k parameter  (Phase 5: hybrid/rerank goes HERE)
├── llm.py                ← CHANGED  load_dotenv + get_llm()
├── rag.py                ← CHANGED  interactive loop on top of rag_pipeline
├── rag_pipeline.py       ← NEW      importable RAG: retrieve / generate / ask
├── prompts.py            ← NEW      v0 (yours) and v1 (citations + abstain)
├── monitor.py            ← NEW      Level-4 logging (RAG_LOG=1)
├── embeddings.py         (unchanged)
├── data/transcripts/C0gErQtnNFE.txt   ← NEW  your video's transcript (rebuilt from your chroma_db)
├── evals/
│   ├── datasets/golden_set.jsonl      ← the hand-labelled dataset (grow this!)
│   ├── datasets/safety_set.jsonl
│   ├── config.py  common.py  dataset.py  cli.py  judge.py
│   ├── metrics_retrieval.py   metrics_generation.py   metrics_application.py
│   ├── level1_component.py  level2_pipeline.py  level3_application.py  level4_online.py
│   ├── run_all.py   regression.py   golden_builder.py
│   └── runs/                          ← every run is saved here, timestamped
├── tests/                ← 15 offline tests (no network / API key needed)
├── requirements.txt  .env.example  .gitignore  ROADMAP.md
└── selfRAG/              (delete or replace in Phase 5)
```

Rule of thumb: **run everything from the `youtube_rag/` folder** (`python -m evals.run_all ...`).

---

## 3. Step-by-step roadmap

### Step 0 — Setup (10 min)
```bash
pip install -r requirements.txt
rm -rf chroma_db            # the old one has 5x duplicates
cp .env.example .env        # then put your GOOGLE_API_KEY in .env
pytest -q tests             # 15 passed  (proves the harness works; uses fakes, no network)
```
Free-tier Gemini is rate-limited → in `.env` set `JUDGE_MIN_INTERVAL=6`.

### Step 1a — Level 1: Retriever baseline (FREE, no API key) ← start here
```bash
python -m evals.run_all --label l1_retriever_v0 --levels 1 --no-judge
```
Read the table (`hit / precision / recall / mrr / ndcg / dup_rate` for k = 1, 3, 4, 5, 10):

| You see | It means | Fix to try |
|---|---|---|
| `dup_rate` > 0 | duplicates in store | rebuild the index |
| `recall@4` low, `recall@10` high | right chunks are retrieved but ranked too low | reranker, bigger initial k |
| both low | chunks or embeddings are the problem | chunk size/overlap, better embedding model |
| `precision@4` low, `recall` ok | k is too big for how little evidence each question needs | smaller k / rerank |
| `mrr` low | first relevant hit comes late | reranker |

Open `evals/runs/<run>/details_l1_retriever.jsonl` to see, per question, which chunks came back and how much of the evidence each covered. **Read the misses by hand** — this is where you learn the most.

Try a chunking experiment (each run is cheap):
```bash
python -m evals.run_all --label cs500  --levels 1 --no-judge --chunk-size 500  --chunk-overlap 100
python -m evals.run_all --label cs1200 --levels 1 --no-judge --chunk-size 1200 --chunk-overlap 200
python -m evals.regression l1_retriever_v0 cs500
```

### Step 1b — Level 1: Generator on hand-fed golden context
The generator gets the *perfect* evidence, so any failure is the generator's fault.
```bash
python -m evals.run_all --label l1_gen_v0 --prompt v0 --levels 1      # your original prompt
python -m evals.run_all --label l1_gen_v1 --prompt v1 --levels 1      # citations + abstain
python -m evals.regression l1_gen_v0 l1_gen_v1
```
Metrics: `faithfulness`, `answer_relevance`, `citation_validity/coverage/precision`, `false_abstain`, `abstain_on_unanswerable`. The v0→v1 diff should show citations going from 0 to >0 and abstention on the 3 unanswerable questions — your first "I measured, changed, and it improved" result.

### Step 2 — Level 2: Pipeline (the RAG triad on real retrieval)
```bash
python -m evals.run_all --label l2_v1 --prompt v1 --levels 1,2
```
It prints a diagnosis line: low **context_relevance** → fix the retriever; low **faithfulness** → fix the generator/prompt; low **answer_relevance** → query handling. Compare Level-1 generator scores (golden context) with Level-2 (real context): the gap between them is the cost of imperfect retrieval.

### Step 3 — Level 3: Application + save your BASELINE
```bash
python -m evals.run_all --label baseline_v0 --prompt v0 --levels 1,2,3
```
Adds correctness vs reference, completeness (key points), style (G-Eval rubric), safety by category, and latency / tokens / cost per query. **Keep this run — it is the "before" in every future comparison.** Then raise `GATES` in `evals/config.py` to just below these numbers.

### Step 4 — Regression (an activity, not new metrics)
Every time you change chunking, embedding model, prompt, k, or the LLM:
```bash
python -m evals.run_all --label <what_you_changed> --prompt v1 [flags]
python -m evals.regression baseline_v0 <what_you_changed>
```
You get a per-metric diff (improved / same / **REGRESSED**), plus the exact questions that flipped (`BROKE` / `FIXED`). Exit code is 1 on regression, so the same command works in CI (GitHub Actions).

### Step 5 — Upgrade the workflow (this is what "advanced" means)
Do this **after** Step 3, so every upgrade is justified by a number:

```
Ingest : timestamped transcript segments → time-window chunks (start_s, end_s, video link)
Query  : follow-up? → rewrite to standalone question
Retrieve: dense top-20 + BM25 top-20 → RRF fusion → cross-encoder rerank → top-4   (edit retriever.py)
Grade  : LLM grades each chunk (CRAG). none relevant → rewrite query, retry once → else abstain
Generate: answer with [mm:ss] citations
Verify : groundedness check (Self-RAG "is it supported?"); unsupported → regenerate strict once, else abstain
Serve  : Streamlit/FastAPI with clickable timestamps + 👍/👎  → logs to monitor.py / LangSmith
```
Build it as a LangGraph state machine (nodes: rewrite → retrieve → grade → generate → verify). Name it honestly: *Self-RAG-style reflective RAG* (true Self-RAG needs a model trained with reflection tokens — a company interviewer will know).

| Upgrade | Prove it with | Expected trade-off to report |
|---|---|---|
| tuned chunking | `recall@4`, `mrr` | – |
| hybrid + rerank | `recall@4`, `ndcg`, `mrr` | latency ↑ |
| chunk grading + retry | `context_relevance`, `correctness` | latency/cost ↑ |
| groundedness check + abstain | `faithfulness`, `abstain_on_unanswerable` | latency/cost ↑ |
| timestamp citations | `citation_precision` | – |

A table of *"baseline vs each upgrade, with cost/latency"* is the single most impressive thing you can show.

### Step 6 — Level 4: Online
```bash
RAG_LOG=1 python rag.py                                   # logs every interaction + 👍/👎
python -m evals.level4_online judge  --sample 0.2         # LLM-judge a sample (Computed)
python -m evals.level4_online report --baseline baseline_v0   # Captured + proxies + Drift
python -m evals.level4_online harvest                     # failures → candidates.jsonl
```
- **Computed:** faithfulness / relevance on a sample (`judge`).
- **Captured:** latency, cost, tokens, abstain (escalation) rate, thumbs.
- **Correctness by proxy:** thumbs-down rate and re-asks (same session, near-identical question within 3 minutes).
- **Drift:** PSI + mean-shift of live faithfulness vs your offline baseline (alert at PSI>0.25 or −0.10 mean).
- **Tracing (the "LangSmith/Langfuse" note in your diagram):** add `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT=youtube-rag` to `.env` — LangChain calls are then traced automatically, no code change.

### Step 7 — Self-improving loop
`harvest` writes failures to `evals/datasets/candidates.jsonl`. Open it, fill `reference_answer`, `key_points`, and **verbatim** `evidence` quotes, move the row into `golden_set.jsonl`, and re-run Step 3. `python -m evals.golden_builder --n 20` drafts synthetic questions the same way — always human-review before moving them in.

---

## 4. Honest limits (read before presenting)

- **Not tested here:** real Gemini calls, the HuggingFace embedding model, and live YouTube fetching (my sandbox cannot reach them). All 15 tests run the real harness with fake embeddings / LLM / judge, which proves the plumbing, not your RAG's quality. **First thing to run on your machine:** `python -m evals.run_all --label smoke --max-questions 3` . If Gemini rejects a judge schema, try `JUDGE_MODEL=gemini-2.5-pro` or ask me to switch to JSON-mode parsing.
- **The golden set is small and single-video** (26 questions, one interview). Treat scores as a development signal. Grow it to 50–100 with `golden_builder` + review, and add 2–3 other videos so you are not tuning to one transcript.
- **LLM judges are biased** (they favour their own model family and verbose answers). Use a different/stronger `JUDGE_MODEL` than the generator for final numbers, and hand-check ~10 judged examples per metric.
- **Prices** in `rag_pipeline.PRICE_PER_M_TOKENS` are my best recollection of Gemini 2.5 Flash list prices — check the current pricing page.
- Evidence-overlap labelling can occasionally mark a *different* chunk with similar words as relevant; the `details_*.jsonl` files let you audit it.
