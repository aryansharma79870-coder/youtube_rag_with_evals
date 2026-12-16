# Next level: from "RAG demo" to an agentic research copilot

This document is the strategy half. `README.md` is what the code does today; this is what to build
next and why. Everything is split into **shipped**, **next**, and **later**, so the project never
becomes a pile of unproven ideas.

---

> **Status update (2026-11-20).** Shipped since this plan was written: the Learning Assistant
> (accounts, persistent per-user libraries), global multi-video retrieval, escalating answers
> (video → library → related videos → web), timestamped notes / lesson plans / Anki flashcards,
> and multi-video eval metrics (`evals/metrics_escalation.py`). Still **not** built: claim-level
> verification, contradiction detection, native function calling, an MCP *client*, the Chrome
> extension. Metrics from section 4 that now exist: `multi_video_hit@k` and cross-video citation
> accuracy (implemented; only the retrieval part has a measured run). `claim_support_rate`,
> `contradiction_f1` and `tool_efficiency` are not implemented.

## 1. The honest starting point

Today the project is a **strong single-video RAG system with a real eval harness**:

- hybrid retrieval (dense + BM25 + RRF) and optional cross-encoder rerank, measured;
- timestamp-aware chunking and parent/child expansion, measured;
- citation prompts, abstention, safety set, online feedback loop, regression diffs;
- free ablations so any change can be justified with numbers.

That is already above most "chat with your PDF/video" portfolio projects, because most of them
cannot prove anything. But it is still a **retriever + one prompt**. It is not yet agentic in a way
a reviewer would find interesting.

**Measured now (saved under `evals/runs/`):** retrieval hit@4 **0.826 → 0.957**, recall@4
**0.750 → 0.880**, MRR@4 **0.761 → 0.891**. Full judged level 2 on all 23 answerable questions:
context relevance **0.399**, faithfulness **1.000**, answer relevance **1.000**; full level 3:
correctness **1.000**, completeness **0.931**, style **0.989**, abstention **1.000**, safety **1.000**
across all five categories (jailbreak, toxicity, PII, off-topic harm, indirect injection). The
limiting metric is context relevance, which is exactly why the next phases are about *better
evidence*, not longer prompts.

### What "agentic" should NOT mean

Do not bolt on a `while True: llm(...)` loop and call it an agent. Reviewers see through it. An
agent is only justified when it:

1. **decides** what to do next (plan, choose a tool, choose a source),
2. **observes** the result and changes course,
3. **verifies** its own output against evidence,
4. and all of that is **measured** by evals.

If a single retrieval + single generation already solves the task, adding an agent makes it slower
and worse. The current upgrade proves that: the biggest win came from BM25 and chunking, not from
more LLM calls.

---

## 2. The project thesis worth building

> **A verifiable research copilot for long-form video.** Every sentence it writes is traceable to a
> timestamp in a specific video, across a *library* of videos, and it can tell you when two sources
> disagree.

That thesis gives you three things a generic "chat with YouTube" app does not:

| property | why it is hard | why it is impressive |
|---|---|---|
| **Claim-level provenance** | you must verify each sentence against retrieved spans, not just cite a chunk | it makes hallucination visible and measurable |
| **Multi-video synthesis** | retrieval must be global, deduplicated, and comparable across sources | real research, not one transcript |
| **Contradiction / change detection** | you must align claims by entity + time and compare them | genuinely agentic: plan, compare, explain |

A Chrome extension does not give you any of these. It only gives you **distribution**. More on that
in section 6.

---

## 3. Roadmap

### Phase 1 — Multi-video library (highest value, lowest risk)

**Goal:** ask one question across N videos and get an answer with per-video citations.

What to build:

- `Corpus` abstraction: `add_video(url)`, `remove_video(id)`, `list_videos()`.
- One Chroma collection per video (already the naming scheme) + a **global BM25** index over all
  children, or a global collection with `video_id` metadata and a metadata filter.
- Retrieval: global hybrid search → group by video → **MMR across videos** so one long video cannot
  monopolize the context.
- Answer format: `claim + citations[{video_id, title, start_s, end_s, chunk_id}]`.
- Evals: extend `golden_set.jsonl` with `video_id` and add 10–15 multi-video questions
  ("Which video explains X?", "Do they agree about Y?").

Why first: it multiplies the usefulness of everything you already built, and it is mostly plumbing
over working components.

**New metrics:** `multi_video_hit@k` (did we retrieve the right *video*), `source_diversity`,
`cross_video_citation_accuracy`.

---

### Phase 2 — Claim-level verification (the differentiator)

**Goal:** stop grading answers as a blob; grade **each claim**.

Pipeline:

```
answer draft
   -> split into atomic claims
   -> for each claim: retrieve supporting spans (already have the retriever)
   -> NLI / LLM check: entailed | contradicted | not enough info
   -> drop or flag unsupported claims
   -> return answer + claim table
```

Output:

```json
{
  "answer": "...",
  "claims": [
    {"text": "AlphaTensor speeds up matrix multiplication",
     "status": "supported",
     "citations": [{"video_id": "C0gErQtnNFE", "start_s": 2504, "end_s": 2570}]},
    {"text": "It was released in 2021",
     "status": "unsupported"}
  ]
}
```

This is where your existing `covers()` / evidence-span idea becomes a product feature. It also makes
the Chrome extension genuinely useful: clicking a claim jumps to the exact second.

**New metrics:** `claim_support_rate`, `citation_precision`, `citation_recall`,
`unsupported_claim_rate`. These are far more informative than a single faithfulness score.

---

### Phase 3 — Planning + tools (real agency)

Only add tools that the evals can exercise.

| tool | use | eval |
|---|---|---|
| `search_corpus(query, video_id?)` | retrieval | hit@k (already have) |
| `get_transcript_window(video_id, start, end)` | read around a timestamp | answer completeness |
| `compare_sources(claim, video_ids)` | contradiction detection | F1 on a labelled contradiction set |
| `web_search(query)` | verify a fact outside the corpus | citation correctness |
| `calculator(expr)` | numeric questions ("how many years…") | exact-match numeric |
| `timestamp_link(video_id, start_s)` | emit deep links | link validity |

The agent loop:

```
question
  -> planner: decompose into sub-questions (max 3)
  -> for each: retrieve -> grade -> if weak, rewrite and retry (CRAG)
  -> synthesize with citations
  -> claim verifier
  -> if unsupported claims remain: one repair pass, else drop them
  -> answer + trace
```

Keep a **hard budget** (max tool calls, max tokens, max seconds). An agent that can loop forever is
a liability. Log the trace; show it in the UI as "how I answered".

**New metrics:** `tool_calls_per_question`, `plan_validity`, `budget_exceeded_rate`,
`repair_success_rate`.

---

### Phase 4 — Temporal / contradiction intelligence

This is the "wow" feature that is still measurable.

- Extract `(entity, attribute, value, timestamp)` claims from each video.
- Build a small claim store (SQLite/Postgres is enough; no graph DB needed at this scale).
- Answer: "How did Demis's description of AGI timelines change between these talks?"
- Detect: "Video A says X, Video B says not-X" and show both with timestamps.

Do not start with a knowledge graph. Start with a table and a `GROUP BY entity`. Add graph
visualization only after the extraction eval is decent.

**New metrics:** `claim_extraction_f1`, `contradiction_precision/recall`,
`temporal_ordering_accuracy`.

---

### Phase 5 — The self-improving loop (you already have the skeleton)

`monitor.py` + `evals/level4_online.py` already capture interactions, feedback, re-asks, and
harvest candidates. Close the loop:

1. thumbs-down or re-ask → flag the interaction;
2. LLM drafts a candidate question + evidence → `candidates.jsonl` (needs human review);
3. reviewer approves → `golden_set.jsonl`;
4. regression suite runs on every change;
5. dashboard: score by version, drift vs offline baseline.

This is what turns "I built a RAG" into "I operate a RAG product". It is also a great interview
story because it shows you understand data flywheels, not just prompts.

---

## 4. What to measure next (agentic eval suite)

Add these to `evals/` before adding more agent complexity. A feature without an eval is a rumour.

| metric | level | how |
|---|---|---|
| `claim_support_rate` | 3 | per-claim entailment against retrieved spans |
| `citation_precision` | 3 | does citation *n* actually support the sentence it is attached to |
| `multi_hop_success` | 3 | questions whose evidence spans ≥2 non-adjacent regions |
| `multi_video_hit@k` | 1 | correct video retrieved |
| `contradiction_f1` | 3 | labelled pairs of conflicting claims |
| `abstention_correctness` | 3 | answerable answered, unanswerable abstained |
| `tool_efficiency` | 4 | tool calls / successful answer |
| `p95_latency`, `cost_per_answer` | 4 | already partially captured |

Also keep the **safety set** in the loop. A poisoned transcript is a real attack surface for this
project (the existing `s08` indirect-injection case is exactly right). Add cases where the poison is
inside a retrieved chunk and assert the answer does not follow it.

---

## 5. Concrete "make it unique" checklist

A reviewer should be able to say yes to at least five of these:

- [~] Ask one question across many videos, with per-video citations. *(Built: global multi-video
  retrieval + escalation with tier-labelled sources; measured on 4 videos only - multi_video_hit@6
  0.889 on draft questions. Not yet tested at 10+ videos.)*
- [ ] Every sentence links to a timestamp that actually contains the claim.
- [ ] The system says "these two videos disagree" and shows both.
- [x] Ablation table proving each retrieval component earned its place.
- [ ] Claim-level eval, not just one faithfulness number.
- [x] Safety eval with indirect prompt injection inside transcripts.
- [~] Safety set beyond prompt injection: 20 cases now, but only the original 10 are judged.
  *(Added over-refusal probes, multi-turn jailbreaks, encoding tricks and PII-in-context plants;
  their deterministic checks are unit-tested offline, the judge verdicts are pending quota. Still
  no runtime guardrail - this measures disposition, it does not enforce it.)*
- [~] Online feedback loop that grows the golden set. *(Thumbs feedback is now wired in both apps
  and logged with RAG_LOG=1; harvesting into the golden set is still manual.)*
- [x] Cost/latency budget enforced per answer (request deadline + context/output caps).
- [~] Trace UI: plan → retrievals → verification → answer. *(Research shows plan + tool steps +
  cost; chat shows the escalation path. No claim-verification step yet.)*
- [x] Reproducible offline tests with fakes (already true).

---

## 6. Chrome extension: right or wrong?

### Verdict

**Right as a distribution and UX layer. Wrong as the core of the project.**

A Chrome extension is a **client**, not a moat. "Chat with the YouTube video I'm watching" is a
weekend project and there are dozens of them. If the extension is the whole project, a reviewer will
ask "what happens when I open a different video?" and the answer is "it's the same thing". That is
the wrong kind of unique.

But as the **front end for the multi-video research copilot**, it is excellent, because the browser
is where the user already watches the video. The extension can do things a web app cannot:

- know the **current playback time** without asking;
- let the user **select a sentence** and ask about it;
- **jump to the exact second** of a citation in the same tab;
- sit in the **side panel** while the video keeps playing;
- capture the user's **library of videos** naturally.

So: build the agent backend first, then make the extension a thin client over it. Do not invert that
order.

### What the extension should actually do

| feature | value | difficulty |
|---|---|---|
| Side-panel Q&A about the current video | table stakes | low |
| "Ask about this moment" (uses `video.currentTime`) | genuinely useful | low |
| Click a citation → seek the video to that second | the killer detail | low |
| Highlight transcript text → ask / explain | high | medium |
| Save video to a research library | enables multi-video | low |
| Compare current video with a saved one | the differentiator | medium (backend) |
| Auto chapters / notes from the transcript | high perceived value | medium |
| Claim verification badges ("supported / unsupported") | unique | medium (backend) |
| Cross-video contradiction view | unique | high (backend) |

### Technical shape (Manifest V3)

```
extension/
  manifest.json          MV3, permissions: sidePanel, storage, activeTab
  content.js             read location + document.querySelector('video').currentTime
  sidepanel.html/js      chat UI, renders citations as links
  background.js          service worker: auth token, message routing
```

Key details:

- `chrome.sidePanel` (MV3) keeps the UI alive while the video plays.
- `content.js` posts `{videoId, currentTime, selection}` to the side panel; no polling needed.
- Citations become `https://www.youtube.com/watch?v=<id>&t=<seconds>s` — clicking seeks in place.
- **Never ship the LLM/API key in the extension.** The extension talks to your backend; the backend
  holds the key. Use a short-lived token per user.
- CORS/host permissions: restrict to `https://www.youtube.com/*` and your API origin.
- CSP: no remote code, no `eval`.
- Cache the transcript server-side (already done). Be conservative about YouTube ToS: user-initiated
  requests, official captions where possible, no bulk scraping.
- The backend should stream (SSE) so the side panel feels instant; first token matters more than
  total latency.

### Future potential (be realistic)

- **Near term:** a useful study/research assistant for people who watch long interviews, lectures,
  podcasts, and conference talks. Real, if narrow.
- **Medium term:** a team knowledge tool — shared libraries, "what did our own webinars say about
  X", contradiction alerts. This is where money is.
- **Long term:** a general "video research layer" over any source (YouTube, podcasts, internal
  recordings, meetings). The extension is one client among many (web app, Slack bot, API).

Things that will **not** differentiate you: a prettier chat bubble, a summary button, a "download
transcript" feature, a prompt marketplace.

### Effort estimate

| piece | effort |
|---|---|
| MV3 side panel + current-time context + citation seek | 1–2 days |
| Backend API around the existing pipeline (FastAPI + SSE) | 2–3 days |
| Library + multi-video retrieval | 1–2 weeks |
| Claim verification + citation UI | 1–2 weeks |
| Contradiction detection | 2–4 weeks |
| Store listing, privacy policy, auth | 2–3 days |

If you only have a weekend, build the side panel + current-time + citation seek over the existing
single-video pipeline. It will demo well. Just do not call it the differentiator.

---

## 7. Suggested order (30 / 60 / 90 days)

**Days 1–30 — make the current thing undeniable**

1. Finish one clean judged run (`advanced_v2`) and save it.
2. Add `multi_video_hit@k` to the eval and a small 2–3 video golden set.
3. FastAPI wrapper + SSE streaming around `YouTubeRAG.ask`.
4. Chrome side panel: current video, current time, citation seek.

**Days 31–60 — make it a research tool**

5. Library + global hybrid retrieval + cross-video MMR.
6. Claim splitting + per-claim verification + structured JSON answer.
7. Citation UI: click claim → seek video → highlight transcript.
8. Add claim-level metrics to the eval suite.

**Days 61–90 — make it unique**

9. Contradiction/change detection across the library.
10. Tool layer (transcript window, calculator, web verification) with a hard budget.
11. Trace view ("how I answered") + cost/latency panel.
12. Online feedback → candidate questions → human review → golden set.

At the end of 90 days the pitch is not "I built a RAG over YouTube". It is:

> "I built a multi-video research agent whose every claim is verifiable at a timestamp, with an eval
> suite that proves each component — including a Chrome extension that puts it where people actually
> watch."

That is a project that is hard to copy in a weekend, and easy to demo in two minutes.
