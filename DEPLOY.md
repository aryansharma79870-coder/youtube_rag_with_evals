# Deploy the public demo (Hugging Face Spaces)

The demo is a Gradio app in front of the existing RAG pipeline. It is deliberately small:

```
browser chat UI (app.py)
      |
      v
session cache: video_id -> one indexed YouTubeRAG   (service.py)
      |
      v
existing pipeline: transcript -> Chroma -> hybrid + rerank -> Gemini -> citations
```

The API key stays on the server. The browser only receives answers, sources, and friendly errors.

## 1. Run it locally

```powershell
cd youtube_rag
.\venv\Scripts\Activate.ps1
python app.py
```

Open <http://localhost:7860>. The first load of a video downloads the embedding and reranker
models and builds its Chroma collection, so it can take 30–60 s on CPU. Later questions reuse the
same indexed session and are much faster.

Useful local settings:

```powershell
$env:RAG_SHOW_METRICS = "1"           # append latency/tokens/cost to answers
$env:RAG_MAX_QUESTIONS_TOTAL = "50"   # protect your own API quota while testing
$env:RAG_RETRIEVAL_MODE = "hybrid"    # if the host is too slow for cross-encoder reranking
python app.py
```

## 2. Create the Space

1. Go to <https://huggingface.co/new-space>.
2. Choose **Gradio** as the SDK, **CPU basic** hardware, and public visibility.
3. Clone the new Space repository (or use the web editor).
4. Copy the project files into it, **excluding**:
   - `.env`
   - `venv/` or `.venv/`
   - `chroma_db/`, `chroma_eval/`, `logs/`, `evals/runs/`
   - `.pytest_cache/`, `__pycache__/`
5. Keep `app.py`, `service.py`, all pipeline modules, `requirements.txt`, and the `data/` folder.
   The `data/transcripts/` cache is optional; it makes repeat demos faster.

The Space needs a `README.md` with its SDK metadata. Use this header (copy the project README
below it if you want the documentation visible on the Space page):

```markdown
---
title: Chat with a YouTube video
emoji: 🎥
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
---

Paste a public YouTube link, ask questions, and click the cited moments.
```

`requirements.txt` already pins `gradio==6.32.0`, so the Space installs the same UI version used by
the offline tests.

## 3. Add the secret

In the Space: **Settings → Variables and secrets → New secret**

| name | value |
|---|---|
| `GOOGLE_API_KEY` | your Google AI Studio key |

Never put the key in `README.md`, `app.py`, a variable, or a commit. If the secret is missing, the
app shows a configuration message instead of exposing the error.

Optional variables:

| variable | default | purpose |
|---|---|---|
| `RAG_MAX_SESSIONS` | `4` | indexed videos kept in RAM; lower it if the Space is memory-constrained |
| `RAG_MAX_TRANSCRIPT_CHARS` | `500000` | reject unusually long videos |
| `RAG_MAX_QUESTIONS_PER_SESSION` | `30` | per-browser question cap |
| `RAG_MAX_QUESTIONS_TOTAL` | `500` | process-wide cap, roughly the free Gemini daily quota |
| `RAG_REQUEST_TIMEOUT_S` | `60` | per-question wall-clock budget |
| `RAG_RETRIEVAL_MODE` | `hybrid_rerank` | `hybrid` if CPU reranking is too slow |
| `RAG_SHOW_METRICS` | `0` | `1` shows latency/tokens/cost under each answer |
| `RAG_CHROMA_DIR` | `./chroma_db` | set to `/data/chroma` only with persistent storage |

Then commit and push. The Space runs `app.py` on port 7860 automatically.

## 4. What is ephemeral, and what that means

On free CPU hardware the filesystem is ephemeral:

- `data/transcripts/<video_id>.json` and `chroma_db/` disappear on restart/rebuild;
- the in-memory session cache also disappears;
- the next visitor to load a video rebuilds its index.

That is acceptable for a portfolio demo. If you want indexes to survive restarts, upgrade the
Space with persistent storage, set `RAG_CHROMA_DIR=/data/chroma`, and keep the space small.

## 5. Public-demo guardrails

The app already enforces:

- **one video per browser session**, with follow-up questions;
- **LRU eviction** after `RAG_MAX_SESSIONS` indexed videos;
- **per-browser and process-wide question caps**;
- **bounded transcript length**, request deadline, context and output caps;
- **no raw transcript/context logging** unless you explicitly enable `RAG_LOG_CONTEXTS=1`;
- **safe error messages** (no tracebacks or keys in the browser);
- **citation validation** before display; invalid `[n]` markers are stripped.

The free Gemini tier is about **500 requests/day**. The `RAG_MAX_QUESTIONS_TOTAL=500` cap is a
safety rail, not a promise of 500 answers/day: a follow-up may also spend a query-rewrite call.
For a busy public link, use a paid key with a hard budget or make the demo clearly time-limited.

## 6. Troubleshooting

| symptom | likely cause | fix |
|---|---|---|
| "Could not load this video's transcript" | captions disabled/private, or YouTube blocks the host IP | try a different public captioned video; a paste-transcript fallback is future work |
| "The demo has reached its Gemini quota" | free-tier 429/quota exhausted | wait, use another key, or raise the budget only if you accept the bill |
| first answer is very slow | models downloading / Chroma built / CPU rerank | warm the Space once, or set `RAG_RETRIEVAL_MODE=hybrid` |
| answers lose reranking | cross-encoder failed to load | inspect Space logs; hybrid retrieval still works and the metric footer says "reranker unavailable" |
| Space restarts lose the index | ephemeral disk | expected; add persistent storage and point `RAG_CHROMA_DIR` at it |
| session expired after a restart | in-memory cache cleared | load the video again |

## 7. Demo script for interviews

1. Open the Space and paste a public interview/podcast link with captions.
2. Ask a multi-part question that needs two excerpts.
3. Click one of the cited timestamps; show that it seeks to the right moment.
4. Ask a follow-up ("and who funds that?") to show query rewriting with history.
5. Ask something not in the transcript; show the abstention ("I don't know based on the video").
6. Open "How it works · limits · privacy"; mention the eval numbers and the guardrails.
7. If asked about scale, be explicit: this is a single-video demo, the free tier is the limit, and
   the roadmap is FastAPI + a custom UI, persistent cache, auth, and per-IP/daily budgets.

Do not claim multi-video libraries, claim-level verification, or a production SLA. Those are in
`NEXT_LEVEL.md`, not in this app.
