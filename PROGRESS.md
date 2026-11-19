# Repair progress (paused 2026-11-17)

Baseline: 79 offline tests passed. Now: **174 passed** (`python -m pytest -q tests`, no API key, no network).
Nothing is committed. Existing evals/datasets/runs were not touched. `.env` was never read for values.

## Done (all with tests)
| Item | Change |
|---|---|
| C1 | `app.py`: question box enabled/disabled via `gr.update` (`_chat_enabled`); `tests/test_app_ui.py`. Old test that locked in the bug was corrected. |
| C2 | `agent.py` rewritten (bounded plan→act→observe→synthesise, `message_text` for AIMessage, safe parsing, scope-restricted tools, hard budgets); `llm.message_text`; `tests/test_agent.py`. |
| C3 | `mcp_server.py` rewritten for installed `mcp 2.3.0` (`MCPServer`, `@tool`), stdout clean, lazy shared service, own isolated MCP user; `tests/test_mcp_server.py`. |
| C4 | Restart-safe: `corpus.ensure_loaded` + `LibraryService.rehydrate` rebuild from SQLite + transcript cache + persistent Chroma. |
| C5 | `library.py` is the only access path; scope derived from the user's rows; empty library = empty scope; owner-checked DB methods; `tests/test_library.py` (two users). |
| H1,H4,H5 | Shared core `multivideo.py` (global candidate pool, global BM25, one cross-encoder pass, MMR with real embeddings + Jaccard fallback, same parent/adaptive expansion); multi-video prompt cites excerpt numbers only; `CorpusAnswer.sources`; validated citations. |
| H2,H3 | `agent_tools.py`: tools raise `ToolError`, never return error strings; study guide/quiz map-reduce over the whole transcript; MCQ parser/validator; DB refuses to store empty content. |
| H6 | Logout clears all user state (`RESET_VALUES`). |
| H7 | `auth.py` `AuthManager`: expiring tokens, lockout, 72-byte/min-length policy, uniform login error; `BrowserState` session restore. |
| H8 | `database.py`: lock + atomic SQL append, owner-checked queries, idempotent migration (adds thumbnail/channel). |
| M1,M2,M3,M4,M6,M7,M8(dashboard),M9,M10,M11(partial),M12 | see code: `rag_pipeline` budget check, BrowserState client id, per-video semaphore, shared CrossEncoder model, `youtube_meta.py` (oEmbed title/thumb), `gr.Error` toasts, feedback→`monitor.log_feedback`, `config.py` central config, `ddgs` with legacy fallback, `.gitignore` WAL/SHM. |
| UI | `dashboard.py` rebuilt: dark sidebar shell (Library/Chat/Research/Studio/Insights), video cards, source panel, disabled-while-busy buttons, reopen history. `rendering.py`. `tests/test_dashboard.py`. |

New modules: `config.py errors.py library.py multivideo.py rendering.py youtube_meta.py`; new tests: `conftest.py test_agent test_app_ui test_auth_db test_dashboard test_library test_mcp_server test_multivideo test_studio_tools`.

## Not done yet (tomorrow)
1. Run the dashboard for real (`python dashboard.py`) and the public app in the browser; visually check layout/CSS (only built + handler-tested so far; Gradio 6 params like `feedback_options`, `gr.skip`, `BrowserState` work in tests).
2. M5 for `app.py` (loading/disabled states), M8 feedback for `app.py`, M11 (transcript language fallback / proxy in `ingestion.py`).
3. Run free retrieval eval (`python -m evals.run_all --label post_refactor --levels 1 --no-judge ...`) + `evals.regression` against `advanced_final` to confirm single-video retrieval unchanged (not run yet; needs real MiniLM).
4. Hugging Face prep: `python_version` + Spaces README header, CPU-only torch pin, startup warm-up of models, remove unused deps from the Space requirements, `requirements.txt` add `ddgs`.
5. Docs: update README, NEXT_LEVEL, DEPLOY (architecture, env vars incl. `RAG_STUDIO_TIMEOUT_S`, `RAG_MAX_CONCURRENT_PER_VIDEO`, `DASHBOARD_PORT`, `DASHBOARD_OPEN_BROWSER`); README test count is stale.
6. Known limits to document: sessions are in-process (server restart = log in again); BM25/rrf score fields on shared chunk docs can race across concurrent asks (metadata only); future NEXT_LEVEL metrics (multi_video_hit@k, claim_support_rate, ...) are NOT implemented; no live Gemini/YouTube/HF run done.
