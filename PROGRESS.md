# Progress (updated 2026-11-22)

`python -m pytest -q tests` -> **234 passed** (baseline before the repair work: 79).
Free retrieval eval re-run matches the published `advanced_final` numbers exactly.

## Done (committed, tested)
- Repairs: C1-C5, H1-H8, most medium items; shared multi-video RAG core; rebuilt dashboard.
- Browser-verified: both apps; chat, library, restart persistence, moment search, study guide,
  quiz (+save), compare, deep research (now library-first), history, error toasts.
- Public app: busy Load/Send buttons, thumbs feedback wired to the Level-4 log.
- Transcripts: English-first, then any manual/auto track (translated when possible), optional
  proxy, clear categorised errors.
- **Escalating answers** (`escalation.py`): selected video(s) -> library -> related YouTube videos
  (optional `YOUTUBE_API_KEY`) -> web -> honest not found; tier-labelled sources; dashboard switch.
- **Learning tools** (`learning.py`): whole-video notes, lesson plans, Anki flashcards with
  validated timestamps, saved per user, downloadable.
- **Evals**: `evals/metrics_escalation.py`, `evals/run_escalation.py`, 24-question multi-video
  draft dataset; first free run: multi_video_hit@6 0.889, evidence_recall@6 0.843.
- HF prep: `deploy/requirements-space.txt` (CPU torch), `deploy/space_README.md`, model warm-up.
- Docs: README section 4, DEPLOY, NEXT_LEVEL status, RESULTS section 7.

- **Claim-level faithfulness badge** (`verification.py`): dashboard chat (browser-verified: "2/2 claims supported") + optional in the public app;
  verifier evaluated (RESULTS section 9): accuracy 0.938, false alarms 0.000.

## Waiting on you
1. Review `evals/datasets/multivideo_candidates.jsonl` (set `"reviewed": true` per checked row;
   confirm the 3 web answers: 2020, "Attention Is All You Need", 2023).
2. (Done) Answer-level escalation eval: tier accuracy 0.875 on the draft set (RESULTS section 8).
3. Optional: create a free `YOUTUBE_API_KEY` to enable the related-videos tier.

## Next candidates
- Comparison-question retrieval (per-video candidates) - the measured weak spot.
- Claim-level verification; native Gemini function calling; MCP client export (Notion/Obsidian).
- Playlist import (needs the YouTube key).
- Browser-check the new Notes / Lesson plan / Flashcards tabs (tested offline only so far).

## UI redesign (2026-11-21, browser-verified 2026-11-22)
- Dashboard restyled as a classic, light study tool: paper background, ink text, deep-teal accent,
  serif headings; top menu Library / Ask / Study / Explore / Research / Progress.
- Every page opens with a guide: what it does, 3 numbered steps, and a tip; every Study/Explore
  tool has a one-line explanation. Progress uses stat cards.
- Browser-checked: sign-in and all six pages at desktop (1280 px) and phone (375 px) width.
  Phone fixes: header and Sign out fit, menu wraps onto two lines, Study's extra tools move into
  a "..." menu instead of widening the page; empty output boxes are hidden.
