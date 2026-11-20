---
title: Chat with a YouTube video
emoji: 🎥
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
---

Paste a public YouTube link, ask questions, and click the cited moments.

Answers come only from the video's transcript; every `[n]` citation links to the exact timestamp.
Retrieval is hybrid (dense + BM25), cross-encoder reranked, and evaluated: see the project README.
