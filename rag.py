"""Interactive CLI (same behaviour as before, now built on rag_pipeline)."""
import os

from rag_pipeline import RagConfig, YouTubeRAG

def main():
    url = input("Enter YouTube URL: ")
    rag = YouTubeRAG(RagConfig(video_url=url))
    print("\nRAG pipeline created successfully!")

    while True:
        question = input("\nAsk your question (blank to quit): ").strip()
        if not question:
            break
        res = rag.ask(question)
        print("\nAnswer:\n" + res.answer)
        print(f"\n({res.latency_s:.1f}s, {res.input_tokens}+{res.output_tokens} tokens, ${res.cost_usd:.5f})")
        if os.getenv("RAG_LOG") == "1":
            from monitor import log_feedback
            fb = input("Helpful? [y/n/enter=skip]: ").strip().lower()
            if fb in ("y", "n"):
                log_feedback(res.interaction_id, 1 if fb == "y" else -1)


if __name__ == "__main__":
    main()
