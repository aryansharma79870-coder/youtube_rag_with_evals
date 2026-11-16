"""database.py — SQLite persistence layer for the YouTube Learning Assistant.

Schema
------
  users              — registered accounts (email, hashed password)
  user_videos        — which videos each user has added to the corpus
  conversations      — chat history per user
  research_history   — saved agentic research results
  quiz_history       — quiz sessions with scores
  study_guide_cache  — cached study guides (avoid regenerating)

Usage::

    from database import DB
    db = DB()                       # or DB("custom_path.db")
    db.create_user("alice@ex.com", "alice", "s3cr3t")
    user = db.get_user_by_email("alice@ex.com")
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import bcrypt

# Default DB path: same folder as this file
_DEFAULT_DB = Path(__file__).resolve().parent / "learning_assistant.db"


# ---------------------------------------------------------------------------
# Low-level connection helper
# ---------------------------------------------------------------------------

def _connect(path: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path), check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    return con


# ---------------------------------------------------------------------------
# DB class
# ---------------------------------------------------------------------------

class DB:
    """Thread-safe SQLite wrapper (WAL mode + single connection w/ mutex)."""

    def __init__(self, path: str | Path = _DEFAULT_DB) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._con = _connect(self.path)
        self._create_tables()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _create_tables(self) -> None:
        self._con.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id          TEXT PRIMARY KEY,
            email       TEXT NOT NULL UNIQUE,
            username    TEXT NOT NULL,
            pw_hash     TEXT NOT NULL,
            created_at  TEXT NOT NULL,
            last_login  TEXT
        );

        CREATE TABLE IF NOT EXISTS user_videos (
            id          TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            video_id    TEXT NOT NULL,
            title       TEXT NOT NULL DEFAULT '',
            duration_s  REAL NOT NULL DEFAULT 0,
            url         TEXT NOT NULL DEFAULT '',
            added_at    TEXT NOT NULL,
            UNIQUE(user_id, video_id)
        );

        CREATE TABLE IF NOT EXISTS conversations (
            id          TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            title       TEXT NOT NULL DEFAULT 'Conversation',
            video_ids   TEXT NOT NULL DEFAULT '[]',
            messages    TEXT NOT NULL DEFAULT '[]',
            created_at  TEXT NOT NULL,
            updated_at  TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS research_history (
            id          TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            question    TEXT NOT NULL,
            answer      TEXT NOT NULL,
            sources     TEXT NOT NULL DEFAULT '[]',
            tool_calls  TEXT NOT NULL DEFAULT '[]',
            latency_s   REAL NOT NULL DEFAULT 0,
            cost_usd    REAL NOT NULL DEFAULT 0,
            created_at  TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS quiz_history (
            id          TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            video_id    TEXT NOT NULL,
            topic       TEXT NOT NULL DEFAULT '',
            questions   TEXT NOT NULL DEFAULT '[]',
            score       INTEGER NOT NULL DEFAULT 0,
            total       INTEGER NOT NULL DEFAULT 0,
            created_at  TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS study_guide_cache (
            id          TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            video_id    TEXT NOT NULL,
            content     TEXT NOT NULL,
            created_at  TEXT NOT NULL,
            UNIQUE(user_id, video_id)
        );
        """)
        self._con.commit()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _uid() -> str:
        return uuid.uuid4().hex

    def _q(self, sql: str, params=()) -> sqlite3.Cursor:
        return self._con.execute(sql, params)

    def _run(self, sql: str, params=()) -> sqlite3.Cursor:
        cur = self._con.execute(sql, params)
        self._con.commit()
        return cur

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------

    def create_user(self, email: str, username: str, password: str) -> dict:
        """Register a new user. Raises ValueError if email already taken."""
        email = email.strip().lower()
        username = username.strip()
        if not email or not username or not password:
            raise ValueError("email, username, and password are required")
        if self.get_user_by_email(email):
            raise ValueError(f"Email '{email}' is already registered")
        pw_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
        uid = self._uid()
        now = self._now()
        self._run(
            "INSERT INTO users(id,email,username,pw_hash,created_at) VALUES(?,?,?,?,?)",
            (uid, email, username, pw_hash, now),
        )
        return {"id": uid, "email": email, "username": username, "created_at": now}

    def get_user_by_email(self, email: str) -> Optional[dict]:
        email = email.strip().lower()
        row = self._q("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        return dict(row) if row else None

    def get_user_by_id(self, user_id: str) -> Optional[dict]:
        row = self._q("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        return dict(row) if row else None

    def verify_password(self, email: str, password: str) -> Optional[dict]:
        """Return the user dict on success, None on failure."""
        user = self.get_user_by_email(email)
        if not user:
            return None
        if bcrypt.checkpw(password.encode(), user["pw_hash"].encode()):
            self._run("UPDATE users SET last_login=? WHERE id=?", (self._now(), user["id"]))
            return user
        return None

    # ------------------------------------------------------------------
    # User videos
    # ------------------------------------------------------------------

    def add_user_video(self, user_id: str, video_id: str,
                       title: str = "", duration_s: float = 0, url: str = "") -> dict:
        """Add a video to the user's library (idempotent — updates on conflict)."""
        vid_pk = self._uid()
        now = self._now()
        self._run(
            """INSERT INTO user_videos(id,user_id,video_id,title,duration_s,url,added_at)
               VALUES(?,?,?,?,?,?,?)
               ON CONFLICT(user_id,video_id) DO UPDATE SET
                   title=excluded.title,
                   duration_s=excluded.duration_s,
                   url=excluded.url""",
            (vid_pk, user_id, video_id, title, duration_s, url, now),
        )
        return {"video_id": video_id, "title": title, "duration_s": duration_s, "url": url}

    def remove_user_video(self, user_id: str, video_id: str) -> None:
        self._run("DELETE FROM user_videos WHERE user_id=? AND video_id=?", (user_id, video_id))

    def get_user_videos(self, user_id: str) -> list[dict]:
        rows = self._q(
            "SELECT * FROM user_videos WHERE user_id=? ORDER BY added_at DESC", (user_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_user_video_ids(self, user_id: str) -> list[str]:
        rows = self._q(
            "SELECT video_id FROM user_videos WHERE user_id=?", (user_id,)
        ).fetchall()
        return [r["video_id"] for r in rows]

    # ------------------------------------------------------------------
    # Conversations
    # ------------------------------------------------------------------

    def create_conversation(self, user_id: str, video_ids: list[str],
                            title: str = "New conversation") -> dict:
        cid = self._uid()
        now = self._now()
        self._run(
            "INSERT INTO conversations(id,user_id,title,video_ids,messages,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
            (cid, user_id, title, json.dumps(video_ids), "[]", now, now),
        )
        return {"id": cid, "title": title, "video_ids": video_ids, "messages": [], "created_at": now}

    def append_message(self, conv_id: str, role: str, content: str) -> None:
        row = self._q("SELECT messages FROM conversations WHERE id=?", (conv_id,)).fetchone()
        if not row:
            return
        msgs = json.loads(row["messages"])
        msgs.append({"role": role, "content": content, "ts": self._now()})
        self._run(
            "UPDATE conversations SET messages=?, updated_at=? WHERE id=?",
            (json.dumps(msgs), self._now(), conv_id),
        )

    def get_conversation(self, conv_id: str) -> Optional[dict]:
        row = self._q("SELECT * FROM conversations WHERE id=?", (conv_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["messages"] = json.loads(d["messages"])
        d["video_ids"] = json.loads(d["video_ids"])
        return d

    def get_user_conversations(self, user_id: str, limit: int = 20) -> list[dict]:
        rows = self._q(
            "SELECT id,title,video_ids,created_at,updated_at FROM conversations "
            "WHERE user_id=? ORDER BY updated_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["video_ids"] = json.loads(d["video_ids"])
            result.append(d)
        return result

    def delete_conversation(self, conv_id: str) -> None:
        self._run("DELETE FROM conversations WHERE id=?", (conv_id,))

    # ------------------------------------------------------------------
    # Research history
    # ------------------------------------------------------------------

    def save_research(self, user_id: str, question: str, answer: str,
                      sources: list, tool_calls: list,
                      latency_s: float = 0, cost_usd: float = 0) -> str:
        rid = self._uid()
        self._run(
            "INSERT INTO research_history(id,user_id,question,answer,sources,tool_calls,latency_s,cost_usd,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (rid, user_id, question, answer,
             json.dumps(sources), json.dumps(tool_calls),
             latency_s, cost_usd, self._now()),
        )
        return rid

    def get_user_research(self, user_id: str, limit: int = 10) -> list[dict]:
        rows = self._q(
            "SELECT * FROM research_history WHERE user_id=? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["sources"] = json.loads(d["sources"])
            d["tool_calls"] = json.loads(d["tool_calls"])
            result.append(d)
        return result

    # ------------------------------------------------------------------
    # Quiz history
    # ------------------------------------------------------------------

    def save_quiz(self, user_id: str, video_id: str, topic: str,
                  questions_text: str, score: int = 0, total: int = 0) -> str:
        qid = self._uid()
        self._run(
            "INSERT INTO quiz_history(id,user_id,video_id,topic,questions,score,total,created_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (qid, user_id, video_id, topic, questions_text, score, total, self._now()),
        )
        return qid

    def get_user_quizzes(self, user_id: str, limit: int = 10) -> list[dict]:
        rows = self._q(
            "SELECT * FROM quiz_history WHERE user_id=? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Study guide cache
    # ------------------------------------------------------------------

    def get_study_guide(self, user_id: str, video_id: str) -> Optional[str]:
        row = self._q(
            "SELECT content FROM study_guide_cache WHERE user_id=? AND video_id=?",
            (user_id, video_id),
        ).fetchone()
        return row["content"] if row else None

    def save_study_guide(self, user_id: str, video_id: str, content: str) -> None:
        uid = self._uid()
        self._run(
            """INSERT INTO study_guide_cache(id,user_id,video_id,content,created_at)
               VALUES(?,?,?,?,?)
               ON CONFLICT(user_id,video_id) DO UPDATE SET content=excluded.content""",
            (uid, user_id, video_id, content, self._now()),
        )

    # ------------------------------------------------------------------
    # Analytics helpers
    # ------------------------------------------------------------------

    def user_stats(self, user_id: str) -> dict:
        """Return a simple stats dict for the user's dashboard."""
        videos = len(self.get_user_video_ids(user_id))
        convs  = self._q("SELECT COUNT(*) FROM conversations WHERE user_id=?",   (user_id,)).fetchone()[0]
        res    = self._q("SELECT COUNT(*) FROM research_history WHERE user_id=?", (user_id,)).fetchone()[0]
        quizzes= self._q("SELECT COUNT(*) FROM quiz_history WHERE user_id=?",     (user_id,)).fetchone()[0]
        return {"videos": videos, "conversations": convs, "research": res, "quizzes": quizzes}
