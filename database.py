"""database.py - SQLite persistence for the Learning Assistant.

Concurrency model: one connection guarded by an ``RLock``. Every public method takes the lock for
the whole statement *and* the row fetch, so threads can never interleave a half-finished
transaction or read from a cursor another thread is advancing. Multi-step updates that used to be
read-modify-write (appending a chat message) are now one atomic SQL statement.

Isolation model: every table that holds user content is accessed only through methods that take
``user_id`` and put it in the WHERE clause. A wrong-owner id behaves exactly like a missing id.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import bcrypt

_DEFAULT_DB = Path(__file__).resolve().parent / "learning_assistant.db"
MAX_PASSWORD_BYTES = 72          # bcrypt hard limit (bcrypt>=5 raises beyond it)
MIN_PASSWORD_CHARS = 8


class PasswordError(ValueError):
    """The password cannot be used (too short / too long)."""


def check_password_policy(password: str) -> None:
    if len(password) < MIN_PASSWORD_CHARS:
        raise PasswordError(f"Password must be at least {MIN_PASSWORD_CHARS} characters.")
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise PasswordError(f"Password must be at most {MAX_PASSWORD_BYTES} bytes.")


def _connect(path: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path), check_same_thread=False, timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA busy_timeout=15000")
    return con


class DB:
    """Thread-safe SQLite wrapper."""

    def __init__(self, path: str | Path = _DEFAULT_DB) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = _connect(self.path)
        self._create_tables()

    # ------------------------------------------------------------------ schema
    def _create_tables(self) -> None:
        with self._lock:
            self._con.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE, username TEXT NOT NULL,
                pw_hash TEXT NOT NULL, created_at TEXT NOT NULL, last_login TEXT
            );
            CREATE TABLE IF NOT EXISTS user_videos (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                video_id TEXT NOT NULL, title TEXT NOT NULL DEFAULT '',
                duration_s REAL NOT NULL DEFAULT 0, url TEXT NOT NULL DEFAULT '',
                added_at TEXT NOT NULL, UNIQUE(user_id, video_id)
            );
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL DEFAULT 'Conversation', video_ids TEXT NOT NULL DEFAULT '[]',
                messages TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS research_history (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                question TEXT NOT NULL, answer TEXT NOT NULL, sources TEXT NOT NULL DEFAULT '[]',
                tool_calls TEXT NOT NULL DEFAULT '[]', latency_s REAL NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS quiz_history (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                video_id TEXT NOT NULL, topic TEXT NOT NULL DEFAULT '',
                questions TEXT NOT NULL DEFAULT '[]', score INTEGER NOT NULL DEFAULT 0,
                total INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS study_guide_cache (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                video_id TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL,
                UNIQUE(user_id, video_id)
            );
            CREATE INDEX IF NOT EXISTS idx_user_videos_video ON user_videos(video_id);
            CREATE TABLE IF NOT EXISTS learning_artifacts (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                video_id TEXT NOT NULL, kind TEXT NOT NULL, content TEXT NOT NULL,
                meta TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL
            );
            """)
            self._migrate()
            self._con.commit()

    def _migrate(self) -> None:
        cols = {r["name"] for r in self._con.execute("PRAGMA table_info(user_videos)")}
        for col, ddl in (("thumbnail_url", "TEXT NOT NULL DEFAULT ''"),
                         ("channel", "TEXT NOT NULL DEFAULT ''")):
            if col not in cols:
                self._con.execute(f"ALTER TABLE user_videos ADD COLUMN {col} {ddl}")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _uid() -> str:
        return uuid.uuid4().hex

    def _fetch(self, sql: str, params=(), one: bool = False):
        with self._lock:
            cur = self._con.execute(sql, params)
            return cur.fetchone() if one else cur.fetchall()

    def _run(self, sql: str, params=()) -> int:
        """Execute + commit atomically; returns the affected row count."""
        with self._lock:
            try:
                cur = self._con.execute(sql, params)
                self._con.commit()
                return cur.rowcount
            except Exception:
                self._con.rollback()
                raise

    # ------------------------------------------------------------------ users
    def create_user(self, email: str, username: str, password: str) -> dict:
        email, username = email.strip().lower(), username.strip()
        if not email or not username or not password:
            raise ValueError("email, username, and password are required")
        check_password_policy(password)
        pw_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
        uid, now = self._uid(), self._now()
        try:
            self._run("INSERT INTO users(id,email,username,pw_hash,created_at) VALUES(?,?,?,?,?)",
                      (uid, email, username, pw_hash, now))
        except sqlite3.IntegrityError as exc:     # UNIQUE(email): race-free duplicate detection
            raise ValueError(f"Email '{email}' is already registered") from exc
        return {"id": uid, "email": email, "username": username, "created_at": now}

    def get_user_by_email(self, email: str) -> Optional[dict]:
        row = self._fetch("SELECT * FROM users WHERE email=?", (email.strip().lower(),), one=True)
        return dict(row) if row else None

    def get_user_by_id(self, user_id: str) -> Optional[dict]:
        row = self._fetch("SELECT * FROM users WHERE id=?", (user_id,), one=True)
        return dict(row) if row else None

    def verify_password(self, email: str, password: str) -> Optional[dict]:
        """User dict on success, None on any failure (including over-long passwords)."""
        user = self.get_user_by_email(email)
        if not user or len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
            return None
        try:
            ok = bcrypt.checkpw(password.encode(), user["pw_hash"].encode())
        except ValueError:
            return None
        if ok:
            self._run("UPDATE users SET last_login=? WHERE id=?", (self._now(), user["id"]))
            return user
        return None

    # ------------------------------------------------------------------ user videos
    def add_user_video(self, user_id: str, video_id: str, title: str = "", duration_s: float = 0,
                       url: str = "", thumbnail_url: str = "", channel: str = "") -> dict:
        self._run(
            """INSERT INTO user_videos(id,user_id,video_id,title,duration_s,url,added_at,thumbnail_url,channel)
               VALUES(?,?,?,?,?,?,?,?,?)
               ON CONFLICT(user_id,video_id) DO UPDATE SET title=excluded.title,
                   duration_s=excluded.duration_s, url=excluded.url,
                   thumbnail_url=excluded.thumbnail_url, channel=excluded.channel""",
            (self._uid(), user_id, video_id, title, duration_s, url, self._now(), thumbnail_url, channel))
        return {"video_id": video_id, "title": title, "duration_s": duration_s, "url": url,
                "thumbnail_url": thumbnail_url, "channel": channel}

    def remove_user_video(self, user_id: str, video_id: str) -> bool:
        """Remove only *this user's* library entry. Returns False if they did not own it."""
        return self._run("DELETE FROM user_videos WHERE user_id=? AND video_id=?",
                         (user_id, video_id)) > 0

    def get_user_videos(self, user_id: str) -> list[dict]:
        return [dict(r) for r in self._fetch(
            "SELECT * FROM user_videos WHERE user_id=? ORDER BY added_at DESC", (user_id,))]

    def get_user_video_ids(self, user_id: str) -> list[str]:
        return [r["video_id"] for r in self._fetch(
            "SELECT video_id FROM user_videos WHERE user_id=?", (user_id,))]

    def user_owns_video(self, user_id: str, video_id: str) -> bool:
        return self._fetch("SELECT 1 FROM user_videos WHERE user_id=? AND video_id=?",
                           (user_id, video_id), one=True) is not None

    def count_video_owners(self, video_id: str) -> int:
        return self._fetch("SELECT COUNT(*) AS n FROM user_videos WHERE video_id=?",
                           (video_id,), one=True)["n"]

    # ------------------------------------------------------------------ conversations
    def create_conversation(self, user_id: str, video_ids: list[str],
                            title: str = "New conversation") -> dict:
        cid, now = self._uid(), self._now()
        self._run("INSERT INTO conversations(id,user_id,title,video_ids,messages,created_at,updated_at) "
                  "VALUES(?,?,?,?,?,?,?)", (cid, user_id, title, json.dumps(video_ids), "[]", now, now))
        return {"id": cid, "title": title, "video_ids": video_ids, "messages": [], "created_at": now}

    def append_message(self, conv_id: str, user_id: str, role: str, content: str,
                       sources: list | None = None) -> bool:
        """Atomic append (one statement, no read-modify-write). False if not the owner's."""
        msg = {"role": role, "content": content, "ts": self._now()}
        if sources:
            msg["sources"] = sources
        now = self._now()
        return self._run(
            "UPDATE conversations SET messages=json_insert(messages,'$[#]',json(?)), updated_at=? "
            "WHERE id=? AND user_id=?", (json.dumps(msg, ensure_ascii=False), now, conv_id, user_id)) > 0

    def get_conversation(self, conv_id: str, user_id: str) -> Optional[dict]:
        row = self._fetch("SELECT * FROM conversations WHERE id=? AND user_id=?",
                          (conv_id, user_id), one=True)
        if not row:
            return None
        d = dict(row)
        d["messages"] = json.loads(d["messages"])
        d["video_ids"] = json.loads(d["video_ids"])
        return d

    def get_user_conversations(self, user_id: str, limit: int = 20) -> list[dict]:
        out = []
        for r in self._fetch("SELECT id,title,video_ids,created_at,updated_at FROM conversations "
                             "WHERE user_id=? ORDER BY updated_at DESC LIMIT ?", (user_id, limit)):
            d = dict(r)
            d["video_ids"] = json.loads(d["video_ids"])
            out.append(d)
        return out

    def delete_conversation(self, conv_id: str, user_id: str) -> bool:
        return self._run("DELETE FROM conversations WHERE id=? AND user_id=?", (conv_id, user_id)) > 0

    # ------------------------------------------------------------------ research
    def save_research(self, user_id: str, question: str, answer: str, sources: list,
                      tool_calls: list, latency_s: float = 0, cost_usd: float = 0) -> str:
        if not (answer or "").strip():
            raise ValueError("refusing to save an empty research answer")
        rid = self._uid()
        self._run("INSERT INTO research_history(id,user_id,question,answer,sources,tool_calls,latency_s,"
                  "cost_usd,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                  (rid, user_id, question, answer, json.dumps(sources), json.dumps(tool_calls),
                   latency_s, cost_usd, self._now()))
        return rid

    @staticmethod
    def _research_row(r) -> dict:
        d = dict(r)
        d["sources"] = json.loads(d["sources"])
        d["tool_calls"] = json.loads(d["tool_calls"])
        return d

    def get_user_research(self, user_id: str, limit: int = 10) -> list[dict]:
        return [self._research_row(r) for r in self._fetch(
            "SELECT * FROM research_history WHERE user_id=? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit))]

    def get_research(self, research_id: str, user_id: str) -> Optional[dict]:
        row = self._fetch("SELECT * FROM research_history WHERE id=? AND user_id=?",
                          (research_id, user_id), one=True)
        return self._research_row(row) if row else None

    # ------------------------------------------------------------------ quizzes
    def save_quiz(self, user_id: str, video_id: str, topic: str, questions_text: str,
                  score: int = 0, total: int = 0) -> str:
        if not (questions_text or "").strip():
            raise ValueError("refusing to save an empty quiz")
        qid = self._uid()
        self._run("INSERT INTO quiz_history(id,user_id,video_id,topic,questions,score,total,created_at) "
                  "VALUES(?,?,?,?,?,?,?,?)",
                  (qid, user_id, video_id, topic, questions_text, score, total, self._now()))
        return qid

    def get_user_quizzes(self, user_id: str, limit: int = 10) -> list[dict]:
        return [dict(r) for r in self._fetch(
            "SELECT * FROM quiz_history WHERE user_id=? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit))]

    def get_quiz(self, quiz_id: str, user_id: str) -> Optional[dict]:
        row = self._fetch("SELECT * FROM quiz_history WHERE id=? AND user_id=?",
                          (quiz_id, user_id), one=True)
        return dict(row) if row else None

    # ------------------------------------------------------------------ study guides
    def get_study_guide(self, user_id: str, video_id: str) -> Optional[str]:
        row = self._fetch("SELECT content FROM study_guide_cache WHERE user_id=? AND video_id=?",
                          (user_id, video_id), one=True)
        return row["content"] if row else None

    def save_study_guide(self, user_id: str, video_id: str, content: str) -> None:
        if not (content or "").strip():
            raise ValueError("refusing to cache an empty study guide")
        self._run("""INSERT INTO study_guide_cache(id,user_id,video_id,content,created_at)
                     VALUES(?,?,?,?,?) ON CONFLICT(user_id,video_id)
                     DO UPDATE SET content=excluded.content, created_at=excluded.created_at""",
                  (self._uid(), user_id, video_id, content, self._now()))

    def delete_study_guide(self, user_id: str, video_id: str) -> bool:
        return self._run("DELETE FROM study_guide_cache WHERE user_id=? AND video_id=?",
                         (user_id, video_id)) > 0

    def get_user_study_guides(self, user_id: str, limit: int = 20) -> list[dict]:
        return [dict(r) for r in self._fetch(
            "SELECT video_id, content, created_at FROM study_guide_cache WHERE user_id=? "
            "ORDER BY created_at DESC LIMIT ?", (user_id, limit))]

    # ------------------------------------------------------------------ learning artifacts
    ARTIFACT_KINDS = ("notes", "lesson_plan", "flashcards")

    def save_artifact(self, user_id: str, video_id: str, kind: str, content: str,
                      meta: dict | None = None) -> str:
        if kind not in self.ARTIFACT_KINDS:
            raise ValueError(f"unknown artifact kind {kind!r}")
        if not (content or "").strip():
            raise ValueError("refusing to save an empty artifact")
        aid = self._uid()
        self._run("INSERT INTO learning_artifacts(id,user_id,video_id,kind,content,meta,created_at) "
                  "VALUES(?,?,?,?,?,?,?)",
                  (aid, user_id, video_id, kind, content, json.dumps(meta or {}), self._now()))
        return aid

    def get_artifact(self, artifact_id: str, user_id: str) -> Optional[dict]:
        row = self._fetch("SELECT * FROM learning_artifacts WHERE id=? AND user_id=?",
                          (artifact_id, user_id), one=True)
        if not row:
            return None
        d = dict(row)
        d["meta"] = json.loads(d["meta"])
        return d

    def list_artifacts(self, user_id: str, kind: str | None = None, limit: int = 30) -> list[dict]:
        sql = "SELECT id, video_id, kind, created_at FROM learning_artifacts WHERE user_id=?"
        params: list = [user_id]
        if kind:
            sql += " AND kind=?"
            params.append(kind)
        rows = self._fetch(sql + " ORDER BY created_at DESC LIMIT ?", (*params, limit))
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ analytics
    def user_stats(self, user_id: str) -> dict:
        def count(table: str) -> int:
            return self._fetch(f"SELECT COUNT(*) AS n FROM {table} WHERE user_id=?",
                               (user_id,), one=True)["n"]
        return {"videos": count("user_videos"), "conversations": count("conversations"),
                "research": count("research_history"), "quizzes": count("quiz_history"),
                "study_guides": count("study_guide_cache"), "artifacts": count("learning_artifacts")}
