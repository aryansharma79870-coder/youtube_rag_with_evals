"""auth.py - session management for the Learning Assistant.

* tokens are random (``secrets``), kept in process memory only, and expire (idle + absolute);
* repeated failed logins for one email are throttled (lockout), without revealing whether the
  email exists;
* password rules live in ``database.check_password_policy`` (min length, bcrypt's 72-byte limit);
* every function is thread-safe.

For multi-process deployments swap ``AuthManager`` for a DB/Redis-backed store; the interface is
small on purpose.
"""
from __future__ import annotations

import secrets
import threading
import time
from typing import Callable, Optional

from database import PasswordError, check_password_policy

GENERIC_LOGIN_ERROR = "Invalid email or password"


class AuthManager:
    def __init__(self, idle_ttl_s: float = 8 * 3600, max_age_s: float = 24 * 3600,
                 max_failures: int = 5, lockout_s: float = 300.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.idle_ttl_s, self.max_age_s = idle_ttl_s, max_age_s
        self.max_failures, self.lockout_s = max_failures, lockout_s
        self._clock = clock
        self._lock = threading.RLock()
        self._sessions: dict[str, dict] = {}
        self._failures: dict[str, list[float]] = {}     # email -> failure timestamps

    # ---------------------------------------------------------------- throttle
    def _locked_for(self, email: str) -> float:
        now = self._clock()
        recent = [t for t in self._failures.get(email, []) if now - t < self.lockout_s]
        self._failures[email] = recent
        if len(recent) >= self.max_failures:
            return self.lockout_s - (now - recent[0])
        return 0.0

    # ---------------------------------------------------------------- sessions
    def _open(self, user: dict) -> str:
        token = secrets.token_urlsafe(32)
        now = self._clock()
        self._sessions[token] = {"user_id": user["id"], "username": user["username"],
                                 "email": user["email"], "created": now, "last_seen": now}
        return token

    def login(self, email: str, password: str, db) -> tuple[Optional[str], str]:
        email = (email or "").strip().lower()
        password = password or ""
        if not email or not password:
            return None, "Email and password are required"
        with self._lock:
            wait = self._locked_for(email)
            if wait > 0:
                return None, f"Too many failed attempts. Try again in {int(wait // 60) + 1} min."
        user = db.verify_password(email, password)
        with self._lock:
            if not user:
                self._failures.setdefault(email, []).append(self._clock())
                return None, GENERIC_LOGIN_ERROR
            self._failures.pop(email, None)
            return self._open(user), ""

    def register(self, email: str, username: str, password: str, confirm: str,
                 db) -> tuple[Optional[str], str]:
        email, username = (email or "").strip().lower(), (username or "").strip()
        password, confirm = password or "", confirm or ""
        if not email or not username or not password:
            return None, "All fields are required"
        if "@" not in email or "." not in email.split("@")[-1]:
            return None, "Enter a valid email address"
        if password != confirm:
            return None, "Passwords do not match"
        try:
            check_password_policy(password)
            user = db.create_user(email, username, password)
        except (PasswordError, ValueError) as exc:
            return None, str(exc)
        with self._lock:
            return self._open(user), ""

    def get_user(self, token: str | None) -> Optional[dict]:
        if not token:
            return None
        with self._lock:
            s = self._sessions.get(token)
            if s is None:
                return None
            now = self._clock()
            if now - s["last_seen"] > self.idle_ttl_s or now - s["created"] > self.max_age_s:
                del self._sessions[token]
                return None
            s["last_seen"] = now
            return {"user_id": s["user_id"], "username": s["username"], "email": s["email"]}

    def logout(self, token: str | None) -> None:
        with self._lock:
            self._sessions.pop(token or "", None)

    def purge_expired(self) -> int:
        with self._lock:
            now = self._clock()
            dead = [t for t, s in self._sessions.items()
                    if now - s["last_seen"] > self.idle_ttl_s or now - s["created"] > self.max_age_s]
            for t in dead:
                del self._sessions[t]
            return len(dead)


_default = AuthManager()


def login(email, password, db):
    return _default.login(email, password, db)


def register(email, username, password, confirm, db):
    return _default.register(email, username, password, confirm, db)


def get_user(token):
    return _default.get_user(token)


def logout(token):
    _default.logout(token)
