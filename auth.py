"""auth.py — Lightweight session management for the YouTube Learning Assistant.

Sessions are stored in-process (dict keyed by UUID token).  For a single-server
deployment this is perfectly fine; swap to Redis/DB-backed tokens for multi-process.

Usage::

    from auth import login, register, get_user, logout

    token, err = login("alice@ex.com", "s3cr3t", db)
    if token:
        user = get_user(token)   # {"user_id": ..., "username": ..., "email": ...}
"""
from __future__ import annotations

import uuid
from typing import Optional

# In-memory session store: token -> user dict
_sessions: dict[str, dict] = {}


def login(email: str, password: str, db) -> tuple[Optional[str], str]:
    """Authenticate and create a session.

    Returns
    -------
    (token, "")        on success
    (None, error_msg)  on failure
    """
    email = (email or "").strip().lower()
    password = password or ""
    if not email or not password:
        return None, "Email and password are required"
    user = db.verify_password(email, password)
    if not user:
        return None, "Invalid email or password"
    token = uuid.uuid4().hex
    _sessions[token] = {
        "user_id": user["id"],
        "username": user["username"],
        "email": user["email"],
    }
    return token, ""


def register(
    email: str,
    username: str,
    password: str,
    confirm: str,
    db,
) -> tuple[Optional[str], str]:
    """Create account and open a session.

    Returns
    -------
    (token, "")        on success
    (None, error_msg)  on failure
    """
    email = (email or "").strip().lower()
    username = (username or "").strip()
    password = password or ""
    confirm = confirm or ""

    if not email or not username or not password:
        return None, "All fields are required"
    if password != confirm:
        return None, "Passwords do not match"
    if len(password) < 6:
        return None, "Password must be at least 6 characters"

    try:
        user = db.create_user(email, username, password)
    except ValueError as exc:
        return None, str(exc)

    token = uuid.uuid4().hex
    _sessions[token] = {
        "user_id": user["id"],
        "username": username,
        "email": email,
    }
    return token, ""


def get_user(token: str) -> Optional[dict]:
    """Return the user dict for *token*, or None if the session is invalid."""
    return _sessions.get(token) if token else None


def logout(token: str) -> None:
    """Invalidate the session token."""
    _sessions.pop(token, None)
