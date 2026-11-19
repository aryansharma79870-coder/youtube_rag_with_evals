"""Unit tests for the new Agentic Learning Assistant components:
- database.py
- auth.py
- agent_tools.py
- dashboard.py (Blocks build)
"""
from __future__ import annotations

import pytest
from database import DB
from auth import login, register, get_user, logout
from agent_tools import web_search_tool, arxiv_search_tool, compare_videos_tool
import dashboard


@pytest.fixture
def tmp_db(tmp_path):
    """Provides a fresh SQLite DB in a temporary directory."""
    db_file = tmp_path / "test_assistant.db"
    return DB(db_file)


def test_db_user_creation_and_auth(tmp_db):
    # Registration
    user = tmp_db.create_user("alice@example.com", "alice", "supersecret123")
    assert user["email"] == "alice@example.com"
    assert user["username"] == "alice"

    # Duplicate rejection
    with pytest.raises(ValueError, match="already registered"):
        tmp_db.create_user("alice@example.com", "alice2", "password123")

    # Password verification
    verified = tmp_db.verify_password("alice@example.com", "supersecret123")
    assert verified is not None
    assert verified["id"] == user["id"]

    # Wrong password
    wrong = tmp_db.verify_password("alice@example.com", "wrongpassword")
    assert wrong is None


def test_db_user_library_and_history(tmp_db):
    user = tmp_db.create_user("bob@example.com", "bob", "secret123")
    uid = user["id"]

    # Add video
    tmp_db.add_user_video(uid, "test_vid_1", title="Test Video 1", duration_s=120.0, url="https://youtube.com/watch?v=test_vid_1")
    vids = tmp_db.get_user_videos(uid)
    assert len(vids) == 1
    assert vids[0]["video_id"] == "test_vid_1"
    assert tmp_db.get_user_video_ids(uid) == ["test_vid_1"]

    # Conversations
    conv = tmp_db.create_conversation(uid, ["test_vid_1"], title="Test Chat")
    assert tmp_db.append_message(conv["id"], uid, "user", "Hello video!")
    assert tmp_db.append_message(conv["id"], uid, "assistant", "Hello student!")
    conv_full = tmp_db.get_conversation(conv["id"], uid)
    assert len(conv_full["messages"]) == 2

    # Quizzes
    qid = tmp_db.save_quiz(uid, "test_vid_1", "Intro", "Q1: What is RAG?", score=5, total=5)
    quizzes = tmp_db.get_user_quizzes(uid)
    assert len(quizzes) == 1
    assert quizzes[0]["id"] == qid

    # Study guide cache
    tmp_db.save_study_guide(uid, "test_vid_1", "# Study Guide Content")
    guide = tmp_db.get_study_guide(uid, "test_vid_1")
    assert guide == "# Study Guide Content"

    # Stats
    stats = tmp_db.user_stats(uid)
    assert stats["videos"] == 1
    assert stats["conversations"] == 1
    assert stats["quizzes"] == 1

    # Remove video
    tmp_db.remove_user_video(uid, "test_vid_1")
    assert len(tmp_db.get_user_videos(uid)) == 0


def test_auth_session_lifecycle(tmp_db):
    # Register through auth
    token, err = register("charlie@example.com", "charlie", "password123", "password123", tmp_db)
    assert err == ""
    assert token is not None

    user = get_user(token)
    assert user["username"] == "charlie"

    # Logout
    logout(token)
    assert get_user(token) is None

    # Login
    tok2, err2 = login("charlie@example.com", "password123", tmp_db)
    assert err2 == ""
    assert tok2 is not None

    # Bad login
    bad_tok, bad_err = login("charlie@example.com", "wrong", tmp_db)
    assert bad_tok is None
    assert "Invalid" in bad_err


def test_dashboard_blocks_build(tmp_db):
    """build_dashboard() constructs every page without crashing (on a throw-away database)."""
    from corpus import VideoCorpus
    demo = dashboard.build_dashboard(dashboard.DashboardApp(db=tmp_db, corpus=VideoCorpus()))
    assert demo is not None
