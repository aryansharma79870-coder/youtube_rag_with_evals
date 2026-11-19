"""H7 (authentication hardening) and H8 (SQLite concurrency / isolation)."""
import threading

import pytest

from auth import AuthManager, GENERIC_LOGIN_ERROR
from database import DB, MAX_PASSWORD_BYTES, PasswordError, check_password_policy


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def manager():
    clock = Clock()
    return AuthManager(idle_ttl_s=60, max_age_s=300, max_failures=3, lockout_s=120, clock=clock), clock


def test_tokens_are_random_and_expire_when_idle(db, manager):
    auth, clock = manager
    t1, _ = auth.register("a@example.com", "a", "correct-horse-1", "correct-horse-1", db)
    t2, _ = auth.login("a@example.com", "correct-horse-1", db)
    assert t1 != t2 and len(t1) >= 32
    assert auth.get_user(t1)["username"] == "a"
    clock.t += 61
    assert auth.get_user(t1) is None                      # idle expiry
    assert auth.get_user(None) is None and auth.get_user("nope") is None


def test_sliding_idle_window_but_absolute_max_age(db, manager):
    auth, clock = manager
    token, _ = auth.register("a@example.com", "a", "correct-horse-1", "correct-horse-1", db)
    for _ in range(5):
        clock.t += 50
        assert auth.get_user(token)                        # activity keeps it alive...
    clock.t += 51                                          # now 301 s after login (> 300 s cap)
    assert auth.get_user(token) is None                    # ...until the absolute cap


def test_logout_invalidates_the_token(db, manager):
    auth, _ = manager
    token, _ = auth.register("a@example.com", "a", "correct-horse-1", "correct-horse-1", db)
    auth.logout(token)
    assert auth.get_user(token) is None


def test_bruteforce_lockout_then_recovery(db, manager):
    auth, clock = manager
    auth.register("a@example.com", "a", "correct-horse-1", "correct-horse-1", db)
    for _ in range(3):
        assert auth.login("a@example.com", "wrong-password", db) == (None, GENERIC_LOGIN_ERROR)
    token, err = auth.login("a@example.com", "correct-horse-1", db)       # right password, still locked
    assert token is None and "Too many failed attempts" in err
    clock.t += 121
    token, err = auth.login("a@example.com", "correct-horse-1", db)
    assert token and err == ""
    assert auth.login("a@example.com", "wrong-password", db)[1] == GENERIC_LOGIN_ERROR   # counter reset


def test_unknown_email_gets_the_same_error_as_a_wrong_password(db, manager):
    auth, _ = manager
    auth.register("a@example.com", "a", "correct-horse-1", "correct-horse-1", db)
    assert auth.login("ghost@example.com", "whatever-123", db) == (None, GENERIC_LOGIN_ERROR)
    assert auth.login("a@example.com", "bad-password-1", db) == (None, GENERIC_LOGIN_ERROR)


def test_password_policy_and_72_byte_limit(db, manager):
    auth, _ = manager
    assert auth.register("a@example.com", "a", "short", "short", db)[0] is None
    assert "at least" in auth.register("a@example.com", "a", "short", "short", db)[1]
    too_long = "x" * (MAX_PASSWORD_BYTES + 1)
    token, err = auth.register("a@example.com", "a", too_long, too_long, db)
    assert token is None and "at most" in err
    multibyte = "é" * 40                                       # 80 bytes, 40 characters
    assert auth.register("b@example.com", "b", multibyte, multibyte, db)[0] is None
    with pytest.raises(PasswordError):
        check_password_policy("1234567")
    # login with an over-long password must be a normal failure, not an exception (bcrypt>=5 raises)
    auth.register("c@example.com", "c", "correct-horse-1", "correct-horse-1", db)
    assert auth.login("c@example.com", "y" * 200, db) == (None, GENERIC_LOGIN_ERROR)


def test_register_validates_inputs(db, manager):
    auth, _ = manager
    assert auth.register("not-an-email", "a", "correct-horse-1", "correct-horse-1", db)[0] is None
    assert auth.register("a@example.com", "a", "correct-horse-1", "different-123", db)[1] == "Passwords do not match"
    assert auth.register("", "", "", "", db)[1] == "All fields are required"
    assert auth.register("a@example.com", "a", "correct-horse-1", "correct-horse-1", db)[0]
    assert "already registered" in auth.register("a@example.com", "a2", "correct-horse-1", "correct-horse-1", db)[1]


def test_purge_expired(db, manager):
    auth, clock = manager
    auth.register("a@example.com", "a", "correct-horse-1", "correct-horse-1", db)
    clock.t += 1000
    assert auth.purge_expired() == 1


# ------------------------------------------------------------------ H8
def test_concurrent_appends_lose_nothing(db, two_users):
    alice, _ = two_users
    cid = db.create_conversation(alice, [], "t")["id"]
    errors = []

    def worker(n):
        try:
            for i in range(25):
                assert db.append_message(cid, alice, "user", f"w{n}-{i}")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    messages = db.get_conversation(cid, alice)["messages"]
    assert len(messages) == 200 and len({m["content"] for m in messages}) == 200


def test_concurrent_reads_and_writes_from_many_threads(db, two_users):
    alice, bob = two_users
    errors = []

    def worker(n):
        try:
            for i in range(20):
                db.add_user_video(alice, f"V{n:02d}{i:08d}", title=f"t{i}")
                db.get_user_videos(alice)
                db.user_stats(bob)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and len(db.get_user_video_ids(alice)) == 120


def test_duplicate_registration_race_is_rejected_by_the_database(db):
    results = []

    def attempt():
        try:
            db.create_user("same@example.com", "x", "password-123")
            results.append("ok")
        except ValueError:
            results.append("dup")

    threads = [threading.Thread(target=attempt) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results.count("ok") == 1 and results.count("dup") == 5


def test_migration_is_idempotent_and_keeps_existing_rows(tmp_path):
    path = tmp_path / "legacy.db"
    first = DB(path)
    uid = first.create_user("a@example.com", "a", "password-123")["id"]
    first.add_user_video(uid, "AAAAAAAAAAA", "t", 1, "u", "thumb", "chan")
    again = DB(path)                                           # re-open: _migrate must not fail
    row = again.get_user_videos(uid)[0]
    assert row["thumbnail_url"] == "thumb" and row["channel"] == "chan"


def test_legacy_database_without_new_columns_is_upgraded(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE users (id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE, username TEXT NOT NULL,
                            pw_hash TEXT NOT NULL, created_at TEXT NOT NULL, last_login TEXT);
        CREATE TABLE user_videos (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, video_id TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '', duration_s REAL NOT NULL DEFAULT 0,
            url TEXT NOT NULL DEFAULT '', added_at TEXT NOT NULL, UNIQUE(user_id, video_id));
        INSERT INTO users VALUES ('u1','a@example.com','a','x','2026-01-01',NULL);
        INSERT INTO user_videos VALUES ('r1','u1','AAAAAAAAAAA','old title',5,'u','2026-01-01');
    """)
    con.commit()
    con.close()
    db = DB(path)
    row = db.get_user_videos("u1")[0]
    assert row["title"] == "old title" and row["thumbnail_url"] == "" and row["channel"] == ""


def test_empty_content_is_refused_not_stored(db, two_users):
    alice, _ = two_users
    for call in (lambda: db.save_study_guide(alice, "V", "  "), lambda: db.save_quiz(alice, "V", "", ""),
                 lambda: db.save_research(alice, "q", "", [], [])):
        with pytest.raises(ValueError):
            call()
