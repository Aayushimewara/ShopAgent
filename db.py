"""
Database helpers: one place for the DB path, connections and schema migrations.

The DB path can be overridden with the SHOPPING_DB_PATH env var. The evals use
this to run against a throw-away copy of store.db so checkout() never pollutes
the real orders table.
"""

import os
import sqlite3
from contextlib import contextmanager

DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "store.db")
DEFAULT_USER_ID = "demo_user"

_migrated: set[str] = set()


def get_db_path() -> str:
    return os.environ.get("SHOPPING_DB_PATH", DEFAULT_DB_PATH)


def _migrate(conn: sqlite3.Connection) -> None:
    """Idempotent, additive migrations. Safe to run on every start."""
    # 1) Orders become per-user. Existing rows are assigned to DEFAULT_USER_ID.
    cols = [r[1] for r in conn.execute("PRAGMA table_info(orders)")]
    if cols and "user_id" not in cols:
        conn.execute(
            f"ALTER TABLE orders ADD COLUMN user_id TEXT NOT NULL DEFAULT '{DEFAULT_USER_ID}'"
        )

    # 2) Persistent user preferences (one row per user + preference key).
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_preferences (
            user_id    TEXT NOT NULL,
            pref_key   TEXT NOT NULL,
            pref_value TEXT NOT NULL,           -- JSON-encoded value
            updated_at TEXT NOT NULL DEFAULT (datetime('now')),
            PRIMARY KEY (user_id, pref_key)
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_orders_user ON orders(user_id)")


@contextmanager
def connect():
    """Yield a connection (rows behave like dicts); commits on success, always closes."""
    path = get_db_path()
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        if path not in _migrated:
            _migrate(conn)
            conn.commit()
            _migrated.add(path)
        yield conn
        conn.commit()
    finally:
        conn.close()
