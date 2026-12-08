"""
Per-user memory: saved preferences and order history.

Pure Python + SQLite so it can be unit-tested without an LLM. The agent reaches
these functions through tools (see shopping_agent.py).
"""

import json
from typing import Any

from db import connect

# Preferences the agent is allowed to store, and how each value is validated.
PREFERENCE_KEYS = ("organic_only", "max_price", "min_rating")


def _coerce(key: str, value: Any) -> Any:
    if key not in PREFERENCE_KEYS:
        raise ValueError(f"Unknown preference '{key}'. Allowed: {', '.join(PREFERENCE_KEYS)}")

    if key == "organic_only":
        if isinstance(value, bool):
            return value
        s = str(value).strip().lower()
        if s in {"true", "yes", "1", "y", "always"}:
            return True
        if s in {"false", "no", "0", "n", "never"}:
            return False
        raise ValueError("organic_only must be true or false")

    try:
        num = float(str(value).replace("$", "").strip())
    except ValueError:
        raise ValueError(f"{key} must be a number") from None
    if key == "max_price" and num <= 0:
        raise ValueError("max_price must be greater than 0")
    if key == "min_rating" and not 0 <= num <= 5:
        raise ValueError("min_rating must be between 0 and 5")
    return num


def set_preference(user_id: str, key: str, value: Any) -> dict:
    clean = _coerce(key, value)
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO user_preferences (user_id, pref_key, pref_value)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id, pref_key)
            DO UPDATE SET pref_value = excluded.pref_value, updated_at = datetime('now')
            """,
            (user_id, key, json.dumps(clean)),
        )
    return {key: clean}


def get_preferences(user_id: str) -> dict:
    with connect() as conn:
        rows = conn.execute(
            "SELECT pref_key, pref_value FROM user_preferences WHERE user_id = ? ORDER BY pref_key",
            (user_id,),
        ).fetchall()
    return {r["pref_key"]: json.loads(r["pref_value"]) for r in rows}


def clear_preference(user_id: str, key: str | None = None) -> int:
    """Delete one preference (or all if key is None). Returns rows removed."""
    with connect() as conn:
        if key is None:
            cur = conn.execute("DELETE FROM user_preferences WHERE user_id = ?", (user_id,))
        else:
            cur = conn.execute(
                "DELETE FROM user_preferences WHERE user_id = ? AND pref_key = ?", (user_id, key)
            )
        return cur.rowcount


def get_order_history(user_id: str, limit: int = 10) -> dict:
    """Recent orders (newest first) plus an aggregate summary, all from the orders table."""
    limit = max(1, min(int(limit), 50))
    with connect() as conn:
        orders = conn.execute(
            """
            SELECT o.id AS order_id, o.product_id, o.product_name, o.price, o.ordered_at
            FROM orders o
            WHERE o.user_id = ?
            ORDER BY o.ordered_at DESC, o.id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()

        agg = conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(price), 0) AS total, MAX(ordered_at) AS last "
            "FROM orders WHERE user_id = ?",
            (user_id,),
        ).fetchone()

        top_cat = conn.execute(
            """
            SELECT p.category AS category, COUNT(*) AS n
            FROM orders o JOIN products p ON p.id = o.product_id
            WHERE o.user_id = ?
            GROUP BY p.category
            ORDER BY n DESC, p.category ASC
            LIMIT 1
            """,
            (user_id,),
        ).fetchone()

    return {
        "orders": [dict(o) for o in orders],
        "summary": {
            "total_orders": agg["n"],
            "total_spent": round(agg["total"], 2),
            "last_order_at": agg["last"],
            "most_ordered_category": top_cat["category"] if top_cat else None,
        },
    }


def apply_preferences(prefs: dict, max_price, is_organic):
    """
    Merge saved preferences into a search call.
      - max_price is a standing ceiling: the effective cap is min(saved, requested).
      - organic_only is a default: used only when the model did not pass is_organic,
        so "show me non-organic honey this time" still works.
    Returns (max_price, is_organic, applied_notes).
    """
    applied = []
    saved_cap = prefs.get("max_price")
    if saved_cap is not None:
        if max_price is None or saved_cap < max_price:
            max_price = saved_cap
            applied.append(f"max_price<=${saved_cap:g}")
    if prefs.get("organic_only") and is_organic is None:
        is_organic = True
        applied.append("organic_only")
    return max_price, is_organic, applied


def format_preferences_for_prompt(prefs: dict) -> str:
    if not prefs:
        return "No saved preferences for this user yet."
    lines = []
    if "organic_only" in prefs:
        lines.append(f"- organic_only: {'yes, only organic products' if prefs['organic_only'] else 'no restriction'}")
    if "max_price" in prefs:
        lines.append(f"- max_price: never show items above ${prefs['max_price']:g}")
    if "min_rating" in prefs:
        lines.append(f"- min_rating: only show items rated {prefs['min_rating']:g} or higher")
    return "\n".join(lines)
