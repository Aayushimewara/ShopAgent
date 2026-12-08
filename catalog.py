"""Plain-Python product search and checkout (no LLM / LangChain dependency)."""

import re
from typing import Optional

from db import connect

# Words that carry no search signal; dropped before matching.
_STOPWORDS = {
    "a", "an", "the", "some", "any", "for", "of", "and", "with", "me", "please",
    "i", "want", "to", "buy", "find", "show", "get", "good", "best", "cheap",
}


def _tokens(query: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if t not in _STOPWORDS]


def search_products_db(
    query: str = "",
    max_price: Optional[float] = None,
    is_organic: Optional[bool] = None,
) -> list[dict]:
    """
    Every word in `query` must appear in the name, description or category
    (so "organic honey" matches "Organic Raw Honey"; plural "oils" matches "oil").
    """
    sql = "SELECT id, name, category, price, description, is_organic FROM products WHERE 1=1"
    params: list = []

    for tok in _tokens(query):
        variants = {tok}
        if len(tok) > 3 and tok.endswith("s"):
            variants.add(tok[:-1])
        clause = []
        for v in sorted(variants):
            for col in ("name", "description", "category"):
                clause.append(f"LOWER({col}) LIKE ?")
                params.append(f"%{v}%")
        sql += " AND (" + " OR ".join(clause) + ")"

    if max_price is not None:
        sql += " AND price <= ?"
        params.append(max_price)
    if is_organic is not None:
        sql += " AND is_organic = ?"
        params.append(1 if is_organic else 0)

    sql += " ORDER BY id"
    with connect() as conn:
        rows = conn.execute(sql, params).fetchall()

    return [
        {
            "id": r["id"],
            "name": r["name"],
            "category": r["category"],
            "price": r["price"],
            "description": r["description"],
            "is_organic": bool(r["is_organic"]),
        }
        for r in rows
    ]


def place_order(user_id: str, product_id: int) -> dict:
    """Insert an order for `user_id`. Returns {order_id, product_name, price} or {error}."""
    with connect() as conn:
        row = conn.execute(
            "SELECT name, price FROM products WHERE id = ?", (product_id,)
        ).fetchone()
        if row is None:
            return {"error": "Product not found"}
        cur = conn.execute(
            "INSERT INTO orders (user_id, product_id, product_name, price) VALUES (?, ?, ?, ?)",
            (user_id, product_id, row["name"], row["price"]),
        )
        return {"order_id": cur.lastrowid, "product_name": row["name"], "price": row["price"]}
