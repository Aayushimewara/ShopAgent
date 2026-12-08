"""Shared helpers for the evals: isolated DB, case loading, ground truth."""
import json
import os
import shutil
import tempfile
from contextlib import contextmanager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(ROOT, "evals")
RESULTS_DIR = os.path.join(EVAL_DIR, "results")


@contextmanager
def isolated_db():
    """Point the app at a throw-away copy of store.db so checkout/preferences never touch the real one."""
    tmpdir = tempfile.mkdtemp(prefix="shopping_eval_")
    dst = os.path.join(tmpdir, "store.db")
    shutil.copy(os.path.join(ROOT, "store.db"), dst)
    old = os.environ.get("SHOPPING_DB_PATH")
    os.environ["SHOPPING_DB_PATH"] = dst
    try:
        yield dst
    finally:
        if old is None:
            os.environ.pop("SHOPPING_DB_PATH", None)
        else:
            os.environ["SHOPPING_DB_PATH"] = old
        shutil.rmtree(tmpdir, ignore_errors=True)


def load_cases(name: str) -> list[dict]:
    with open(os.path.join(EVAL_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def save_results(name: str, payload: dict) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


def ground_truth_products(spec: dict) -> list[dict]:
    """
    What a correct answer must contain, computed straight from the DB (NOT from the agent):
    products matching query/max_price/is_organic whose average rating >= min_rating.
    """
    from catalog import search_products_db
    from reviews_api import get_product_rating

    found = search_products_db(spec.get("query", ""), spec.get("max_price"), spec.get("is_organic"))
    out = []
    for p in found:
        r = get_product_rating(p["id"])
        if r["average_rating"] >= spec.get("min_rating", 0):
            out.append({**p, "average_rating": r["average_rating"], "review_count": r["review_count"]})
    return out
