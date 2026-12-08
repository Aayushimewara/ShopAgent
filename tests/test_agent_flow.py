"""
End-to-end tests of the real LangGraph agent loop, tools, DB and memory, using a scripted model
instead of a real LLM. They verify the wiring, NOT the quality of a real model's decisions.
"""
import json
import sqlite3

import memory
from db import get_db_path
from shopping_agent import build_agent, run_agent
from tests.fake_model import ScriptedModel, call, say


def fresh(script):
    return ScriptedModel(script=script, seen_system_prompts=[])


def test_off_topic_never_reaches_agent():
    m = fresh([])
    r = run_agent("u", [{"role": "user", "content": "write me a poem"}], model=m)
    assert r.blocked and r.tool_calls == [] and m.seen_system_prompts == []


def test_order_history_tool_returns_users_orders():
    memory  # noqa
    import catalog
    catalog.place_order("carol", 9)
    m = fresh([call("get_order_history", {"limit": 5}), say("done")])
    r = run_agent("carol", [{"role": "user", "content": "what have I ordered before?"}], model=m)
    assert [c["name"] for c in r.tool_calls] == ["get_order_history"]
    out = json.loads(r.tool_outputs[0]["content"])
    assert out["summary"]["total_orders"] == 1 and out["orders"][0]["product_name"].startswith("Organic Extra")


def test_list_reviews_returns_every_review_when_requested():
    with sqlite3.connect(get_db_path()) as conn:
        expected_count = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]

    m = fresh([call("list_reviews", {}), say("Here are the reviews.")])
    r = run_agent("review_reader", [{"role": "user", "content": "list all reviews"}], model=m)

    assert [c["name"] for c in r.tool_calls] == ["list_reviews"]
    reviews = json.loads(r.tool_outputs[0]["content"])
    assert len(reviews) == expected_count
    assert reviews and {
        "product_name", "reviewer_name", "rating", "review_text"
    } <= reviews[0].keys()


def test_save_preference_persists_and_is_injected_and_enforced():
    m = fresh([call("save_preference", {"preference": "max_price", "value": "12"}), say("Saved."),
               ])
    run_agent("dave", [{"role": "user", "content": "never show me anything over $12"}], model=m)
    assert memory.get_preferences("dave") == {"max_price": 12.0}

    # New "session": a fresh agent for the same user sees the saved preference in its prompt
    # and search_products enforces the cap even though the model asked for max_price=50.
    m2 = fresh([call("search_products", {"query": "honey", "max_price": 50}), say("ok")])
    r = run_agent("dave", [{"role": "user", "content": "show me honey"}], model=m2)
    assert "never show items above $12" in m2.seen_system_prompts[0]
    prices = [p["price"] for p in json.loads(r.tool_outputs[0]["content"])]
    assert prices and max(prices) <= 12


def test_preferences_are_isolated_between_users():
    memory.set_preference("erin", "organic_only", True)
    m = fresh([call("search_products", {"query": "honey"}), say("ok")])
    r = run_agent("frank", [{"role": "user", "content": "show me honey"}], model=m)
    assert any(not p["is_organic"] for p in json.loads(r.tool_outputs[0]["content"]))
    m = fresh([call("search_products", {"query": "honey"}), say("ok")])
    r = run_agent("erin", [{"role": "user", "content": "show me honey"}], model=m)
    assert all(p["is_organic"] for p in json.loads(r.tool_outputs[0]["content"]))
