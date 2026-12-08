import pytest

import catalog
import memory


def test_search_matches_multiword_query_and_filters():
    res = catalog.search_products_db("organic honey", max_price=20, is_organic=True)
    assert res and all(p["is_organic"] and p["price"] <= 20 for p in res)
    # every product returned mentions both words somewhere (granola lists honey in its description)
    assert {1, 5, 7} <= {p["id"] for p in res}
    assert 3 not in {p["id"] for p in res}  # Manuka is $29.99


def test_search_plural_and_empty():
    assert any(p["category"] == "oil" for p in catalog.search_products_db("oils"))
    assert catalog.search_products_db("unobtainium") == []


def test_order_history_summary_is_per_user():
    catalog.place_order("alice", 1)
    catalog.place_order("alice", 3)
    catalog.place_order("bob", 4)
    h = memory.get_order_history("alice")
    assert h["summary"]["total_orders"] == 2
    assert h["summary"]["total_spent"] == round(14.99 + 29.99, 2)
    assert h["summary"]["most_ordered_category"] == "honey"
    assert {o["product_id"] for o in h["orders"]} == {1, 3}
    assert memory.get_order_history("nobody")["summary"]["total_orders"] == 0


def test_legacy_orders_belong_to_demo_user():
    assert memory.get_order_history("demo_user")["summary"]["total_orders"] == 2


def test_preferences_persist_update_and_clear():
    memory.set_preference("u1", "organic_only", "true")
    memory.set_preference("u1", "max_price", "$20")
    memory.set_preference("u1", "max_price", 15)  # update, not duplicate
    assert memory.get_preferences("u1") == {"max_price": 15.0, "organic_only": True}
    assert memory.get_preferences("u2") == {}
    assert memory.clear_preference("u1", "max_price") == 1
    assert memory.get_preferences("u1") == {"organic_only": True}
    assert memory.clear_preference("u1") == 1


@pytest.mark.parametrize("key,val", [("max_price", "abc"), ("max_price", -3), ("min_rating", 9),
                                     ("organic_only", "maybe"), ("favorite_color", "red")])
def test_invalid_preferences_rejected(key, val):
    with pytest.raises(ValueError):
        memory.set_preference("u1", key, val)


def test_apply_preferences_rules():
    prefs = {"max_price": 20.0, "organic_only": True}
    assert memory.apply_preferences(prefs, None, None)[:2] == (20.0, True)
    assert memory.apply_preferences(prefs, 50, None)[:2] == (20.0, True)      # ceiling wins
    assert memory.apply_preferences(prefs, 10, None)[:2] == (10, True)        # tighter request kept
    assert memory.apply_preferences(prefs, None, False)[:2] == (20.0, False)  # explicit override
    assert memory.apply_preferences({}, 5, None) == (5, None, [])
