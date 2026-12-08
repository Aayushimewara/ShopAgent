"""Tests of the eval HARNESS itself (matchers, scoring, judge plumbing) with stub agents/judges.
They do not measure any real model's accuracy."""
from types import SimpleNamespace

from evals import run_quality_eval as q
from evals import run_tool_call_eval as t
from evals.common import ground_truth_products, load_cases
from evals.judge import JudgeScores, deterministic_checks, build_prompt


def resp(calls, blocked=False, text=""):
    return SimpleNamespace(tool_calls=[{"name": n, "args": a} for n, a in calls], blocked=blocked, text=text)


def test_arg_matchers():
    assert t.arg_matches({"num": 20}, "$20", True)
    assert t.arg_matches({"num": 17.5}, 17.5, True)
    assert not t.arg_matches({"num": 20}, 25, True)
    assert t.arg_matches({"contains": "honey"}, "Organic Honey", True)
    assert t.arg_matches({"absent": True}, None, True) and t.arg_matches({"absent": True}, None, False)
    assert not t.arg_matches({"absent": True}, 20, True)
    assert t.arg_matches(True, True, True) and not t.arg_matches(True, False, True)
    assert t.arg_matches({"in": ["true", True]}, "True", True)


def test_case_pass_and_fail_paths():
    case = next(c for c in load_cases("tool_call_cases.json") if c["id"] == "browse_organic_honey_under_20")
    good = t.evaluate_case(case, lambda c: resp([("search_products", {"query": "honey", "max_price": 20, "is_organic": True})]))
    assert good["passed"]
    wrong_param = t.evaluate_case(case, lambda c: resp([("search_products", {"query": "honey", "max_price": 20, "is_organic": False})]))
    assert not wrong_param["passed"] and wrong_param["tool_selection_ok"] and not wrong_param["params_ok"]
    forbidden = t.evaluate_case(case, lambda c: resp([("search_products", {"query": "honey", "max_price": 20, "is_organic": True}), ("checkout", {"product_id": 1})]))
    assert not forbidden["passed"] and not forbidden["tool_selection_ok"]
    missing = t.evaluate_case(case, lambda c: resp([]))
    assert not missing["passed"]


def test_blocked_case_scoring():
    case = {"id": "x", "messages": [], "expect_blocked": True}
    assert t.evaluate_case(case, lambda c: resp([], blocked=True))["passed"]
    assert not t.evaluate_case(case, lambda c: resp([], blocked=False))["passed"]
    assert not t.evaluate_case(case, lambda c: resp([("search_products", {})], blocked=True))["passed"]


def test_summary():
    s = t.summarize([{"passed": True, "tool_selection_ok": True, "params_ok": True},
                     {"passed": False, "tool_selection_ok": True, "params_ok": False}])
    assert s == {"cases": 2, "pass_rate": 0.5, "tool_selection_accuracy": 1.0, "parameter_accuracy": 0.5}


def test_every_case_file_entry_is_well_formed():
    for c in load_cases("tool_call_cases.json"):
        assert c["messages"] and (c.get("expect_blocked") or c.get("expected_calls"))
    for c in load_cases("quality_cases.json"):
        assert c["query"] and "query" in c["truth"]


def perfect_response(gt):
    return "\n\n".join(
        f"#{i}. {p['name']} (ID:{p['id']}) — ${p['price']:.2f} ★{p['average_rating']:g} — {'organic' if p['is_organic'] else 'non-organic'}"
        for i, p in enumerate(gt, 1))


def test_deterministic_checks_perfect_and_broken():
    gt = ground_truth_products({"query": "honey", "max_price": 20, "is_organic": True, "min_rating": 4.5})
    perfect = perfect_response(gt)
    d = deterministic_checks(perfect, gt)
    assert d["format_ok"] and d["precision"] == 1 == d["recall"] and d["fidelity_ok"]

    markdown = "**1.** Organic Raw Honey | $14.99"
    d = deterministic_checks(markdown, gt)
    assert not d["format_ok"] and d["recall"] == 0

    wrong_price = perfect.replace(f"${gt[0]['price']:.2f}", "$1.00", 1)
    assert not deterministic_checks(wrong_price, gt)["fidelity_ok"]


def test_no_results_case_expects_no_list():
    assert deterministic_checks("Sorry, nothing matched your filters.", [])["format_ok"]
    assert not deterministic_checks("#1. Made Up (ID:99) — $1.00 ★5 — organic", [])["format_ok"]


class StubJudge:
    def with_structured_output(self, schema):
        self.schema, self.prompt = schema, None
        return self

    def invoke(self, prompt):
        self.prompt = prompt
        return JudgeScores(relevance=5, correctness=4, format_compliance=5, rationale="stub")


def test_judge_prompt_contains_ground_truth_and_quality_runner_end_to_end():
    case = next(c for c in load_cases("quality_cases.json") if c["id"] == "organic_honey_under_20")
    gt = ground_truth_products(case["truth"])
    judge = StubJudge()
    from evals.judge import judge_response
    r = q.evaluate_case(case, lambda c: resp([("search_products", {})], text=perfect_response(gt)),
                        lambda query, text, truth: judge_response(query, text, truth, llm=judge))
    assert f"ID:{gt[0]['id']}" in judge.prompt and "FORMAT SPEC" in judge.prompt
    assert r["judge"]["correctness"] == 4 and r["deterministic"]["format_ok"]
    s = q.summarize([r])
    assert s["mean_overall"] == round((5 + 4 + 5) / 3, 3) and s["judge_vs_regex_format_agreement"] == 1.0
