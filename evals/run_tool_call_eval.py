"""
Tool-call accuracy eval.

For each test query we run the REAL agent (guardrail -> LLM -> tools) and assert that
  * every expected tool was called with the expected arguments, and
  * no forbidden tool was called (e.g. checkout during browsing), and
  * off-topic queries are blocked by the guardrail with zero tool calls.

Arg specs in tool_call_cases.json:
  scalar            exact match (strings case-insensitive)
  {"num": 20}       numeric match (accepts "20", "$20", 20.0)
  {"contains": "x"} substring, case-insensitive
  {"in": [...]}     one of the listed values
  {"absent": true}  arg must be missing or null

Usage:  python -m evals.run_tool_call_eval [--sleep 1.0] [--min-accuracy 0.85] [--only id1,id2]
Needs GROQ_API_KEY. Runs on a temp copy of the DB.
"""
import argparse
import sys
import time
from typing import Callable

from evals.common import isolated_db, load_cases, save_results


def _to_float(v):
    try:
        return float(str(v).replace("$", "").strip())
    except (TypeError, ValueError):
        return None


def arg_matches(spec, actual, present: bool) -> bool:
    if isinstance(spec, dict):
        if spec.get("absent"):
            return (not present) or actual is None
        if not present or actual is None:
            return False
        if "num" in spec:
            got = _to_float(actual)
            return got is not None and abs(got - float(spec["num"])) < 1e-9
        if "contains" in spec:
            return str(spec["contains"]).lower() in str(actual).lower()
        if "in" in spec:
            norm = lambda x: x.lower() if isinstance(x, str) else x
            return norm(actual) in [norm(x) for x in spec["in"]]
        raise ValueError(f"Unknown arg spec: {spec}")
    if not present:
        return False
    if isinstance(spec, str):
        return str(actual).lower() == spec.lower()
    return actual == spec


def call_matches(expected: dict, actual: dict) -> bool:
    if expected["tool"] != actual["name"]:
        return False
    args = actual.get("args", {}) or {}
    return all(arg_matches(spec, args.get(k), k in args) for k, spec in expected.get("args", {}).items())


def evaluate_case(case: dict, run: Callable) -> dict:
    """`run(case)` -> AgentResponse-like object with .blocked and .tool_calls."""
    resp = run(case)
    calls = resp.tool_calls
    names = [c["name"] for c in calls]
    result = {"id": case["id"], "tool_calls": calls, "blocked": resp.blocked, "failures": []}

    if case.get("expect_blocked"):
        if not resp.blocked:
            result["failures"].append("expected guardrail to block, but it was allowed")
        if calls:
            result["failures"].append(f"tools were called on a blocked request: {names}")
        result["tool_selection_ok"] = result["params_ok"] = not result["failures"]
    else:
        if resp.blocked:
            result["failures"].append("guardrail wrongly blocked a shopping request")

        expected = case.get("expected_calls", [])
        sel_ok = all(e["tool"] in names for e in expected)
        for bad in case.get("forbidden_tools", []):
            if bad in names:
                sel_ok = False
                result["failures"].append(f"forbidden tool called: {bad}")
        for e in expected:
            if e["tool"] not in names:
                result["failures"].append(f"missing tool call: {e['tool']}")

        params_ok = True
        for e in expected:
            same_tool = [c for c in calls if c["name"] == e["tool"]]
            if same_tool and not any(call_matches(e, c) for c in same_tool):
                params_ok = False
                result["failures"].append(f"{e['tool']} args {e.get('args')} not matched by {[c['args'] for c in same_tool]}")
        result["tool_selection_ok"] = sel_ok and not resp.blocked
        result["params_ok"] = params_ok and sel_ok and not resp.blocked

    result["passed"] = result["tool_selection_ok"] and result["params_ok"]
    return result


def summarize(results: list[dict]) -> dict:
    n = len(results)
    pct = lambda k: round(sum(bool(r[k]) for r in results) / n, 4) if n else 0.0
    return {
        "cases": n,
        "pass_rate": pct("passed"),
        "tool_selection_accuracy": pct("tool_selection_ok"),
        "parameter_accuracy": pct("params_ok"),
    }


def default_runner(case: dict):
    import memory
    from shopping_agent import run_agent

    user_id = case.get("user_id") or f"eval_{case['id']}"
    for k, v in (case.get("setup_prefs") or {}).items():
        memory.set_preference(user_id, k, v)
    return run_agent(user_id, case["messages"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between cases (rate limits)")
    ap.add_argument("--min-accuracy", type=float, default=None, help="exit 1 if pass rate is lower")
    ap.add_argument("--only", default="", help="comma-separated case ids")
    args = ap.parse_args(argv)

    cases = load_cases("tool_call_cases.json")
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]

    results = []
    with isolated_db():
        for case in cases:
            try:
                r = evaluate_case(case, default_runner)
            except Exception as exc:  # an API/runtime error counts as a failure, not a crash
                r = {"id": case["id"], "passed": False, "tool_selection_ok": False, "params_ok": False,
                     "tool_calls": [], "blocked": False, "failures": [f"runtime error: {exc}"]}
            results.append(r)
            print(f"[{'PASS' if r['passed'] else 'FAIL'}] {r['id']}")
            for f in r["failures"]:
                print(f"        - {f}")
            if args.sleep:
                time.sleep(args.sleep)

    summary = summarize(results)
    path = save_results("tool_call_results.json", {"summary": summary, "results": results})
    print("\n=== Tool-call accuracy ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"details: {path}")

    if args.min_accuracy is not None and summary["pass_rate"] < args.min_accuracy:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
