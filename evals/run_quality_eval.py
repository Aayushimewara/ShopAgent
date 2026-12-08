"""
Response-quality eval (LLM-as-judge).

For each query: run the real agent, compute the ground-truth product list straight from SQLite,
then score the answer on relevance / correctness / format compliance (1-5) with a judge model.
A deterministic checker (regex format check, precision/recall of product IDs, price/rating
fidelity) is reported next to the judge so you can see whether the judge can be trusted.

Usage:  python -m evals.run_quality_eval [--sleep 1.0] [--min-score 4.0]
Needs GROQ_API_KEY. Set JUDGE_MODEL to use a different judge (default differs from the agent model).
"""
import argparse
import statistics
import sys
import time

from evals.common import ground_truth_products, isolated_db, load_cases, save_results
from evals.judge import judge_response, deterministic_checks, JUDGE_MODEL


def evaluate_case(case: dict, run, judge) -> dict:
    truth = ground_truth_products(case["truth"])
    resp = run(case)
    scores = judge(case["query"], resp.text, truth)
    det = deterministic_checks(resp.text, truth)
    return {
        "id": case["id"],
        "query": case["query"],
        "response": resp.text,
        "blocked": resp.blocked,
        "tool_calls": [c["name"] for c in resp.tool_calls],
        "judge": {"relevance": scores.relevance, "correctness": scores.correctness,
                  "format_compliance": scores.format_compliance, "rationale": scores.rationale},
        "deterministic": det,
    }


def summarize(results: list[dict]) -> dict:
    ok = [r for r in results if "judge" in r]
    if not ok:
        return {"cases_scored": 0}
    mean = lambda f: round(statistics.mean(f(r) for r in ok), 3)
    judge_fmt_agrees = sum((r["judge"]["format_compliance"] >= 4) == r["deterministic"]["format_ok"] for r in ok)
    return {
        "cases_scored": len(ok),
        "judge_model": JUDGE_MODEL,
        "mean_relevance": mean(lambda r: r["judge"]["relevance"]),
        "mean_correctness": mean(lambda r: r["judge"]["correctness"]),
        "mean_format_compliance": mean(lambda r: r["judge"]["format_compliance"]),
        "mean_overall": mean(lambda r: (r["judge"]["relevance"] + r["judge"]["correctness"] + r["judge"]["format_compliance"]) / 3),
        "deterministic_format_pass_rate": mean(lambda r: float(r["deterministic"]["format_ok"])),
        "mean_product_precision": mean(lambda r: r["deterministic"]["precision"]),
        "mean_product_recall": mean(lambda r: r["deterministic"]["recall"]),
        "judge_vs_regex_format_agreement": round(judge_fmt_agrees / len(ok), 3),
    }


def default_runner(case: dict):
    from shopping_agent import run_agent
    return run_agent(f"quality_{case['id']}", [{"role": "user", "content": case["query"]}])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--min-score", type=float, default=None, help="exit 1 if mean_overall is lower")
    args = ap.parse_args(argv)

    results = []
    with isolated_db():
        for case in load_cases("quality_cases.json"):
            try:
                r = evaluate_case(case, default_runner, judge_response)
            except Exception as exc:
                r = {"id": case["id"], "error": str(exc)}
            results.append(r)
            if "judge" in r:
                j = r["judge"]
                print(f"{r['id']:<34} rel={j['relevance']} cor={j['correctness']} fmt={j['format_compliance']} "
                      f"| regex_fmt={r['deterministic']['format_ok']} P={r['deterministic']['precision']} R={r['deterministic']['recall']}")
            else:
                print(f"{r['id']:<34} ERROR {r['error']}")
            if args.sleep:
                time.sleep(args.sleep)

    summary = summarize(results)
    path = save_results("quality_results.json", {"summary": summary, "results": results})
    print("\n=== Response quality (LLM-as-judge) ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"details: {path}")
    if args.min_score is not None and summary.get("mean_overall", 0) < args.min_score:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
