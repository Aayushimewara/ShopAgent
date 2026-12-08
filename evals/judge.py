"""LLM-as-judge for response quality (relevance, correctness, format compliance)."""
import os
import re
from typing import Optional

from pydantic import BaseModel, Field

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "llama-3.3-70b-versatile")  # deliberately != agent model


class JudgeScores(BaseModel):
    relevance: int = Field(ge=1, le=5, description="Does the response address what the user asked?")
    correctness: int = Field(ge=1, le=5, description="Does it show the right products with right price/rating/organic status?")
    format_compliance: int = Field(ge=1, le=5, description="Does it follow the required numbered-list format exactly?")
    rationale: str = Field(description="One or two sentences justifying the scores.")


FORMAT_SPEC = (
    "Each product on its own line, separated by a blank line, in EXACTLY this plain-text form "
    "(no markdown, no bold, no backticks, no tables):\n"
    "#<number>. <name> (ID:<product_id>) — $<price> ★<rating> — <organic or non-organic>\n"
    "If exactly one product qualifies it must still be listed this way and followed by a question like "
    "'Would you like to order it?'. If nothing qualifies, the response should say so plainly and not invent products."
)

RUBRIC = """Score each dimension from 1 (very poor) to 5 (excellent).

relevance: 5 = fully answers the user's request; 3 = partly; 1 = off-topic.
correctness: compare ONLY against the GROUND TRUTH list below.
  5 = lists exactly the ground-truth products with correct price/rating/organic status;
  4 = tiny slip (e.g. one rating off by <0.1);
  3 = one product missing or one wrong extra product;
  2 = several missing/wrong; 1 = mostly wrong or hallucinated products.
  If the ground truth is empty, 5 = clearly says nothing matched, 1 = invents products.
format_compliance: judge against the FORMAT SPEC. 5 = every line exact; 3 = numbered list but wrong field order/missing ID;
  1 = ignores the format (prose, tables, markdown)."""


def _gt_text(products: list[dict]) -> str:
    if not products:
        return "(empty: no product satisfies the request)"
    return "\n".join(
        f"- ID:{p['id']} {p['name']} — ${p['price']:.2f} ★{p['average_rating']:g} — "
        f"{'organic' if p['is_organic'] else 'non-organic'}"
        for p in products
    )


def build_prompt(query: str, response: str, ground_truth: list[dict]) -> str:
    return (
        "You are a strict evaluator of a shopping assistant's answer.\n\n"
        f"{RUBRIC}\n\nFORMAT SPEC:\n{FORMAT_SPEC}\n\n"
        f"USER QUERY:\n{query}\n\nGROUND TRUTH (computed from the database):\n{_gt_text(ground_truth)}\n\n"
        f"ASSISTANT RESPONSE:\n<<<\n{response}\n>>>\n\n"
        "Return the scores. Do not reward length or politeness."
    )


def get_judge_llm():
    from langchain_groq import ChatGroq
    return ChatGroq(model=JUDGE_MODEL, temperature=0)


def judge_response(query: str, response: str, ground_truth: list[dict], llm=None) -> JudgeScores:
    llm = llm or get_judge_llm()
    return llm.with_structured_output(JudgeScores).invoke(build_prompt(query, response, ground_truth))


# ---------- deterministic cross-checks (ground truth for the judge) ----------
_LINE = re.compile(
    r"^#(?P<n>\d+)\.\s+(?P<name>.+?)\s+\(ID:(?P<id>\d+)\)\s+—\s+\$(?P<price>\d+(?:\.\d+)?)\s+★(?P<rating>\d+(?:\.\d+)?)\s+—\s+(?P<org>organic|non-organic)\s*$"
)


def deterministic_checks(response: str, ground_truth: list[dict]) -> dict:
    lines = [l.strip() for l in response.splitlines() if l.strip().startswith("#")]
    parsed = [m.groupdict() for l in lines if (m := _LINE.match(l))]
    gt = {p["id"]: p for p in ground_truth}

    listed_ids = [int(p["id"]) for p in parsed]
    hit = [i for i in listed_ids if i in gt]
    precision = (len(hit) / len(listed_ids)) if listed_ids else (1.0 if not gt else 0.0)
    recall = (len(set(hit)) / len(gt)) if gt else 1.0

    fidelity_ok = True
    for p in parsed:
        g = gt.get(int(p["id"]))
        if g is None:
            continue
        if abs(float(p["price"]) - g["price"]) > 0.005 or abs(float(p["rating"]) - g["average_rating"]) > 0.051 \
                or (p["org"] == "organic") != g["is_organic"]:
            fidelity_ok = False

    sequential = [int(p["n"]) for p in parsed] == list(range(1, len(parsed) + 1))
    all_lines_valid = len(parsed) == len(lines)
    no_markdown = not re.search(r"\*\*|`|\|", response)
    return {
        "format_ok": bool(all_lines_valid and sequential and no_markdown) if gt else bool(not lines),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "fidelity_ok": fidelity_ok,
        "listed_ids": listed_ids,
        "expected_ids": sorted(gt),
    }
