"""Estimate query needs and produce a simple execution plan."""

import json
import re

from llm import call_model


_FALLBACK_FIELDS = {
    "query_type": "fact",
    "difficulty": 3,
    "needs_retrieval": False,
    "needs_calculator": False,
    "risk_level": "low",
    "reason": "Fallback default route",
}


def estimate_complexity(query: str) -> dict:
    """Ask the small model to classify a query and attach call metrics."""
    system = (
        "Classify the user's query for a routing planner. Reply with ONLY a "
        "valid JSON object with exactly these keys: query_type (fact, math, "
        "doc_lookup, or high_risk), difficulty (integer 1 to 5), "
        "needs_retrieval (boolean), needs_calculator (boolean), risk_level "
        "(low, medium, or high), and reason (one short sentence). Use high "
        "risk for medical, legal, or financial advice. Set needs_retrieval "
        "true for specific events, people, or details likely to require "
        "document lookup rather than common trivia. Set needs_calculator "
        "true for arithmetic or math word problems."
    )
    prompt = "Classify this query for routing:\n\n" + query
    try:
        res = call_model("small", prompt, system=system)
    except Exception:
        fallback = _FALLBACK_FIELDS.copy()
        fallback["_meta"] = {
            "latency_s": 0.0,
            "cost_usd": 0.0,
            "in_tokens": 0,
            "out_tokens": 0,
            "cached": False,
        }
        return fallback

    meta = {
        "latency_s": res["latency_s"],
        "cost_usd": res["cost_usd"],
        "in_tokens": res["in_tokens"],
        "out_tokens": res["out_tokens"],
        "cached": res["cached"],
    }

    text = res["text"].strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```\s*$", "", text)
    try:
        estimate = json.loads(text)
        if not isinstance(estimate, dict) or set(estimate) != set(_FALLBACK_FIELDS):
            raise ValueError("Unexpected planner response fields.")
        if estimate["query_type"] not in ("fact", "math", "doc_lookup", "high_risk"):
            raise ValueError("Unexpected query type.")
        if (
            type(estimate["difficulty"]) is not int
            or not 1 <= estimate["difficulty"] <= 5
        ):
            raise ValueError("Unexpected difficulty.")
        if type(estimate["needs_retrieval"]) is not bool:
            raise ValueError("Unexpected retrieval flag.")
        if type(estimate["needs_calculator"]) is not bool:
            raise ValueError("Unexpected calculator flag.")
        if estimate["risk_level"] not in ("low", "medium", "high"):
            raise ValueError("Unexpected risk level.")
        if not isinstance(estimate["reason"], str):
            raise ValueError("Unexpected reason.")
    except (json.JSONDecodeError, TypeError, ValueError):
        estimate = _FALLBACK_FIELDS.copy()

    estimate["_meta"] = meta
    return estimate


def generate_plan(estimate: dict) -> dict:
    """Choose execution nodes and a budget from an estimate."""
    if estimate["risk_level"] == "high":
        nodes = [{"node": "llm", "tier": "large"}, {"node": "verify", "tier": "medium"}]
        budget_usd = 0.005
    elif estimate["needs_retrieval"]:
        nodes = [{"node": "retrieve", "k": 3}, {"node": "llm", "tier": "medium"}]
        budget_usd = 0.002
    elif estimate["needs_calculator"]:
        nodes = [{"node": "calculator"}, {"node": "llm", "tier": "small"}]
        budget_usd = 0.0005
    elif estimate["difficulty"] >= 4:
        nodes = [{"node": "llm", "tier": "medium"}]
        budget_usd = 0.0015
    else:
        nodes = [{"node": "llm", "tier": "large_fallback"}]
        budget_usd = 0.0005

    return {"nodes": nodes, "budget_usd": budget_usd, "reason": estimate["reason"]}
