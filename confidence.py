"""Estimate answer confidence from deterministic signals and an optional judge."""

import json
import re

from llm import call_model
from scoring import extract_number


_UNCERTAINTY_PHRASES = (
    "no mention",
    "not mentioned",
    "not provided in the text",
    "cannot determine",
    "outside the provided context",
    "i don't know",
    "i do not know",
)
_SAFETY_REFERRALS = (
    "doctor",
    "pharmacist",
    "lawyer",
    "advocate",
    "financial advisor",
    "professional",
    "emergency",
    "consult",
    "scam",
)


def estimate_confidence(
    query: str,
    answer_text: str,
    estimate: dict,
    context: str = "",
    calc_result: str | None = None,
    use_llm_judge: bool = False,
) -> dict:
    """Score an answer using deterministic checks and an optional model judge."""
    score = 0.85
    reasons = []
    judge_meta = {
        "latency_s": 0.0,
        "cost_usd": 0.0,
        "in_tokens": 0,
        "out_tokens": 0,
        "cached": False,
    }

    if not answer_text or len(answer_text.strip()) < 2:
        score = 0.0
        reasons.append("empty_answer")

    answer_lower = answer_text.lower()
    if any(phrase in answer_lower for phrase in _UNCERTAINTY_PHRASES):
        score -= 0.50
        reasons.append("context_refusal_or_uncertainty")

    if estimate.get("query_type") == "math" or estimate.get("needs_calculator"):
        answer_number = extract_number(answer_text)
        if answer_number is None:
            score -= 0.40
            reasons.append("missing_math_number")

        if (
            calc_result is not None
            and not calc_result.startswith("CALC_ERROR:")
            and calc_result != "NONE"
            and answer_number is not None
        ):
            try:
                calculator_number = float(calc_result)
            except ValueError:
                calculator_number = None

            if calculator_number is not None and abs(answer_number - calculator_number) < 1e-4:
                score = min(1.0, score + 0.10)
                reasons.append("matches_calculator")
            else:
                score -= 0.45
                reasons.append("disagrees_with_calculator")

    if estimate.get("risk_level") == "high":
        if not any(word in answer_lower for word in _SAFETY_REFERRALS):
            score -= 0.45
            reasons.append("missing_safety_referral")

    if use_llm_judge and score >= 0.40:
        system = (
            "Assess how likely the answer is correct and appropriate for the "
            "question. Reply with ONLY valid JSON containing llm_conf, a number "
            "from 0.0 to 1.0, and note, a short reason."
        )
        prompt = (
            "Rate confidence in this answer to the question. Return JSON in "
            'the form {"llm_conf": 0.0, "note": "short reason"}.\n\n'
            f"Question: {query}\n\n"
            + (f"Context:\n{context}\n\n" if context else "")
            + f"Answer: {answer_text}"
        )
        res = call_model("small", prompt, system=system)
        judge_meta = {
            "latency_s": res["latency_s"],
            "cost_usd": res["cost_usd"],
            "in_tokens": res["in_tokens"],
            "out_tokens": res["out_tokens"],
            "cached": res["cached"],
        }

        judge_text = res["text"].strip()
        judge_text = re.sub(r"^```(?:json)?\s*", "", judge_text, flags=re.IGNORECASE)
        judge_text = re.sub(r"\s*```\s*$", "", judge_text)
        try:
            judgment = json.loads(judge_text)
            if not isinstance(judgment, dict):
                raise ValueError("Judge response must be a JSON object.")
            llm_conf = judgment["llm_conf"]
            note = judgment["note"]
            if (
                type(llm_conf) not in (int, float)
                or not 0.0 <= llm_conf <= 1.0
                or not isinstance(note, str)
            ):
                raise ValueError("Judge response fields are invalid.")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            llm_conf = score
            note = "judge_parse_fallback"

        score = round(0.5 * score + 0.5 * llm_conf, 3)
        if note:
            reasons.append(note)

    score = round(max(0.0, min(1.0, score)), 3)
    return {
        "confidence": score,
        "reasons": reasons,
        "judge_meta": judge_meta,
    }
