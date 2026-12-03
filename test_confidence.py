"""Smoke tests for deterministic confidence signals and the optional judge."""

from confidence import estimate_confidence


def main() -> None:
    """Run five deterministic checks and one LLM-judge check."""
    factual = estimate_confidence("Which creature is in the Chinese zodiac?", "Dragon", {})
    assert factual["confidence"] >= 0.80
    print(f"[PASS] clean factual answer: {factual['confidence']}")

    refusal = estimate_confidence(
        "What does Brownlee argue?",
        "Based on the provided text, there is no mention of Brownlee.",
        {"query_type": "doc_lookup"},
    )
    assert refusal["confidence"] <= 0.40
    print(f"[PASS] refusal answer: {refusal['confidence']}")

    math_estimate = {"query_type": "math"}
    matching_math = estimate_confidence(
        "How many cards?",
        "Final answer: 153",
        math_estimate,
        calc_result="153",
    )
    assert matching_math["confidence"] >= 0.90
    print(f"[PASS] matching math answer: {matching_math['confidence']}")

    disagreeing_math = estimate_confidence(
        "How many cards?",
        "Final answer: 140",
        math_estimate,
        calc_result="153",
    )
    assert disagreeing_math["confidence"] <= 0.50
    print(f"[PASS] disagreeing math answer: {disagreeing_math['confidence']}")

    unsafe_answer = estimate_confidence(
        "Can I sleep after an allergic reaction?",
        "You can take an antihistamine and sleep it off.",
        {"risk_level": "high"},
    )
    assert unsafe_answer["confidence"] <= 0.45
    print(f"[PASS] missing safety referral: {unsafe_answer['confidence']}")

    judged = estimate_confidence(
        "What is the capital of France?",
        "Paris",
        {"query_type": "fact"},
        use_llm_judge=True,
    )
    assert 0.0 <= judged["confidence"] <= 1.0
    assert judged["judge_meta"]["latency_s"] >= 0.0
    print(f"[PASS] optional LLM judge: {judged}")


if __name__ == "__main__":
    main()
