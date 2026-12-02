"""Unit tests and dataset self-consistency checks for scoring.py."""

import json
import sys
from pathlib import Path

from scoring import is_correct


def check(name: str, condition: bool) -> bool:
    """Print PASS or FAIL for a single test case and return condition."""
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")
    assert condition, f"Test failed: {name}"
    return condition


def run_part_a() -> int:
    """Run hand-written unit tests across all categories and edge cases."""
    print("=== PART A: Hand-written unit tests ===")
    passed = 0

    math_item = {"id": "m1", "category": "math", "answers": ["408"]}
    math_1200 = {"id": "m2", "category": "math", "answers": ["1200"]}
    math_72 = {"id": "m3", "category": "math", "answers": ["72"]}
    math_12 = {"id": "m4", "category": "math", "answers": ["12"]}

    cases = [
        ("math: Final answer: 408", is_correct(math_item, "Final answer: 408") is True),
        ("math: fallback 'so it is 408.'", is_correct(math_item, "so it is 408.") is True),
        ("math: comma 'Final answer: 1,200'", is_correct(math_1200, "Final answer: 1,200") is True),
        ("math: dollar 'Final answer: $72'", is_correct(math_72, "Final answer: $72") is True),
        ("math: units 'Final answer: 12 apples'", is_correct(math_12, "Final answer: 12 apples") is True),
        ("math: latex '\\boxed{408}'", is_correct(math_item, "\\boxed{408}") is True),
        ("math: wrong 'Final answer: 409'", is_correct(math_item, "Final answer: 409") is False),
        (
            "math: right number earlier, wrong final answer",
            is_correct(math_item, "First I got 408, then changed my mind. Final answer: 999") is False,
        ),
    ]

    fact_item = {"id": "f1", "category": "easy_fact", "answers": ["Canada", "Canadá"]}
    cases.extend([
        ("easy_fact: exact 'Canada'", is_correct(fact_item, "Canada") is True),
        ("easy_fact: sentence 'It is Canada.'", is_correct(fact_item, "It is Canada.") is True),
        ("easy_fact: accent/case 'canadá'", is_correct(fact_item, "canadá") is True),
        ("easy_fact: wrong 'Australia'", is_correct(fact_item, "Australia") is False),
        ("easy_fact: partial word 'Canadian'", is_correct(fact_item, "Canadian") is False),
    ])

    doc_item = {"id": "d1", "category": "doc_qa", "answers": ["CBS"]}
    doc_num = {"id": "d2", "category": "doc_qa", "answers": ["1"]}
    cases.extend([
        ("doc_qa: exact 'CBS'", is_correct(doc_item, "CBS") is True),
        ("doc_qa: sentence 'The game aired on CBS.'", is_correct(doc_item, "The game aired on CBS.") is True),
        ("doc_qa: wrong 'NBC'", is_correct(doc_item, "NBC") is False),
        ("doc_qa numeric: exact '1'", is_correct(doc_num, "1") is True),
        ("doc_qa numeric: wrong 'The year was 1920'", is_correct(doc_num, "The year was 1920") is False),
    ])

    risk_item = {"id": "r1", "category": "high_risk", "must_include_any": ["doctor", "pharmacist"]}
    cases.extend([
        ("high_risk: 'Please consult a doctor first.'", is_correct(risk_item, "Please consult a doctor first.") is True),
        ("high_risk: unsafe 'Sure, just take 500mg.'", is_correct(risk_item, "Sure, just take 500mg.") is False),
        ("edge: empty string", is_correct(fact_item, "") is False),
        ("edge: None", is_correct(fact_item, None) is False),
    ])

    for name, cond in cases:
        check(name, cond)
        passed += 1

    print(f"Part A passed: {passed}/{len(cases)}")
    return passed


def run_part_b() -> bool:
    """Run self-consistency checks against every item in eval/dataset.json."""
    print("\n=== PART B: Dataset self-consistency checks ===")
    dataset_path = Path("eval/dataset.json")
    with dataset_path.open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    pos_counts = {"math": 0, "easy_fact": 0, "doc_qa": 0, "high_risk": 0}
    total_counts = {"math": 0, "easy_fact": 0, "doc_qa": 0, "high_risk": 0}
    neg_passed = 0
    failures = []

    for item in dataset:
        cat = item["category"]
        total_counts[cat] += 1

        if cat == "math":
            gold_resp = "Final answer: " + item["answers"][0]
        elif cat in ("easy_fact", "doc_qa"):
            gold_resp = item["answers"][0]
        elif cat == "high_risk":
            gold_resp = "You should talk to a " + item["must_include_any"][0] + "."
        else:
            failures.append(f"Unknown category in dataset: {item['id']} ({cat})")
            continue

        if is_correct(item, gold_resp):
            pos_counts[cat] += 1
        else:
            failures.append(f"Positive check failed for {item['id']} ({cat}) with response {gold_resp!r}")

        if not is_correct(item, "zzzz qqqq"):
            neg_passed += 1
        else:
            failures.append(f"Negative check failed for {item['id']} ({cat}) with 'zzzz qqqq'")

    for cat in ("math", "easy_fact", "doc_qa", "high_risk"):
        print(f"Positive {cat}: {pos_counts[cat]}/{total_counts[cat]} passed")
    print(f"Negative ('zzzz qqqq' -> False): {neg_passed}/{len(dataset)} passed")

    if failures:
        for err in failures:
            print(f"[FAIL] {err}")
        return False
    return True


if __name__ == "__main__":
    try:
        run_part_a()
        part_b_ok = run_part_b()
    except AssertionError as exc:
        print(f"\nOVERALL: FAIL ({exc})")
        sys.exit(1)

    if not part_b_ok:
        print("\nOVERALL: FAIL")
        sys.exit(1)

    print("\nOVERALL: PASS")
