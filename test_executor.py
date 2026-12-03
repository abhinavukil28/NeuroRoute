"""Run NeuroRoute end to end on the demo queries."""

import json
from pathlib import Path

from executor import run_neuroroute
from scoring import is_correct


def main() -> None:
    """Execute and score each example in eval/demo_queries.json."""
    dataset_path = Path(__file__).resolve().parent / "eval" / "demo_queries.json"
    with dataset_path.open("r", encoding="utf-8") as file:
        items = json.load(file)

    for item in items:
        result = run_neuroroute(item["query"])
        correct = is_correct(item, result["answer_text"])
        answer_preview = result["answer_text"].replace("\n", " ")[:120]
        print(
            f"id: {item['id']} | category: {item['category']} | "
            f"plan_nodes: {result['plan_nodes']} | correct: {correct} | "
            f"total_latency_s: {result['total_latency_s']:.4f} | "
            f"total_cost_usd: {result['total_cost_usd']:.8f} | "
            f"answer: {answer_preview}"
        )


if __name__ == "__main__":
    main()
