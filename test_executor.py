"""Run NeuroRoute end to end on the demo queries."""

import json
from pathlib import Path

from executor import run_neuroroute
from scoring import is_correct


def main() -> None:
    """Execute and score the demo queries plus one forced-escalation check."""
    dataset_path = Path(__file__).resolve().parent / "eval" / "demo_queries.json"
    with dataset_path.open("r", encoding="utf-8") as file:
        items = json.load(file)

    for item in items:
        result = run_neuroroute(item["query"], conf_threshold=0.70)
        correct = is_correct(item, result["answer_text"])
        answer_preview = result["answer_text"].replace("\n", " ")[:100]
        print(
            f"id: {item['id']} | category: {item['category']} | "
            f"plan_nodes: {result['plan_nodes']} | "
            f"escalated: {result['escalated']} | "
            f"tiers_used: {result['tiers_used']} | "
            f"confidence: {result['confidence']} | "
            f"stop_reason: {result['stop_reason']} | correct: {correct} | "
            f"total_latency_s: {result['total_latency_s']:.4f} | "
            f"total_cost_usd: {result['total_cost_usd']:.8f} | "
            f"answer: {answer_preview}"
        )

    forced_query = "Is 17 an even number?"
    forced_result = run_neuroroute(forced_query, conf_threshold=0.90)
    print(
        f"forced_escalation_check: query: {forced_query} | "
        f"escalated: {forced_result['escalated']} | "
        f"tiers_used: {forced_result['tiers_used']} | "
        f"confidence: {forced_result['confidence']} | "
        f"stop_reason: {forced_result['stop_reason']}"
    )


if __name__ == "__main__":
    main()
