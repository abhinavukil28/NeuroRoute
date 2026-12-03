"""Print planner estimates and generated plans for demo queries."""

import json
from pathlib import Path

from planner import estimate_complexity, generate_plan


def main() -> None:
    """Run the planner on every example in eval/demo_queries.json."""
    dataset_path = Path(__file__).resolve().parent / "eval" / "demo_queries.json"
    with dataset_path.open("r", encoding="utf-8") as file:
        items = json.load(file)

    for item in items:
        estimate = estimate_complexity(item["query"])
        plan = generate_plan(estimate)
        print(f"id: {item['id']}")
        print(f"category: {item['category']}")
        print(f"query: {item['query']}")
        print(
            "estimate: "
            f"query_type={estimate['query_type']}, "
            f"risk_level={estimate['risk_level']}, "
            f"needs_retrieval={estimate['needs_retrieval']}, "
            f"needs_calculator={estimate['needs_calculator']}"
        )
        print(f"nodes: {plan['nodes']}")
        print(f"reason: {plan['reason']}")
        print()


if __name__ == "__main__":
    main()
