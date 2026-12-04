"""Evaluate NeuroRoute, saving resumable results and comparison summaries."""

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from tqdm import tqdm

import confidence as confidence_module
import config
import executor as executor_module
import llm as llm_module
import planner as planner_module
import tools as tools_module
from executor import run_neuroroute
from scoring import is_correct


_ROOT = Path(__file__).resolve().parent
_CATEGORIES = ("easy_fact", "math", "doc_qa", "high_risk")
_BASELINE_NAMES = (
    "always_small",
    "always_large_fallback",
    "always_medium",
    "always_large",
    "always_rag_medium",
    "always_everything",
)
_ALL_TIERS = {**config.TIERS, "large_fallback": config.FALLBACK_LARGE}
_MIN_GAP_S = {"gemini": 7.0, "groq": 2.0}
_LAST_LIVE_CALL: dict[str, float] = {}
_ORIGINAL_CALL_MODEL = llm_module.call_model


def _paced_call_model(
    tier: str,
    prompt: str,
    system: str | None = None,
    max_tokens: int = 4096,
) -> dict:
    """Throttle only uncached model requests, using the tier's provider."""
    tier_config = _ALL_TIERS[tier]
    provider = tier_config["provider"]
    cache_key = llm_module._make_cache_key(
        tier, tier_config["model"], system, prompt, max_tokens
    )
    cache_path = llm_module.CACHE_DIR / f"{cache_key}.json"
    is_cached = cache_path.exists()

    if not is_cached:
        gap = _MIN_GAP_S.get(provider, 0.0)
        previous_call = _LAST_LIVE_CALL.get(provider)
        if previous_call is not None:
            remaining = gap - (time.monotonic() - previous_call)
            if remaining > 0:
                time.sleep(remaining)

    try:
        return _ORIGINAL_CALL_MODEL(tier, prompt, system, max_tokens)
    finally:
        if not is_cached:
            _LAST_LIVE_CALL[provider] = time.monotonic()


def _install_call_pacing() -> None:
    """Apply the evaluator's provider pacing to every call_model user."""
    for module in (
        llm_module,
        executor_module,
        planner_module,
        confidence_module,
        tools_module,
    ):
        module.call_model = _paced_call_model


def _select_items(dataset: list[dict], per_category: int | None) -> list[dict]:
    """Return all examples or the first N examples from each category."""
    if per_category is None:
        return dataset
    if per_category < 0:
        raise ValueError("--per-category must be non-negative.")

    counts = {category: 0 for category in _CATEGORIES}
    selected = []
    for item in dataset:
        category = item["category"]
        if category in counts and counts[category] < per_category:
            selected.append(item)
            counts[category] += 1
    return selected


def _atomic_write_json(path: Path, data: object) -> None:
    """Write JSON to a temporary sibling file and replace the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temp_path.replace(path)


def _record_for_item(item: dict, result: dict) -> dict:
    """Create the stable JSON record for one successfully executed item."""
    return {
        "id": item["id"],
        "category": item["category"],
        "query": item["query"],
        "plan_nodes": result["plan_nodes"],
        "reason": result["reason"],
        "escalated": result["escalated"],
        "escalation_count": result["escalation_count"],
        "stop_reason": result["stop_reason"],
        "confidence": result["confidence"],
        "confidence_reasons": result["confidence_reasons"],
        "tiers_used": result["tiers_used"],
        "retrieved_ids": result["retrieved_ids"],
        "answer_text": result["answer_text"],
        "correct": is_correct(item, result["answer_text"]),
        "total_latency_s": result["total_latency_s"],
        "total_cost_usd": result["total_cost_usd"],
        "total_in_tokens": result["total_in_tokens"],
        "total_out_tokens": result["total_out_tokens"],
        "steps": result["steps"],
        "error": None,
    }


def _error_record(item: dict, error: Exception) -> dict:
    """Create a complete record when processing an item fails."""
    return {
        "id": item["id"],
        "category": item["category"],
        "query": item["query"],
        "plan_nodes": [],
        "reason": None,
        "escalated": False,
        "escalation_count": 0,
        "stop_reason": "error",
        "confidence": 0.0,
        "confidence_reasons": [],
        "tiers_used": [],
        "retrieved_ids": [],
        "answer_text": "",
        "correct": False,
        "total_latency_s": 0.0,
        "total_cost_usd": 0.0,
        "total_in_tokens": 0,
        "total_out_tokens": 0,
        "steps": [],
        "error": str(error),
    }


def _ordered_records(items: list[dict], records_by_id: dict[str, dict]) -> list[dict]:
    """Order selected records like the dataset and preserve other saved rows."""
    selected_ids = {item["id"] for item in items}
    records = [
        records_by_id[item["id"]]
        for item in items
        if item["id"] in records_by_id
    ]
    records.extend(
        record
        for item_id, record in records_by_id.items()
        if item_id not in selected_ids
    )
    return records


def _summarize(records: list[dict]) -> dict:
    """Calculate overall, per-category, cost, latency, and route metrics."""
    total = len(records)
    correct = sum(bool(record["correct"]) for record in records)
    latencies = [record["total_latency_s"] for record in records]
    costs = [record["total_cost_usd"] for record in records]
    route_counts = Counter(
        " -> ".join(record["plan_nodes"]) or "(no plan)"
        for record in records
    )

    by_category = {}
    for category in _CATEGORIES:
        category_records = [
            record for record in records if record["category"] == category
        ]
        category_total = len(category_records)
        category_correct = sum(
            bool(record["correct"]) for record in category_records
        )
        by_category[category] = {
            "correct": category_correct,
            "total": category_total,
            "accuracy_pct": (
                100.0 * category_correct / category_total if category_total else 0.0
            ),
        }

    return {
        "overall": {
            "correct": correct,
            "total": total,
            "accuracy_pct": 100.0 * correct / total if total else 0.0,
        },
        "by_category": by_category,
        "avg_latency_s": sum(latencies) / total if total else 0.0,
        "median_latency_s": statistics.median(latencies) if latencies else 0.0,
        "total_cost_usd": sum(costs),
        "avg_cost_usd": sum(costs) / total if total else 0.0,
        "escalated": sum(bool(record["escalated"]) for record in records),
        "escalation_rate_pct": (
            100.0 * sum(bool(record["escalated"]) for record in records) / total
            if total
            else 0.0
        ),
        "errors": sum(record["error"] is not None for record in records),
        "route_distribution": dict(route_counts),
    }


def _print_summary(summary: dict) -> None:
    """Print NeuroRoute accuracy, latency, cost, escalation, and routes."""
    overall = summary["overall"]
    print(f"\nNeuroRoute summary ({overall['total']} queries)")
    print(
        f"Overall accuracy: {overall['correct']}/{overall['total']} "
        f"({overall['accuracy_pct']:.1f}%)"
    )
    print("Per-category accuracy:")
    for category in _CATEGORIES:
        result = summary["by_category"][category]
        print(
            f"  {category}: {result['correct']}/{result['total']} "
            f"({result['accuracy_pct']:.1f}%)"
        )
    print(f"Average latency: {summary['avg_latency_s']:.3f}s")
    print(f"Median latency: {summary['median_latency_s']:.3f}s")
    print(f"Total cost: ${summary['total_cost_usd']:.6f}")
    print(f"Average cost per query: ${summary['avg_cost_usd']:.6f}")
    print(
        f"Escalation rate: {summary['escalated']}/{overall['total']} "
        f"({summary['escalation_rate_pct']:.1f}%)"
    )
    print("Route distribution:")
    for route, count in sorted(summary["route_distribution"].items()):
        print(f"  {route}: {count}")
    print(f"Errors: {summary['errors']}")


def _comparison_rows(neuroroute_summary: dict, baseline_summary: dict) -> list[list[str]]:
    """Format the six baseline summaries and NeuroRoute for one table."""
    baseline_pipelines = baseline_summary["pipelines"]
    rows = []
    for name in _BASELINE_NAMES:
        pipeline = baseline_pipelines[name]
        rows.append(
            [
                name,
                f"{pipeline['overall']['accuracy_pct']:.1f}%",
                *[
                    f"{pipeline['by_category'][category]['accuracy_pct']:.1f}%"
                    for category in _CATEGORIES
                ],
                f"{pipeline['avg_latency_s']:.3f}",
                f"${pipeline['total_cost_usd']:.6f}",
            ]
        )

    rows.append(
        [
            "neuroroute",
            f"{neuroroute_summary['overall']['accuracy_pct']:.1f}%",
            *[
                f"{neuroroute_summary['by_category'][category]['accuracy_pct']:.1f}%"
                for category in _CATEGORIES
            ],
            f"{neuroroute_summary['avg_latency_s']:.3f}",
            f"${neuroroute_summary['total_cost_usd']:.6f}",
        ]
    )
    return rows


def _print_comparison(rows: list[list[str]]) -> None:
    """Print the unified baseline and NeuroRoute comparison table."""
    headers = [
        "Pipeline",
        "Overall",
        "easy_fact",
        "math",
        "doc_qa",
        "high_risk",
        "Avg Latency (s)",
        "Total Cost ($)",
    ]
    widths = [
        max(len(header), *(len(row[index]) for row in rows))
        for index, header in enumerate(headers)
    ]
    row_format = "  ".join(f"{{:<{width}}}" for width in widths)
    print("\nBaseline comparison")
    print(row_format.format(*headers))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print(row_format.format(*row))


def main() -> None:
    """Run the selected dataset, resume completed items, and print summaries."""
    parser = argparse.ArgumentParser(description="Evaluate NeuroRoute.")
    parser.add_argument(
        "--per-category",
        type=int,
        default=None,
        help="Run the first N items from each category and save under results/smoke/.",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.70,
        help="Confidence threshold used for automatic escalation.",
    )
    parser.add_argument(
        "--use-llm-judge",
        action="store_true",
        help="Use the optional LLM confidence judge.",
    )
    args = parser.parse_args()

    dataset_path = _ROOT / "eval" / "dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    items = _select_items(dataset, args.per_category)
    outdir = _ROOT / ("results/smoke" if args.per_category is not None else "results")
    results_path = outdir / "neuroroute_results.json"
    outdir.mkdir(parents=True, exist_ok=True)

    records_by_id = {}
    if results_path.exists():
        existing_records = json.loads(results_path.read_text(encoding="utf-8"))
        records_by_id = {record["id"]: record for record in existing_records}
    completed_ids = {
        record_id
        for record_id, record in records_by_id.items()
        if record.get("error") is None
    }
    skipped = sum(item["id"] in completed_ids for item in items)
    print(f"Skipping {skipped} completed items.")

    _install_call_pacing()
    for item in tqdm(items, desc="NeuroRoute"):
        if item["id"] in completed_ids:
            continue
        try:
            result = run_neuroroute(
                item["query"],
                conf_threshold=args.conf_threshold,
                use_llm_judge=args.use_llm_judge,
            )
            record = _record_for_item(item, result)
        except Exception as exc:
            record = _error_record(item, exc)
            print(f"[ERROR] {item['id']}: {exc}")

        records_by_id[item["id"]] = record
        _atomic_write_json(
            results_path,
            _ordered_records(items, records_by_id),
        )

    selected_records = [
        records_by_id[item["id"]]
        for item in items
        if item["id"] in records_by_id
    ]
    summary = _summarize(selected_records)
    _print_summary(summary)

    baseline_summary_path = _ROOT / "results" / "summary.json"
    baseline_summary = None
    if args.per_category is None and baseline_summary_path.exists():
        baseline_summary = json.loads(
            baseline_summary_path.read_text(encoding="utf-8")
        )
        rows = _comparison_rows(summary, baseline_summary)
        _print_comparison(rows)

    if args.per_category is None and len(dataset) == 100:
        _atomic_write_json(
            outdir / "final_comparison.json",
            {
                "neuroroute": summary,
                "baselines": baseline_summary["pipelines"]
                if baseline_summary is not None
                else None,
            },
        )


if __name__ == "__main__":
    main()
