"""Honest 60/40 tuning and held-out NeuroRoute evaluation."""

import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

from tqdm import tqdm

import config
import confidence as confidence_module
import executor as executor_module
import llm as llm_module
import planner as planner_module
import tools as tools_module
from executor import run_neuroroute
from scoring import is_correct


ROOT = Path(__file__).resolve().parent
CATEGORIES = ("easy_fact", "math", "doc_qa", "high_risk")
THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
BASELINE_NAMES = (
    "always_small",
    "always_large_fallback",
    "always_medium",
    "always_large",
    "always_rag_medium",
    "always_everything",
)
ALL_TIERS = {**config.TIERS, "large_fallback": config.FALLBACK_LARGE}
MIN_GAP = {"gemini": 7.0, "groq": 2.0}
LAST_LIVE_CALL = {}
ORIGINAL_CALL_MODEL = llm_module.call_model


def paced_call_model(tier, prompt, system=None, max_tokens=4096):
    """Throttle uncached LLM calls while preserving llm.py caching."""
    tier_config = ALL_TIERS[tier]
    provider = tier_config["provider"]
    cache_key = llm_module._make_cache_key(
        tier, tier_config["model"], system, prompt, max_tokens
    )
    cache_path = llm_module.CACHE_DIR / f"{cache_key}.json"
    cached = cache_path.exists()

    if not cached:
        gap = MIN_GAP.get(provider, 0.0)
        previous = LAST_LIVE_CALL.get(provider)
        if previous is not None:
            remaining = gap - (time.monotonic() - previous)
            if remaining > 0:
                time.sleep(remaining)

    try:
        return ORIGINAL_CALL_MODEL(tier, prompt, system, max_tokens)
    finally:
        if not cached:
            LAST_LIVE_CALL[provider] = time.monotonic()


def install_pacing():
    """Patch call_model imports used by all in-repository model callers."""
    for module in (
        llm_module,
        executor_module,
        planner_module,
        confidence_module,
        tools_module,
    ):
        module.call_model = paced_call_model


def atomic_write(path, data):
    """Write JSON atomically through a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temp_path.replace(path)


def make_split(dataset, demos):
    """Create a reproducible stratified 60/40 split."""
    dataset_ids = {item["id"] for item in dataset}
    demo_ids = {item["id"] for item in demos}
    if dataset_ids & demo_ids:
        raise RuntimeError("Dataset and demo query IDs overlap.")

    rng = random.Random(42)
    tuning_ids = []
    heldout_ids = []
    tuning_items = []
    heldout_items = []

    for category in CATEGORIES:
        category_items = [item for item in dataset if item["category"] == category]
        rng.shuffle(category_items)
        tuning_count = int(len(category_items) * 0.60)
        tuning_items.extend(category_items[:tuning_count])
        heldout_items.extend(category_items[tuning_count:])
        tuning_ids.extend(item["id"] for item in category_items[:tuning_count])
        heldout_ids.extend(item["id"] for item in category_items[tuning_count:])

    rng.shuffle(tuning_items)
    rng.shuffle(heldout_items)
    return tuning_items, heldout_items, tuning_ids, heldout_ids


def run_items(items, threshold):
    """Run NeuroRoute across items and collect basic result records."""
    records = []
    for item in tqdm(items, desc=f"t={threshold:.2f}", leave=True):
        result = run_neuroroute(
            item["query"],
            conf_threshold=threshold,
        )
        record = {
            "id": item["id"],
            "category": item["category"],
            "answer_text": result["answer_text"],
            "correct": is_correct(item, result["answer_text"]),
            "escalated": result["escalated"],
            "escalation_count": result["escalation_count"],
            "total_latency_s": result["total_latency_s"],
            "total_cost_usd": result["total_cost_usd"],
            "confidence": result["confidence"],
            "stop_reason": result["stop_reason"],
            "plan_nodes": result["plan_nodes"],
            "steps": result["steps"],
        }
        records.append(record)
    return records


def summarize_tuning(records, threshold):
    """Compute tuning sweep metrics."""
    correct_count = sum(record["correct"] for record in records)
    total = len(records)
    accuracy_pct = 100.0 * correct_count / total if total else 0.0
    total_cost = sum(record["total_cost_usd"] for record in records)
    avg_latency = (
        sum(record["total_latency_s"] for record in records) / total
        if total
        else 0.0
    )
    escalated = sum(record["escalated"] for record in records)
    escalation_rate_pct = 100.0 * escalated / total if total else 0.0
    return {
        "conf_threshold": threshold,
        "correct_count": correct_count,
        "total": total,
        "accuracy_pct": round(accuracy_pct, 1),
        "total_cost_usd": round(total_cost, 8),
        "avg_latency_s": round(avg_latency, 4),
        "escalation_rate_pct": round(escalation_rate_pct, 1),
        "utility": round(accuracy_pct - 200 * total_cost, 3),
    }


def summarize_baseline(records, heldout_ids, name):
    """Summarize one baseline's exact held-out records."""
    selected = [record for record in records if record["id"] in heldout_ids]
    total = len(selected)
    correct = sum(bool(record["correct"]) for record in selected)
    by_category = {}
    for category in CATEGORIES:
        category_records = [
            record for record in selected if record["category"] == category
        ]
        category_correct = sum(
            bool(record["correct"]) for record in category_records
        )
        category_total = len(category_records)
        by_category[category] = {
            "correct": category_correct,
            "total": category_total,
            "accuracy_pct": (
                100.0 * category_correct / category_total
                if category_total
                else 0.0
            ),
        }

    return {
        "name": name,
        "oracle": name == "always_everything",
        "correct_count": correct,
        "total": total,
        "accuracy_pct": 100.0 * correct / total if total else 0.0,
        "by_category": by_category,
        "avg_latency_s": (
            sum(record["latency_s"] for record in selected) / total
            if total
            else 0.0
        ),
        "total_cost_usd": sum(record["cost_usd"] for record in selected),
        "escalation_rate_pct": 0.0,
    }


def summarize_heldout(records, item_by_id):
    """Compute held-out NeuroRoute summary and category metrics."""
    total = len(records)
    correct = sum(record["correct"] for record in records)
    by_category = {}
    for category in CATEGORIES:
        category_records = [
            record for record in records
            if item_by_id[record["id"]]["category"] == category
        ]
        category_correct = sum(record["correct"] for record in category_records)
        category_total = len(category_records)
        by_category[category] = {
            "correct": category_correct,
            "total": category_total,
            "accuracy_pct": (
                100.0 * category_correct / category_total
                if category_total
                else 0.0
            ),
        }
    return {
        "correct_count": correct,
        "total": total,
        "accuracy_pct": 100.0 * correct / total if total else 0.0,
        "by_category": by_category,
        "avg_latency_s": (
            sum(record["total_latency_s"] for record in records) / total
            if total
            else 0.0
        ),
        "total_cost_usd": sum(record["total_cost_usd"] for record in records),
        "escalation_rate_pct": (
            100.0 * sum(record["escalated"] for record in records) / total
            if total
            else 0.0
        ),
    }


def classify_escalations(heldout_items, best_records, initial_records):
    """Classify each best-threshold escalation relative to its initial answer."""
    initial_by_id = {record["id"]: record for record in initial_records}
    outcome_counts = Counter()
    details = {}

    for record in best_records:
        if not record["escalated"]:
            continue
        initial = initial_by_id[record["id"]]
        initial_right = initial["correct"]
        final_right = record["correct"]
        if not initial_right and final_right:
            outcome = "fixed_wrong_answer"
        elif initial_right and final_right:
            outcome = "extra_cost_already_right"
        elif not initial_right and not final_right:
            outcome = "still_wrong"
        else:
            outcome = "broke_right_answer"
        outcome_counts[outcome] += 1
        details[record["id"]] = outcome

    return {
        "escalated_items": sum(record["escalated"] for record in best_records),
        "outcomes": dict(outcome_counts),
        "details": details,
    }


def print_tuning_table(sweep):
    """Print the threshold sweep table."""
    print("\n60-Question Tuning Sweep")
    headers = [
        "Threshold",
        "Accuracy",
        "Cost",
        "Avg Latency",
        "Escalation",
        "Utility",
    ]
    rows = [
        [
            f"{row['conf_threshold']:.2f}",
            f"{row['correct_count']}/{row['total']} ({row['accuracy_pct']:.1f}%)",
            f"${row['total_cost_usd']:.6f}",
            f"{row['avg_latency_s']:.3f}s",
            f"{row['escalation_rate_pct']:.1f}%",
            f"{row['utility']:.3f}",
        ]
        for row in sweep
    ]
    widths = [
        max(len(header), *(len(row[index]) for row in rows))
        for index, header in enumerate(headers)
    ]
    row_format = "  ".join(f"{{:<{width}}}" for width in widths)
    print(row_format.format(*headers))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print(row_format.format(*row))


def print_comparison_table(rows):
    """Print the fair 40-item held-out comparison table."""
    print("\n40-Question Held-Out Comparison")
    headers = [
        "Pipeline",
        "Overall",
        "Easy Fact",
        "Math",
        "Doc QA",
        "High Risk",
        "Avg Latency",
        "Total Cost",
        "Escalation",
    ]
    formatted = []
    for row in rows:
        name = f"{row['name']} (oracle)" if row["oracle"] else row["name"]
        formatted.append([
            name,
            f"{row['correct_count']}/{row['total']} ({row['accuracy_pct']:.1f}%)",
            f"{row['by_category']['easy_fact']['accuracy_pct']:.1f}%",
            f"{row['by_category']['math']['accuracy_pct']:.1f}%",
            f"{row['by_category']['doc_qa']['accuracy_pct']:.1f}%",
            f"{row['by_category']['high_risk']['accuracy_pct']:.1f}%",
            f"{row['avg_latency_s']:.3f}s",
            f"${row['total_cost_usd']:.6f}",
            f"{row['escalation_rate_pct']:.1f}%",
        ])
    widths = [
        max(len(header), *(len(row[index]) for row in formatted))
        for index, header in enumerate(headers)
    ]
    row_format = "  ".join(f"{{:<{width}}}" for width in widths)
    print(row_format.format(*headers))
    print("  ".join("-" * width for width in widths))
    for row in formatted:
        print(row_format.format(*row))


def print_escalation_audit(audit, best_threshold):
    """Print the escalation outcome breakdown."""
    print("\nEscalation Outcome Breakdown")
    print(f"Best threshold: {best_threshold:.2f}")
    print(f"Escalated held-out items: {audit['escalated_items']}")
    for outcome in (
        "fixed_wrong_answer",
        "extra_cost_already_right",
        "still_wrong",
        "broke_right_answer",
    ):
        print(f"{outcome}: {audit['outcomes'].get(outcome, 0)}")


def main():
    """Run tuning, held-out evaluation, and baseline comparison."""
    install_pacing()
    dataset = json.loads(
        (ROOT / "eval" / "dataset.json").read_text(encoding="utf-8")
    )
    demos = json.loads(
        (ROOT / "eval" / "demo_queries.json").read_text(encoding="utf-8")
    )
    tuning_items, heldout_items, tuning_ids, heldout_ids = make_split(
        dataset, demos
    )
    atomic_write(
        ROOT / "results" / "split_60_40.json",
        {
            "seed": 42,
            "tuning_set": tuning_ids,
            "heldout_set": heldout_ids,
        },
    )

    sweep = []
    tuning_results = {}
    for threshold in THRESHOLDS:
        records = run_items(tuning_items, threshold)
        tuning_results[threshold] = records
        sweep.append(summarize_tuning(records, threshold))

    best_threshold = max(sweep, key=lambda row: row["utility"])["conf_threshold"]
    print(f"\nBest tuning threshold: {best_threshold:.2f}")
    print_tuning_table(sweep)

    heldout_records = run_items(heldout_items, best_threshold)
    atomic_write(
        ROOT / "results" / "heldout_neuroroute.json",
        heldout_records,
    )

    initial_records = run_items(heldout_items, 0.0)
    audit = classify_escalations(
        heldout_items,
        heldout_records,
        initial_records,
    )

    heldout_id_set = set(heldout_ids)
    item_by_id = {item["id"]: item for item in heldout_items}
    heldout_summary = summarize_heldout(heldout_records, item_by_id)

    comparison_rows = [heldout_summary | {"name": "neuroroute", "oracle": False}]
    for name in BASELINE_NAMES:
        baseline_path = ROOT / "results" / f"baseline_{name}.json"
        baseline_records = json.loads(
            baseline_path.read_text(encoding="utf-8")
        )
        comparison_rows.append(
            summarize_baseline(
                baseline_records,
                heldout_id_set,
                name,
            )
        )

    print_comparison_table(comparison_rows)
    print_escalation_audit(audit, best_threshold)

    output = {
        "seed": 42,
        "tuning_set_ids": tuning_ids,
        "heldout_set_ids": heldout_ids,
        "tuning_sweep": sweep,
        "best_threshold": best_threshold,
        "heldout_neuroroute": heldout_summary,
        "baseline_heldout_comparison": [
            {
                key: value
                for key, value in row.items()
                if key != "oracle"
            }
            for row in comparison_rows
        ],
        "escalation_outcome_breakdown": audit,
    }
    atomic_write(
        ROOT / "results" / "tuning_and_heldout.json",
        output,
    )


if __name__ == "__main__":
    main()
