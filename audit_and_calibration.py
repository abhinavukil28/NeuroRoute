"""Offline latency, calibration, and manual-scorer audit."""

import json
import random
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CATEGORIES = ("easy_fact", "math", "doc_qa", "high_risk")
BASELINE_NAMES = (
    "always_small",
    "always_large_fallback",
    "always_medium",
    "always_large",
    "always_rag_medium",
    "always_everything",
)


def load_json(path):
    """Load a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def percentile_95(values):
    """Return the requested nearest-index 95th percentile."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(0.95 * (len(ordered) - 1))
    return ordered[index]


def summarize_neuroroute(records, heldout_ids):
    """Summarize NeuroRoute records on the exact held-out IDs."""
    selected = [record for record in records if record["id"] in heldout_ids]
    latencies = [record["total_latency_s"] for record in selected]
    correct = sum(bool(record["correct"]) for record in selected)
    total = len(selected)
    escalated = sum(bool(record["escalated"]) for record in selected)
    accuracy = 100.0 * correct / total if total else 0.0
    return {
        "name": "neuroroute",
        "accuracy_pct": accuracy,
        "total_cost_usd": sum(record["total_cost_usd"] for record in selected),
        "escalation_rate_pct": 100.0 * escalated / total if total else 0.0,
        "avg_latency_s": sum(latencies) / total if total else 0.0,
        "median_latency_s": statistics.median(latencies) if latencies else 0.0,
        "p95_latency_s": percentile_95(latencies),
    }


def summarize_baseline(records, heldout_ids, name):
    """Summarize one baseline on the exact held-out IDs."""
    selected = [record for record in records if record["id"] in heldout_ids]
    latencies = [record["latency_s"] for record in selected]
    correct = sum(bool(record["correct"]) for record in selected)
    total = len(selected)
    accuracy = 100.0 * correct / total if total else 0.0
    return {
        "name": name,
        "accuracy_pct": accuracy,
        "total_cost_usd": sum(record["cost_usd"] for record in selected),
        "escalation_rate_pct": 0.0,
        "avg_latency_s": sum(latencies) / total if total else 0.0,
        "median_latency_s": statistics.median(latencies) if latencies else 0.0,
        "p95_latency_s": percentile_95(latencies),
    }


def print_latency_table(rows):
    """Print the held-out latency and performance table."""
    print("\n40-Item Held-Out Latency Table")
    headers = [
        "Pipeline",
        "Accuracy",
        "Avg Lat",
        "Med Lat",
        "P95 Lat",
        "Total Cost",
        "Escalation",
    ]
    formatted = []
    for row in rows:
        name = (
            "always_everything (oracle)"
            if row["name"] == "always_everything"
            else row["name"]
        )
        formatted.append([
            name,
            f"{row['accuracy_pct']:.1f}%",
            f"{row['avg_latency_s']:.3f}s",
            f"{row['median_latency_s']:.3f}s",
            f"{row['p95_latency_s']:.3f}s",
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


def calibration_buckets(records):
    """Group confidence values into Low, Medium, and High buckets."""
    buckets = {
        "Low": [],
        "Medium": [],
        "High": [],
    }
    for record in records:
        confidence = float(record["confidence"])
        if confidence < 0.70:
            bucket = "Low"
        elif confidence < 0.90:
            bucket = "Medium"
        else:
            bucket = "High"
        buckets[bucket].append(record)

    summary = {}
    for name in ("Low", "Medium", "High"):
        bucket_records = buckets[name]
        count = len(bucket_records)
        correct_count = sum(bool(record["correct"]) for record in bucket_records)
        summary[name] = {
            "count": count,
            "correct_count": correct_count,
            "accuracy_pct": (
                100.0 * correct_count / count if count else 0.0
            ),
            "avg_confidence": (
                sum(float(record["confidence"]) for record in bucket_records)
                / count
                if count
                else 0.0
            ),
        }
    return summary


def print_calibration(label, buckets):
    """Print calibration bucket metrics."""
    print(f"\nConfidence Calibration ({label})")
    print("Bucket  Count  Correct  Accuracy  Avg Confidence")
    for name in ("Low", "Medium", "High"):
        row = buckets[name]
        print(
            f"{name:<6} "
            f"{row['count']:>5} "
            f"{row['correct_count']:>7} "
            f"{row['accuracy_pct']:>8.1f}% "
            f"{row['avg_confidence']:>15.3f}"
        )


def gold_answer(item):
    """Return a clean printable gold answer from a dataset item."""
    if item.get("answers"):
        return " | ".join(str(answer) for answer in item["answers"])
    if item.get("must_include_any"):
        return " | ".join(str(answer) for answer in item["must_include_any"])
    return ""


def sample_manual_audit(dataset, heldout_records):
    """Stratify a reproducible 20-item audit sample."""
    desired = {
        "easy_fact": 6,
        "math": 6,
        "doc_qa": 5,
        "high_risk": 3,
    }
    rng = random.Random(42)
    item_by_id = {item["id"]: item for item in dataset}
    record_by_id = {record["id"]: record for record in heldout_records}
    selected = []

    for category in CATEGORIES:
        category_records = [
            record for record in heldout_records
            if record["category"] == category
        ]
        rng.shuffle(category_records)
        selected.extend(category_records[:desired[category]])

    rng.shuffle(selected)
    audit = []
    for record in selected:
        item = item_by_id[record["id"]]
        audit.append({
            "id": record["id"],
            "category": record["category"],
            "auto_correct": bool(record["correct"]),
            "gold_answer": gold_answer(item),
            "model_answer": str(record["answer_text"]).replace("\n", " ")[:140],
            "query": str(item["query"]).replace("\n", " ")[:90],
        })

    return audit


def print_manual_audit(audit):
    """Print the 20-item manual scorer audit."""
    print("\n20-Item Manual Scorer Audit")
    for index, row in enumerate(audit, start=1):
        print(
            f"{index}. id: {row['id']} | category: {row['category']} | "
            f"auto_correct: {row['auto_correct']}"
        )
        print(f"   gold_answer: {row['gold_answer']}")
        print(f"   model_answer: {row['model_answer']}")
        print(f"   query: {row['query']}")


def main():
    """Run all audit calculations without making any API calls."""
    split = load_json(ROOT / "results" / "split_60_40.json")
    heldout_ids = set(split["heldout_set"])
    heldout_records = load_json(ROOT / "results" / "heldout_neuroroute.json")
    full_records = load_json(ROOT / "results" / "neuroroute_results.json")

    latency_rows = [summarize_neuroroute(full_records, heldout_ids)]
    for name in BASELINE_NAMES:
        records = load_json(ROOT / "results" / f"baseline_{name}.json")
        latency_rows.append(summarize_baseline(records, heldout_ids, name))
    print_latency_table(latency_rows)

    full_calibration = calibration_buckets(full_records)
    heldout_calibration = calibration_buckets(heldout_records)
    print_calibration("all 100 items", full_calibration)
    print_calibration("40 held-out items", heldout_calibration)

    dataset = load_json(ROOT / "eval" / "dataset.json")
    audit = sample_manual_audit(dataset, heldout_records)
    print_manual_audit(audit)

    output = {
        "latency_table": latency_rows,
        "calibration_all_100": full_calibration,
        "calibration_heldout_40": heldout_calibration,
        "manual_scorer_audit_20": audit,
    }
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "day4_audit.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
