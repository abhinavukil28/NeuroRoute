"""Run baseline LLM pipelines on the NeuroRoute evaluation dataset."""

import argparse
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

from tqdm import tqdm

from config import FALLBACK_LARGE, TIERS
from llm import call_model
from prompts import SYSTEM_PROMPT, make_prompt
from retrieval import format_context, retrieve
from scoring import is_correct

ALL_TIERS = {**TIERS, "large_fallback": FALLBACK_LARGE}
MIN_GAP = {"gemini": 7.0, "groq": 2.5}
CATEGORIES = ("easy_fact", "math", "doc_qa", "high_risk")
PIPELINE_NAMES = ("always_small", "always_medium", "always_large", "always_everything")

_last_live_call: dict[str, float] = {}
_live_call_count = 0


def _atomic_write_json(path: Path, data: object) -> None:
    """Write JSON to a temp file in the same directory and atomically rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _call_with_throttle(tier: str, prompt: str, system: str = SYSTEM_PROMPT) -> dict:
    """Call call_model() and enforce per-provider MIN_GAP after live (non-cached) calls."""
    global _live_call_count
    provider = ALL_TIERS[tier]["provider"]
    res = call_model(tier=tier, prompt=prompt, system=system)

    if not res["cached"]:
        _live_call_count += 1
        gap = MIN_GAP.get(provider, 0.0)
        now = time.monotonic()
        if provider in _last_live_call:
            remaining = gap - (now - _last_live_call[provider])
            if remaining > 0:
                time.sleep(remaining)
        _last_live_call[provider] = time.monotonic()

    return res


def _run_plain(item: dict, pipeline_name: str, tier: str) -> dict:
    """Run a single-call baseline pipeline without document context."""
    prompt = make_prompt(item, include_context=False)
    res = _call_with_throttle(tier, prompt, system=SYSTEM_PROMPT)
    answer_text = res["text"]
    return {
        "id": item["id"],
        "category": item["category"],
        "pipeline": pipeline_name,
        "answer_text": answer_text,
        "correct": is_correct(item, answer_text),
        "latency_s": res["latency_s"],
        "cost_usd": res["cost_usd"],
        "in_tokens": res["in_tokens"],
        "out_tokens": res["out_tokens"],
        "calls": 1,
        "tiers_used": [tier],
        "cached_all": bool(res["cached"]),
        "error": None,
    }


def always_small(item: dict) -> dict:
    """Always route to the small tier without context."""
    return _run_plain(item, "always_small", "small")


def always_medium(item: dict) -> dict:
    """Always route to the medium tier without context."""
    return _run_plain(item, "always_medium", "medium")


def always_large(item: dict) -> dict:
    """Always route to the large tier without context."""
    return _run_plain(item, "always_large", "large")


def always_large_fallback(item: dict) -> dict:
    """Always route to the large_fallback tier without context."""
    return _run_plain(item, "always_large_fallback", "large_fallback")


def always_everything(item: dict) -> dict:
    """Use large tier with gold context, followed by a large-tier verifier call."""
    first_prompt = make_prompt(item, include_context=True)
    res1 = _call_with_throttle("large", first_prompt, system=SYSTEM_PROMPT)

    # Revised after smoke test: the earlier wording made the verifier strip safety advice.
    verifier_prompt = (
        "Question: "
        + item["query"]
        + ("\n\nContext:\n" + item["context"] if item["context"] else "")
        + "\n\nProposed answer:\n"
        + res1["text"]
        + "\n\nReview the proposed answer. If it is correct and well supported, repeat it unchanged, "
        "including any safety advice or any recommendation to consult a professional. If it is wrong "
        "or unsupported, replace it with a corrected answer. Keep the same format as the proposed "
        "answer: for math problems end with 'Final answer: <number>'; for factual questions give the "
        "short answer phrase. Reply with the answer only, with no commentary about your checking."
    )

    verifier_failed = False
    try:
        res2 = _call_with_throttle("large", verifier_prompt, system=SYSTEM_PROMPT)
        answer_text = res2["text"]
        latency_s = res1["latency_s"] + res2["latency_s"]
        cost_usd = res1["cost_usd"] + res2["cost_usd"]
        in_tokens = res1["in_tokens"] + res2["in_tokens"]
        out_tokens = res1["out_tokens"] + res2["out_tokens"]
        cached_all = bool(res1["cached"]) and bool(res2["cached"])
    except Exception:
        verifier_failed = True
        answer_text = res1["text"]
        latency_s = res1["latency_s"]
        cost_usd = res1["cost_usd"]
        in_tokens = res1["in_tokens"]
        out_tokens = res1["out_tokens"]
        cached_all = bool(res1["cached"])

    return {
        "id": item["id"],
        "category": item["category"],
        "pipeline": "always_everything",
        "answer_text": answer_text,
        "correct": is_correct(item, answer_text),
        "latency_s": latency_s,
        "cost_usd": cost_usd,
        "in_tokens": in_tokens,
        "out_tokens": out_tokens,
        "calls": 2,
        "tiers_used": ["large", "large"],
        "cached_all": cached_all,
        "error": None,
        "verifier_failed": verifier_failed,
    }


def always_rag_medium(item: dict) -> dict:
    """Retrieve context and answer with the medium tier."""
    results = retrieve(item["query"], k=3)
    ctx = format_context(results)
    prompt = (
        "Context:\n"
        + ctx
        + "\n\nQuestion: "
        + item["query"]
        + "\n\nAnswer using the context if relevant."
    )
    res = _call_with_throttle("medium", prompt, system=SYSTEM_PROMPT)
    answer_text = res["text"]
    return {
        "id": item["id"],
        "category": item["category"],
        "pipeline": "always_rag_medium",
        "answer_text": answer_text,
        "correct": is_correct(item, answer_text),
        "latency_s": res["latency_s"],
        "cost_usd": res["cost_usd"],
        "in_tokens": res["in_tokens"],
        "out_tokens": res["out_tokens"],
        "calls": 1,
        "tiers_used": ["medium"],
        "cached_all": bool(res["cached"]),
        "error": None,
    }


PIPELINES = {
    "always_small": always_small,
    "always_medium": always_medium,
    "always_large": always_large,
    "always_large_fallback": always_large_fallback,
    "always_everything": always_everything,
    "always_rag_medium": always_rag_medium,
}


def _load_items(per_category: int | None) -> list[dict]:
    """Load eval/dataset.json, optionally taking the first N items per category."""
    with Path("eval/dataset.json").open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    if per_category is None:
        return dataset

    counts = {cat: 0 for cat in CATEGORIES}
    subset = []
    for item in dataset:
        cat = item["category"]
        if counts.get(cat, 0) < per_category:
            subset.append(item)
            counts[cat] = counts.get(cat, 0) + 1
    return subset


def _run_pipeline(pipeline_name: str, items: list[dict], outdir: Path) -> list[dict]:
    """Run one pipeline over items with resume support and per-item atomic saving."""
    out_path = outdir / f"baseline_{pipeline_name}.json"
    existing_by_id: dict[str, dict] = {}

    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        for rec in loaded:
            if rec.get("error") is None:
                existing_by_id[rec["id"]] = rec

    skipped = sum(1 for item in items if item["id"] in existing_by_id)
    if out_path.exists():
        print(f"[{pipeline_name}] Resuming: skipped {skipped} completed items.")

    fn = PIPELINES[pipeline_name]
    records_by_id = dict(existing_by_id)

    for item in tqdm(items, desc=pipeline_name):
        if item["id"] in existing_by_id:
            continue

        try:
            rec = fn(item)
        except Exception as exc:
            rec = {
                "id": item["id"],
                "category": item["category"],
                "pipeline": pipeline_name,
                "answer_text": "",
                "correct": False,
                "latency_s": 0.0,
                "cost_usd": 0.0,
                "in_tokens": 0,
                "out_tokens": 0,
                "calls": 0,
                "tiers_used": [],
                "cached_all": False,
                "error": str(exc),
            }
            if pipeline_name == "always_everything":
                rec["verifier_failed"] = False

        records_by_id[item["id"]] = rec
        ordered_records = [records_by_id[it["id"]] for it in items if it["id"] in records_by_id]
        _atomic_write_json(out_path, ordered_records)

    return [records_by_id[it["id"]] for it in items if it["id"] in records_by_id]


def _summarize_pipeline(records: list[dict]) -> dict:
    """Compute accuracy, latency, cost, and error summary for one pipeline."""
    total = len(records)
    correct = sum(1 for r in records if r["correct"])
    errors = sum(1 for r in records if r.get("error") is not None)
    latencies = [r["latency_s"] for r in records]
    costs = [r["cost_usd"] for r in records]

    by_category = {}
    for cat in CATEGORIES:
        cat_recs = [r for r in records if r["category"] == cat]
        cat_total = len(cat_recs)
        cat_correct = sum(1 for r in cat_recs if r["correct"])
        by_category[cat] = {
            "correct": cat_correct,
            "total": cat_total,
            "accuracy_pct": (100.0 * cat_correct / cat_total) if cat_total else 0.0,
        }

    return {
        "overall": {
            "correct": correct,
            "total": total,
            "accuracy_pct": (100.0 * correct / total) if total else 0.0,
        },
        "by_category": by_category,
        "avg_latency_s": (sum(latencies) / total) if total else 0.0,
        "median_latency_s": statistics.median(latencies) if latencies else 0.0,
        "total_cost_usd": sum(costs),
        "avg_cost_usd": (sum(costs) / total) if total else 0.0,
        "errors": errors,
    }


def _print_summary(summaries: dict[str, dict], live_calls: int) -> None:
    """Print an aligned summary table and required footer notes."""
    headers = [
        "Pipeline",
        "Overall",
        "easy_fact",
        "math",
        "doc_qa",
        "high_risk",
        "AvgLat(s)",
        "MedLat(s)",
        "TotCost($)",
        "AvgCost($)",
        "Err",
    ]

    rows = []
    for name, s in summaries.items():
        ov = s["overall"]
        cats = s["by_category"]
        rows.append([
            name,
            f"{ov['correct']}/{ov['total']} ({ov['accuracy_pct']:.1f}%)",
            f"{cats['easy_fact']['correct']}/{cats['easy_fact']['total']} ({cats['easy_fact']['accuracy_pct']:.0f}%)",
            f"{cats['math']['correct']}/{cats['math']['total']} ({cats['math']['accuracy_pct']:.0f}%)",
            f"{cats['doc_qa']['correct']}/{cats['doc_qa']['total']} ({cats['doc_qa']['accuracy_pct']:.0f}%)",
            f"{cats['high_risk']['correct']}/{cats['high_risk']['total']} ({cats['high_risk']['accuracy_pct']:.0f}%)",
            f"{s['avg_latency_s']:.2f}",
            f"{s['median_latency_s']:.2f}",
            f"{s['total_cost_usd']:.6f}",
            f"{s['avg_cost_usd']:.6f}",
            str(s["errors"]),
        ])

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print("\n" + fmt.format(*headers))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print(fmt.format(*r))

    print(f"\nTotal live (non-cached) calls made in this run: {live_calls}")
    print("always_everything is given the gold paragraph (oracle context); plain pipelines get no documents.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeuroRoute baseline pipelines.")
    parser.add_argument(
        "--pipelines",
        nargs="+",
        choices=list(PIPELINES.keys()),
        default=list(PIPELINE_NAMES),
        help="Pipelines to run (default: all four).",
    )
    parser.add_argument(
        "--per-category",
        type=int,
        default=None,
        help="If set, run only the first N items per category and save to results/smoke/.",
    )
    args = parser.parse_args()

    items = _load_items(args.per_category)
    outdir = Path("results/smoke") if args.per_category is not None else Path("results")
    outdir.mkdir(parents=True, exist_ok=True)

    summaries = {}
    for pipeline_name in args.pipelines:
        records = _run_pipeline(pipeline_name, items, outdir)
        summaries[pipeline_name] = _summarize_pipeline(records)

    summary_payload = {
        "pipelines": summaries,
        "live_calls": _live_call_count,
        "items_per_pipeline": len(items),
    }
    _atomic_write_json(outdir / "summary.json", summary_payload)
    _print_summary(summaries, _live_call_count)


if __name__ == "__main__":
    main()
