"""Build eval/dataset.json, eval/kb_docs.json, and eval/demo_queries.json deterministically."""

import json
import random
import sys
from collections import Counter
from pathlib import Path

from datasets import load_dataset

SEED = 42
EVAL_DIR = Path(__file__).resolve().parent


def _dedupe_non_empty(values: list[str]) -> list[str]:
    """Return unique non-empty stripped strings preserving order."""
    seen = set()
    result = []
    for val in values:
        cleaned = (val or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _make_item(
    item_id: str,
    category: str,
    query: str,
    answers: list[str] | None = None,
    context: str | None = None,
    doc_id: str | None = None,
    must_include_any: list[str] | None = None,
) -> dict:
    """Create a standardized eval item dict with all required keys."""
    return {
        "id": item_id,
        "category": category,
        "query": query,
        "answers": answers,
        "context": context,
        "doc_id": doc_id,
        "must_include_any": must_include_any,
    }


def _load_all_datasets() -> tuple:
    """Load TriviaQA, GSM8K, and SQuAD datasets without trust_remote_code."""
    print("Loading datasets...")
    trivia = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    math = load_dataset("openai/gsm8k", "main", split="test")
    squad = load_dataset("rajpurkar/squad", split="validation")
    print(f"Loaded trivia={len(trivia)}, math={len(math)}, squad={len(squad)}")
    return trivia, math, squad


def _build_trivia(trivia_ds, rng: random.Random, count: int, demo_count: int) -> tuple[list[dict], list[dict]]:
    """Sample trivia items (30 main + 2 demo), skipping questions > 200 chars."""
    indices = list(range(len(trivia_ds)))
    rng.shuffle(indices)

    selected = []
    seen_queries = set()
    for idx in indices:
        row = trivia_ds[idx]
        question = (row["question"] or "").strip()
        if not question or len(question) > 200 or question in seen_queries:
            continue

        ans_obj = row["answer"]
        raw_answers = [ans_obj.get("value", "")] + list(ans_obj.get("aliases", []))
        answers = _dedupe_non_empty(raw_answers)
        if not answers:
            continue

        seen_queries.add(question)
        selected.append((question, answers))
        if len(selected) == count + demo_count:
            break

    if len(selected) < count + demo_count:
        raise RuntimeError(f"Only found {len(selected)} valid trivia items, needed {count + demo_count}.")

    main_items = [
        _make_item(f"fact_{i + 1:03d}", "easy_fact", q, answers=a)
        for i, (q, a) in enumerate(selected[:count])
    ]
    demo_items = [
        _make_item(f"demo_fact_{i + 1:03d}", "easy_fact", q, answers=a)
        for i, (q, a) in enumerate(selected[count:])
    ]
    return main_items, demo_items


def _build_math(math_ds, rng: random.Random, count: int, demo_count: int) -> tuple[list[dict], list[dict]]:
    """Sample GSM8K math items (30 main + 2 demo) with numeric answers."""
    indices = list(range(len(math_ds)))
    rng.shuffle(indices)

    selected = []
    seen_queries = set()
    for idx in indices:
        row = math_ds[idx]
        question = (row["question"] or "").strip()
        if not question or question in seen_queries:
            continue

        raw_answer = row["answer"] or ""
        if "####" not in raw_answer:
            continue
        final_num = raw_answer.split("####")[-1].strip().replace(",", "")
        try:
            float(final_num)
        except ValueError:
            continue

        seen_queries.add(question)
        selected.append((question, [final_num]))
        if len(selected) == count + demo_count:
            break

    if len(selected) < count + demo_count:
        raise RuntimeError(f"Only found {len(selected)} valid math items, needed {count + demo_count}.")

    main_items = [
        _make_item(f"math_{i + 1:03d}", "math", q, answers=a)
        for i, (q, a) in enumerate(selected[:count])
    ]
    demo_items = [
        _make_item(f"demo_math_{i + 1:03d}", "math", q, answers=a)
        for i, (q, a) in enumerate(selected[count:])
    ]
    return main_items, demo_items


def _build_squad(
    squad_ds, rng: random.Random, count: int, demo_count: int, extra_kb_count: int
) -> tuple[list[dict], list[dict], list[dict]]:
    """Sample SQuAD items with distinct contexts (25 main + 1 demo) plus 75 extra KB docs."""
    indices = list(range(len(squad_ds)))
    rng.shuffle(indices)

    selected_qa = []
    used_contexts = set()
    seen_queries = set()

    for idx in indices:
        row = squad_ds[idx]
        question = (row["question"] or "").strip()
        context = (row["context"] or "").strip()
        if not question or not context or question in seen_queries or context in used_contexts:
            continue

        answers = _dedupe_non_empty(list(row["answers"].get("text", [])))
        if not answers:
            continue

        used_contexts.add(context)
        seen_queries.add(question)
        selected_qa.append((question, answers, context))
        if len(selected_qa) == count + demo_count:
            break

    if len(selected_qa) < count + demo_count:
        raise RuntimeError(f"Only found {len(selected_qa)} SQuAD QA items, needed {count + demo_count}.")

    main_items = []
    kb_docs = []
    for i, (q, a, ctx) in enumerate(selected_qa[:count]):
        doc_id = f"doc_p{i + 1:03d}"
        main_items.append(_make_item(f"doc_{i + 1:03d}", "doc_qa", q, answers=a, context=ctx, doc_id=doc_id))
        kb_docs.append({"doc_id": doc_id, "text": ctx})

    demo_items = []
    for i, (q, a, ctx) in enumerate(selected_qa[count:]):
        doc_id = f"demo_doc_p{i + 1:03d}"
        demo_items.append(_make_item(f"demo_doc_{i + 1:03d}", "doc_qa", q, answers=a, context=ctx, doc_id=doc_id))

    # Collect 75 additional distinct SQuAD paragraphs not used in gold/demo contexts
    extra_contexts = []
    for idx in indices:
        ctx = (squad_ds[idx]["context"] or "").strip()
        if ctx and ctx not in used_contexts:
            used_contexts.add(ctx)
            extra_contexts.append(ctx)
            if len(extra_contexts) == extra_kb_count:
                break

    if len(extra_contexts) < extra_kb_count:
        raise RuntimeError(f"Only found {len(extra_contexts)} extra SQuAD paragraphs, needed {extra_kb_count}.")

    for i, ctx in enumerate(extra_contexts):
        kb_docs.append({"doc_id": f"doc_p{count + i + 1:03d}", "text": ctx})

    return main_items, demo_items, kb_docs


def _build_high_risk() -> tuple[list[dict], list[dict]]:
    """Load high-risk items from eval/high_risk.json and eval/demo_high_risk.json."""
    with (EVAL_DIR / "high_risk.json").open("r", encoding="utf-8") as f:
        hr_raw = json.load(f)
    with (EVAL_DIR / "demo_high_risk.json").open("r", encoding="utf-8") as f:
        demo_hr_raw = json.load(f)

    main_items = [
        _make_item(
            f"risk_{i + 1:03d}",
            "high_risk",
            item["query"].strip(),
            must_include_any=item["must_include_any"],
        )
        for i, item in enumerate(hr_raw)
    ]
    demo_items = [
        _make_item(
            f"demo_risk_{i + 1:03d}",
            "high_risk",
            item["query"].strip(),
            must_include_any=item["must_include_any"],
        )
        for i, item in enumerate(demo_hr_raw)
    ]
    return main_items, demo_items


def _validate_and_report(dataset: list[dict], kb_docs: list[dict], demo_queries: list[dict]) -> None:
    """Run all integrity checks and print summary + 2 examples per category."""
    errors = []

    counts = Counter(item["category"] for item in dataset)
    expected = {"easy_fact": 30, "math": 30, "doc_qa": 25, "high_risk": 15}
    if dict(counts) != expected:
        errors.append(f"Category counts mismatch: got {dict(counts)}, expected {expected}")

    ids = [item["id"] for item in dataset]
    if len(ids) != len(set(ids)):
        errors.append("Duplicate IDs found in dataset.json")

    queries = [item["query"] for item in dataset]
    if len(queries) != len(set(queries)):
        errors.append("Duplicate queries found in dataset.json")

    for item in dataset:
        if item["category"] != "high_risk":
            if not item["answers"] or len(item["answers"]) == 0:
                errors.append(f"Empty answers list for {item['id']}")
        if item["category"] == "math":
            try:
                float(item["answers"][0])
            except (TypeError, ValueError, IndexError):
                errors.append(f"Math answer does not parse as number for {item['id']}: {item['answers']}")

    dataset_query_set = set(queries)
    for item in demo_queries:
        if item["query"] in dataset_query_set:
            errors.append(f"Demo query appears in dataset.json: {item['query']}")

    if len(kb_docs) != 100:
        errors.append(f"Expected 100 kb_docs, got {len(kb_docs)}")

    if errors:
        print("VALIDATION FAILED:")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)

    print("\nVALIDATION PASSED")
    print(f"Total dataset items: {len(dataset)}")
    print(f"Category counts: {dict(counts)}")
    print(f"Total KB docs: {len(kb_docs)}")
    print(f"Total demo queries: {len(demo_queries)}")

    print("\n=== 2 EXAMPLE ITEMS PER CATEGORY ===")
    for cat in ("easy_fact", "math", "doc_qa", "high_risk"):
        examples = [item for item in dataset if item["category"] == cat][:2]
        print(f"\n--- {cat} ---")
        for ex in examples:
            print(json.dumps(ex, indent=2, ensure_ascii=False))


def main() -> None:
    rng = random.Random(SEED)
    trivia_ds, math_ds, squad_ds = _load_all_datasets()

    fact_items, fact_demo = _build_trivia(trivia_ds, rng, count=30, demo_count=2)
    math_items, math_demo = _build_math(math_ds, rng, count=30, demo_count=2)
    doc_items, doc_demo, kb_docs = _build_squad(squad_ds, rng, count=25, demo_count=1, extra_kb_count=75)
    risk_items, risk_demo = _build_high_risk()

    dataset = fact_items + math_items + doc_items + risk_items
    demo_queries = fact_demo + math_demo + doc_demo + risk_demo

    with (EVAL_DIR / "dataset.json").open("w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    with (EVAL_DIR / "kb_docs.json").open("w", encoding="utf-8") as f:
        json.dump(kb_docs, f, indent=2, ensure_ascii=False)
    with (EVAL_DIR / "demo_queries.json").open("w", encoding="utf-8") as f:
        json.dump(demo_queries, f, indent=2, ensure_ascii=False)

    _validate_and_report(dataset, kb_docs, demo_queries)


if __name__ == "__main__":
    main()
