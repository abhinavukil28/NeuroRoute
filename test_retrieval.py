"""Evaluate semantic retrieval against the document-QA examples."""

import json
from pathlib import Path

import retrieval


_ROOT = Path(__file__).resolve().parent
_DATASET_PATH = _ROOT / "eval" / "dataset.json"


def main() -> None:
    """Print hit@1, hit@3, and all document-QA misses."""
    with _DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)
    items = [item for item in dataset if item.get("category") == "doc_qa"]

    hit_at_1 = 0
    hit_at_3 = 0
    misses = []
    for item in items:
        results = retrieval.retrieve(item["query"], k=3)
        returned_ids = [result["doc_id"] for result in results]
        gold_doc_id = item["doc_id"]
        if returned_ids and returned_ids[0] == gold_doc_id:
            hit_at_1 += 1
        if gold_doc_id in returned_ids:
            hit_at_3 += 1
        else:
            misses.append((item, returned_ids))

    total = len(items)
    print(f"hit@1: {hit_at_1}/{total} ({hit_at_1 / total * 100:.1f}%)")
    print(f"hit@3: {hit_at_3}/{total} ({hit_at_3 / total * 100:.1f}%)")
    print(f"Misses (gold not in top 3): {len(misses)}")
    for item, returned_ids in misses:
        print(
            f"id: {item['id']} | query: {item['query']} | "
            f"gold doc_id: {item['doc_id']} | returned ids: {returned_ids}"
        )
    print(f"Live embedding API calls: {retrieval.LIVE_EMBEDDING_API_CALLS}")


if __name__ == "__main__":
    main()
