"""Pre-cache NeuroRoute and always-large demo executions."""

import json
import time
from pathlib import Path

import config
import confidence as confidence_module
import executor as executor_module
import llm as llm_module
import planner as planner_module
import tools as tools_module
from prompts import SYSTEM_PROMPT


ROOT = Path(__file__).resolve().parent
ALL_TIERS = {**config.TIERS, "large_fallback": config.FALLBACK_LARGE}
MIN_GAP = {"gemini": 7.0, "groq": 2.0}
LAST_LIVE_CALL = {}
ORIGINAL_CALL_MODEL = llm_module.call_model


def paced_call_model(tier, prompt, system=None, max_tokens=4096):
    """Sleep between live provider calls, but never for cached calls."""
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
    """Apply pacing to all in-repository call_model imports."""
    for module in (
        llm_module,
        executor_module,
        planner_module,
        confidence_module,
        tools_module,
    ):
        module.call_model = paced_call_model


def main():
    """Rehearse both NeuroRoute and always-large for all held-out demo queries."""
    install_pacing()
    demos = json.loads(
        (ROOT / "eval" / "demo_queries.json").read_text(encoding="utf-8")
    )
    traces = []

    for item in demos:
        neuroroute = executor_module.run_neuroroute(
            item["query"],
            conf_threshold=0.50,
        )
        always_large = paced_call_model(
            "large",
            item["query"],
            system=SYSTEM_PROMPT,
        )
        trace = {
            "id": item["id"],
            "category": item["category"],
            "query": item["query"],
            "neuroroute": {
                "plan_nodes": neuroroute["plan_nodes"],
                "escalated": neuroroute["escalated"],
                "confidence": neuroroute["confidence"],
                "total_latency_s": neuroroute["total_latency_s"],
                "total_cost_usd": neuroroute["total_cost_usd"],
                "answer_text": neuroroute["answer_text"],
            },
            "always_large": {
                "answer_text": always_large["text"],
                "latency_s": always_large["latency_s"],
                "cost_usd": always_large["cost_usd"],
                "cached": always_large["cached"],
            },
        }
        traces.append(trace)
        print(
            f"{item['id']} | "
            f"plan_nodes: {neuroroute['plan_nodes']} | "
            f"escalated: {neuroroute['escalated']} | "
            f"confidence: {neuroroute['confidence']} | "
            f"total_latency_s: {neuroroute['total_latency_s']:.4f} | "
            f"total_cost_usd: {neuroroute['total_cost_usd']:.8f}"
        )

    output_path = ROOT / "results" / "demo_rehearsal.json"
    output_path.write_text(
        json.dumps(traces, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
