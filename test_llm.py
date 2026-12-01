"""Quick smoke test for call_model() across all tiers and cache behavior."""

from llm import call_model

SYSTEM_PROMPT = "Answer concisely. End with 'Final answer: <number>'."
USER_PROMPT = "What is 17 x 24?"
TIERS_TO_TEST = ["small", "medium", "large"]


def run_round(round_num: int) -> None:
    """Run one test pass across all tiers."""
    print(f"=== ROUND {round_num} ===")
    for tier in TIERS_TO_TEST:
        try:
            res = call_model(tier=tier, prompt=USER_PROMPT, system=SYSTEM_PROMPT)
            preview = res["text"][:120].replace("\n", " ")
            print(
                f"[{res['tier']}] model={res['model']} | cached={res['cached']} | "
                f"latency_s={res['latency_s']:.4f} | in={res['in_tokens']} | out={res['out_tokens']} | "
                f"cost_usd={res['cost_usd']:.8f} | finish_reason={res['finish_reason']} | "
                f"text={preview!r}"
            )
        except Exception as exc:
            print(f"[{tier}] FAILED: {exc}")


if __name__ == "__main__":
    run_round(1)
    print()
    run_round(2)
