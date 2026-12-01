"""Test candidate large models (large_fallback and large_qwen) via call_model()."""

from llm import call_model

SYSTEM_PROMPT = "Answer concisely. End with 'Final answer: <number>'."
USER_PROMPT = "What is 17 x 24?"
CANDIDATE_TIERS = ["large_fallback", "large_qwen"]


if __name__ == "__main__":
    for tier in CANDIDATE_TIERS:
        try:
            res = call_model(tier=tier, prompt=USER_PROMPT, system=SYSTEM_PROMPT)
            preview = res["text"][:200].replace("\n", " ")
            print(
                f"[{res['tier']}] model={res['model']} | latency_s={res['latency_s']:.4f} | "
                f"in={res['in_tokens']} | out={res['out_tokens']} | "
                f"cost_usd={res['cost_usd']:.8f} | finish_reason={res['finish_reason']} | "
                f"text={preview!r}"
            )
        except Exception as exc:
            print(f"[{tier}] FAILED: {exc}")
