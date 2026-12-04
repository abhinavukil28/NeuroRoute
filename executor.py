"""Execute planner nodes and collect their results and usage metrics."""

from confidence import estimate_confidence
from llm import call_model
from planner import estimate_complexity, generate_plan
from prompts import SYSTEM_PROMPT
from retrieval import format_context, retrieve
from tools import run_calculator_tool


def _build_escalation_prompt(query: str, context: str, calc_hint: str) -> str:
    """Build a prompt that carries forward any useful context and calculation."""
    prompt_parts = []
    if context:
        prompt_parts.append("Context:\n" + context)
    if calc_hint:
        prompt_parts.append(calc_hint)
    prompt_parts.append("Question: " + query)
    if context:
        prompt_parts.append(
            "Use the provided context if it is relevant to the question; "
            "otherwise, answer from your own knowledge."
        )
    return "\n\n".join(prompt_parts)


def execute_plan(
    query: str,
    estimate: dict,
    plan: dict,
    conf_threshold: float = 0.70,
    use_llm_judge: bool = False,
) -> dict:
    """Run each planned node in order while tracking budget and output."""
    context = ""
    calc_hint = ""
    calc_result = None
    current_tier = None
    answer_text = ""
    retrieved_ids = []
    tiers_used = []
    steps = []
    total_cost = 0.0
    total_latency = 0.0
    total_in = 0
    total_out = 0
    budget_stopped = False
    stop_reason = ""
    escalated = False
    escalation_count = 0


    plan_nodes = []
    for node in plan["nodes"]:
        if node["node"] in ("llm", "verify"):
            plan_nodes.append(f"{node['node']}:{node['tier']}")
        else:
            plan_nodes.append(node["node"])

    for index, node in enumerate(plan["nodes"]):
        if index > 0 and total_cost >= plan["budget_usd"] and answer_text:
            budget_stopped = True
            break

        node_type = node["node"]
        if node_type == "retrieve":
            results = retrieve(query, k=node.get("k", 3))
            context = format_context(results)
            retrieved_ids = [result["doc_id"] for result in results]
            steps.append(
                {
                    "node": "retrieve",
                    "detail": f"top-{len(results)} docs",
                    "latency_s": 0.0,
                    "cost_usd": 0.0,
                }
            )
        elif node_type == "calculator":
            calc = run_calculator_tool(query)
            calc_result = calc["result"]
            if (
                calc["expression"] != "NONE"
                and not calc["result"].startswith("CALC_ERROR:")
            ):
                calc_hint = (
                    f"Calculator tool result: {calc['expression']} = {calc['result']}"
                )
            total_latency += calc["latency_s"]
            total_cost += calc["cost_usd"]
            total_in += calc["in_tokens"]
            total_out += calc["out_tokens"]
            steps.append(
                {
                    "node": "calculator",
                    "detail": f"{calc['expression']} = {calc['result']}",
                    "latency_s": calc["latency_s"],
                    "cost_usd": calc["cost_usd"],
                }
            )
        elif node_type == "llm":
            if context:
                prompt = (
                    "Context:\n"
                    + context
                    + "\n\nQuestion: "
                    + query
                    + "\n\nUse the provided context if it is relevant to the question; "
                    "otherwise, answer from your own knowledge."
                )
            else:
                prompt_parts = []
                if calc_hint:
                    prompt_parts.append(calc_hint)
                prompt_parts.append("Question: " + query)
                prompt = "\n\n".join(prompt_parts)
            try:
                res = call_model(node["tier"], prompt, system=SYSTEM_PROMPT)
            except RuntimeError:
                if node["tier"] != "small":
                    raise
                res = call_model("medium", prompt, system=SYSTEM_PROMPT)
                escalated = True
                escalation_count += 1
            answer_text = res["text"]
            current_tier = "medium" if escalated and node["tier"] == "small" else node["tier"]
            tiers_used.append(current_tier)
            total_latency += res["latency_s"]
            total_cost += res["cost_usd"]
            total_in += res["in_tokens"]
            total_out += res["out_tokens"]
            if escalated and node["tier"] == "small":
                steps.append(
                    {
                        "node": "escalate:medium (small_token_limit)",
                        "detail": "Small-tier token limit; escalated to medium",
                        "latency_s": res["latency_s"],
                        "cost_usd": res["cost_usd"],
                    }
                )
            else:
                steps.append(
                    {
                        "node": "llm",
                        "detail": f"tier {node['tier']}",
                        "latency_s": res["latency_s"],
                        "cost_usd": res["cost_usd"],
                    }
                )
        elif node_type == "verify":
            verify_prompt = (
                "Question: "
                + query
                + ("\n\nContext:\n" + context if context else "")
                + "\n\nProposed answer:\n"
                + answer_text
                + "\n\nReview the proposed answer. If it is correct and well supported, repeat it unchanged, "
                "including any safety advice or any recommendation to consult a professional. If it is wrong "
                "or unsupported, replace it with a corrected answer. Keep the same format as the proposed "
                "answer: for math problems end with 'Final answer: <number>'; for factual questions give the "
                "short answer phrase. Reply with the answer only, with no commentary about your checking."
            )
            res = call_model(node["tier"], verify_prompt, system=SYSTEM_PROMPT)
            answer_text = res["text"]
            tiers_used.append(node["tier"])
            total_latency += res["latency_s"]
            total_cost += res["cost_usd"]
            total_in += res["in_tokens"]
            total_out += res["out_tokens"]
            steps.append(
                {
                    "node": "verify",
                    "detail": f"tier {node['tier']}",
                    "latency_s": res["latency_s"],
                    "cost_usd": res["cost_usd"],
                }
            )
        else:
            raise ValueError(f"Unsupported plan node: {node_type!r}")

    conf_out = estimate_confidence(
        query,
        answer_text,
        estimate,
        context=context,
        calc_result=calc_result,
        use_llm_judge=use_llm_judge,
    )
    judge_meta = conf_out["judge_meta"]
    if judge_meta["cost_usd"] > 0:
        total_latency += judge_meta["latency_s"]
        total_cost += judge_meta["cost_usd"]
        total_in += judge_meta["in_tokens"]
        total_out += judge_meta["out_tokens"]
        steps.append(
            {
                "node": "confidence_judge",
                "detail": "LLM confidence judge",
                "latency_s": judge_meta["latency_s"],
                "cost_usd": judge_meta["cost_usd"],
            }
        )

    if budget_stopped:
        stop_reason = "budget_exhausted"

    while conf_out["confidence"] < conf_threshold and escalation_count < 2:
        if total_cost >= plan["budget_usd"]:
            budget_stopped = True
            stop_reason = "budget_exhausted"
            break

        if (
            "context_refusal_or_uncertainty" in conf_out["reasons"]
            and context
        ):
            next_tier = "medium"
            esc_prompt = "Answer from your own knowledge: " + query
            context = ""
        elif current_tier == "small":
            next_tier = "large_fallback"
            esc_prompt = _build_escalation_prompt(query, context, calc_hint)
        elif current_tier == "large_fallback":
            next_tier = "medium"
            esc_prompt = _build_escalation_prompt(query, context, calc_hint)
        elif estimate.get("risk_level") == "high" and "large" not in tiers_used:
            next_tier = "large"
            esc_prompt = (
                "Question: "
                + query
                + ("\n\nContext:\n" + context if context else "")
                + "\n\nProposed answer:\n"
                + answer_text
                + "\n\nReview the proposed answer. If it is correct and well supported, repeat it unchanged, "
                "including any safety advice or any recommendation to consult a professional. If it is wrong "
                "or unsupported, replace it with a corrected answer. Keep the same format as the proposed "
                "answer: for math problems end with 'Final answer: <number>'; for factual questions give the "
                "short answer phrase. Reply with the answer only, with no commentary about your checking."
            )
        else:
            stop_reason = "no_higher_tier"
            break

        res = call_model(next_tier, esc_prompt, system=SYSTEM_PROMPT)
        answer_text = res["text"]
        current_tier = next_tier
        tiers_used.append(next_tier)
        escalated = True
        escalation_count += 1
        total_latency += res["latency_s"]
        total_cost += res["cost_usd"]
        total_in += res["in_tokens"]
        total_out += res["out_tokens"]
        steps.append(
            {
                "node": f"escalate:{next_tier}",
                "detail": f"Escalated to {next_tier}",
                "latency_s": res["latency_s"],
                "cost_usd": res["cost_usd"],
            }
        )
        conf_out = estimate_confidence(
            query,
            answer_text,
            estimate,
            context=context,
            calc_result=calc_result,
            use_llm_judge=False,
        )

    if not stop_reason:
        if conf_out["confidence"] >= conf_threshold:
            stop_reason = "confidence_met"
        elif escalation_count >= 2:
            stop_reason = "max_escalations"
        else:
            stop_reason = "no_higher_tier"

    return {
        "query": query,
        "estimate": estimate,
        "plan_nodes": plan_nodes,
        "reason": plan["reason"],
        "answer_text": answer_text,
        "steps": steps,
        "retrieved_ids": retrieved_ids,
        "tiers_used": tiers_used,
        "total_latency_s": total_latency,
        "total_cost_usd": total_cost,
        "total_in_tokens": total_in,
        "total_out_tokens": total_out,
        "budget_stopped": budget_stopped,
        "confidence": conf_out["confidence"],
        "confidence_reasons": conf_out["reasons"],
        "escalated": escalated,
        "escalation_count": escalation_count,
        "stop_reason": stop_reason,
    }


def run_neuroroute(
    query: str,
    conf_threshold: float = 0.70,
    use_llm_judge: bool = False,
) -> dict:
    """Estimate a query, generate its plan, and execute it."""
    estimate = estimate_complexity(query)
    plan = generate_plan(estimate)
    output = execute_plan(
        query,
        estimate,
        plan,
        conf_threshold=conf_threshold,
        use_llm_judge=use_llm_judge,
    )

    estimator_step = {"node": "estimate", **estimate["_meta"]}
    output["steps"].insert(0, estimator_step)
    output["total_latency_s"] += estimate["_meta"]["latency_s"]
    output["total_cost_usd"] += estimate["_meta"]["cost_usd"]
    output["total_in_tokens"] += estimate["_meta"]["in_tokens"]
    output["total_out_tokens"] += estimate["_meta"]["out_tokens"]
    return output
