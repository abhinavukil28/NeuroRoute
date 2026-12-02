"""Prompt templates and formatting helpers for NeuroRoute."""

SYSTEM_PROMPT = (
    "You are a careful assistant. Answer concisely. For math problems, show brief reasoning "
    "and then end with the line 'Final answer: <number>' where <number> is only the number, "
    "with no units, symbols or commas. For factual questions, answer with just the short answer phrase."
)


def make_prompt(item: dict, include_context: bool = False) -> str:
    """Build the user prompt for an evaluation item, optionally including its context."""
    if include_context and item.get("context") is not None:
        return "Context:\n" + item["context"] + "\n\nQuestion: " + item["query"] + "\n\nAnswer using the context."
    return item["query"]
