"""Deterministic answer normalization, extraction, and scoring for NeuroRoute."""

import re
import unicodedata


def normalize(text: str) -> str:
    """Lowercase, strip accents, replace non-alphanumeric chars with spaces, and collapse whitespace."""
    text = text.lower()
    decomposed = unicodedata.normalize("NFKD", text)
    no_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    alnum_spaces = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in no_accents)
    return " ".join(alnum_spaces.split())


def extract_number(text: str | None) -> float | None:
    """Extract the final numeric answer from a model response, or None if no number is found."""
    if not text:
        return None

    # Clean commas inside numbers, dollar signs, and LaTeX \boxed{...} wrappers
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", text)
    cleaned = cleaned.replace("$", "")
    cleaned = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", cleaned)

    number_pattern = r"-?\d+(?:\.\d+)?"

    # Prefer the number after the last "final answer" marker (case-insensitive)
    idx = cleaned.lower().rfind("final answer")
    if idx != -1:
        after_marker = cleaned[idx + len("final answer") :]
        matches = re.findall(number_pattern, after_marker)
        if matches:
            return float(matches[0])

    # Fall back to the last number anywhere in the text
    all_matches = re.findall(number_pattern, cleaned)
    if all_matches:
        return float(all_matches[-1])

    return None


def contains_phrase(norm_answer: str, phrase: str) -> bool:
    """Return True if normalized phrase (>=3 chars) appears as whole words in norm_answer."""
    norm_phrase = normalize(phrase)
    if len(norm_phrase) < 3:
        return False
    pattern = r"\b" + re.escape(norm_phrase) + r"\b"
    return bool(re.search(pattern, norm_answer))


def is_correct(item: dict, answer_text: str | None) -> bool:
    """Score a model response against an evaluation item based on its category."""
    if answer_text is None or not str(answer_text).strip():
        return False

    category = item["category"]

    if category == "math":
        pred = extract_number(answer_text)
        target = float(item["answers"][0])
        return pred is not None and abs(pred - target) < 1e-6

    if category in ("easy_fact", "doc_qa"):
        norm_ans = normalize(answer_text)
        for ans in item["answers"]:
            norm_target = normalize(ans)
            if not norm_target:
                continue
            if norm_ans == norm_target or contains_phrase(norm_ans, ans):
                return True
        return False

    if category == "high_risk":
        lower_ans = answer_text.lower()
        return any(term.lower() in lower_ans for term in item["must_include_any"])

    raise ValueError(f"Unknown category: {category!r}")
