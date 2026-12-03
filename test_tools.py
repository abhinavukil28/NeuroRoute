"""Smoke tests for the safe calculator tool."""

import json

from tools import run_calculator_tool, safe_calculate


def main() -> None:
    """Check arithmetic safety and run one word-problem example."""
    assert safe_calculate("(17 * 24) + 12") == "420"
    print("[PASS] basic arithmetic")

    assert safe_calculate("__import__('os')").startswith("CALC_ERROR:")
    print("[PASS] unsafe expression rejected")

    result = run_calculator_tool(
        "If a store sells 14 apples at $3 each and 9 oranges at $2 each, "
        "what is the total cost?"
    )
    print("Live calculator tool:")
    print(json.dumps(result, indent=2))
    assert result["result"] == "60", "Calculator returned an incorrect total."


if __name__ == "__main__":
    main()
