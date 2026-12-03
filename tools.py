"""Safe arithmetic tools backed by the configured small model."""

import ast
import math
import operator

from llm import call_model


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MAX_EXPRESSION_LENGTH = 512
_MAX_AST_NODES = 100
_MAX_POWER = 1000
_MAX_INTEGER_BITS = 4096


def _check_number(value: int | float) -> int | float:
    """Reject non-finite floats and excessively large integer results."""
    if type(value) is int:
        if value.bit_length() > _MAX_INTEGER_BITS:
            raise ValueError("Integer result is too large.")
    elif type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Result is not finite.")
    else:
        raise ValueError("Only real numeric results are allowed.")
    return value


def _evaluate(node: ast.AST) -> int | float:
    """Evaluate one supported arithmetic syntax-tree node."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return _check_number(node.value)

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        value = _evaluate(node.operand)
        return _check_number(_UNARY_OPERATORS[type(node.op)](value))

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POWER:
            raise ValueError("Exponent is too large.")
        result = _BINARY_OPERATORS[type(node.op)](left, right)
        return _check_number(result)

    raise ValueError("Unsupported or unsafe expression.")


def safe_calculate(expression: str) -> str:
    """Evaluate basic arithmetic without executing Python code."""
    try:
        if len(expression) > _MAX_EXPRESSION_LENGTH:
            raise ValueError("Expression is too long.")
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
            raise ValueError("Expression is too complex.")
        result = _evaluate(tree.body)
        if type(result) is float and result.is_integer():
            return str(int(result))
        return str(result)
    except (
        ArithmeticError,
        MemoryError,
        RecursionError,
        SyntaxError,
        TypeError,
        ValueError,
    ):
        return "CALC_ERROR: Invalid or unsafe expression."


def run_calculator_tool(query: str) -> dict:
    """Ask the small model for one expression, then calculate it safely."""
    system = (
        "Translate math word problems into one arithmetic expression using only "
        "+, -, *, /, //, %, **, and parentheses. If the problem cannot be "
        "reduced to one expression, reply NONE. Reply with ONLY the expression "
        "or NONE."
    )
    prompt = (
        "Convert this math word problem into one arithmetic expression, or "
        "reply NONE if it cannot be reduced to one expression:\n\n"
        + query
    )
    res = call_model("small", prompt, system=system)
    expression = res["text"].strip()
    result = "NONE" if expression.upper() == "NONE" else safe_calculate(expression)

    return {
        "expression": expression,
        "result": result,
        "latency_s": res["latency_s"],
        "cost_usd": res["cost_usd"],
        "in_tokens": res["in_tokens"],
        "out_tokens": res["out_tokens"],
        "cached": res["cached"],
    }
