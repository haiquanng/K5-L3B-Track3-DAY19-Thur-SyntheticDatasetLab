"""One-step arithmetic environment and a fail-closed exact verifier."""

import ast
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
import random
import re

from .solver import solve

MAX_OUTPUT = 256
VERIFIER_VERSION = "1.0"
OPERATORS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


@dataclass(frozen=True)
class Task:
    seed: int
    numbers: tuple[int, ...]
    target: int
    family: str

    def __post_init__(self):
        if (type(self.seed) is not int or self.seed < 0 or len(self.numbers) != 4
                or any(type(n) is not int or not 1 <= n <= 9 for n in self.numbers)
                or type(self.target) is not int or not 1 <= self.target <= 100):
            raise ValueError("Task requires four integer cards 1..9 and target 1..100")

    def to_dict(self):
        return {**asdict(self), "numbers": list(self.numbers)}


@dataclass(frozen=True)
class Verdict:
    passed: bool
    code: str
    reason: str
    value: str | None = None
    canonical: str | None = None
    trace: tuple[dict, ...] = ()

    def to_dict(self):
        return {**asdict(self), "trace": list(self.trace)}


def make_task(seed: int) -> Task:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = random.Random(seed)
    family = ("sum", "mixed", "24")[seed % 3]
    for _ in range(1000):
        cards = tuple(rng.randint(1, 9) for _ in range(4))
        if family == "sum":
            target = sum(cards)
        elif family == "mixed":
            target = cards[0] * cards[1] + cards[2] - cards[3]
        else:
            target = 24
        if 1 <= target <= 100 and solve(cards, target) is not None:
            return Task(seed, cards, target, family)
    raise RuntimeError("Could not generate a solvable task")


def messages_for(task: Task, prompt_version: str = "v1") -> list[dict]:
    if prompt_version not in ("v1", "v2", "v3"):
        raise ValueError(f"Unknown prompt version: {prompt_version}")
    messages = [
        {"role": "system", "content": (
            "Solve an arithmetic puzzle. Use all four given numbers exactly once. "
            "Use only +, -, *, / and parentheses. Division is exact rational division. "
            "Do not concatenate numbers, add constants, use powers or unary signs. "
            "Reply with ONLY one arithmetic expression, no explanation, no equals sign, "
            "no Markdown. Example: for numbers [1, 2, 3, 4] and target 21, "
            "reply (1+2)*(3+4).")},
        {"role": "user", "content": f"Numbers: {list(task.numbers)}\nTarget: {task.target}"},
    ]
    if prompt_version in ("v2", "v3"):
        messages[0]["content"] = (
            "Find an expression equal to the target using each of the four numbers "
            "exactly once. Allowed: + - * / and parentheses. Return ONLY the expression. "
            "No equals sign, explanations or extra numbers. "
            "A simple sum is allowed: check the sum of all four numbers first. "
            "If that fails, try multiplying two numbers then adding/subtracting the "
            "other two, or other groupings. Check your arithmetic before answering. "
            "Examples:\nNumbers [2, 4, 6, 8], target 20 -> 2+4+6+8\n"
            "Numbers [2, 3, 4, 1], target 9 -> 2*3+4-1\n"
            "Numbers [1, 2, 3, 4], target 21 -> (1+2)*(3+4)\n"
            "Numbers [1, 3, 4, 6], target 24 -> 6/(1-3/4)"
        )
    if prompt_version == "v3":
        a, b, c, d = task.numbers
        # Fixed templates depend only on the cards, not target or solver output.
        candidates = [f"{a}+{b}+{c}+{d}", f"{a}*{b}+{c}-{d}",
                      f"({a}+{b})*({c}+{d})", f"{a}*{b}-{c}+{d}",
                      f"({a}-{b})*({c}+{d})", f"({a}+{b})*{c}-{d}",
                      f"{a}*{b}*{c}/{d}", f"({a}+{b}+{c})/{d}"]
        random.Random(task.seed + 19000).shuffle(candidates)
        messages[-1]["content"] += (
            "\nSuggested candidates (not guaranteed to work):\n" + "\n".join(candidates)
            + "\nCalculate and select a candidate that equals the target. You may "
            "write another expression if none works. Return ONLY the expression."
        )
    return messages


class InvalidExpression(ValueError):
    pass


def verify(task: Task, output: str) -> Verdict:
    if not isinstance(output, str):
        return Verdict(False, "invalid_type", "Output must be a string")
    if len(output) > MAX_OUTPUT:
        return Verdict(False, "output_too_long", f"Output exceeds {MAX_OUTPUT} characters")
    expression = output.strip(" \t\r\n")
    if not expression:
        return Verdict(False, "empty_output", "No expression supplied")
    # Reject comments, newlines inside the answer, Unicode digits, alternate
    # numeric spellings and prose before parsing. Never execute model output.
    if re.fullmatch(r"[1-9+*/() \t-]+", expression) is None:
        return Verdict(False, "invalid_characters", "Only cards 1..9 and arithmetic syntax allowed")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return Verdict(False, "invalid_syntax", "Expected exactly one arithmetic expression")
    if sum(1 for _ in ast.walk(tree)) > 16:
        return Verdict(False, "expression_too_large", "Expression exceeds four cards and three operations")
    leaves = []
    trace = []

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            leaves.append(node.value)
            return Fraction(node.value), str(node.value)
        if not isinstance(node, ast.BinOp) or type(node.op) not in OPERATORS:
            raise InvalidExpression("Only binary +, -, *, / and integer cards are allowed")
        left, left_expression = visit(node.left)
        right, right_expression = visit(node.right)
        op = OPERATORS[type(node.op)]
        if op == "+":
            value = left + right
        elif op == "-":
            value = left - right
        elif op == "*":
            value = left * right
        else:
            value = left / right
        canonical = f"({left_expression}{op}{right_expression})"
        trace.append({"left": str(left), "op": op, "right": str(right), "result": str(value)})
        return value, canonical

    try:
        value, canonical = visit(tree.body)
    except InvalidExpression as exc:
        return Verdict(False, "unsupported_syntax", str(exc))
    except ZeroDivisionError:
        return Verdict(False, "division_by_zero", "Division by zero")
    if Counter(leaves) != Counter(task.numbers):
        return Verdict(False, "card_mismatch", "Use each given card exactly once",
                       str(value), canonical, tuple(trace))
    if value != Fraction(task.target):
        return Verdict(False, "wrong_value", f"Got {value}; target is {task.target}",
                       str(value), canonical, tuple(trace))
    return Verdict(True, "pass", "All cards used once and exact target reached",
                   str(value), canonical, tuple(trace))


class ArithmeticEnv:
    """State: a task and an unsubmitted/submitted answer; action: one expression.

    The verifier computes an operation trace; these are replayed arithmetic
    operations, not model reasoning or multi-turn tool calls.
    """

    actions = "Submit exactly one expression using all four cards"

    def __init__(self):
        self.task = None
        self.done = False

    def reset(self, seed: int, prompt_version: str = "v1") -> dict:
        self.task = make_task(seed)
        self.done = False
        return {"task": self.task.to_dict(), "messages": messages_for(self.task, prompt_version),
                "actions": self.actions}

    def step(self, expression: str) -> Verdict:
        if self.task is None or self.done:
            raise RuntimeError("Call reset before submitting one action per episode")
        self.done = True
        return verify(self.task, expression)
