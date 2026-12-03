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


def pair_sheet(numbers: tuple[int, ...]) -> str:
    """All three disjoint pairings. Each value uses exactly two input positions."""
    def values(a, b):
        return (f"{a}+{b}={a+b}, {a}*{b}={a*b}, {a}-{b}={a-b}, "
                f"{b}-{a}={b-a}, {a}/{b}={Fraction(a, b)}, {b}/{a}={Fraction(b, a)}")

    a, b, c, d = numbers
    return "\n".join(f"[{values(x, y)}] and [{values(z, w)}]"
                     for x, y, z, w in ((a, b, c, d), (a, c, b, d), (a, d, b, c)))


def suggested_expressions(task: Task) -> list[str]:
    a, b, c, d = task.numbers
    candidates = [f"{a}+{b}+{c}+{d}", f"{a}*{b}+{c}-{d}",
                  f"({a}+{b})*({c}+{d})", f"{a}*{b}-{c}+{d}",
                  f"({a}-{b})*({c}+{d})", f"({a}+{b})*{c}-{d}",
                  f"{a}*{b}*{c}/{d}", f"({a}+{b}+{c})/{d}"]
    random.Random(task.seed + 19000).shuffle(candidates)
    return candidates


def messages_for(task: Task, prompt_version: str = "v1") -> list[dict]:
    if prompt_version == "v11":
        # At reset the numerical model estimates are still to be collected.
        return messages_for(task, "v1")
    if prompt_version == "v10":
        from .guided import inverse_worksheet
        return [
            {"role": "system", "content":
             "Solve a four-card arithmetic puzzle. Each row describes a possible expression. "
             "The calculator shows the value of its right operand and the value needed to "
             "reach the target. Find a row where these two numbers are equal and copy "
             "its expression. If no row matches, write your own expression. "
             "Reply with only an expression using the original cards exactly once."},
            {"role": "user", "content": f"Cards {list(task.numbers)}, target {task.target}\n"
             + inverse_worksheet(task) + "\nCopy the expression with matching values, or solve freely."}]
    if prompt_version == "v9":
        a, b, c, d = task.numbers
        return [{"role": "system", "content":
                 "You have a short worksheet before submitting the final four-card expression. "
                 "Evaluate each trial numerically. If it reaches the target, record it and stop. "
                 "Otherwise try another grouping. Use each of the four cards once."},
                {"role": "user", "content": f"Cards: {a}, {b}, {c}, {d}. Target: {task.target}.\n"
                 f"First try {a}+{b}+{c}+{d}. Next try {a}*{b}+{c}-{d}. "
                 "If neither works, try another expression using + - * / and parentheses. "
                 "Use short equation lines."}]
    if prompt_version in ("v7", "v8"):
        from .guided import worksheet
        lines = [f"{chr(65+i)}. {x}{op}{y}    =    {u} {op} {v}"
                 for i, ((x, u), op, (y, v)) in enumerate(worksheet(task))]
        instruction = ("Reply with the four-card expression. You may also write your own expression."
                       if prompt_version == "v7" else "Reply with the letter of your chosen row.")
        return [
            {"role": "system", "content":
             "Find the target using the four cards once each. On each row the calculator "
             "has simplified the left and right sides of the final operation. Compute that "
             "last operation and choose a row whose value equals the target. Some puzzles "
             "have no correct row. " + instruction},
            {"role": "user", "content": f"Cards: {list(task.numbers)}\nTarget: {task.target}\n"
             + "\n".join(lines) + f"\nTarget: {task.target}. " + instruction},
        ]
    if prompt_version == "v6":
        return [
            {"role": "system", "content": (
                "Use four number cards exactly once to reach the target using + - * / "
                "and parentheses. Fill in a short arithmetic worksheet. First write out the "
                "sum of all four cards and compute its value. If it misses, test products, "
                "differences, divisions or other groupings on subsequent lines. Compute the "
                "value of each trial. Once a trial reaches the target, copy its expression "
                "on one last line starting with FINAL:. Use only the original cards on that line.\n"
                "Example for [1, 2, 3, 4], target 21:\n"
                "1+2+3+4 = 10\n(1+2)*(3+4) = 21\nFINAL: (1+2)*(3+4)")},
            {"role": "user", "content": f"Numbers: {list(task.numbers)}\nTarget: {task.target}"},
        ]
    if prompt_version == "v5":
        messages = messages_for(task, "v4")
        messages[0]["content"] = (
            "Solve the four-card target puzzle. Use each card exactly once and only "
            "+ - * / and parentheses. You may use a few lines for trial arithmetic. "
            "Check the sum and the product of the first two cards plus or minus the others, "
            "then try other combinations if needed. Submit exactly one final line, "
            "FINAL: followed by the expression using the original cards. "
            "For example, with [1,2,3,4] targeting 21 the final line is FINAL: (1+2)*(3+4)."
        )
        messages[-1]["content"] = messages[-1]["content"].replace(
            "Return ONLY the expression.", "End with FINAL: and your single expression.")
        return messages
    if prompt_version not in ("v1", "v2", "v3", "v4"):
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
    if prompt_version in ("v2", "v3", "v4"):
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
    if prompt_version in ("v3", "v4"):
        messages[-1]["content"] += (
            "\nSuggested candidates (not guaranteed to work):\n" + "\n".join(suggested_expressions(task))
            + "\nCalculate and select a candidate that equals the target. You may "
            "write another expression if none works. Return ONLY the expression."
        )
    if prompt_version == "v4":
        messages[-1]["content"] += (
            "\nPair calculations, grouped into disjoint pairs. Within a row, combine "
            "one value from each bracket to reach the target. You can also use a "
            "different grouping. Substitute the original cards in the final expression.\n"
            + pair_sheet(task.numbers)
        )
    return messages


def submission_messages(task, draft):
    return messages_for(task, "v9") + [{"role": "assistant", "content": draft},
            {"role": "user", "content": f"Now submit one expression equal to {task.target}. "
             f"Use exactly the original four cards {list(task.numbers)}. Output only the expression."}]


class InvalidExpression(ValueError):
    pass


def submitted_answer(output: str, prompt_version: str) -> str | None:
    """Take only the explicit final submission in worksheet mode, even if a trial was correct."""
    if prompt_version not in ("v5", "v6"):
        return output
    if not isinstance(output, str) or len(output) > 4096:
        return None
    lines = output.rstrip(" \t\r\n").split("\n")
    finals = [i for i, line in enumerate(lines) if line.lstrip(" \t").upper().startswith("FINAL:")]
    if not lines or finals != [len(lines) - 1]:
        return None
    return lines[-1].lstrip(" \t")[len("FINAL:"):].strip(" \t")


def score_response(task: Task, output: str, prompt_version: str) -> Verdict:
    if prompt_version == "v8":
        from .guided import worksheet
        if not isinstance(output, str) or re.fullmatch("[A-P]", output) is None:
            return Verdict(False, "invalid_choice", "Expected one offered letter A through P")
        (left, _), op, (right, _) = worksheet(task)[ord(output) - ord("A")]
        return verify(task, f"{left}{op}{right}")
    if prompt_version not in ("v5", "v6"):
        return verify(task, output)
    answer = submitted_answer(output, prompt_version)
    if answer is None:
        return Verdict(False, "invalid_submission", "Expected one final submission on the last line")
    return verify(task, answer)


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
        self.prompt_version = prompt_version
        return {"task": self.task.to_dict(), "messages": messages_for(self.task, prompt_version),
                "actions": self.actions}

    def step(self, expression: str) -> Verdict:
        if self.task is None or self.done:
            raise RuntimeError("Call reset before submitting one action per episode")
        self.done = True
        return score_response(self.task, expression, self.prompt_version)
