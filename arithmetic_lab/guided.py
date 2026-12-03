"""Expression syntax and a card-only arithmetic worksheet for guided generation."""

from collections import Counter
from fractions import Fraction
from operator import add, sub, mul, truediv
import random

OPS = {"+": add, "-": sub, "*": mul, "/": truediv}


def worksheet(task):
    a, b, c, d = task.numbers
    # Split each suggestion at its outer operation. Never compute the last operation.
    def pair(x, op, y):
        return f"({x}{op}{y})", OPS[op](Fraction(x), Fraction(y))

    def triple(x, op1, y, op2, z):
        expr, value = pair(x, op1, y)
        return f"({expr}{op2}{z})", OPS[op2](value, z)

    def card(x):
        return str(x), x

    rows = [
        (pair(a, "+", b), "+", pair(c, "+", d)),
        (pair(a, "*", b), "+", pair(c, "-", d)),
        (pair(a, "*", b), "-", pair(c, "-", d)),
        (pair(a, "+", b), "*", pair(c, "+", d)),
        (pair(a, "+", b), "*", pair(c, "-", d)),
        (pair(a, "-", b), "*", pair(c, "+", d)),
        (pair(a, "*", c), "+", pair(b, "*", d)),
        (pair(a, "*", d), "-", pair(b, "*", c)),
        (triple(a, "+", b, "+", c), "*", card(d)),
        (triple(b, "+", c, "-", d), "*", card(a)),
        (triple(a, "*", b, "*", c), "/", card(d)),
        (triple(a, "+", b, "*", c), "-", card(d)),
        (pair(a, "+", c), "*", pair(b, "-", d)),
        (pair(a, "*", b), "+", pair(c, "*", d)),
        (pair(a, "*", d), "+", pair(b, "-", c)),
        (pair(a, "*", c), "+", pair(b, "+", d)),
    ]
    random.Random(task.seed + 23501).shuffle(rows)
    return rows


def inverse_worksheet(task):
    """For L op R = T, show R and the required R. No equality check or row filtering."""
    lines = []
    target = Fraction(task.target)
    for (left, x), op, (right, y) in worksheet(task):
        if op == "+":
            needed = str(target - x)
        elif op == "-":
            needed = str(x - target)
        elif op == "*":
            needed = str(target / x) if x else "impossible"
        else:
            needed = str(x / target) if x else "impossible"
        lines.append(f"right {y}, need {needed} | {left}{op}{right}")
    return "\n".join(lines)


def expression_choices(text, cards):
    """Possible next characters; None is EOS. All four cards must be consumed."""
    remaining = Counter(map(str, cards))
    groups = []   # number of binary operators inside each open pair, including nested groups
    operand = True
    for token in text:
        if token.isdigit():
            remaining[token] -= 1
            operand = False
        elif token == "(":
            groups.append(0)
        elif token == ")":
            groups.pop()
            operand = False
        else:
            groups = [count + 1 for count in groups]
            operand = True
    unused = sum(remaining.values())
    if operand:
        options = {digit for digit, count in remaining.items() if count > 0}
        if unused >= 2 and len(groups) < 3 and not text.endswith("("):
            options.add("(")
        return options
    options = set(OPS) if unused else set()
    if groups and groups[-1] > 0:
        options.add(")")
    if not unused and not groups:
        options.add(None)
    return options


def expression_processor(tokenizer, cards):
    """Mask logits by syntax and card availability only. No target is accepted."""
    import mlx.core as mx

    char_ids = {}
    for char in "123456789+-*/()":
        ids = tokenizer.encode(char, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Tokenizer must encode {char!r} as one token")
        char_ids[char] = ids[0]
    reverse = {token_id: char for char, token_id in char_ids.items()}
    # MLX passes the entire prompt on step one and appends one token at subsequent steps.
    start = None

    def process(tokens, logits):
        nonlocal start
        if start is None:
            start = tokens.size
        generated = tokens[start:].tolist()
        if tokenizer.eos_token_id in generated:
            return logits
        chars = "".join(reverse[t] for t in generated)
        options = expression_choices(chars, cards)
        ids = [char_ids[c] if c is not None else tokenizer.eos_token_id for c in options]
        masked = mx.full(logits.shape, -float("inf"), dtype=logits.dtype)
        masked[:, ids] = logits[:, ids]
        return masked

    return process


def choice_processor(tokenizer, count):
    import mlx.core as mx

    labels = [chr(65 + i) for i in range(count)]
    tokens = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
    if any(len(ids) != 1 for ids in tokens):
        raise ValueError("A choice label must encode as a single token")
    ids = [items[0] for items in tokens]
    def process(tokens, logits):
        masked = mx.full(logits.shape, -float("inf"), dtype=logits.dtype)
        masked[:, ids] = logits[:, ids]
        return masked
    return process
