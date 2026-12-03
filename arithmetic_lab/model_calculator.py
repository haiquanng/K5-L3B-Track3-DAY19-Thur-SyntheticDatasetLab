"""Target-blind model arithmetic followed by a separately generated four-card answer."""

from dataclasses import replace
from fractions import Fraction
import re

from .guided import worksheet


def proposals(task):
    a, b, c, d = task.numbers
    rows = {}
    for cards in ((a, b, c, d), (b, d, a, c), (c, a, d, b)):
        for (left, x), op, (right, y) in worksheet(replace(task, numbers=cards)):
            rows[f"{left}{op}{right}"] = f"{x} {op} {y}"
    return rows


def questions(task):
    return list(dict.fromkeys(proposals(task).values()))


def calculation_prompt(question):
    return ("Complete each calculation with its value.\n"
            "3 + 4 = 7\n9 - 4 = 5\n6 * 3 = 18\n8 / 4 = 2\n"
            + question + " =")


def predicted_value(raw):
    first = raw.split("\n", 1)[0].strip()
    if not re.fullmatch(r"-?[0-9]{1,5}(?:/[1-9][0-9]{0,4}|\.[0-9]{1,5})?", first):
        return None
    return Fraction(first)


def shortlisted(task, predictions):
    operands = questions(task)
    if (not isinstance(predictions, list) or len(predictions) != len(operands)
            or any(not isinstance(s, str) or len(s) > 256 for s in predictions)):
        raise ValueError("Expected one raw numeric model completion per arithmetic question")
    guesses = dict(zip(operands, map(predicted_value, predictions)))
    return [expr for expr, question in proposals(task).items() if guesses[question] == task.target]


def final_messages(task, predictions):
    matches = shortlisted(task, predictions)
    hints = ("Another model pass estimated that these expressions reach the target:\n"
             + "\n".join(matches) if matches else "The numerical estimates gave no match.")
    return [{"role": "system", "content": "Use all four number cards exactly once and + - * / "
             "and parentheses to reach the target. The estimates below can be wrong. "
             "Submit only your best four-card expression."},
            {"role": "user", "content": f"Cards: {list(task.numbers)}\nTarget: {task.target}\n" + hints}]


def predict_values(model, tokenizer, task):
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler

    prompts = [tokenizer.encode(calculation_prompt(q), add_special_tokens=False) for q in questions(task)]
    return batch_generate(model, tokenizer, prompts, max_tokens=8,
                          sampler=make_sampler(temp=0.0), verbose=False).texts
