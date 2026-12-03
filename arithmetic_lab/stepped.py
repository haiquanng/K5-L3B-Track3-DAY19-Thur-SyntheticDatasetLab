"""A bounded environment where each model action combines two live cards."""

import json
from fractions import Fraction

from .environment import Task, Verdict, make_task, verify

STEP_VERSION = "steps-v1"
ACTION_LIMIT = 256
SYSTEM_PROMPT = (
    "Reach the target by combining cards. The environment calculates exact values for you. "
    "Each card has an ID and a value: choose IDs, not values. On each turn reply ONLY "
    'with one JSON object like {"left":0,"op":"+","right":1}. '
    "Choose two DIFFERENT IDs currently in the pool and one operation + - * /. "
    "The two cards disappear and a new card ID appears with the computed value. "
    "Use the feedback for your next action. All four original cards must be used; "
    "after exactly three valid actions the last value must equal the target. "
    "Invalid JSON, unavailable IDs or division by zero ends the episode. "
    "Addition is allowed: if all values sum to the target, add them one pair at a time. "
    "Do not return an expression, explanation, array, Markdown or extra fields."
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


class StepArithmeticEnv:
    def __init__(self):
        self.task = None
        self.done = False
        self.verdict = None
        self.steps = 0
        self._pool = {}
        self._next_id = 4

    def reset(self, task: Task | int) -> dict:
        self.task = make_task(task) if type(task) is int else task
        if not isinstance(self.task, Task):
            raise ValueError("reset requires a task or nonnegative integer seed")
        self._pool = {i: (Fraction(n), str(n)) for i, n in enumerate(self.task.numbers)}
        self._next_id = 4
        self.steps = 0
        self.done = False
        self.verdict = None
        return self.snapshot()

    def snapshot(self) -> dict:
        if self.task is None:
            raise RuntimeError("Call reset first")
        return {"target": self.task.target,
                "pool": [{"id": i, "value": str(value)} for i, (value, _) in self._pool.items()],
                "steps": self.steps, "remaining_steps": 3 - self.steps, "done": self.done}

    def _fail(self, code: str, reason: str) -> dict:
        self.done = True
        self.verdict = Verdict(False, code, reason)
        return {"accepted": False, "code": code, "reason": reason, "created": None,
                "state": self.snapshot(), "verdict": self.verdict.to_dict()}

    def step(self, output: str) -> dict:
        if self.task is None or self.done:
            raise RuntimeError("Call reset; an episode ends on an invalid action or after three moves")
        if not isinstance(output, str) or not output or len(output) > ACTION_LIMIT:
            return self._fail("invalid_action", "Action must be a nonempty string up to 256 characters")
        try:
            action = json.loads(output, object_pairs_hook=_unique_object)
        except (ValueError, RecursionError):
            return self._fail("invalid_json", "Expected one JSON object with unique fields")
        if not isinstance(action, dict) or set(action) != {"left", "op", "right"}:
            return self._fail("invalid_action", "Exactly left, op and right are required")
        left, op, right = action["left"], action["op"], action["right"]
        if type(left) is not int or type(right) is not int or left == right:
            return self._fail("invalid_ids", "Choose two distinct integer IDs")
        if left not in self._pool or right not in self._pool:
            return self._fail("unavailable_card", "A chosen ID is absent or already consumed")
        if not isinstance(op, str) or op not in ("+", "-", "*", "/"):
            return self._fail("invalid_operation", "Allowed operations are + - * /")
        a, ea = self._pool[left]
        b, eb = self._pool[right]
        if op == "/" and not b:
            return self._fail("division_by_zero", "Cannot divide by a zero-valued card")
        if op == "+":
            value = a + b
        elif op == "-":
            value = a - b
        elif op == "*":
            value = a * b
        else:
            value = a / b
        expression = f"({ea}{op}{eb})"
        del self._pool[left], self._pool[right]
        new_id = self._next_id
        self._pool[new_id] = (value, expression)
        self._next_id += 1
        self.steps += 1
        if len(self._pool) == 1:
            self.done = True
            # Cross-check the whole expression with the original AST/card verifier.
            self.verdict = verify(self.task, expression)
        return {"accepted": True,
                "code": self.verdict.code if self.done else "continue",
                "reason": self.verdict.reason if self.done else "Valid action; choose the next pair",
                "created": {"id": new_id, "value": str(value)},
                "state": self.snapshot(),
                "verdict": self.verdict.to_dict() if self.done else None}


def legal_actions(state: dict) -> list[dict]:
    """Full action space, excluding only illegal IDs and zero denominators."""
    cards = state["pool"]
    return [{"left": a["id"], "op": op, "right": b["id"]}
            for a in cards for b in cards if a["id"] != b["id"]
            for op in ("+", "-", "*", "/") if op != "/" or Fraction(b["value"]) != 0]


def _state_content(state: dict, version: str, feedback: str | None = None) -> str:
    content = {"state": state}
    if feedback is not None:
        content["feedback"] = feedback
    if version == "v2":
        content["allowed_actions"] = legal_actions(state)
    return json.dumps(content)


def initial_messages(env: StepArithmeticEnv, version: str = "v1") -> list[dict]:
    if version not in ("v1", "v2"):
        raise ValueError("Stepped prompt version must be v1 or v2")
    prompt = SYSTEM_PROMPT
    if version == "v2":
        prompt += (" The user supplies allowed_actions: COPY exactly one JSON object from this list. "
                   "These actions are legal, not guaranteed to solve the puzzle. The list changes "
                   "after every move: never copy an action from an earlier list. "
                   'For example, after IDs 0 and 1 disappear, an action using 0 is illegal. '
                   'If IDs 2, 3, 4 remain, {"left":2,"op":"+","right":3} combines two live cards.')
    return [{"role": "system", "content": prompt},
            {"role": "user", "content": _state_content(env.snapshot(), version)}]


def next_messages(messages: list[dict], output: str, transition: dict, version: str = "v1") -> list[dict]:
    return messages + [{"role": "assistant", "content": output},
                       {"role": "user", "content": _state_content(transition["state"], version,
                                                                    transition["code"])}]
