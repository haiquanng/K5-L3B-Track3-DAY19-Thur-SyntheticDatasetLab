"""Capture real calls and replay every action and environment observation."""

import json

from .environment import make_task
from .stepped import StepArithmeticEnv, initial_messages, next_messages

EPISODE_KEYS = {"id", "task", "attempt", "sampling_seed", "turns"}


def _header(config: dict, task_index: int, attempt: int) -> dict:
    seed = config["task_seeds"][task_index]
    return {"id": f"{seed}:{attempt}", "task": make_task(seed).to_dict(), "attempt": attempt,
            "sampling_seed": config["sampling_seed"] + task_index * config["attempts_per_task"] + attempt}


def collect_episode(config: dict, task_index: int, attempt: int, respond) -> dict:
    """respond(messages) makes exactly one model call; no retries or repairs."""
    row = {**_header(config, task_index, attempt), "turns": []}
    env = StepArithmeticEnv()
    env.reset(config["task_seeds"][task_index])
    version = config.get("prompt_version", "v1")
    messages = initial_messages(env, version)
    while not env.done:
        output = respond(messages)
        if not isinstance(output, str):
            raise ValueError("Model backend must return a string")
        row["turns"].append({"messages": messages, "output": output})
        transition = env.step(output)
        messages = next_messages(messages, output, transition, version)
    return row


def label_episode(row: dict, config: dict, task_index: int, attempt: int) -> dict:
    if not isinstance(row, dict) or set(row) != EPISODE_KEYS:
        raise ValueError("Invalid trajectory row schema")
    header = {key: value for key, value in row.items() if key != "turns"}
    if json.dumps(header, sort_keys=True) != json.dumps(_header(config, task_index, attempt), sort_keys=True):
        raise ValueError("Trajectory task, attempt, order or sampling seed mismatch")
    turns = row["turns"]
    if not isinstance(turns, list) or not 1 <= len(turns) <= 3:
        raise ValueError("A completed episode requires 1..3 model calls")
    env = StepArithmeticEnv()
    env.reset(config["task_seeds"][task_index])
    version = config.get("prompt_version", "v1")
    messages = initial_messages(env, version)
    transitions = []
    for turn in turns:
        if env.done:
            raise ValueError("Trajectory contains actions after the episode ended")
        if (not isinstance(turn, dict) or set(turn) != {"messages", "output"}
                or not isinstance(turn["output"], str)):
            raise ValueError("Invalid model-call schema")
        if json.dumps(turn["messages"], sort_keys=True) != json.dumps(messages, sort_keys=True):
            raise ValueError("Trajectory prompt or feedback differs from environment replay")
        transition = env.step(turn["output"])
        transitions.append(transition)
        messages = next_messages(messages, turn["output"], transition, version)
    if not env.done:
        raise ValueError("Incomplete trajectory; environment has not terminated")
    return {**row, "transitions": transitions, "verdict": env.verdict.to_dict()}
