"""Offline labeling, deduplication and reproducible audit of archived runs."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

from .environment import VERIFIER_VERSION, make_task, messages_for, verify

CONFIG_KEYS = {"model", "revision", "task_seeds", "attempts_per_task", "sampling_seed",
               "temperature", "top_p", "max_tokens"}
ROW_KEYS = {"id", "task", "messages", "attempt", "sampling_seed", "output"}


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                            for row in rows), encoding="utf-8")


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc


def read_jsonl(path: Path):
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read JSONL {path}: {exc}") from exc


def validate_config(config):
    if (not isinstance(config, dict)
            or set(config) - {"prompt_version"} != CONFIG_KEYS):
        raise ValueError(f"Config must have exactly these fields: {sorted(CONFIG_KEYS)}")
    if config.get("prompt_version", "v1") not in ("v1", "v2", "v3"):
        raise ValueError("prompt_version must be v1, v2 or v3")
    if not isinstance(config["model"], str) or not config["model"]:
        raise ValueError("model must be a nonempty Hugging Face repo ID")
    if not isinstance(config["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", config["revision"]):
        raise ValueError("revision must pin a 40-character model commit SHA")
    seeds = config["task_seeds"]
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("task_seeds must be unique nonnegative integers")
    for key in ("attempts_per_task", "max_tokens", "sampling_seed"):
        if type(config[key]) is not int or config[key] < (0 if key == "sampling_seed" else 1):
            raise ValueError(f"Invalid {key}")
    last_seed = config["sampling_seed"] + len(seeds) * config["attempts_per_task"] - 1
    if last_seed >= 2**64:
        raise ValueError("All derived sampling seeds must fit an unsigned 64-bit integer")
    for key in ("temperature", "top_p"):
        value = config[key]
        try:
            finite = type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"Invalid {key}")
    if config["temperature"] < 0 or not 0 < config["top_p"] <= 1:
        raise ValueError("Require temperature >= 0 and 0 < top_p <= 1")
    return config


def read_config(path: Path):
    return validate_config(read_json(path))


def make_row(config, task_index: int, attempt: int, output: str) -> dict:
    seed = config["task_seeds"][task_index]
    task = make_task(seed)
    return {"id": f"{seed}:{attempt}", "task": task.to_dict(),
            "messages": messages_for(task, config.get("prompt_version", "v1")),
            "attempt": attempt,
            "sampling_seed": config["sampling_seed"] + task_index * config["attempts_per_task"] + attempt,
            "output": output}


def build_artifacts(rows: list[dict], config: dict) -> dict:
    validate_config(config)
    expected_count = len(config["task_seeds"]) * config["attempts_per_task"]
    if len(rows) != expected_count:
        raise ValueError(f"Incomplete run: expected {expected_count} rows, got {len(rows)}")
    accepted, rejected, duplicates = [], [], []
    seen = set()
    per_task = []
    family_counts = {}
    for index, seed in enumerate(config["task_seeds"]):
        task = make_task(seed)
        passed = 0
        family = family_counts.setdefault(task.family, {"generated": 0, "passed": 0})
        for attempt in range(config["attempts_per_task"]):
            row = rows[index * config["attempts_per_task"] + attempt]
            if not isinstance(row, dict) or set(row) != ROW_KEYS or not isinstance(row["output"], str):
                raise ValueError("Invalid raw row schema")
            expected = make_row(config, index, attempt, row["output"])
            # JSON serialization distinguishes bools from integer indices/seeds.
            if json.dumps(row, sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise ValueError(f"Task, prompt, order or seed mismatch for {seed}:{attempt}")
            verdict = verify(task, row["output"])
            labeled = {**row, "verdict": verdict.to_dict()}
            passed += int(verdict.passed)
            family["generated"] += 1
            family["passed"] += int(verdict.passed)
            if not verdict.passed:
                rejected.append(labeled)
                continue
            # Same task semantics, same AST: whitespace/parentheses don't add data.
            key = (tuple(sorted(task.numbers)), task.target, verdict.canonical)
            if key in seen:
                duplicates.append(labeled)
            else:
                seen.add(key)
                accepted.append(labeled)
        per_task.append({"seed": seed, "family": task.family, "passed": passed,
                         "failed": config["attempts_per_task"] - passed})
    total_passed = len(accepted) + len(duplicates)
    summary = {
        "generated": len(rows), "passed": total_passed, "failed": len(rejected),
        "kept": len(accepted), "duplicates": len(duplicates),
        "pass_rate": round(total_passed / len(rows), 6),
        "tasks": len(per_task), "attempts_per_task": config["attempts_per_task"],
        "tasks_with_pass": sum(t["passed"] > 0 for t in per_task),
        "tasks_with_both": sum(t["passed"] > 0 and t["failed"] > 0 for t in per_task),
        "tasks_all_pass": sum(t["failed"] == 0 for t in per_task),
        "tasks_all_fail": sum(t["passed"] == 0 for t in per_task),
        "rejection_reasons": dict(sorted(Counter(r["verdict"]["code"] for r in rejected).items())),
        "per_family": dict(sorted(family_counts.items())), "per_task": per_task,
    }
    sft = [{"source_id": row["id"], "messages": row["messages"] +
            [{"role": "assistant", "content": row["output"].strip()}]} for row in accepted]
    return {"accepted.jsonl": accepted, "rejected.jsonl": rejected,
            "duplicates.jsonl": duplicates, "sft.jsonl": sft, "summary.json": summary}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_provenance(provenance: dict, config: dict):
    if (not isinstance(provenance, dict)
            or not isinstance(provenance.get("backend"), str) or not provenance["backend"]
            or provenance.get("model") != config["model"]
            or provenance.get("revision") != config["revision"]):
        raise ValueError("Provenance must name a backend and match config model/revision")


def save_run(root: Path, config: dict, rows: list[dict], provenance: dict):
    artifacts = build_artifacts(rows, config)
    provenance = dict(provenance)
    provenance.setdefault("model", config["model"])
    provenance.setdefault("revision", config["revision"])
    validate_provenance(provenance, config)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "config.json", config)
    write_jsonl(root / "raw.jsonl", rows)
    for name, value in artifacts.items():
        (write_jsonl if name.endswith(".jsonl") else write_json)(root / name, value)
    write_json(root / "manifest.json", {
        "status": "complete", "verifier_version": VERIFIER_VERSION,
        "config_sha256": digest(root / "config.json"),
        "raw_sha256": digest(root / "raw.jsonl"), "provenance": provenance,
    })
    return artifacts["summary.json"]


def audit(root: Path) -> dict:
    config = read_config(root / "config.json")
    manifest = read_json(root / "manifest.json")
    if (not isinstance(manifest, dict) or manifest.get("status") != "complete"
            or manifest.get("verifier_version") != VERIFIER_VERSION
            or manifest.get("config_sha256") != digest(root / "config.json")
            or manifest.get("raw_sha256") != digest(root / "raw.jsonl")
            or not isinstance(manifest.get("provenance"), dict)):
        raise ValueError("Manifest status, version or input hashes do not match")
    validate_provenance(manifest["provenance"], config)
    artifacts = build_artifacts(read_jsonl(root / "raw.jsonl"), config)
    for name, expected in artifacts.items():
        actual = (read_jsonl if name.endswith(".jsonl") else read_json)(root / name)
        if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError(f"Artifact differs from offline recomputation: {name}")
    return artifacts["summary.json"]
