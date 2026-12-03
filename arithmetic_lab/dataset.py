"""Offline labeling, deduplication and reproducible audit of archived runs."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

from .environment import (VERIFIER_VERSION, make_task, messages_for, score_response,
                          submission_messages, submitted_answer)

CONFIG_KEYS = {"model", "revision", "task_seeds", "attempts_per_task", "sampling_seed",
               "temperature", "top_p", "max_tokens"}
OPTIONAL_CONFIG_KEYS = {"prompt_version", "mode", "study_sha256", "study_split"}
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
            or set(config) - OPTIONAL_CONFIG_KEYS != CONFIG_KEYS):
        raise ValueError(f"Config must have exactly these fields: {sorted(CONFIG_KEYS)}")
    if config.get("prompt_version", "v1") not in {f"v{i}" for i in range(1, 12)}:
        raise ValueError("Unknown prompt_version")
    if config.get("mode", "expression-v1") not in ("expression-v1", "steps-v1"):
        raise ValueError("mode must be expression-v1 or steps-v1")
    if config.get("mode") == "steps-v1" and config.get("prompt_version", "v1") not in ("v1", "v2"):
        raise ValueError("Stepped mode supports prompt v1 or v2")
    if ("study_sha256" in config) != ("study_split" in config):
        raise ValueError("Study fingerprint and split must be specified together")
    if "study_sha256" in config:
        if (not isinstance(config["study_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", config["study_sha256"])
                or config["study_split"] not in ("calibration", "evaluation")):
            raise ValueError("Invalid study fingerprint or split")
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


def make_row(config, task_index: int, attempt: int, output: str, draft: str | None = None,
             predictions=None) -> dict:
    seed = config["task_seeds"][task_index]
    task = make_task(seed)
    prompt_version = config.get("prompt_version", "v1")
    if prompt_version == "v9" and not isinstance(draft, str):
        raise ValueError("Two-call worksheet requires the model's raw draft")
    messages = submission_messages(task, draft) if prompt_version == "v9" else messages_for(task, prompt_version)
    extra = {}
    if prompt_version == "v11":
        from .model_calculator import final_messages
        if predictions is None:
            raise ValueError("Missing raw numeric model predictions")
        messages = final_messages(task, predictions)
        extra["predictions"] = predictions
    return {"id": f"{seed}:{attempt}", "task": task.to_dict(), "messages": messages, **extra,
            "attempt": attempt,
            "sampling_seed": config["sampling_seed"] + task_index * config["attempts_per_task"] + attempt,
            "output": output}


def build_artifacts(rows: list[dict], config: dict) -> dict:
    validate_config(config)
    expected_count = len(config["task_seeds"]) * config["attempts_per_task"]
    if len(rows) != expected_count:
        raise ValueError(f"Incomplete run: expected {expected_count} rows, got {len(rows)}")
    if config.get("mode") == "steps-v1":
        from .trajectories import label_episode
        labeled = [label_episode(row, config, i // config["attempts_per_task"],
                                 i % config["attempts_per_task"]) for i, row in enumerate(rows)]
        return _partition_artifacts(labeled, config)
    labeled = []
    for index, seed in enumerate(config["task_seeds"]):
        task = make_task(seed)
        for attempt in range(config["attempts_per_task"]):
            row = rows[index * config["attempts_per_task"] + attempt]
            calculator = config.get("prompt_version") == "v11"
            keys = ROW_KEYS | {"predictions"} if calculator else ROW_KEYS
            if not isinstance(row, dict) or set(row) != keys or not isinstance(row["output"], str):
                raise ValueError("Invalid raw row schema")
            draft = None
            if config.get("prompt_version") == "v9":
                messages = row["messages"]
                if (not isinstance(messages, list) or len(messages) != 4
                        or not isinstance(messages[2], dict)):
                    raise ValueError("Missing raw model worksheet")
                draft = messages[2].get("content")
            predictions = row.get("predictions")
            if calculator and attempt and predictions != rows[index * config["attempts_per_task"]]["predictions"]:
                raise ValueError("Cached numeric predictions changed between attempts")
            expected = make_row(config, index, attempt, row["output"], draft, predictions)
            if json.dumps(row, sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise ValueError(f"Task, prompt, order or seed mismatch for {seed}:{attempt}")
            version = config.get("prompt_version", "v1")
            labeled.append({**row, "verdict": score_response(task, row["output"], version).to_dict()})
    return _partition_artifacts(labeled, config)


def _partition_artifacts(labeled_rows: list[dict], config: dict) -> dict:
    """Partition verified rows; shared by expression and trajectory replay."""
    accepted, rejected, duplicates = [], [], []
    seen = set()
    per_task = []
    family_counts = {}
    for index, seed in enumerate(config["task_seeds"]):
        task = make_task(seed)
        passed = 0
        family = family_counts.setdefault(task.family, {"generated": 0, "passed": 0})
        for attempt in range(config["attempts_per_task"]):
            labeled = labeled_rows[index * config["attempts_per_task"] + attempt]
            verdict = labeled["verdict"]
            passed += int(verdict["passed"])
            family["generated"] += 1
            family["passed"] += int(verdict["passed"])
            if not verdict["passed"]:
                rejected.append(labeled)
                continue
            # Same task semantics, same AST: whitespace/parentheses don't add data.
            key = (tuple(sorted(task.numbers)), task.target, verdict["canonical"])
            if key in seen:
                duplicates.append(labeled)
            else:
                seen.add(key)
                accepted.append(labeled)
        per_task.append({"seed": seed, "family": task.family, "passed": passed,
                         "failed": config["attempts_per_task"] - passed})
    total_passed = len(accepted) + len(duplicates)
    summary = {
        "generated": len(labeled_rows), "passed": total_passed, "failed": len(rejected),
        "kept": len(accepted), "duplicates": len(duplicates),
        "pass_rate": round(total_passed / len(labeled_rows), 6),
        "tasks": len(per_task), "attempts_per_task": config["attempts_per_task"],
        "tasks_with_pass": sum(t["passed"] > 0 for t in per_task),
        "tasks_with_both": sum(t["passed"] > 0 and t["failed"] > 0 for t in per_task),
        "tasks_all_pass": sum(t["failed"] == 0 for t in per_task),
        "tasks_all_fail": sum(t["passed"] == 0 for t in per_task),
        "rejection_reasons": dict(sorted(Counter(r["verdict"]["code"] for r in rejected).items())),
        "per_family": dict(sorted(family_counts.items())), "per_task": per_task,
    }
    stepped = config.get("mode") == "steps-v1"
    prompt_version = config.get("prompt_version", "v1")
    sft = []
    for row in accepted:
        if stepped:
            prompt = row["turns"][-1]["messages"]
            answer = row["turns"][-1]["output"]
        elif prompt_version in ("v5", "v6", "v9", "v11"):
            # Distill only the final expression; the model's trial calculations are ungraded.
            direct_prompt = "v4" if prompt_version == "v5" else "v1"
            prompt = messages_for(make_task(row["task"]["seed"]), direct_prompt)
            answer = submitted_answer(row["output"], prompt_version)
        else:
            prompt = row["messages"]
            answer = row["output"].strip()
        sft.append({"source_id": row["id"],
                    "messages": prompt + [{"role": "assistant", "content": answer}]})
    if "mode" in config:
        summary["mode"] = config["mode"]
        summary["model_calls"] = (sum(len(row["turns"]) for row in labeled_rows)
                                  if stepped else len(labeled_rows))
    if stepped:
        summary["accepted_actions"] = sum(t["accepted"] for row in labeled_rows
                                          for t in row["transitions"])
    if prompt_version == "v9":
        summary["model_calls"] = 2 * len(labeled_rows)
    if prompt_version == "v11":
        predictions = sum(len(row["predictions"]) for row in labeled_rows if row["attempt"] == 0)
        summary["numeric_completions"] = predictions
        summary["model_calls"] = predictions + len(labeled_rows)
        summary["inference_batches"] = len(per_task) + len(labeled_rows)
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
    if config.get("study_split") == "evaluation":
        if (provenance.get("source_dirty") is not False
                or not isinstance(provenance.get("git_commit"), str)
                or re.fullmatch(r"[0-9a-f]{40}", provenance["git_commit"]) is None
                or not isinstance(provenance.get("source_sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", provenance["source_sha256"]) is None):
            raise ValueError("Evaluation provenance must record a clean committed source snapshot")


def save_run(root: Path, config: dict, rows: list[dict], provenance: dict, study: dict | None = None):
    artifacts = build_artifacts(rows, config)
    if "study_sha256" in config:
        from .study import check_study_config
        check_study_config(config, study)
    elif study is not None:
        raise ValueError("Run config must pin the supplied study")
    provenance = dict(provenance)
    provenance.setdefault("model", config["model"])
    provenance.setdefault("revision", config["revision"])
    validate_provenance(provenance, config)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "config.json", config)
    if study is not None:
        write_json(root / "study.json", study)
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
    if "study_sha256" in config:
        from .study import check_study_config
        check_study_config(config, read_json(root / "study.json"))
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
