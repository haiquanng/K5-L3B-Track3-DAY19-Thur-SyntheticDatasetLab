"""Audited paired evaluation with explicit model-call budgets."""

from pathlib import Path

from .dataset import audit, build_artifacts, digest, read_config, read_json, read_jsonl


def paired_outcomes(expression_rows: list[dict], step_rows: list[dict]) -> dict:
    if ([row["id"] for row in expression_rows] != [row["id"] for row in step_rows]
            or not expression_rows):
        raise ValueError("Rows must pair by task/attempt in the same order")
    counts = {"both_pass": 0, "steps_only": 0, "expression_only": 0, "both_fail": 0}
    for left, right in zip(expression_rows, step_rows):
        a, b = left["verdict"]["passed"], right["verdict"]["passed"]
        key = "both_pass" if a and b else "expression_only" if a else "steps_only" if b else "both_fail"
        counts[key] += 1
    return counts


def compare_runs(expression_root: Path, steps_root: Path) -> dict:
    left, right = audit(expression_root), audit(steps_root)
    a, b = read_config(expression_root / "config.json"), read_config(steps_root / "config.json")
    if (a.get("mode") != "expression-v1" or b.get("mode") != "steps-v1"
            or a.get("study_split") != "evaluation" or b.get("study_split") != "evaluation"
            or a.get("study_sha256") != b.get("study_sha256")
            or a.get("study_sha256") is None):
        raise ValueError("Compare expression and stepped evaluation runs from the same pinned study")
    provenance_a = read_json(expression_root / "manifest.json")["provenance"]
    provenance_b = read_json(steps_root / "manifest.json")["provenance"]
    if any(provenance_a.get(key) != provenance_b.get(key) for key in ("git_commit", "source_sha256")):
        raise ValueError("Paired evaluation runs must use the same frozen source snapshot")
    artifacts = []
    for root, config in [(expression_root, a), (steps_root, b)]:
        outputs = build_artifacts(read_jsonl(root / "raw.jsonl"), config)
        rows = outputs["accepted.jsonl"] + outputs["duplicates.jsonl"] + outputs["rejected.jsonl"]
        by_id = {row["id"]: row for row in rows}
        artifacts.append([by_id[f"{seed}:{attempt}"] for seed in config["task_seeds"]
                          for attempt in range(config["attempts_per_task"])])
    return {"study_sha256": a["study_sha256"], "split": "evaluation",
            "source_commit": provenance_a["git_commit"], "source_sha256": provenance_a["source_sha256"],
            "expression_prompt_version": a.get("prompt_version", "v1"),
            "steps_prompt_version": b.get("prompt_version", "v1"),
            "tasks": left["tasks"], "attempts_per_task": a["attempts_per_task"],
            "pairing": "Same task, attempt and initial sampling seed; different prompts and call counts",
            "compute_caveat": "128 output tokens per call; steps can use three calls versus one expression call",
            "expression": left, "steps": right,
            "paired_episodes": paired_outcomes(*artifacts),
            "inputs": {"expression_raw_sha256": digest(expression_root / "raw.jsonl"),
                       "steps_raw_sha256": digest(steps_root / "raw.jsonl")}}
