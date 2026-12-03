"""A fixed protocol that excludes semantic task overlap, not just seed reuse."""

from collections import Counter
import hashlib
import json

from .environment import Task, make_task

DEMONSTRATIONS = [((2, 4, 6, 8), 20), ((2, 3, 4, 1), 9),
                  ((1, 2, 3, 4), 21), ((1, 3, 4, 6), 24), ((1, 2, 3, 4), 10)]
PARAMETERS = {"model": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
              "revision": "8b403126fc14f14cfc99bb4cfa72ecbc129ea677",
              "attempts_per_task": 3, "sampling_seed": 1900,
              "temperature": 0.8, "top_p": 0.95, "max_tokens": 128}


def task_key(task: Task):
    return tuple(sorted(task.numbers)), task.target


def fingerprint(value) -> str:
    serialized = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def build_study(protocol_version: str = "arithmetic-study-v2") -> dict:
    if protocol_version not in ("arithmetic-study-v1", "arithmetic-study-v2"):
        raise ValueError("Unknown study protocol")
    legacy = list(range(24))
    calibration = list(range(100, 106))
    seen = {task_key(make_task(seed)) for seed in legacy + calibration}
    seen.update((tuple(sorted(cards)), target) for cards, target in DEMONSTRATIONS)
    counts = Counter()
    evaluation = []
    seed = 1000
    while len(evaluation) < 24:
        task = make_task(seed)
        key = task_key(task)
        if counts[task.family] < 8 and key not in seen:
            evaluation.append(seed)
            seen.add(key)
            counts[task.family] += 1
        seed += 1
    study = {"protocol_version": protocol_version, **PARAMETERS,
            "legacy_task_seeds": legacy, "calibration_task_seeds": calibration,
            "evaluation_task_seeds": evaluation,
            "calibration_tasks": [make_task(seed).to_dict() for seed in calibration],
            "evaluation_tasks": [make_task(seed).to_dict() for seed in evaluation],
            "demonstrations": [{"numbers": list(cards), "target": target}
                               for cards, target in DEMONSTRATIONS],
            "selection_rule": "Start at seed 1000; retain 8 per family, excluding all seen semantic task keys",
            "comparison": "expression/v3 versus steps/v1; matched task, attempt and initial sampling seed",
            "compute_limit": "128 output tokens per call; expression 1 call, steps up to 3 calls",
            "freeze_rule": "Commit this protocol and prompts before evaluation; do not tune on evaluation results"}
    if protocol_version == "arithmetic-study-v2":
        study["evaluation_methods"] = {"expression-v1": {"prompt_version": "v3"},
                                       "steps-v1": {"prompt_version": "v2"}}
        study["comparison"] = "expression/v3 versus stepped environment/v1 with action-menu prompt/v2"
        study["source_policy"] = "Evaluation requires committed clean code/config; record commit and source digest"
    return study


def validate_study(study: dict):
    # The protocol is deliberately fixed, including the selection algorithm and
    # model settings. A changed experiment needs a new protocol version.
    if (not isinstance(study, dict)
            or fingerprint(study) != fingerprint(build_study(study.get("protocol_version")))):
        raise ValueError("Study differs from its fixed arithmetic-study protocol")
    legacy = {task_key(make_task(seed)) for seed in study["legacy_task_seeds"]}
    calibration = {task_key(make_task(seed)) for seed in study["calibration_task_seeds"]}
    demonstration = {(tuple(sorted(item["numbers"])), item["target"])
                     for item in study["demonstrations"]}
    evaluation = {task_key(make_task(seed)) for seed in study["evaluation_task_seeds"]}
    if (len(calibration) != 6 or calibration & (legacy | demonstration)
            or len(evaluation) != 24 or evaluation & (legacy | calibration | demonstration)):
        raise ValueError("Study task contents overlap")
    return study


def check_study_config(config: dict, study: dict):
    validate_study(study)
    if config.get("study_sha256") != fingerprint(study):
        raise ValueError("Run config does not match the pinned study fingerprint")
    split = config.get("study_split")
    if split not in ("calibration", "evaluation"):
        raise ValueError("study_split must be calibration or evaluation")
    if split == "evaluation":
        if study["protocol_version"] != "arithmetic-study-v2":
            raise ValueError("Evaluation requires the method-pinned v2 protocol")
        method = study["evaluation_methods"].get(config.get("mode"))
        if method is None or config.get("prompt_version") != method["prompt_version"]:
            raise ValueError("Evaluation mode/prompt does not match the frozen method definition")
    if config["task_seeds"] != study[f"{split}_task_seeds"]:
        raise ValueError("Run tasks do not match the named study split")
    for key in PARAMETERS:
        if json.dumps(config.get(key)) != json.dumps(study[key]):
            raise ValueError(f"Study/run parameter mismatch: {key}")
