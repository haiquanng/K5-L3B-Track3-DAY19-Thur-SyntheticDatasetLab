"""Optional real-model runner. Import MLX only when generation is requested."""

from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

from .dataset import make_row, read_config, read_json, save_run, write_json
from .environment import ArithmeticEnv, submission_messages


def source_state() -> dict:
    root = Path(__file__).resolve().parent.parent
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain",
                                      "--untracked-files=all", "--", "arithmetic_lab", "config"], text=True)
    hasher = hashlib.sha256()
    for path in sorted((root / "arithmetic_lab").glob("*.py")):
        hasher.update(path.name.encode() + b"\x00" + path.read_bytes())
    return {"git_commit": commit, "source_dirty": bool(status), "source_sha256": hasher.hexdigest()}


def generate_run(config_path: Path, out: Path, study_path: Path | None = None) -> dict:
    config = read_config(config_path)
    study = read_json(study_path) if study_path is not None else None
    if "study_sha256" in config:
        from .study import check_study_config
        check_study_config(config, study)
    elif study is not None:
        raise ValueError("Config must pin the supplied study")
    if out.exists():
        raise ValueError(f"Output already exists: {out}; choose a new directory")
    source = source_state()
    if config.get("study_split") == "evaluation" and source["source_dirty"]:
        raise ValueError("Commit all code/config changes before evaluation; the protocol must be frozen")
    try:
        import mlx.core as mx
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
    except ImportError as exc:
        raise ValueError("Local generation requires Apple Silicon and requirements-mlx.txt") from exc
    model, tokenizer = load(config["model"], revision=config["revision"], trust_remote_code=False)
    out.mkdir(parents=True)
    write_json(out / "config.json", config)
    provenance = {
        "backend": "mlx-lm", "model": config["model"], "revision": config["revision"], **source,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in
                     ("mlx", "mlx-lm", "transformers", "huggingface-hub", "numpy")},
        "mode": config.get("mode", "expression-v1"),
        "note": "Each recorded call is real; no solver answers injected, action repairs or retries",
    }
    write_json(out / "in_progress.json", provenance)
    rows = []
    started = time.monotonic()
    sampler = make_sampler(temp=config["temperature"], top_p=config["top_p"])
    env = ArithmeticEnv()

    def respond(messages, cards=None):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        processors = None
        limit = config["max_tokens"]
        if config.get("prompt_version") == "v9" and cards is None:
            limit = min(limit, 144)
        if config.get("prompt_version") in ("v7", "v10", "v11") or (config.get("prompt_version") == "v9" and cards is not None):
            from .guided import expression_processor
            processors = [expression_processor(tokenizer, cards)]
        elif config.get("prompt_version") == "v8":
            from .guided import choice_processor
            processors = [choice_processor(tokenizer, 16)]
            limit = 1
        return generate(model, tokenizer, prompt=prompt, max_tokens=limit, sampler=sampler,
                        logits_processors=processors, verbose=False)

    # Flush every raw response so interrupted runs remain inspectable. A partial
    # run has no complete manifest and is rejected by the offline audit.
    with (out / "raw.jsonl").open("w", encoding="utf-8") as raw:
        for index, seed in enumerate(config["task_seeds"]):
            predictions = None
            for attempt in range(config["attempts_per_task"]):
                base_seed = config["sampling_seed"] + index * config["attempts_per_task"] + attempt
                # Same initial seed per paired episode; later stepped calls
                # continue the stream, without reseeding or retrying actions.
                mx.random.seed(base_seed)
                if config.get("mode") == "steps-v1":
                    from .trajectories import collect_episode, label_episode
                    row = collect_episode(config, index, attempt, respond)
                    code = label_episode(row, config, index, attempt)["verdict"]["code"]
                else:
                    observation = env.reset(seed, config.get("prompt_version", "v1"))
                    messages = observation["messages"]
                    draft = None
                    if config.get("prompt_version") == "v9":
                        draft = respond(messages)
                        messages = submission_messages(env.task, draft)
                    elif config.get("prompt_version") == "v11":
                        from .model_calculator import final_messages, predict_values
                        if predictions is None:
                            predictions = predict_values(model, tokenizer, env.task)
                            mx.random.seed(base_seed)
                        messages = final_messages(env.task, predictions)
                    row = make_row(config, index, attempt, respond(messages, env.task.numbers), draft, predictions)
                    code = env.step(row["output"]).code
                raw.write(json.dumps(row, ensure_ascii=False) + "\n")
                raw.flush()
                rows.append(row)
                print(f"{len(rows)}/{len(config['task_seeds']) * config['attempts_per_task']} "
                      f"task={seed} attempt={attempt}: {code}", flush=True)
    provenance["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    provenance["elapsed_seconds"] = round(time.monotonic() - started, 3)
    summary = save_run(out, config, rows, provenance, study=study)
    (out / "in_progress.json").unlink()
    return summary
