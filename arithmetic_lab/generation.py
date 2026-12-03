"""Optional real-model runner. Import MLX only when generation is requested."""

from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

from .dataset import make_row, read_config, save_run, write_json
from .environment import ArithmeticEnv


def generate_run(config_path: Path, out: Path) -> dict:
    config = read_config(config_path)
    if out.exists():
        raise ValueError(f"Output already exists: {out}; choose a new directory")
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
        "backend": "mlx-lm", "model": config["model"], "revision": config["revision"],
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in
                     ("mlx", "mlx-lm", "transformers", "huggingface-hub", "numpy")},
        "note": "One actual model call per row; no solver answers injected or retries",
    }
    write_json(out / "in_progress.json", provenance)
    rows = []
    started = time.monotonic()
    sampler = make_sampler(temp=config["temperature"], top_p=config["top_p"])
    env = ArithmeticEnv()
    # Flush every raw response so interrupted runs remain inspectable. A partial
    # run has no complete manifest and is rejected by the offline audit.
    with (out / "raw.jsonl").open("w", encoding="utf-8") as raw:
        for index, seed in enumerate(config["task_seeds"]):
            for attempt in range(config["attempts_per_task"]):
                observation = env.reset(seed, config.get("prompt_version", "v1"))
                row = make_row(config, index, attempt, "")
                mx.random.seed(row["sampling_seed"])
                prompt = tokenizer.apply_chat_template(observation["messages"], tokenize=False,
                                                       add_generation_prompt=True)
                output = generate(model, tokenizer, prompt=prompt, max_tokens=config["max_tokens"],
                                  sampler=sampler, verbose=False)
                row["output"] = output
                raw.write(json.dumps(row, ensure_ascii=False) + "\n")
                raw.flush()
                rows.append(row)
                verdict = env.step(output)
                print(f"{len(rows)}/{len(config['task_seeds']) * config['attempts_per_task']} "
                      f"task={seed} attempt={attempt}: {verdict.code}", flush=True)
    provenance["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    provenance["elapsed_seconds"] = round(time.monotonic() - started, 3)
    summary = save_run(out, config, rows, provenance)
    (out / "in_progress.json").unlink()
    return summary
