import argparse
import json
from pathlib import Path
import sys

from .dataset import audit, read_config, read_json, read_jsonl, save_run, write_json
from .redteam import run_redteam


def main() -> int:
    parser = argparse.ArgumentParser(description="LAB 19: exact arithmetic synthetic dataset")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Run a real local model (requires MLX)")
    generate.add_argument("--config", type=Path, default=Path("config/experiment.json"))
    generate.add_argument("--out", type=Path, required=True)
    generate.add_argument("--study", type=Path, help="Pinned study manifest for calibration/evaluation runs")
    check = commands.add_parser("audit", help="Offline verification of every saved artifact")
    check.add_argument("run", type=Path)
    replay = commands.add_parser("replay", help="Rebuild labels and metrics offline into a new directory")
    replay.add_argument("run", type=Path)
    replay.add_argument("--out", type=Path, required=True)
    redteam = commands.add_parser("redteam", help="Check explicit attacks and valid controls")
    redteam.add_argument("--out", type=Path)
    redteam.add_argument("--mode", choices=("expression", "steps"), default="expression")
    study_check = commands.add_parser("study-check", help="Validate the frozen disjoint evaluation protocol")
    study_check.add_argument("study", type=Path)
    compare = commands.add_parser("compare", help="Audited paired comparison of the held-out runs")
    compare.add_argument("expression", type=Path)
    compare.add_argument("steps", type=Path)
    compare.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "audit":
            result = audit(args.run)
        elif args.command == "replay":
            if args.out.exists():
                raise ValueError(f"Output already exists: {args.out}; choose a new directory")
            # Audit the source first; don't bless altered inputs by replaying.
            audit(args.run)
            result = save_run(args.out, read_config(args.run / "config.json"),
                              read_jsonl(args.run / "raw.jsonl"),
                              read_json(args.run / "manifest.json")["provenance"],
                              study=read_json(args.run / "study.json")
                              if (args.run / "study.json").exists() else None)
        elif args.command == "study-check":
            from .study import fingerprint, validate_study
            study = validate_study(read_json(args.study))
            result = {"study_sha256": fingerprint(study),
                      "calibration_tasks": len(study["calibration_task_seeds"]),
                      "evaluation_tasks": len(study["evaluation_task_seeds"]),
                      "evaluation_task_seeds": study["evaluation_task_seeds"],
                      "semantic_overlap": 0}
        elif args.command == "compare":
            from .comparison import compare_runs
            result = compare_runs(args.expression, args.steps)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                write_json(args.out, result)
        elif args.command == "redteam":
            if args.mode == "steps":
                from .redteam import run_step_redteam
                result = run_step_redteam()
            else:
                result = run_redteam()
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                write_json(args.out, result)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 1 if result["mismatches"] else 0
        else:
            from .generation import generate_run
            result = generate_run(args.config, args.out, study_path=args.study)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
