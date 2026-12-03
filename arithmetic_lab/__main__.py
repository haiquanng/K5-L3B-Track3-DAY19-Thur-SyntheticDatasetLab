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
    check = commands.add_parser("audit", help="Offline verification of every saved artifact")
    check.add_argument("run", type=Path)
    replay = commands.add_parser("replay", help="Rebuild labels and metrics offline into a new directory")
    replay.add_argument("run", type=Path)
    replay.add_argument("--out", type=Path, required=True)
    redteam = commands.add_parser("redteam", help="Check explicit attacks and valid controls")
    redteam.add_argument("--out", type=Path)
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
                              read_json(args.run / "manifest.json")["provenance"])
        elif args.command == "redteam":
            result = run_redteam()
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                write_json(args.out, result)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 1 if result["mismatches"] else 0
        else:
            from .generation import generate_run
            result = generate_run(args.config, args.out)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
