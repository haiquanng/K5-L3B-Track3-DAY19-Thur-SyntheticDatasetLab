import copy
import json
from pathlib import Path
import tempfile
import unittest

from arithmetic_lab.dataset import (audit, build_artifacts, make_row, read_config,
                                    write_json, write_jsonl, save_run)
from arithmetic_lab.solver import solve
from arithmetic_lab.environment import make_task

CONFIG = {"model": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
          "revision": "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3",
          "task_seeds": [0, 1], "attempts_per_task": 3, "sampling_seed": 19,
          "temperature": 0.8, "top_p": 0.95, "max_tokens": 128}


def fixture_rows(config):
    rows = []
    for index, seed in enumerate(config["task_seeds"]):
        task = make_task(seed)
        expression = solve(task.numbers, task.target)
        for attempt in range(config["attempts_per_task"]):
            rows.append(make_row(config, index, attempt,
                                 expression if attempt < 2 else "999"))
    return rows


class DatasetTests(unittest.TestCase):
    def test_counts_and_deduplication_come_from_real_verification(self):
        artifacts = build_artifacts(fixture_rows(CONFIG), CONFIG)
        summary = artifacts["summary.json"]
        self.assertEqual((summary["generated"], summary["passed"], summary["failed"],
                          summary["kept"], summary["duplicates"]), (6, 4, 2, 2, 2))
        self.assertEqual(summary["tasks_with_both"], 2)
        self.assertEqual(sum(summary["rejection_reasons"].values()), 2)
        self.assertEqual(len(artifacts["accepted.jsonl"]), 2)
        self.assertEqual(len(artifacts["rejected.jsonl"]), 2)

    def test_partial_run_and_mismatched_task_prompt_or_seed_are_rejected(self):
        rows = fixture_rows(CONFIG)
        with self.assertRaises(ValueError):
            build_artifacts(rows[:-1], CONFIG)
        for field, value in [("task", {}), ("messages", []), ("sampling_seed", 0),
                             ("id", "fake"), ("attempt", True)]:
            altered = copy.deepcopy(rows)
            altered[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_artifacts(altered, CONFIG)

    def test_audit_detects_changes_in_every_saved_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture_rows(CONFIG)
            save_run(root, CONFIG, rows, {"backend": "test fixture, not model generation"})
            self.assertEqual(audit(root)["generated"], 6)
            for name in ["raw.jsonl", "accepted.jsonl", "rejected.jsonl", "duplicates.jsonl", "sft.jsonl",
                         "summary.json", "manifest.json", "config.json"]:
                path = root / name
                original = path.read_text()
                path.write_text("{}\n")
                with self.subTest(name=name), self.assertRaises(ValueError):
                    audit(root)
                path.write_text(original)

    def test_audit_detects_tampered_trace_even_with_same_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_run(root, CONFIG, fixture_rows(CONFIG), {"backend": "test fixture"})
            path = root / "accepted.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0]["verdict"]["trace"][0]["result"] = "999"
            write_jsonl(path, rows)
            with self.assertRaises(ValueError):
                audit(root)

    def test_audit_detects_boolean_replaced_with_integer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_run(root, CONFIG, fixture_rows(CONFIG), {"backend": "test fixture"})
            path = root / "accepted.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0]["verdict"]["passed"] = 1
            write_jsonl(path, rows)
            with self.assertRaises(ValueError):
                audit(root)

    def test_audit_rejects_provenance_that_contradicts_model_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_run(root, CONFIG, fixture_rows(CONFIG), {"backend": "test fixture"})
            path = root / "manifest.json"
            manifest = json.loads(path.read_text())
            for altered in [{"model": "fake model"}, {"revision": False}, {"backend": ""}]:
                bad = copy.deepcopy(manifest)
                bad["provenance"].update(altered)
                write_json(path, bad)
                with self.subTest(altered=altered), self.assertRaises(ValueError):
                    audit(root)

    def test_invalid_config_is_rejected_before_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for key, value in [("attempts_per_task", 0), ("attempts_per_task", True),
                               ("task_seeds", [0, 0]), ("task_seeds", []),
                               ("task_seeds", [-1]), ("temperature", float("nan")),
                               ("temperature", 10**1000), ("sampling_seed", 2**64 - 1),
                               ("top_p", 0), ("revision", "main"), ("max_tokens", -1)]:
                # Deliberately write nonstandard NaN to exercise input rejection.
                path.write_text(json.dumps({**CONFIG, key: value}))
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    read_config(path)


if __name__ == "__main__":
    unittest.main()
