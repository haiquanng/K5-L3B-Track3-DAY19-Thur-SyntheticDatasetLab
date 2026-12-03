import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from arithmetic_lab.dataset import save_run
from test_dataset import CONFIG, fixture_rows


class CLITests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "arithmetic_lab", *map(str, args)],
                              capture_output=True, text=True)

    def test_offline_audit_and_replay_with_no_model_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "source"
            save_run(root, CONFIG, fixture_rows(CONFIG), {"backend": "test fixture"})
            result = self.run_cli("audit", root)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["generated"], 6)
            destination = Path(tmp) / "replay"
            result = self.run_cli("replay", root, "--out", destination)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((root / "accepted.jsonl").read_bytes(),
                             (destination / "accepted.jsonl").read_bytes())
            self.assertEqual(self.run_cli("audit", destination).returncode, 0)
            # An existing result must never be overwritten accidentally.
            self.assertNotEqual(self.run_cli("replay", root, "--out", destination).returncode, 0)

    def test_redteam_matches_all_expected_results(self):
        result = self.run_cli("redteam")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["mismatches"], 0)
        self.assertGreaterEqual(report["attacks_blocked"], 15)
        self.assertTrue(report["naive_bypass"]["naive_passed"])
        self.assertFalse(report["naive_bypass"]["strict_passed"])

    def test_invalid_run_returns_failure_without_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_cli("audit", tmp)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("error:", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_study_check_and_trajectory_replay_work_offline(self):
        result = self.run_cli("study-check", "config/study.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["semantic_overlap"], 0)
        from test_trajectory_dataset import CONFIG as STEP_CONFIG, fixture_rows as step_rows
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "source"
            destination = Path(tmp) / "replay"
            save_run(root, STEP_CONFIG, step_rows(), {"backend": "test fixture"})
            result = self.run_cli("replay", root, "--out", destination)
            self.assertEqual(result.returncode, 0, result.stderr)
            for file in root.iterdir():
                self.assertEqual(file.read_bytes(), (destination / file.name).read_bytes())
            result = self.run_cli("compare", root, root)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("Traceback", result.stderr)

    def test_step_redteam_checks_action_protocol(self):
        result = self.run_cli("redteam", "--mode", "steps")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["mismatches"], 0)
        self.assertEqual(report["valid_controls"], 3)
        self.assertGreaterEqual(report["attacks_blocked"], 15)


if __name__ == "__main__":
    unittest.main()
