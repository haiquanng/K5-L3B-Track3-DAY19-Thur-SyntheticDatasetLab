import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from arithmetic_lab.dataset import audit, build_artifacts, save_run, write_json, write_jsonl
from arithmetic_lab.trajectories import collect_episode
from arithmetic_lab.study import PARAMETERS, build_study, check_study_config, fingerprint
from arithmetic_lab.comparison import paired_outcomes

CONFIG = {**PARAMETERS, "task_seeds": [0], "mode": "steps-v1"}
SUM_ACTIONS = ['{"left":0,"op":"+","right":1}',
               '{"left":2,"op":"+","right":3}',
               '{"left":4,"op":"+","right":5}']


def fixture_rows(config=CONFIG):
    rows = []
    for attempt in range(config["attempts_per_task"]):
        outputs = iter(SUM_ACTIONS if attempt < 2 else ["{}"])  # genuine test fixture
        rows.append(collect_episode(config, 0, attempt, lambda messages: next(outputs)))
    return rows


class TrajectoryDatasetTests(unittest.TestCase):
    def test_evaluation_cannot_start_with_uncommitted_code(self):
        from arithmetic_lab.generation import generate_run
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "must-not-exist"
            with patch("arithmetic_lab.generation.source_state", return_value={"source_dirty": True}):
                with self.assertRaisesRegex(ValueError, "Commit all code/config"):
                    generate_run(Path("config/evaluation-steps.json"), out, Path("config/study.json"))
            self.assertFalse(out.exists())

    def test_complete_episodes_filter_and_export_the_actual_conversation(self):
        rows = fixture_rows()
        artifacts = build_artifacts(rows, CONFIG)
        summary = artifacts["summary.json"]
        self.assertEqual([summary[k] for k in ("generated", "passed", "failed", "kept", "duplicates")],
                         [3, 2, 1, 1, 1])
        self.assertEqual(summary["model_calls"], 7)
        self.assertEqual(summary["accepted_actions"], 6)
        accepted = artifacts["accepted.jsonl"][0]
        self.assertEqual(len(accepted["transitions"]), 3)
        sft_messages = artifacts["sft.jsonl"][0]["messages"]
        self.assertEqual(len(sft_messages), 7)
        self.assertEqual(sft_messages[-1], {"role": "assistant", "content": SUM_ACTIONS[-1]})

    def test_replay_detects_tampered_observation_prompt_and_partial_episode(self):
        rows = fixture_rows()
        mutations = []
        changed = copy.deepcopy(rows); changed[0]["turns"][1]["messages"][-1]["content"] = "fake state"
        mutations.append(changed)
        changed = copy.deepcopy(rows); changed[0]["turns"] = changed[0]["turns"][:-1]
        mutations.append(changed)
        changed = copy.deepcopy(rows); changed[0]["turns"].append(changed[0]["turns"][-1])
        mutations.append(changed)
        for changed in mutations:
            with self.assertRaises(ValueError):
                build_artifacts(changed, CONFIG)

    def test_step_artifacts_audit_and_roundtrip_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "original"
            replay = Path(tmp) / "replay"
            rows = fixture_rows()
            save_run(root, CONFIG, rows, {"backend": "test fixture"})
            self.assertEqual(audit(root)["kept"], 1)
            save_run(replay, CONFIG, rows, json.loads((root / "manifest.json").read_text())["provenance"])
            for file in root.iterdir():
                self.assertEqual(file.read_bytes(), (replay / file.name).read_bytes())
            accepted = json.loads((root / "accepted.jsonl").read_text())
            accepted["transitions"][0]["created"]["value"] = "999"
            write_jsonl(root / "accepted.jsonl", [accepted])
            with self.assertRaises(ValueError):
                audit(root)

    def test_study_copy_is_required_and_fingerprint_checked(self):
        study = build_study()
        config = {**CONFIG, "task_seeds": study["calibration_task_seeds"],
                  "study_sha256": fingerprint(study), "study_split": "calibration"}
        check_study_config(config, study)
        for changed in [{**config, "task_seeds": [0]}, {**config, "study_sha256": "fake"},
                        {**config, "max_tokens": 1}]:
            with self.assertRaises(ValueError):
                check_study_config(changed, study)
        rows = []
        for index in range(len(config["task_seeds"])):
            for attempt in range(config["attempts_per_task"]):
                rows.append(collect_episode(config, index, attempt, lambda messages: "{}"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                save_run(root, config, rows, {"backend": "test fixture"})
            save_run(root, config, rows, {"backend": "test fixture"}, study=study)
            self.assertEqual(audit(root)["generated"], 18)
            copied = copy.deepcopy(study)
            copied["evaluation_task_seeds"][0] = 0
            write_json(root / "study.json", copied)
            with self.assertRaises(ValueError):
                audit(root)

    def test_paired_counts_track_wins_and_reject_unpaired_rows(self):
        def row(id, passed):
            return {"id": id, "verdict": {"passed": passed}}
        left = [row("a", True), row("b", False), row("c", True), row("d", False)]
        right = [row("a", True), row("b", True), row("c", False), row("d", False)]
        self.assertEqual(paired_outcomes(left, right),
                         {"both_pass": 1, "steps_only": 1, "expression_only": 1, "both_fail": 1})
        with self.assertRaises(ValueError):
            paired_outcomes(left, right[::-1])


if __name__ == "__main__":
    unittest.main()
