import copy
import unittest

from arithmetic_lab.environment import make_task
from arithmetic_lab.study import build_study, check_study_config, fingerprint, task_key, validate_study, PARAMETERS


class StudyTests(unittest.TestCase):
    def test_split_is_reproducible_balanced_and_semantically_disjoint(self):
        study = build_study()
        self.assertEqual(study, build_study())
        validate_study(study)
        self.assertEqual(len(study["evaluation_task_seeds"]), 24)
        evaluation = [make_task(seed) for seed in study["evaluation_task_seeds"]]
        keys = [task_key(task) for task in evaluation]
        self.assertEqual(len(set(keys)), 24)
        for family in ("sum", "mixed", "24"):
            self.assertEqual(sum(task.family == family for task in evaluation), 8)
        seen = {task_key(make_task(seed)) for seed in
                study["legacy_task_seeds"] + study["calibration_task_seeds"]}
        self.assertFalse(set(keys) & seen)

    def test_changed_or_overlapping_study_is_rejected(self):
        study = build_study()
        for field, value in [("evaluation_task_seeds", [0] * 24),
                             ("calibration_task_seeds", study["evaluation_task_seeds"][:6]),
                             ("evaluation_tasks", []), ("protocol_version", "fake")]:
            altered = copy.deepcopy(study)
            altered[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_study(altered)

    def test_fingerprint_ignores_dict_order_but_detects_content_changes(self):
        study = build_study()
        reordered = dict(reversed(list(study.items())))
        self.assertEqual(fingerprint(study), fingerprint(reordered))
        changed = {**study, "max_tokens": 64}
        self.assertNotEqual(fingerprint(study), fingerprint(changed))

    def test_evaluation_methods_and_prompts_are_pinned(self):
        study = build_study()
        config = {**PARAMETERS, "task_seeds": study["evaluation_task_seeds"],
                  "mode": "expression-v1", "prompt_version": "v3",
                  "study_sha256": fingerprint(study), "study_split": "evaluation"}
        check_study_config(config, study)
        for changed in [{**config, "prompt_version": "v1"}, {**config, "mode": "fake"},
                        {**config, "mode": "steps-v1", "prompt_version": "v1"}]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                check_study_config(changed, study)


if __name__ == "__main__":
    unittest.main()
