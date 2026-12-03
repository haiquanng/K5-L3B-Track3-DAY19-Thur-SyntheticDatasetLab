from dataclasses import replace
import unittest

from arithmetic_lab.dataset import build_artifacts, make_row
from arithmetic_lab.environment import ArithmeticEnv, make_task, messages_for, pair_sheet, verify
from test_dataset import CONFIG


class WorksheetTests(unittest.TestCase):
    def test_pair_sheet_uses_only_pairs_and_never_the_target(self):
        task = make_task(0)
        suffix = pair_sheet(task.numbers)
        self.assertEqual(len(suffix.splitlines()), 3)
        self.assertIn("3/4=3/4", pair_sheet((3, 4, 3, 4)))
        for variant in ("v4", "v5"):
            for target in (1, 97):
                prompt = messages_for(replace(task, target=target), variant)
                self.assertTrue(prompt[-1]["content"].endswith(suffix))

    def test_only_one_explicit_final_answer_can_pass(self):
        env = ArithmeticEnv()
        task = make_task(0)
        correct = "+".join(map(str, task.numbers))
        for version in ("v5", "v6"):
            for output in (correct, f"FINAL: {correct}\nMore", f"FINAL: {correct}\nFinal: {correct}",
                           f"trial {correct}\nFINAL: 9", f"FINAL: {correct} # skip",
                           f"FINAL: {correct}\u2003", f"{'x'*4096}\nFINAL: {correct}"):
                env.reset(0, version)
                self.assertFalse(env.step(output).passed)
            env.reset(0, version)
            self.assertEqual(env.step(f"bad draft\nFINAL: {correct}"), verify(task, correct))

    def test_draft_stays_in_raw_and_only_verified_final_is_distilled(self):
        config = {**CONFIG, "task_seeds": [0], "attempts_per_task": 1,
                  "mode": "expression-v1", "prompt_version": "v5"}
        task = make_task(0)
        answer = "+".join(map(str, task.numbers))
        row = make_row(config, 0, 0, f"trial arithmetic\nFINAL: {answer}")
        artifacts = build_artifacts([row], config)
        self.assertEqual(artifacts["accepted.jsonl"][0]["output"], row["output"])
        sft = artifacts["sft.jsonl"][0]["messages"]
        self.assertEqual(sft[:-1], messages_for(task, "v4"))
        self.assertEqual(sft[-1], {"role": "assistant", "content": answer})
    def test_free_worksheet_gives_only_the_task_and_exports_a_direct_prompt(self):
        config = {**CONFIG, "task_seeds": [0], "attempts_per_task": 1,
                  "mode": "expression-v1", "prompt_version": "v6"}
        task = make_task(0)
        answer = "+".join(map(str, task.numbers))
        row = make_row(config, 0, 0, f"FINAL: {answer}")
        self.assertEqual(row["messages"][-1], messages_for(task, "v1")[-1])
        messages = build_artifacts([row], config)["sft.jsonl"][0]["messages"]
        self.assertEqual(messages[:-1], messages_for(task, "v1"))
        self.assertEqual(messages[-1]["content"], answer)

class GuidedTests(unittest.TestCase):
    def test_every_small_grammar_path_terminates_and_uses_all_cards(self):
        from arithmetic_lab.guided import expression_choices
        task = make_task(0)
        stack = [""]
        terminals = 0
        cards = (1, 1, 1, 1)
        task = replace(task, numbers=cards)
        while stack:
            prefix = stack.pop()
            choices = expression_choices(prefix, cards)
            self.assertTrue(choices, prefix)
            self.assertLessEqual(len(prefix), 13)
            for token in choices:
                if token is None:
                    self.assertIn(verify(task, prefix).code, ("pass", "wrong_value", "division_by_zero"))
                    terminals += 1
                else:
                    stack.append(prefix + token)
        self.assertGreater(terminals, 64)

    def test_candidate_worksheet_and_inverse_arithmetic(self):
        from fractions import Fraction
        from arithmetic_lab.guided import inverse_worksheet, worksheet
        from arithmetic_lab.environment import score_response
        for seed in (0, 1, 2, 2000, 2005):
            task = make_task(seed)
            alternate = replace(task, target=99)
            self.assertEqual(worksheet(task), worksheet(alternate))
            lines = inverse_worksheet(task).splitlines()
            self.assertEqual(len(lines), 16)
            for i, ((left, _), op, (right, y)) in enumerate(worksheet(task)):
                submitted = score_response(task, chr(65+i), "v8")
                self.assertEqual(submitted, verify(task, f"{left}{op}{right}"))
                values, expr = lines[i].split(" | ")
                self.assertEqual(expr, f"{left}{op}{right}")
                required = values.split("need ")[1]
                self.assertEqual(submitted.passed, required != "impossible" and Fraction(required) == y)
            for invalid in ("Q", "AA", "A\n", " A", "Ａ"):
                self.assertEqual(score_response(task, invalid, "v8").code, "invalid_choice")

    def test_draft_generation_counts_both_calls_and_keeps_only_verified_output_in_sft(self):
        config = {**CONFIG, "mode": "expression-v1", "prompt_version": "v9",
                  "task_seeds": [0], "attempts_per_task": 1}
        answer = "+".join(map(str, make_task(0).numbers))
        draft = "An intentionally ungraded example draft."
        row = make_row(config, 0, 0, answer, draft)
        out = build_artifacts([row], config)
        self.assertEqual(out["summary.json"]["model_calls"], 2)
        self.assertEqual(out["accepted.jsonl"][0]["messages"][2]["content"], draft)
        self.assertEqual(out["sft.jsonl"][0]["messages"], messages_for(make_task(0), "v1") +
                         [{"role": "assistant", "content": answer}])
        row["messages"].pop(2)
        with self.assertRaises(ValueError):
            build_artifacts([row], config)

class ModelCalculatorTests(unittest.TestCase):
    def test_model_prediction_questions_are_target_blind_and_fail_closed(self):
        from arithmetic_lab.model_calculator import calculation_prompt, predicted_value, questions
        task = make_task(0)
        self.assertEqual(questions(task), questions(replace(task, target=99)))
        self.assertEqual(len(questions(task)), len(set(questions(task))))
        self.assertTrue(calculation_prompt("2 + 3").endswith("2 + 3 ="))
        self.assertEqual(predicted_value(" -5/2\nnext"), predicted_value("-2.5\n"))
        for raw in ("", "1/0", "24 extra", "1+2", "9**9", "nan", "$24"):
            self.assertIsNone(predicted_value(raw))

    def test_false_teacher_hint_cannot_make_a_wrong_expression_pass(self):
        from arithmetic_lab.model_calculator import proposals, questions, shortlisted
        config = {**CONFIG, "mode": "expression-v1", "prompt_version": "v11",
                  "task_seeds": [0], "attempts_per_task": 2}
        task = make_task(0)
        questions_list = questions(task)
        expr, q = next((expr, q) for expr, q in proposals(task).items() if not verify(task, expr).passed)
        preds = ["unknown"] * len(questions_list)
        preds[questions_list.index(q)] = str(task.target)
        self.assertIn(expr, shortlisted(task, preds))
        answer = "+".join(map(str, task.numbers))
        rows = [make_row(config, 0, i, value, predictions=preds.copy())
                for i, value in enumerate((expr, answer))]
        artifacts = build_artifacts(rows, config)
        self.assertEqual(artifacts["summary.json"]["passed"], 1)
        self.assertEqual(artifacts["summary.json"]["model_calls"], len(preds) + 2)
        self.assertEqual(artifacts["summary.json"]["inference_batches"], 3)
        self.assertEqual(artifacts["sft.jsonl"][0]["messages"][:-1], messages_for(task, "v1"))
        rows[1]["predictions"][0] += "!"
        with self.assertRaisesRegex(ValueError, "changed between attempts"):
            build_artifacts(rows, config)
