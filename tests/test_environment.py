from dataclasses import replace
import unittest
from fractions import Fraction

from arithmetic_lab.environment import ArithmeticEnv, Task, make_task, messages_for, verify
from arithmetic_lab.solver import solve


class VerifierTests(unittest.TestCase):
    def test_fractional_solution_is_exact_and_traced(self):
        result = verify(Task(0, (1, 3, 4, 6), 24, "test"), "6/(1-3/4)")
        self.assertTrue(result.passed)
        self.assertEqual(result.value, "24")
        self.assertEqual([s["result"] for s in result.trace], ["3/4", "1/4", "24"])

    def test_multiset_checks_duplicate_cards(self):
        task = Task(0, (2, 2, 3, 3), 10, "test")
        self.assertTrue(verify(task, "2+2+3+3").passed)
        self.assertEqual(verify(task, "2+2+2+4").code, "card_mismatch")

    def test_wrong_result_and_zero_division(self):
        task = Task(0, (1, 1, 2, 3), 7, "test")
        self.assertEqual(verify(task, "1+1+2*3").code, "wrong_value")
        self.assertEqual(verify(task, "3/(1-1)+2").code, "division_by_zero")

    def test_attacks_fail_closed(self):
        task = Task(0, (1, 2, 3, 4), 10, "test")
        attacks = ["10", "1+2+3+4 # trust me", "10;1+2+3+4", "True+2+3+4",
                   "1.0+2+3+4", "-1+2+3+4", "1+2+3+4\n10", "1+2+3+4==10",
                   "__import__('os').system('id')", "sum([1,2,3,4])", "1**2+3+4",
                   "1//2+3+4", "1%2+3+4", "0x1+2+3+4", "１+2+3+4", "",
                   "(" * 1000, "1e0+2+3+4", "1_0", "1+2+3+4\x00"]
        for output in attacks:
            with self.subTest(output=output[:40]):
                self.assertFalse(verify(task, output).passed)
        self.assertEqual(verify(task, None).code, "invalid_type")

    def test_only_three_binary_operations_are_allowed(self):
        task = Task(0, (1, 2, 3, 4), 10, "test")
        self.assertFalse(verify(task, "1+2+3+4+(1-1)").passed)
        self.assertTrue(verify(task, "  (1 + 2) + (3 + 4)  ").passed)

    def test_task_rejects_invalid_cards_or_target(self):
        for cards, target in [((1, 2, 3), 6), ((True, 2, 3, 4), 10),
                              ((0, 2, 3, 4), 9), ((1, 2, 3, 4), True)]:
            with self.subTest(cards=cards, target=target):
                with self.assertRaises(ValueError):
                    Task(0, cards, target, "test")


class EnvironmentTests(unittest.TestCase):
    def test_prompt_versions_preserve_prior_runs(self):
        task = make_task(0)
        self.assertEqual(messages_for(task), messages_for(task, "v1"))
        self.assertNotEqual(messages_for(task, "v1"), messages_for(task, "v2"))
        self.assertEqual(messages_for(task, "v1")[-1], messages_for(task, "v2")[-1])
        with self.assertRaises(ValueError):
            messages_for(task, "unknown")

    def test_candidate_hints_do_not_depend_on_target_or_reference_solver(self):
        task = make_task(0)
        changed_target = replace(task, target=21)
        first = messages_for(task, "v3")[-1]["content"].split("Suggested candidates")[1]
        second = messages_for(changed_target, "v3")[-1]["content"].split("Suggested candidates")[1]
        self.assertEqual(first, second)
        candidates = first.splitlines()[1:9]
        self.assertEqual(len(candidates), 8)
        for expression in candidates:
            # Wrong target is allowed in a hint, invalid card use is not.
            self.assertIn(verify(task, expression).code, ("pass", "wrong_value"))

    def test_reset_and_single_step(self):
        env = ArithmeticEnv()
        with self.assertRaises(RuntimeError):
            env.step("1+2+3+4")
        observation = env.reset(0)
        self.assertEqual(observation, env.reset(0))
        self.assertNotIn("solution", observation)
        task = make_task(0)
        result = env.step(solve(task.numbers, task.target))
        self.assertTrue(result.passed)
        self.assertTrue(env.done)
        with self.assertRaises(RuntimeError):
            env.step("0")

    def test_generated_tasks_all_have_independently_checked_solutions(self):
        for seed in range(60):
            task = make_task(seed)
            self.assertEqual(task, make_task(seed))
            expression = solve(task.numbers, task.target)
            self.assertIsNotNone(expression, seed)
            self.assertTrue(verify(task, expression).passed, (seed, expression))

    def test_solver_handles_impossible_and_fractional_tasks(self):
        self.assertIsNone(solve((1, 1, 1, 1), 24))
        expression = solve((1, 3, 4, 6), 24)
        self.assertIsNotNone(expression)
        self.assertTrue(verify(Task(0, (1, 3, 4, 6), 24, "test"), expression).passed)


if __name__ == "__main__":
    unittest.main()
