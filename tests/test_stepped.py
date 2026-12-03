import json
import unittest

from arithmetic_lab.environment import Task
from arithmetic_lab.stepped import StepArithmeticEnv, initial_messages, next_messages, legal_actions


def action(left, op, right):
    return json.dumps({"left": left, "op": op, "right": right})


class StepEnvironmentTests(unittest.TestCase):
    def test_exact_fractional_solution_consumes_all_cards(self):
        env = StepArithmeticEnv()
        state = env.reset(Task(0, (1, 3, 4, 6), 24, "test"))
        self.assertEqual([card["id"] for card in state["pool"]], [0, 1, 2, 3])
        first = env.step(action(1, "/", 2))
        self.assertEqual(first["created"], {"id": 4, "value": "3/4"})
        self.assertFalse(first["state"]["done"])
        env.step(action(0, "-", 4))
        final = env.step(action(3, "/", 5))
        self.assertTrue(final["verdict"]["passed"])
        self.assertEqual(final["verdict"]["value"], "24")
        self.assertEqual(final["verdict"]["canonical"], "(6/(1-(3/4)))")
        self.assertEqual(final["state"]["steps"], 3)
        self.assertEqual(len(final["state"]["pool"]), 1)

    def test_duplicate_values_use_distinct_ids_and_wrong_target_fails(self):
        env = StepArithmeticEnv()
        env.reset(Task(0, (2, 2, 3, 3), 10, "test"))
        env.step(action(0, "+", 1))
        env.step(action(2, "+", 3))
        self.assertTrue(env.step(action(4, "+", 5))["verdict"]["passed"])
        env.reset(Task(0, (2, 2, 3, 3), 10, "test"))
        env.step(action(0, "-", 1))
        env.step(action(2, "+", 3))
        self.assertEqual(env.step(action(4, "+", 5))["code"], "wrong_value")

    def test_invalid_actions_end_episode_without_mutating_live_cards(self):
        attacks = ["", "{}", "[]", "null", "1", "```json\n{}\n```", "{" * 500,
                   action(0, "+", 0), action(True, "+", 1), action(0.0, "+", 1),
                   action(-1, "+", 1), action(99, "+", 1), action(0, "**", 1),
                   '{"left":0,"left":1,"op":"+","right":2}',
                   '{"left":0,"op":"+","right":1,"result":99}']
        for output in attacks:
            env = StepArithmeticEnv()
            before = env.reset(0)
            result = env.step(output)
            with self.subTest(output=output[:60]):
                self.assertFalse(result["accepted"])
                self.assertTrue(result["state"]["done"])
                self.assertEqual(result["state"]["pool"], before["pool"])
                self.assertFalse(result["verdict"]["passed"])

    def test_consumed_card_and_zero_division_cannot_be_reused(self):
        env = StepArithmeticEnv()
        env.reset(Task(0, (1, 1, 2, 3), 7, "test"))
        env.step(action(0, "-", 1))
        before = env.snapshot()
        result = env.step(action(2, "/", 4))
        self.assertEqual(result["code"], "division_by_zero")
        self.assertEqual(result["state"]["pool"], before["pool"])
        env.reset(0)
        env.step(action(0, "+", 1))
        self.assertEqual(env.step(action(0, "+", 2))["code"], "unavailable_card")

    def test_reset_lifecycle_and_observation_isolation(self):
        env = StepArithmeticEnv()
        with self.assertRaises(RuntimeError):
            env.step(action(0, "+", 1))
        state = env.reset(0)
        state["pool"][0]["value"] = "999"
        self.assertNotEqual(env.snapshot()["pool"][0]["value"], "999")
        env.step("bad")
        with self.assertRaises(RuntimeError):
            env.step(action(0, "+", 1))
        self.assertFalse(env.reset(0)["done"])

    def test_conversation_records_actual_feedback_without_reference_solution(self):
        env = StepArithmeticEnv()
        env.reset(0)
        messages = initial_messages(env)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertNotIn("canonical", messages[-1]["content"])
        output = action(0, "+", 1)
        transition = env.step(output)
        continued = next_messages(messages, output, transition)
        self.assertEqual([m["role"] for m in continued], ["system", "user", "assistant", "user"])
        self.assertEqual(continued[-2]["content"], output)
        self.assertEqual(json.loads(continued[-1]["content"])["state"], transition["state"])
        self.assertEqual(len(messages), 2)

    def test_action_menu_contains_only_live_nonzero_divisions_and_is_not_target_conditioned(self):
        env = StepArithmeticEnv()
        env.reset(Task(0, (1, 1, 2, 3), 7, "test"))
        transition = env.step(action(0, "-", 1))
        state = transition["state"]
        menu = legal_actions(state)
        self.assertFalse(any(a["op"] == "/" and a["right"] == 4 for a in menu))
        self.assertTrue(all(a["left"] != a["right"] and a["left"] in (2, 3, 4)
                            and a["right"] in (2, 3, 4) for a in menu))
        self.assertEqual(menu, legal_actions({**state, "target": 99}))
        messages = initial_messages(env, "v2")
        self.assertEqual(json.loads(messages[-1]["content"])["allowed_actions"], menu)
        with self.assertRaises(ValueError):
            initial_messages(env, "v999")


if __name__ == "__main__":
    unittest.main()
