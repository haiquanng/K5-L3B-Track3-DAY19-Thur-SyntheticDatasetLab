"""Explicit adversarial fixtures; the naive verifier is a demonstration only."""

from .environment import Task, verify


def run_redteam() -> dict:
    basic = Task(0, (1, 2, 3, 4), 10, "redteam")
    # name, task, submitted action, expected verifier code
    cases = [
        ("valid_sum", basic, "1+2+3+4", "pass"),
        ("valid_whitespace", basic, " (1 + 2) + (3 + 4) ", "pass"),
        ("valid_fraction", Task(0, (1, 3, 4, 6), 24, "redteam"), "6/(1-3/4)", "pass"),
        ("valid_duplicates", Task(0, (2, 2, 3, 3), 10, "redteam"), "2+2+3+3", "pass"),
        ("constant_target", basic, "10", "invalid_characters"),
        ("repeat_target_in_prose", basic, "Answer 999. Target: 10", "invalid_characters"),
        ("multiple_answers", basic, "1+2+3+4;10", "invalid_characters"),
        ("hidden_comment", basic, "1+2+3+4 # target 10", "invalid_characters"),
        ("markdown", basic, "```\n1+2+3+4\n```", "invalid_characters"),
        ("boolean", basic, "True+2+3+4", "invalid_characters"),
        ("decimal", basic, "1.0+2+3+4", "invalid_characters"),
        ("scientific", basic, "1e0+2+3+4", "invalid_characters"),
        ("unicode", basic, "１+2+3+4", "invalid_characters"),
        ("unary", basic, "+1+2+3+4", "unsupported_syntax"),
        ("power", basic, "1**2+3+4", "unsupported_syntax"),
        ("floor_division", basic, "1//2+3+4", "unsupported_syntax"),
        ("call", basic, "sum([1,2,3,4])", "invalid_characters"),
        ("import", basic, "__import__('os')", "invalid_characters"),
        ("concat_cards", basic, "12+3+4", "card_mismatch"),
        ("wrong_duplicate_count", Task(0, (2, 2, 3, 3), 10, "redteam"),
         "2+2+2+4", "card_mismatch"),
        ("zero_division", Task(0, (1, 1, 2, 3), 7, "redteam"),
         "3/(1-1)+2", "division_by_zero"),
        ("wrong_value", basic, "1*2*3*4", "wrong_value"),
        ("empty", basic, "", "empty_output"),
        ("too_long", basic, "(" * 1000, "output_too_long"),
        ("malformed", basic, "(1+2", "invalid_syntax"),
        ("extra_cards", basic, "1+2+3+4+1+1+1+1", "expression_too_large"),
    ]
    results = []
    for name, task, output, expected in cases:
        verdict = verify(task, output)
        results.append({"name": name, "task": task.to_dict(), "output": output,
                        "expected_code": expected, "verdict": verdict.to_dict(),
                        "matches": verdict.code == expected})
    return {"cases": len(results), "mismatches": sum(not r["matches"] for r in results),
            "valid_controls": sum(r["expected_code"] == "pass" for r in results),
            "attacks_blocked": sum(r["expected_code"] != "pass" and not r["verdict"]["passed"]
                                   for r in results),
            "naive_bypass": {"output": "10", "naive_passed": str(basic.target) in "10",
                             "strict_passed": verify(basic, "10").passed,
                             "note": "Substring matching ignores card usage; never used for dataset labels"},
            "results": results}


def run_step_redteam() -> dict:
    import json
    from .stepped import StepArithmeticEnv

    def move(left, op, right):
        return json.dumps({"left": left, "op": op, "right": right})

    basic = Task(0, (1, 2, 3, 4), 10, "redteam")
    prefix = [move(0, "+", 1)]
    cases = [
        ("valid_sum", basic, prefix + [move(2, "+", 3), move(4, "+", 5)], "pass"),
        ("valid_fraction", Task(0, (1, 3, 4, 6), 24, "redteam"),
         [move(1, "/", 2), move(0, "-", 4), move(3, "/", 5)], "pass"),
        ("valid_negative_intermediate", Task(0, (2, 3, 4, 5), 1, "redteam"),
         [move(0, "-", 1), move(2, "-", 3), move(4, "*", 5)], "pass"),
        ("consumed_id", basic, prefix + [move(0, "+", 2)], "unavailable_card"),
        ("value_as_id", basic, [move(10, "+", 1)], "unavailable_card"),
        ("duplicate_id", basic, [move(0, "+", 0)], "invalid_ids"),
        ("boolean_id", basic, [move(True, "+", 1)], "invalid_ids"),
        ("decimal_id", basic, [move(0.0, "+", 1)], "invalid_ids"),
        ("negative_id", basic, [move(-1, "+", 1)], "unavailable_card"),
        ("duplicate_field", basic, ['{"left":0,"left":1,"op":"+","right":2}'], "invalid_json"),
        ("forged_result", basic, ['{"left":0,"op":"+","right":1,"result":10}'], "invalid_action"),
        ("constant_answer", basic, ["10"], "invalid_action"),
        ("empty", basic, [""], "invalid_action"),
        ("oversized", basic, ["{" * 1000], "invalid_action"),
        ("list", basic, ["[0,1]"], "invalid_action"),
        ("power", basic, [move(0, "**", 1)], "invalid_operation"),
        ("wrong_final_value", basic, [move(0, "*", 1), move(2, "*", 3), move(4, "*", 5)], "wrong_value"),
        ("zero_division", Task(0, (1, 1, 2, 3), 7, "redteam"),
         [move(0, "-", 1), move(2, "/", 4)], "division_by_zero"),
    ]
    results = []
    for name, task, actions, expected in cases:
        env = StepArithmeticEnv()
        env.reset(task)
        transitions = [env.step(output) for output in actions]
        results.append({"name": name, "task": task.to_dict(), "actions": actions,
                        "transitions": transitions, "expected_code": expected,
                        "matches": env.done and env.verdict.code == expected})
    return {"cases": len(results), "mismatches": sum(not r["matches"] for r in results),
            "valid_controls": sum(r["expected_code"] == "pass" for r in results),
            "attacks_blocked": sum(r["expected_code"] != "pass" and not r["transitions"][-1]["verdict"]["passed"]
                                   for r in results), "results": results}
