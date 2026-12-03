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
