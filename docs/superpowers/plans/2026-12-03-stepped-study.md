# Stepped arithmetic evaluation plan

**Goal:** Complete the accepted improvements and publish measured comparisons.
**Spec:** `docs/superpowers/specs/2026-12-03-stepped-study-design.md`
**Execution:** Native implementation with an independent final review.
**Stack:** Existing Python 3.12 standard-library pipeline; cached optional MLX.

## Constraints and review focus

- Preserve legacy output bytes and semantics; no CoAuth trailers or API keys.
- Pair actions consume two distinct live IDs; values and IDs are different.
- Failed actions cannot mutate state; every episode is bounded by three calls.
- Replay validates the conversation and every transition, not just the result.
- Task contents must be disjoint, even when different seeds collide.
- Freeze the protocol before evaluation; disclose unequal model-call budgets.

## Tasks

- [x] Add failing tests for stepped state transitions, attacks and lifecycle;
  implement `StepArithmeticEnv` and deterministic conversation construction in
  `arithmetic_lab/stepped.py`; run the complete suite.
- [x] Add failing tests for semantically disjoint study splits and configuration
  fingerprints; implement `arithmetic_lab/study.py` and pin `config/study.json`.
- [x] Add replay/dedup/SFT/tamper tests; implement stepped dataset integration
  while keeping old artifacts unchanged. Extend CLI with study and comparison.
- [x] Run calibration only, settle action prompt, and commit the frozen study,
  configs and code before any evaluation generation.
- [x] Generate both evaluation runs with the pinned model and no tuning;
  audit, replay and produce a paired comparison with actual call counts.
- [x] Run independent review and fix material findings; update README, TEAM
  and CI; run clean-environment checks, commit, push, verify remote CI.

## Progress

- Starting commit: `f12451b`; clean main, legacy CI successful.
- User accepted the two recommended improvements and existing push permission.

- Environment/replay/study implemented; 40 tests pass. Independent review found
  only missing method/prompt pin enforcement. Regression reproduced it; fixed
  with protocol v2 evaluation_methods and immutable protocol v1 support for
  archived calibration. Evaluation requires clean committed code/config and
  records commit plus source digest.
- Calibration seeds 100..105 only: prompt v1 0/18 PASS, 32 calls; action-menu
  prompt v2 2/18 PASS, 48 calls, one kept after dedupe. Both preserved.
- Frozen evaluation: Qwen 1.5B, expression/v3 versus steps/v1 prompt/v2;
  task seeds 1000..1023, three attempts, no semantic overlap. No evaluation
  directory existed before the freeze commit. No further prompt tuning.

- Evaluation completed under frozen commit `1f54356`, source clean, same
  source hash and protocol for both methods. Expression: 6/72 PASS, 66 FAIL,
  5 kept, 72 calls. Steps: 3/72 PASS, 69 FAIL, 3 kept, 186 calls.
- Paired outcomes: 0 both-pass, 3 steps-only, 6 expression-only, 63 both-fail.
  Report explicitly states stepped pass rate regressed and compute increased.
  No prompt tuning or task replacement followed these observations.
- New action red team: 18 cases, 15 attacks blocked and 3 valid controls;
  all match. Legacy 26-case report remains unchanged. All archived runs
  audit and replay; README/TEAM/CI report all measured outcomes and limits.
