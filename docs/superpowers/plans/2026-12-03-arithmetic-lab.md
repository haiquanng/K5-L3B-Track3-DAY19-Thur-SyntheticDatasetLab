# Arithmetic Lab Implementation Plan

> Execution: implement in this session; user already requested completion, commit and push.

**Goal:** Deliver a real synthetic arithmetic dataset with a defensible verifier.

**Architecture:** A standard-library environment/parser and an independent search
solver feed a local MLX model runner. Offline replay creates filtered JSONL and
metrics; an audit compares every derived artifact with recomputation.

**Tech Stack:** Python 3.12, unittest, Fraction/AST, optional MLX-LM.

**Spec:** `docs/superpowers/specs/2026-12-03-arithmetic-design.md`

## Global constraints

- No API key required for local generation; do not fabricate model output.
- No Co-authored-by trailers; no invented personal/student information.
- Preserve original guide, make all numerical claims reproducible.

## Review focus

- Duplicate cards and bool/decimal/unary literals must not bypass card checks.
- Exact fractions, zero division, oversized and malformed inputs fail safely.
- Correct expression embedded in prose or multiple answers must not pass.
- Replay must detect changed task seeds, prompts, labels, traces or artifacts.
- Missing/partial generations must not silently count as a completed run.

### Task 1: Environment, verifier, solver

**Files:** `arithmetic_lab/environment.py`, `arithmetic_lab/solver.py`,
`tests/test_environment.py`.

- [x] Write and run behavioral tests for exact fractions, card multiplicity,
  reset/step lifecycle, independent solvability, invalid grammar and attacks.
- [x] Implement immutable task/verdict, exact expression verifier, seeded task
  families and an independent exhaustive pair-combination solver.
- [x] Run `python3 -m unittest discover -s tests -v`; commit the tested core.

### Task 2: Model runner and offline artifacts

**Files:** `arithmetic_lab/dataset.py`, `arithmetic_lab/__main__.py`,
`tests/test_dataset.py`, `config/experiment.json`, `data/`, `requirements-mlx.txt`.

- [x] Write and run tests using a recorded test fixture with PASS, FAIL and
  duplicate outputs, then tamper with each artifact to test offline auditing.
- [x] Implement `generate`, `replay`, `audit` and `redteam` CLI commands;
  generation writes raw rows incrementally and records actual provenance.
- [x] Run a small pilot to measure feasibility, preserve it separately.
- [x] Run the configured experiment; retain raw, accepted, rejected, duplicate
  outputs, metrics, model provenance and attack results.
- [x] Recompute all metrics and audit without MLX/network; commit artifacts.

### Task 3: Submission and verification

**Files:** `README.md`, `TEAM.md`, `docs/assignment.md`, CI configuration.

- [x] Preserve original README as assignment; write one-page Vietnamese report
  with measured metrics, exploit demonstration, limitations and rerun commands.
- [x] Fill known team information; mark any missing user-supplied metadata.
- [x] Run full tests, red-team checks, offline audit and clean-environment replay.
- [x] Review diff, check no secrets or CoAuth trailers, commit and push origin.

## Execution record

- Initial state: clean main at `1701f3c`; repository contains assignment only.
- Host: arm64 Apple Silicon, 16 GiB RAM, Python 3.12.10.
- Read README, RUBRIC, TEAM and all guide source sections.

- Task 1 complete: commit `4f6a64a`, 9 tests pass; 60 generated tasks have
  independent reference solutions accepted by the strict verifier.
- Task 2 pipeline: commit `d1436aa`; actual 0.5B pilot: 12/12 rejected.
  Model changed to 1.5B after this observed calibration failure; pilot kept.
- Independent review: no arithmetic/count defect found. Fixed contradictory
  model provenance, uint64 sampling-seed overflow and huge numeric config
  overflow; regression checks failed before fixes, 19 tests now pass.
- Clean Python venv with no third-party dependencies: tests pass and archived
  0.5B pilot replays byte-for-byte. Verifier acceptance rules remain fixed.
- Team metadata supplied by user: Thur, Nguyễn Văn Hải Quân, 2A202603994,
  one member, L3B. TEAM.md filled without inferred personal details.

- Calibration continued: 1.5B/v1 and 1.5B/v2 both 0/12 PASS. Kept both raw
  runs. v3 offers eight unlabelled candidate expressions built from card-only
  templates (no solver or target lookup). v3 pilot: 1/12 PASS, 11 FAIL.
- Main uses 1.5B/v3, 24 seeds × 3 attempts. Archived v1/v2 prompts remain
  reproducible; none of the main tasks matches a fixed demonstration.
- Added regression tests for versioned prompts and target-independent hints;
  full suite 21 tests pass before the main run finishes.

- Task 2 complete: main actual run 72 rows, 9 PASS, 63 FAIL, 3 duplicate
  PASS, 6 kept. Per-task outcomes: 5 mixed, 1 all-PASS, 18 all-FAIL.
  All five archived runs audit with standard-library-only Python. Main
  replay matches every file byte-for-byte.
- Task 3 submission: README documents full calibration history, actual
  examples, low pass rate, assisted prompt, no sum examples retained,
  reused pilot tasks, no training and AI assistance. TEAM metadata complete.
- Final checks and push are recorded by the final commit and remote status.
