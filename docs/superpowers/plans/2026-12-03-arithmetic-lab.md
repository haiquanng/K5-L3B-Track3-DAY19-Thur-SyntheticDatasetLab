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

- [ ] Write and run behavioral tests for exact fractions, card multiplicity,
  reset/step lifecycle, independent solvability, invalid grammar and attacks.
- [ ] Implement immutable task/verdict, exact expression verifier, seeded task
  families and an independent exhaustive pair-combination solver.
- [ ] Run `python3 -m unittest discover -s tests -v`; commit the tested core.

### Task 2: Model runner and offline artifacts

**Files:** `arithmetic_lab/dataset.py`, `arithmetic_lab/__main__.py`,
`tests/test_dataset.py`, `config/experiment.json`, `data/`, `requirements-mlx.txt`.

- [ ] Write and run tests using a recorded test fixture with PASS, FAIL and
  duplicate outputs, then tamper with each artifact to test offline auditing.
- [ ] Implement `generate`, `replay`, `audit` and `redteam` CLI commands;
  generation writes raw rows incrementally and records actual provenance.
- [ ] Run a small pilot to measure feasibility, preserve it separately.
- [ ] Run the configured experiment; retain raw, accepted, rejected, duplicate
  outputs, metrics, model provenance and attack results.
- [ ] Recompute all metrics and audit without MLX/network; commit artifacts.

### Task 3: Submission and verification

**Files:** `README.md`, `TEAM.md`, `docs/assignment.md`, CI configuration.

- [ ] Preserve original README as assignment; write one-page Vietnamese report
  with measured metrics, exploit demonstration, limitations and rerun commands.
- [ ] Fill known team information; mark any missing user-supplied metadata.
- [ ] Run full tests, red-team checks, offline audit and clean-environment replay.
- [ ] Review diff, check no secrets or CoAuth trailers, commit and push origin.

## Execution record

- Initial state: clean main at `1701f3c`; repository contains assignment only.
- Host: arm64 Apple Silicon, 16 GiB RAM, Python 3.12.10.
- Read README, RUBRIC, TEAM and all guide source sections.
