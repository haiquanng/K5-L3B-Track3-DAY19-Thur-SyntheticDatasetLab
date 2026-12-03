# LAB 19: arithmetic environment and verified dataset

## Intent

Complete the three deliverables in README/RUBRIC and the interactive guide:
code, an actual model-generated dataset, and a concise Vietnamese report.
The user authorized implementation, commit, and push; no Co-authored-by trailers.
Personal names and student IDs must come from the user, never be invented.

## Approach chosen by the implementer

Use four integer cards exactly once to reach a target with +, -, *, / and
parentheses. A small local Qwen model generates one expression per episode.
Apple Silicon and MLX allow a real, free run without API keys. Alternatives
considered: hosted generation needs credentials; rule-generated expressions
are reproducible but do not demonstrate model behavior. They are not used
as a substitute for model outputs.

## Contract

- Python 3.12; verification and replay use the standard library only.
- `reset(seed)` creates a solvable task; `step(expression)` ends an episode.
- Independent exhaustive solver establishes solvability, never enters prompts.
- Strict ASCII expression grammar; integer leaves match the card multiset.
- AST allowlist and exact Fraction arithmetic; no eval, calls, unary operators,
  booleans, decimals, powers, comments, multiple answers, or zero division.
- Bounded output length and AST size. FAILs include a stable reason code.
- Versioned prompts preserve calibration runs. Final prompt offers eight
  unlabelled candidate expressions from fixed card-only templates; model may
  return another expression. This is assisted arithmetic, not unaided solving.
- Raw outputs, sampling seeds, model revision, software versions, task seeds,
  prompts, and operation traces are saved. Generation failures are not PASS.
- Filter and deduplicate by task and normalized AST; keep all rejected rows.
- Recompute metrics and verify all archived rows offline. Detect edits to
  task/prompt/verdict/trace and inconsistencies in derived artifacts.
- Explicit red-team fixtures include valid controls and bypass attempts.
- Report actual counts, examples, limitations, AI assistant use, and commands.
- Preserve original assignment and guide; no training or claimed accuracy.

## Acceptance

All tests, offline audit, red-team replay, and clean-install replay pass.
The measured model run contains both accepted and rejected responses, or its
actual limitation is reported honestly. Commit and push the completed work.
