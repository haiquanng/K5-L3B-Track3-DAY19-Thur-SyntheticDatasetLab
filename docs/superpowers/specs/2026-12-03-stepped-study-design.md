# Improved LAB 19: held-out evaluation and real action trajectories

The user accepted the recommended improvements: a separate evaluation split
and an environment with individual pair-combination actions. Existing permission
to implement, run, commit and push remains; commits must omit CoAuth trailers.

## Approach

Keep the original expression verifier, task generator and all archived runs.
Add a three-action environment: model submits JSON with two live card IDs and
one of + - * /. The environment computes the exact Fraction, consumes the two
IDs and creates a fresh ID. Every original card must contribute to the final
value. Invalid actions terminate the episode with FAIL; no silent correction
or retries. Final reconstructed expression must also pass the old verifier.

Using a stronger hosted model would need new credentials and obscure the effect
of the environment change. Repeating only the old experiment would retain its
pilot overlap. Use the cached, pinned local Qwen 1.5B for both methods instead.

## Evaluation protocol

- New calibration tasks: seeds 100..105. Evaluation: 24 newly generated tasks,
  eight per family, starting at seed 1000 and screening solely for uniqueness.
- Exclude matching task content (sorted card multiset plus target) across
  calibration, legacy seeds 0..23, demonstrations, and evaluation itself.
- Commit model parameters, split manifest and prompts before any evaluation
  calls. Do not tune after seeing evaluation outcomes.
- Run expression/v3 and steps/v1 on the same 24 tasks, three attempts per task,
  same base seeds, model revision, temperature, top_p and per-call token cap.
- The stepped method has up to three calls per episode. Report actual calls
  and clearly distinguish this from an equal-compute comparison.
- Store full conversations, raw actions and environment transitions. Replay
  every transition offline and reject incomplete, edited or overlong episodes.
- Pin and copy the study manifest into each new run. Audit its fingerprint,
  task separation and agreement with run configuration.
- Retain raw failures, deduplicate accepted reconstructed expressions, export
  actual multistep conversations to SFT and report paired outcomes.
- Preserve old artifact compatibility. No API key, model training or result
  guarantees. Publish measured regressions as well as improvements.

## Verification

Tests cover exact fractional/negative intermediates, duplicate card values,
consumed IDs, same-ID reuse, boolean IDs, duplicate JSON keys, divide-by-zero,
unknown operations, malformed actions, episode limits and altered trajectories.
All archived runs must still audit and replay. CI checks the new study and
comparison alongside legacy artifacts. README and TEAM report actual results.
