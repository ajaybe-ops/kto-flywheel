# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
semantic versioning.

## [1.0.1] - 2026-12-07

### Added

- `examples/custom_labeler.py`, a wiring template for human or LLM judges.
- Pre-commit configuration for Ruff and basic file hygiene.
- `CITATION.cff` metadata.
- Architecture diagram alongside the measured accuracy chart.
- `py.typed` marker for downstream type checkers.

### Changed

- CI uses the current major versions of `actions/checkout` and
  `actions/setup-python`.
- Lint and format checks include the `examples/` directory.

## [1.0.0] - 2026-12-07

### Added

- From-scratch KTO loss with detached mismatched-prompt KL baseline, frozen
  reference, and exact `λ_y − v` objective.
- Strict unpaired binary-feedback data contract and batch repair that
  guarantees both classes and at least two distinct prompts per batch.
- Inverse-frequency class weighting with weighted class masses constrained to
  `1:1 … 4:3`.
- AdamW training loop with KTO LR validated at `2×–10×` the DPO rate,
  per-step class rewards, `z0`, class ratio logging, and joint-decline LR
  reduction.
- Iterative flywheel: held-out evaluation, fresh generation, pluggable binary
  labelling, replay, reference reset, best-checkpoint rollback, and marginal
  gain stopping.
- Final diagnostics: positive reward gap, token-level KL to the original SFT,
  accuracy trajectory, and exact class weights.
- Offline CPU demo with a tiny two-stage SFT model and a systematic bias for
  KTO to remove.
- 17 tests covering loss algebra, gradient detachment, frozen references,
  batching, class caps, label strictness, and flywheel data hygiene.
- CI for Python 3.10–3.12, lint/format checks, and an end-to-end demo smoke
  test.
