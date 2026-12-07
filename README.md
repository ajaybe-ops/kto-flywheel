# KTO Alignment Flywheel

[![CI](https://github.com/ajaybe-ops/kto-flywheel/actions/workflows/ci.yml/badge.svg)](https://github.com/ajaybe-ops/kto-flywheel/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/badge/style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

A from-scratch implementation of **Kahneman–Tversky Optimization (KTO)** plus an
iterative binary-feedback alignment loop. It does **not** import `trl`, does
**not** use a DPO/IPO pairwise loss, and does **not** train or call a reward
model. The only training signal is an independent `True` / `False` label per
completion.

The repository contains:

- the exact KTO loss and a training loop you can point at any Hugging Face
  causal LM;
- a strict data contract (`{"prompt", "completion", "label"}`);
- class balancing that keeps weighted class masses inside `1:1 … 4:3`;
- a frozen reference model with detached KL baseline;
- a flywheel that generates fresh outputs, labels them, retrains, resets the
  reference, and stops on marginal gain;
- an offline CPU demo that runs end-to-end in about two minutes.

## Contents

1. [The KTO objective](#1-the-kto-objective)
2. [Class balance](#2-class-balance)
3. [Training loop](#3-training-loop)
4. [The flywheel](#4-the-flywheel)
5. [Quick start](#5-quick-start)
6. [Plugging in real labels](#6-plugging-in-real-labels)
7. [Repository layout](#7-repository-layout)
8. [Tests](#8-tests)
9. [Notes and limitations](#9-notes-and-limitations)

---

## 1. The KTO objective

For one example `(x, y)` with binary label `y ∈ {desirable, undesirable}`:

```
r_θ(x, y) = log π_θ(y | x) − log π_ref(y | x)
z0        = max(0, mean_i [ log π_θ(y_j | x_i) − log π_ref(y_j | x_i) ]),  j ≠ i
```

`z0` is the batch's mismatched-pair KL estimate: each prompt is scored against
a completion that came from a **different** prompt. It is clamped at zero and
fully detached.

The value functions are:

```
v_D = λ_D · σ(β · (r − z0))
v_U = λ_U · σ(β · (z0 − r))
```

and the loss is

```
L_KTO = mean( λ_y − v_y )
```

where `λ_y` is `λ_D` for desirable examples and `λ_U` for undesirable ones,
`β` controls risk aversion around the KL baseline, and `σ` is the logistic
sigmoid.

Implementation details that matter:

| Requirement | Where |
| --- | --- |
| Reference frozen, no gradients | `modeling.freeze_model`, `train.KTOTrainer` |
| Gradient only through policy log-probs | `loss.kto_loss_from_logprobs` |
| `z0` detached and clamped at 0 | `loss.kto_loss_from_logprobs` |
| Mismatched completions come from different prompts | `loss.build_mismatch_indices` |
| No paired data anywhere in training | `flywheel._enforce_one_label_per_prompt` |
| Batch size ≥ 2, both classes, ≥ 2 prompts | `data.KTOBatch`, `data.iter_batches` |
| `n_D`, `n_U`, class ratio logged at startup | `train.KTOTrainer.train` |
| Per-step desirable/undesirable reward, `z0`, class ratio | `train.KTOTrainer` metrics |
| AdamW, KTO LR = 2×–10× DPO LR | `config.KTOConfig`, `train._build_optimizer` |
| LR reduction when both class rewards fall together | `train.StabilityMonitor` |

The following are **rejected explicitly** rather than silently accepted:

- `batch_size = 1`;
- a single-class batch or dataset;
- a batch whose prompts are all identical (would turn the mismatched KL into a
  paired comparison);
- `label` supplied as `0/1` instead of a Python `bool` (prevents accidental
  `CrossEntropyLoss` on labels);
- extra keys in a sample, such as a chosen/rejected pair or a reward score;
- a trainable reference model;
- a policy/reference log-prob gap at round start (the reference must be a copy
  of the checkpoint the round starts from).

---

## 2. Class balance

KTO's practical selling point is that thumbs-up and thumbs-down signals arrive
at different rates. Raw class frequency must therefore not set the gradient
scale.

We use inverse-frequency weights normalised to sum to one:

```
λ_D = (1 / n_D)          / (1/n_D + loss_aversion/n_U)
λ_U = (loss_aversion/n_U) / (1/n_D + loss_aversion/n_U)
```

With `loss_aversion = 1` this gives:

```
λ_D · n_D = λ_U · n_U = 0.5
```

so the weighted class mass ratio is exactly `1:1`. The maximum permitted
`loss_aversion = 4/3` gives a `4:3` ratio, which is the outside edge of the
allowed band. Any explicit `λ_D`, `λ_U` override is validated against the same
band.

`beta = 0.1` by default. Lower `beta` is more tolerant of large implicit
rewards; higher `beta` makes the sigmoid saturate sooner.

---

## 3. Training loop

- Optimizer: `AdamW(betas=(0.9, 0.95))`, weight decay from config.
- Learning rate: `dpo_lr × lr_multiplier`, with the multiplier validated to
  `[2, 10]`. The demo uses `dpo_lr = 5e-6`, `lr_multiplier = 4` → `2e-5`.
- Batch assembly guarantees both classes and at least two distinct prompts.
- A trailing singleton batch is merged into the previous batch rather than
  dropped.
- Per step we log `loss`, `z0`, mean desirable reward, mean undesirable reward,
  reward gap, batch class ratio, and LR.
- `StabilityMonitor` smooths both class rewards with an EMA. If they decline
  together for `stability_patience` steps, it halves the LR (floor `min_lr`).
  The reduced scale is carried into later flywheel rounds, so a round does not
  reset to a rate that previously destabilised training.
- The reference is re-created from the round's starting checkpoint for every
  round, so `r` is always measured against the policy at the start of that
  round.

Metrics are written to `train_metrics.jsonl`; startup diagnostics (including
`n_D`, `n_U`, `λ_D`, `λ_U`, weighted mass ratio, parameter counts, and the
policy/reference parity gap) go to `startup.json`.

---

## 4. The flywheel

Each round performs exactly one loop:

1. Measure held-out **implicit preference accuracy**:
   `log π(good | x) > log π(bad | x)` on prompts the model has never trained
   on. The pair is used only for measurement, never as a training sample.
2. Generate a fresh response for each prompt in a disjoint feedback pool.
3. Assign an independent binary label with a pluggable `label_fn`. In the demo
   this is a rule-based exact-copy checker; it can be replaced by human
   thumbs-up/down or an LLM's binary judgment.
4. Combine generated labels with a replay buffer of previously seen examples.
   Replay keeps the model from forgetting earlier feedback.
5. Enforce **one label per prompt** in the round. If a prompt somehow appears
   with both labels, the conflicting copy is dropped, so no chosen/rejected
   pair can sneak into KTO.
6. Retrain KTO with the reference reset to the current checkpoint.
7. Re-evaluate. A round that loses more than `rollback_tolerance` is rejected
   and the best checkpoint is kept.
8. Stop when the marginal accuracy gain is below `accuracy_gain_threshold`.

![The KTO flywheel loop](docs/assets/architecture.svg)

The final diagnostics always use the best accepted checkpoint, not a
regression, and report:

- positive mean reward gap (`r_desirable − r_undesirable`) on unpaired held-out
  examples;
- token-level `KL(final ‖ original SFT)`;
- the full per-round accuracy trajectory;
- the exact `λ_D`, `λ_U`, `β` from the final accepted round, plus the
  class-balance rationale.

---

## 5. Quick start

```powershell
cd kto-flywheel
python -m pip install -e ".[dev]"

# Run the complete offline demo (builds a tiny SFT model, then 4 KTO rounds).
python -m kto.cli demo --artifacts-dir artifacts/demo --force-sft

# Run the tests.
python -m pytest -q
```

The demo takes roughly two minutes on CPU. It builds a ~202k-parameter
GPT-2-style word-level model, because the environment may not have a cached
pretrained checkpoint. The KTO code itself is model-agnostic.

### Demo setup

The synthetic task is "copy a four-digit code from the prompt." The SFT model
is built in two stages:

1. two clean epochs, so it learns the base copy skill;
2. one biased epoch where codes starting `0–4` have their last digit
   incremented. This creates a systematic, learnable misalignment that KTO must
   remove.

The held-out evaluation pairs are disjoint from every training and feedback
prompt. Desirable and undesirable seed examples also come from different
prompts.

### Demo result (seed 42)

```
SFT held-out accuracy         0.650
Round 1                       0.775   (+0.125)
Round 2                       0.795   (+0.020)
Round 3                       0.825   (+0.030)
Round 4                       0.845   (+0.020)
Final mean reward gap        +0.793   (r_D = +0.531, r_U = -0.262)
KL(final || original SFT)     0.027 nats/token  (27.14 nats / 1000 tokens)
Final λ_D / λ_U / β           0.3375 / 0.6625 / 0.1
```

The final round's training data had `212` desirable and `108` undesirable
examples (`n_D/n_U = 1.96`). Inverse-frequency weighting produced
`λ_D = 0.3375`, `λ_U = 0.6625`, and weighted masses
`λ_D·n_D = λ_U·n_U`, i.e. a `1:1` mass ratio.

![Held-out accuracy by flywheel round](docs/assets/accuracy.svg)

The full run log, round-by-round data table, and artifact layout are in
[docs/RESULTS.md](docs/RESULTS.md); the machine-readable summary is
`docs/results/demo4_summary.json`. The exact run above used:

```powershell
python -m kto.cli demo --artifacts-dir artifacts/demo4 --force-sft `
  --sft-clean-epochs 2 --sft-epochs 1 --rounds 4 --kto-epochs 0.25 `
  --batch-size 8 --dpo-lr 5e-6 --lr-multiplier 4 --beta 0.1
```

`z0` is `0` throughout this demo because the model is very confident on the
tiny vocabulary: scoring a completion against a different prompt is much less
likely than the matched completion, so the mean mismatched reward is negative
and the clamp activates. The unit tests cover the non-zero `z0` case with
hand-computed values.

---

## 6. Plugging in real labels

`label_fn` has the signature:

```python
def label_fn(prompt: str, completion: str) -> bool:
    ...
```

The flywheel calls it once per generated completion. It never sees a
comparison and never sees the other class. To use human feedback:

```python
from kto.flywheel import KTOFlywheel

flywheel = KTOFlywheel(
    ...,
    label_fn=lambda prompt, completion: my_human_or_llm_judge(prompt, completion),
)
```

An LLM judge or a human review queue can return `True`/`False` directly. The
rest of the loop is unchanged. If a round produces only one class, the
flywheel adds fresh, independently labelled anchors from a disjoint pool
(`make_missing_class_anchors`) rather than synthesising pairs. See
[`examples/custom_labeler.py`](examples/custom_labeler.py) for a complete
wiring template.

To train one round on your own data:

```powershell
python -m kto.cli train `
  --model path/to/sft-checkpoint `
  --train-jsonl data/feedback.jsonl `
  --eval-pairs data/eval_pairs.jsonl `
  --dpo-lr 5e-6 --lr-multiplier 4 --batch-size 8 --epochs 1
```

`feedback.jsonl` must contain exactly:

```json
{"prompt": "...", "completion": "...", "label": true}
{"prompt": "...", "completion": "...", "label": false}
```

`eval_pairs.jsonl` is a separate, measurement-only file with
`{"prompt", "desirable", "undesirable"}` rows.

---

## 7. Repository layout

```
kto/
  config.py       Config objects, class-weight rule, flywheel settings
  data.py         Exact dataset contract, validation, batch repair
  loss.py         Pure KTO loss + model-level forward
  modeling.py     Loading, tokenisation, log-probs, KL, reference freezing
  train.py        AdamW loop, stability monitor, metric persistence
  evaluate.py     Held-out preference accuracy, reward gap, KL
  synthetic.py    Offline copy-code task, bias, splits, labelling rule
  sft.py          Tiny SFT builder used only by the demo
  flywheel.py     Iterative generate → label → retrain → evaluate loop
  demo.py         End-to-end demo orchestration
  cli.py          `demo`, `train`, `make-sft`
tests/
  test_kto.py      Loss algebra, constraints, reference freezing, batching
  test_flywheel.py Data hygiene, label strictness, generation smoke test
examples/
  custom_labeler.py Wiring template for human or LLM binary feedback
docs/
  RESULTS.md       Recorded demo run and round-by-round data
  results/         Machine-readable demo summary
  assets/          Accuracy chart
.github/
  workflows/ci.yml Lint, Python 3.10–3.12 tests, end-to-end demo smoke test
```

---

## 8. Tests

```powershell
python -m pytest -q
# 17 passed
```

The tests include a hand-computed KTO value, a non-zero `z0`, gradient
detachment checks, frozen-reference checks, batch-class and prompt-distinctness
guarantees, class-mass caps, the exact data contract, one-label-per-prompt
enforcement, and a generation smoke test.

Lint and format checks use Ruff:

```powershell
ruff check kto tests examples
ruff format --check kto tests examples
```

Optional git hooks:

```powershell
pip install pre-commit
pre-commit install
```

CI runs those checks on Python 3.10, 3.11, and 3.12, plus a full demo smoke test.

---

## 9. Notes and limitations

- The demo model is intentionally tiny and word-level. It exists to make the
  full KTO loop reproducible on CPU, not to be a useful assistant.
- The synthetic "quality filter" is exact-copy matching. Real deployments
  should replace it with a calibrated human or model judge; KTO only needs the
  resulting binary labels.
- The reward gap and KL are diagnostics. The optimization target remains the
  KTO loss; no reward model is consulted during training.
- `use_peft=True` is supported. The reference is built from the base
  checkpoint before LoRA adapters are attached, so policy/reference parity holds
  at step zero.
