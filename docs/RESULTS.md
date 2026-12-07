# Demo Results

This page records one complete run of the offline CPU demo. The run is
deterministic for seed `42` on the same environment; `docs/results/demo4_summary.json`
is the exact machine-readable output.

## Command

```powershell
python -m kto.cli demo --artifacts-dir artifacts/demo4 --force-sft `
  --sft-clean-epochs 2 --sft-epochs 1 --rounds 4 --kto-epochs 0.25 `
  --batch-size 8 --dpo-lr 5e-6 --lr-multiplier 4 --beta 0.1
```

## Setup

| Component | Value |
| --- | --- |
| Base model | ~202k-parameter GPT-2-style, word-level vocabulary |
| Task | copy a four-digit code from the prompt |
| SFT warmup | 2 clean epochs (learns to copy) |
| SFT bias injection | 1 epoch, codes starting `0–4` get the last digit incremented |
| KTO batch size | 8 |
| KTO epochs per round | 0.25 |
| KTO LR | `2e-5` = 4 × DPO `5e-6` |
| `β` | `0.1` |
| Rounds | 4 |
| Feedback samples per round | 256 |
| Replay fraction | 0.25 |

All evaluation prompts, seed prompts, feedback prompts, and anchor prompts come
from disjoint pools. Desirable and undesirable seed examples also use different
prompts. No round ever contains two labels for the same prompt.

## Accuracy trajectory

![Held-out implicit preference accuracy by round](assets/accuracy.svg)

| Round | Held-out accuracy | Gain | Accepted |
| --- | --- | --- | --- |
| 0 (SFT) | 0.650 | — | — |
| 1 | 0.775 | +0.125 | yes |
| 2 | 0.795 | +0.020 | yes |
| 3 | 0.825 | +0.030 | yes |
| 4 | 0.845 | +0.020 | yes |

The loop stopped because it reached the configured four rounds, not because it
regressed. A fifth round would have been allowed by the `0.005` marginal-gain
threshold.

## Final diagnostics

| Metric | Value |
| --- | --- |
| Mean reward gap `r_D − r_U` | **+0.793085** |
| Mean `r_D` | +0.531072 |
| Mean `r_U` | −0.262013 |
| KL(final ‖ original SFT) | 0.027141 nats/token |
| KL over 1000 scored tokens | 27.1407 nats |
| Final `λ_D` | 0.3375 |
| Final `λ_U` | 0.6625 |
| `β` | 0.1 |

The final round trained on 212 desirable and 108 undesirable examples
(`n_D / n_U = 1.963`). Inverse-frequency weighting gave

```
λ_D · n_D = 0.3375 × 212 = 71.55
λ_U · n_U = 0.6625 × 108 = 71.55
```

so the weighted class masses are equal (`1:1`), inside the required
`1:1 … 4:3` band.

## Round-by-round data

| Round | `n_D` | `n_U` | Raw ratio | `λ_D` | `λ_U` | Generated | Replay | Steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 400 | 400 | 1.000 | 0.5000 | 0.5000 | 0 | 0 | 25 |
| 2 | 176 | 144 | 1.222 | 0.4500 | 0.5500 | 256 | 64 | 10 |
| 3 | 197 | 123 | 1.602 | 0.3844 | 0.6156 | 256 | 64 | 10 |
| 4 | 212 | 108 | 1.963 | 0.3375 | 0.6625 | 256 | 64 | 10 |

Round 1 uses the historical seed log, so it has no generated examples. Later
rounds train only on freshly generated, independently labelled responses plus
replay. As the policy improves, the desirable share of generated feedback rises
and the class weights shift automatically.

## Why `z0` is zero here

`z0 = max(0, mean(policy_mismatch − reference_mismatch))`. The tiny model is very
confident on its small vocabulary: scoring a completion against a *different*
prompt is much less likely than scoring the matched completion. The mean
mismatched reward is therefore negative and the clamp activates. This is a
property of the demo task, not a stub: `tests/test_kto.py` exercises the
non-zero case with hand-computed values.

## Artifacts produced by the run

```
artifacts/demo4/
  data/                      seed JSONL, eval pairs, feedback prompts, anchors
  sft_model/                 tiny SFT checkpoint
  flywheel/
    flywheel_summary.json    final diagnostics
    round_01/ … round_04/
      train.jsonl            exact unpaired data for the round
      train_metrics.jsonl    per-step loss, z0, class rewards, LR
      startup.json           class counts, weights, parity, parameter counts
      model/                 saved policy after the round
```

Generated artifacts are ignored by git and can be recreated with the command
above. Only the machine-readable summary is committed, under
`docs/results/demo4_summary.json`.
