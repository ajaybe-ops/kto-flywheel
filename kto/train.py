"""The KTO training loop: AdamW, aggressive LR, per-step reward logging, and
automatic LR reduction when both class rewards start declining together.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from .config import ClassWeights, KTOConfig
from .data import (
    KTOExample,
    iter_batches,
    validate_dataset,
)
from .loss import compute_kto_loss, kto_loss_from_logprobs
from .modeling import (
    assert_frozen,
    count_parameters,
    encode_batch,
    freeze_model,
    sequence_logprobs,
)

LOGGER = logging.getLogger("kto")


@dataclass
class StabilityState:
    ema_desirable: float | None = None
    ema_undesirable: float | None = None
    consecutive_declines: int = 0
    reductions: int = 0


class StabilityMonitor:
    """Detect the failure mode the specification calls out.

    If the mean implicit reward for *both* desirable and undesirable examples
    is falling, the policy is being pushed below the reference across the
    board, which usually means the learning rate is too aggressive.  We smooth
    the two reward series and halve the LR after a sustained joint decline.
    """

    def __init__(
        self,
        *,
        patience: int = 3,
        factor: float = 0.5,
        min_lr: float = 1e-7,
        ema_decay: float = 0.9,
    ) -> None:
        self.patience = max(1, patience)
        self.factor = factor
        self.min_lr = min_lr
        self.ema_decay = ema_decay
        self.state = StabilityState()

    def update(self, reward_d: float, reward_u: float, current_lr: float) -> tuple[bool, float]:
        s = self.state
        if s.ema_desirable is None:
            s.ema_desirable = reward_d
            s.ema_undesirable = reward_u
            return False, current_lr

        prev_d, prev_u = s.ema_desirable, s.ema_undesirable
        s.ema_desirable = self.ema_decay * prev_d + (1 - self.ema_decay) * reward_d
        s.ema_undesirable = self.ema_decay * prev_u + (1 - self.ema_decay) * reward_u

        declined = s.ema_desirable < prev_d and s.ema_undesirable < prev_u
        s.consecutive_declines = s.consecutive_declines + 1 if declined else 0
        if s.consecutive_declines >= self.patience:
            new_lr = max(self.min_lr, current_lr * self.factor)
            if new_lr < current_lr:
                s.consecutive_declines = 0
                s.reductions += 1
                LOGGER.warning(
                    "Stability check: both class rewards are declining "
                    "(EMA D=%.4f, EMA U=%.4f). Reducing LR %.2e -> %.2e.",
                    s.ema_desirable,
                    s.ema_undesirable,
                    current_lr,
                    new_lr,
                )
                return True, new_lr
        return False, current_lr


class KTOTrainer:
    def __init__(
        self,
        *,
        policy: torch.nn.Module,
        reference: torch.nn.Module,
        tokenizer,
        config: KTOConfig,
        device: str | torch.device,
        weights: ClassWeights | None = None,
        output_dir: str | Path | None = None,
        initial_lr_scale: float = 1.0,
    ) -> None:
        self.policy = policy
        self.reference = reference
        self.tokenizer = tokenizer
        self.config = config
        self.device = torch.device(device)
        self.output_dir = Path(output_dir or config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        freeze_model(self.reference)
        assert_frozen(self.reference, "reference")
        self.weights = weights
        self.optimizer: torch.optim.Optimizer | None = None
        self.base_lr = config.effective_lr
        # Carried across flywheel rounds: if a previous round found a lower LR
        # stable, do not reset to the aggressive base rate and collapse again.
        self.lr_scale = float(initial_lr_scale)
        if not (0.0 < self.lr_scale <= 1.0):
            raise ValueError("initial_lr_scale must be in (0, 1].")
        self.stability = StabilityMonitor(
            patience=config.stability_patience,
            factor=config.stability_factor,
            min_lr=config.min_lr,
        )
        self.history: list[dict[str, float | int]] = []
        self.startup: dict[str, object] = {}

    def _build_optimizer(self) -> torch.optim.Optimizer:
        params = [p for p in self.policy.parameters() if p.requires_grad]
        if not params:
            raise RuntimeError("Policy has no trainable parameters.")
        return torch.optim.AdamW(
            params,
            lr=self.base_lr,
            betas=(0.9, 0.95),
            weight_decay=self.config.weight_decay,
        )

    def _set_lr(self, step: int, total_steps: int) -> float:
        warmup = max(1, int(total_steps * self.config.warmup_ratio))
        warm = min(1.0, (step + 1) / warmup)
        lr = self.base_lr * self.lr_scale * warm
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def _check_reference_parity(self, examples: Sequence[KTOExample]) -> float:
        """At round start, policy and reference must agree.

        For full fine-tuning they are identical copies.  For LoRA, the base is
        identical and the freshly initialised adapter is zero-effect.  A large
        mismatch means the reference is not the initial SFT policy.
        """

        probe = list(examples[:2])
        batch = encode_batch(
            self.tokenizer,
            [e.prompt for e in probe],
            [e.completion for e in probe],
            max_length=self.config.max_length,
            device=self.device,
        )
        was_training = self.policy.training
        self.policy.eval()
        p_logp, _ = sequence_logprobs(self.policy, batch)
        r_logp, _ = sequence_logprobs(self.reference, batch)
        if was_training:
            self.policy.train()
        gap = float((p_logp - r_logp).abs().max().item())
        if gap > 1e-3:
            raise RuntimeError(
                "Policy/reference parity check failed at round start "
                f"(max |logp gap|={gap:.6g}). The reference must be a frozen copy "
                "of the SFT policy the round starts from, and a PEFT policy's "
                "adapters must start with zero effect."
            )
        return gap

    def train(
        self,
        examples: Sequence[KTOExample | dict],
        *,
        weights: ClassWeights | None = None,
    ) -> list[dict[str, float | int]]:
        parsed = [ex if isinstance(ex, KTOExample) else KTOExample.from_dict(ex) for ex in examples]
        stats = validate_dataset(parsed, batch_size=self.config.batch_size)
        weights = (
            weights
            or self.weights
            or self.config.resolved_weights(stats.n_desirable, stats.n_undesirable)
        )
        if weights.n_desirable != stats.n_desirable or weights.n_undesirable != stats.n_undesirable:
            raise ValueError(
                "ClassWeights were computed for different class counts "
                f"({weights.n_desirable}/{weights.n_undesirable}) than the dataset "
                f"({stats.n_desirable}/{stats.n_undesirable}). Recompute weights "
                "for each flywheel round."
            )
        self.weights = weights

        total, trainable = count_parameters(self.policy)
        ref_total, ref_trainable = count_parameters(self.reference)
        parity_gap = self._check_reference_parity(parsed)

        self.startup = {
            "n_desirable": stats.n_desirable,
            "n_undesirable": stats.n_undesirable,
            "n_total": stats.n_total,
            "class_ratio_desirable_over_undesirable": stats.class_ratio,
            "n_distinct_prompts": stats.n_distinct_prompts,
            "lambda_d": weights.lambda_d,
            "lambda_u": weights.lambda_u,
            "weighted_mass_ratio": weights.mass_ratio,
            "beta": self.config.beta,
            "per_device_batch_size": self.config.batch_size,
            "grad_accum": self.config.grad_accum,
            "effective_batch_size": self.config.batch_size * self.config.grad_accum,
            "learning_rate": self.base_lr,
            "initial_lr_scale": self.lr_scale,
            "effective_initial_learning_rate": self.base_lr * self.lr_scale,
            "dpo_lr": self.config.dpo_lr,
            "lr_multiplier": self.config.lr_multiplier,
            "policy_parameters": total,
            "policy_trainable_parameters": trainable,
            "reference_parameters": ref_total,
            "reference_trainable_parameters": ref_trainable,
            "initial_policy_reference_parity_max_gap": parity_gap,
            "reference_frozen": True,
        }
        LOGGER.info(
            "KTO startup | n_D=%d n_U=%d class_ratio=%.4f | lambda_D=%.6f "
            "lambda_U=%.6f weighted_mass_ratio=%.4f | beta=%.4f | "
            "batch=%d x accum=%d | lr=%.3g (%.1fx DPO, scale %.2f) | "
            "trainable=%d/%d | reference frozen=%d params",
            stats.n_desirable,
            stats.n_undesirable,
            stats.class_ratio,
            weights.lambda_d,
            weights.lambda_u,
            weights.mass_ratio,
            self.config.beta,
            self.config.batch_size,
            self.config.grad_accum,
            self.base_lr * self.lr_scale,
            self.config.lr_multiplier,
            self.lr_scale,
            trainable,
            total,
            ref_total,
        )
        self.optimizer = self._build_optimizer()
        self.optimizer.zero_grad(set_to_none=True)
        batches_per_epoch = _count_batches(len(parsed), self.config.batch_size)
        steps_per_epoch = max(1, math.ceil(batches_per_epoch / self.config.grad_accum))
        target_steps = max(1, round(steps_per_epoch * self.config.epochs))
        if self.config.max_steps > 0:
            target_steps = min(target_steps, self.config.max_steps)

        self.history = []
        global_step = 0
        micro_in_accum = 0
        accum_metrics: list[dict[str, float]] = []
        accum_size = 0
        started = time.time()
        self.policy.train()

        def commit_step() -> None:
            nonlocal global_step, micro_in_accum, accum_metrics, accum_size
            if micro_in_accum == 0:
                return
            if self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.policy.parameters() if p.requires_grad],
                    self.config.grad_clip,
                )
            lr = self._set_lr(global_step, target_steps)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

            metrics = _average_metrics(accum_metrics)
            metrics.update(
                {
                    "step": global_step + 1,
                    "epoch": epoch + 1,
                    "lr": lr,
                    "batch_class_ratio_desirable_over_undesirable": last_ratio[0],
                    "batch_size": accum_size,
                    "elapsed_seconds": time.time() - started,
                }
            )
            reduced, new_lr = self.stability.update(
                metrics["mean_reward_desirable"],
                metrics["mean_reward_undesirable"],
                lr,
            )
            if reduced:
                self.lr_scale = new_lr / self.base_lr
                metrics["lr_reduced"] = 1
                for group in self.optimizer.param_groups:
                    group["lr"] = new_lr
            else:
                metrics["lr_reduced"] = 0
            metrics["lr_reductions_total"] = self.stability.state.reductions

            self.history.append(metrics)
            global_step += 1
            if global_step % max(1, self.config.log_every) == 0 or global_step == target_steps:
                LOGGER.info(
                    "step %d/%d | loss=%.5f | z0=%.4f | r_D=%.4f | r_U=%.4f "
                    "| gap=%.4f | batch ratio=%.2f | lr=%.2e",
                    global_step,
                    target_steps,
                    metrics["loss"],
                    metrics["z0"],
                    metrics["mean_reward_desirable"],
                    metrics["mean_reward_undesirable"],
                    metrics["reward_gap_desirable_minus_undesirable"],
                    metrics["batch_class_ratio_desirable_over_undesirable"],
                    metrics["lr"],
                )

            micro_in_accum = 0
            accum_metrics = []
            accum_size = 0

        last_ratio = [1.0]
        epoch = 0
        while global_step < target_steps:
            made_progress = False
            for batch in iter_batches(
                parsed,
                self.config.batch_size,
                seed=self.config.seed,
                epoch=epoch,
            ):
                made_progress = True
                out, _meta = compute_kto_loss(
                    self.policy,
                    self.reference,
                    self.tokenizer,
                    batch.examples,
                    weights=weights,
                    config=self.config,
                    device=self.device,
                )
                loss = out.loss / self.config.grad_accum
                loss.backward()
                micro_in_accum += 1
                accum_metrics.append(out.metrics())
                accum_size += batch.size
                last_ratio[0] = batch.class_ratio

                if micro_in_accum >= self.config.grad_accum:
                    commit_step()
                    if global_step >= target_steps:
                        break
            if not made_progress:
                raise RuntimeError("Batch iterator produced no batches.")
            # Flush a partial accumulation at epoch end so no feedback is lost.
            if micro_in_accum > 0 and global_step < target_steps:
                commit_step()
            epoch += 1
            if epoch > target_steps + 2:
                raise RuntimeError("Training loop failed to reach target steps.")

        self._write_history()
        return self.history

    def _write_history(self) -> None:
        path = self.output_dir / "train_metrics.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in self.history:
                f.write(json.dumps(row, default=_json_default) + "\n")
        (self.output_dir / "startup.json").write_text(
            json.dumps(self.startup, indent=2, default=_json_default), encoding="utf-8"
        )


def _average_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("No metrics to average.")
    keys = rows[0].keys()
    return {k: float(sum(r[k] for r in rows) / len(rows)) for k in keys}


def _count_batches(n_examples: int, batch_size: int) -> int:
    """Mirror iter_batches: a trailing singleton is merged, not dropped."""
    q, r = divmod(n_examples, batch_size)
    if q == 0:
        return 0
    if r == 0:
        return q
    if r == 1:
        return q
    return q + 1


def _json_default(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


# Re-exported for callers that want the pure loss without a model.
__all__ = ["KTOTrainer", "StabilityMonitor", "StabilityState", "kto_loss_from_logprobs"]
