"""Configuration objects and the class-balance weighting rule.

The weighting rule is deliberately explicit: KTO's whole practical advantage
over paired preference methods is that thumbs-up / thumbs-down signals arrive
at a different rate.  Raw class frequencies therefore must not be allowed to
set the gradient scale.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# The specification allows the two class contributions to differ by at most
# 4:3 after weighting.  We use that as the upper bound on loss aversion.
MAX_CLASS_MASS_RATIO = 4.0 / 3.0


@dataclass(frozen=True)
class ClassWeights:
    """Resolved ``lambda_D`` / ``lambda_U`` values for one training run."""

    lambda_d: float
    lambda_u: float
    n_desirable: int
    n_undesirable: int
    base_d: float = 1.0
    base_u: float = 1.0

    def __post_init__(self) -> None:
        if self.n_desirable < 1 or self.n_undesirable < 1:
            raise ValueError(
                "KTO requires both classes. Got "
                f"n_desirable={self.n_desirable}, n_undesirable={self.n_undesirable}."
            )
        if self.lambda_d <= 0 or self.lambda_u <= 0:
            raise ValueError("lambda_D and lambda_U must both be positive.")
        ratio = self.mass_ratio
        if not (1.0 - 1e-9 <= ratio <= MAX_CLASS_MASS_RATIO + 1e-9):
            raise ValueError(
                "Weighted class masses must fall in [1:1, 4:3]; got "
                f"{ratio:.6f}:1. Adjust loss_aversion / lambda values."
            )

    @property
    def n_total(self) -> int:
        return self.n_desirable + self.n_undesirable

    @property
    def class_ratio(self) -> float:
        """Raw n_desirable / n_undesirable, as required in startup logs."""
        return self.n_desirable / self.n_undesirable

    @property
    def desirable_mass(self) -> float:
        return self.lambda_d * self.n_desirable

    @property
    def undesirable_mass(self) -> float:
        return self.lambda_u * self.n_undesirable

    @property
    def mass_ratio(self) -> float:
        """Larger weighted class mass divided by the smaller one."""
        a, b = self.desirable_mass, self.undesirable_mass
        return max(a, b) / min(a, b)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(
            class_ratio=self.class_ratio,
            desirable_mass=self.desirable_mass,
            undesirable_mass=self.undesirable_mass,
            mass_ratio=self.mass_ratio,
        )
        return d


def compute_class_weights(
    n_desirable: int,
    n_undesirable: int,
    loss_aversion: float = 1.0,
) -> ClassWeights:
    """Inverse-frequency class weights with an optional loss-aversion tilt.

    KTO's objective contains ``lambda_y`` in two places: it scales the value
    function and it is the reference value ``lambda_y - v``.  Canonical KTO
    sets those weights inversely proportional to class frequency, so the two
    classes contribute comparable gradient mass even when thumbs-up vastly
    outnumbers thumbs-down.

    We first form unnormalised weights ``1 / n_class`` (times the optional
    loss-aversion multiplier on the undesirable class), then normalise them to
    sum to one.  This gives:

        lambda_D * n_D = 1 / (1 + loss_aversion)
        lambda_U * n_U = loss_aversion / (1 + loss_aversion)

    so the weighted mass ratio is exactly ``loss_aversion``.  With the default
    ``loss_aversion=1`` the ratio is 1:1; the largest permitted value 4/3
    stays inside the required 1:1 .. 4:3 band.
    """

    if n_desirable < 1 or n_undesirable < 1:
        raise ValueError(
            "Cannot compute KTO class weights without both classes; got "
            f"n_desirable={n_desirable}, n_undesirable={n_undesirable}."
        )
    if not (1.0 - 1e-12 <= loss_aversion <= MAX_CLASS_MASS_RATIO + 1e-12):
        raise ValueError(f"loss_aversion must be in [1, 4/3], got {loss_aversion}.")

    raw_d = 1.0 / n_desirable
    raw_u = loss_aversion / n_undesirable
    z = raw_d + raw_u
    return ClassWeights(
        lambda_d=raw_d / z,
        lambda_u=raw_u / z,
        n_desirable=n_desirable,
        n_undesirable=n_undesirable,
        base_d=1.0,
        base_u=loss_aversion,
    )


@dataclass
class KTOConfig:
    """Training-loop configuration.

    ``lr`` is intentionally independent of the DPO learning-rate convention.
    If left as ``None`` it is derived as ``dpo_lr * lr_multiplier`` and the
    multiplier is validated to lie in the required 2x .. 10x band.
    """

    model_name_or_path: str = ""
    tokenizer_name_or_path: str | None = None

    # KTO math
    beta: float = 0.1
    loss_aversion: float = 1.0
    # If provided, these override the inverse-frequency weights.
    lambda_d: float | None = None
    lambda_u: float | None = None

    # Optimisation
    lr: float | None = None
    dpo_lr: float = 5e-6
    lr_multiplier: float = 4.0
    batch_size: int = 8
    grad_accum: int = 1
    epochs: float = 1.0
    max_steps: int = -1
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    warmup_ratio: float = 0.03
    seed: int = 42

    # Model handling
    device: str = "auto"
    dtype: str = "float32"
    max_length: int = 512
    use_peft: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    # Logging / stability
    log_every: int = 1
    stability_patience: int = 3
    stability_factor: float = 0.5
    min_lr: float = 1e-7
    output_dir: str = "artifacts/kto_run"

    def __post_init__(self) -> None:
        self.validate()

    @property
    def effective_lr(self) -> float:
        if self.lr is not None:
            return float(self.lr)
        return float(self.dpo_lr * self.lr_multiplier)

    def validate(self) -> None:
        # Hard constraint: a per-device batch of one makes the in-batch
        # mismatched-pair KL estimate degenerate (z0 becomes meaningless).
        if self.batch_size < 2:
            raise ValueError(
                "KTO requires per-device batch_size >= 2: the KL baseline is "
                "estimated by pairing prompts with completions from other "
                "examples in the batch. Got batch_size="
                f"{self.batch_size}."
            )
        if self.grad_accum < 1:
            raise ValueError("grad_accum must be >= 1.")
        if self.beta <= 0:
            raise ValueError("beta must be > 0.")
        if not (2.0 - 1e-12 <= self.lr_multiplier <= 10.0 + 1e-12):
            raise ValueError(
                "KTO's learning rate must be 2x..10x the DPO rate on the same "
                f"model; got lr_multiplier={self.lr_multiplier}."
            )
        if self.lr is None and self.dpo_lr <= 0:
            raise ValueError("dpo_lr must be positive when lr is not set.")
        if self.lr is not None and self.lr <= 0:
            raise ValueError("lr must be positive.")
        if not (1.0 - 1e-12 <= self.loss_aversion <= MAX_CLASS_MASS_RATIO + 1e-12):
            raise ValueError(f"loss_aversion must lie in [1, 4/3], got {self.loss_aversion}.")
        if self.max_length < 2:
            raise ValueError("max_length must be at least 2.")
        if self.dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError(f"Unsupported dtype: {self.dtype}")

    def resolved_weights(self, n_desirable: int, n_undesirable: int) -> ClassWeights:
        if (self.lambda_d is None) != (self.lambda_u is None):
            raise ValueError("Set both lambda_d and lambda_u, or neither.")
        if self.lambda_d is not None:
            return ClassWeights(
                lambda_d=float(self.lambda_d),
                lambda_u=float(self.lambda_u),
                n_desirable=n_desirable,
                n_undesirable=n_undesirable,
            )
        return compute_class_weights(n_desirable, n_undesirable, loss_aversion=self.loss_aversion)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["effective_lr"] = self.effective_lr
        return d


@dataclass
class FlywheelConfig:
    """Iterative binary-feedback loop configuration."""

    rounds: int = 4
    min_rounds: int = 2
    accuracy_gain_threshold: float = 0.005  # 0.5 percentage points
    rollback_tolerance: float = 0.01  # accept noise-sized regressions
    feedback_samples: int = 256
    replay_fraction: float = 0.25
    min_examples_per_class: int = 4
    generation_do_sample: bool = False
    generation_temperature: float = 0.8
    generation_top_p: float = 0.95
    max_new_tokens: int = 8
    generation_batch_size: int = 32
    seed: int = 42
    keep_round_checkpoints: bool = True

    def validate(self) -> None:
        if self.rounds < 1:
            raise ValueError("rounds must be >= 1.")
        if not (1 <= self.min_rounds <= self.rounds):
            raise ValueError("min_rounds must be in [1, rounds].")
        if not (0.0 <= self.accuracy_gain_threshold < 1.0):
            raise ValueError("accuracy_gain_threshold must be in [0, 1).")
        if not (0.0 <= self.rollback_tolerance < 1.0):
            raise ValueError("rollback_tolerance must be in [0, 1).")
        if self.feedback_samples < 2:
            raise ValueError("feedback_samples must be >= 2.")
        if not (0.0 <= self.replay_fraction < 1.0):
            raise ValueError("replay_fraction must be in [0, 1).")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
