"""From-scratch Kahneman-Tversky Optimization (KTO) and binary-feedback flywheel.

No TRL KTOTrainer, no DPO, no reward model, no PPO.  The loss in
``kto.loss`` is transcribed directly from the specification and unit-tested
against a hand-computed reference.
"""

from .config import ClassWeights, KTOConfig
from .data import KTOExample, load_jsonl, save_jsonl, validate_dataset
from .loss import KTOLossOutput, compute_kto_loss, kto_loss_from_logprobs

__all__ = [
    "ClassWeights",
    "KTOConfig",
    "KTOExample",
    "KTOLossOutput",
    "compute_kto_loss",
    "kto_loss_from_logprobs",
    "load_jsonl",
    "save_jsonl",
    "validate_dataset",
]

__version__ = "1.0.0"
