"""Assemble a KTO trainer with a frozen reference copy of the SFT policy."""

from __future__ import annotations

from pathlib import Path

import torch

from .config import ClassWeights, KTOConfig
from .modeling import (
    attach_lora,
    count_parameters,
    freeze_model,
    load_causal_lm,
    load_tokenizer,
    resolve_device,
)
from .train import KTOTrainer


def build_trainer(
    model_path: str | Path,
    config: KTOConfig,
    *,
    tokenizer_path: str | Path | None = None,
    weights: ClassWeights | None = None,
    output_dir: str | Path | None = None,
    device: str | torch.device | None = None,
    initial_lr_scale: float = 1.0,
) -> tuple[KTOTrainer, object]:
    """Load policy + reference and return a trainer.

    Ordering matters for PEFT: the reference is loaded from the same SFT
    checkpoint *before* adapters are attached, so it remains the unadapted
    base.  LoRA's B matrix is zero-initialised, so policy and reference agree
    at step zero.
    """

    config.validate()
    dev = torch.device(device) if device is not None else resolve_device(config.device)
    tokenizer_name = str(tokenizer_path or config.tokenizer_name_or_path or model_path)
    tokenizer = load_tokenizer(tokenizer_name)

    policy = load_causal_lm(model_path, device=dev, dtype=config.dtype)
    reference = load_causal_lm(model_path, device=dev, dtype=config.dtype)
    freeze_model(reference)

    if config.use_peft:
        # Reference is intentionally the base model, not base+adapters.
        policy = attach_lora(
            policy,
            r=config.lora_r,
            alpha=config.lora_alpha,
            dropout=config.lora_dropout,
        )
        policy.to(dev)
        for name, param in policy.named_parameters():
            if "lora_" not in name:
                param.requires_grad_(False)

    policy.train()
    _, trainable = count_parameters(policy)
    if trainable == 0:
        raise RuntimeError("No trainable policy parameters after model setup.")

    trainer = KTOTrainer(
        policy=policy,
        reference=reference,
        tokenizer=tokenizer,
        config=config,
        device=dev,
        weights=weights,
        output_dir=output_dir,
        initial_lr_scale=initial_lr_scale,
    )
    trainer.model_path = str(model_path)  # type: ignore[attr-defined]
    return trainer, tokenizer
