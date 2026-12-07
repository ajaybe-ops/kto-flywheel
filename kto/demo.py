"""End-to-end CPU demo: build a tiny SFT model, then run the KTO flywheel."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .config import FlywheelConfig, KTOConfig
from .data import save_jsonl
from .flywheel import KTOFlywheel
from .modeling import load_tokenizer
from .sft import train_tiny_sft
from .synthetic import (
    make_code_splits,
    make_eval_pairs,
    make_feedback_prompts,
    make_seed_kto_dataset,
)

LOGGER = logging.getLogger("kto.demo")


def run_demo(
    *,
    artifacts_dir: str | Path = "artifacts",
    force_sft: bool = False,
    sft_epochs: int = 1,
    sft_clean_epochs: int = 2,
    rounds: int = 4,
    kto_epochs: float = 0.25,
    batch_size: int = 8,
    dpo_lr: float = 5e-6,
    lr_multiplier: float = 4.0,
    beta: float = 0.1,
    seed: int = 42,
    device: str = "auto",
) -> dict[str, object]:
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    data_dir = artifacts / "data"
    sft_dir = artifacts / "sft_model"
    work_dir = artifacts / "flywheel"

    splits = make_code_splits(
        n_sft=3000,
        n_seed_desirable=400,
        n_seed_undesirable=400,
        n_eval=200,
        n_feedback=1200,
        n_anchor=400,
        seed=seed,
    )
    eval_pairs = make_eval_pairs(splits["eval"], seed=seed)
    seed_data = make_seed_kto_dataset(
        splits["seed_desirable"],
        splits["seed_undesirable"],
        seed=seed,
        systematic_bias=True,
    )
    feedback_prompts = make_feedback_prompts(splits["feedback"])

    save_jsonl(seed_data, data_dir / "seed_kto.jsonl")
    with (data_dir / "eval_pairs.jsonl").open("w", encoding="utf-8") as f:
        for p in eval_pairs:
            f.write(
                json.dumps(
                    {
                        "prompt": p.prompt,
                        "desirable": p.desirable,
                        "undesirable": p.undesirable,
                    }
                )
                + "\n"
            )
    (data_dir / "feedback_prompts.json").write_text(
        json.dumps(feedback_prompts, indent=2), encoding="utf-8"
    )
    (data_dir / "anchor_codes.json").write_text(
        json.dumps(splits["anchor"], indent=2), encoding="utf-8"
    )

    sft_ready = (sft_dir / "config.json").exists() and (
        (sft_dir / "model.safetensors").exists() or (sft_dir / "pytorch_model.bin").exists()
    )
    if force_sft or not sft_ready:
        LOGGER.info("Building the tiny SFT model (this is the only non-KTO stage)")
        train_tiny_sft(
            sft_dir,
            n_sft_codes=len(splits["sft"]),
            noise_rate=0.30,
            systematic_bias=True,
            epochs=sft_epochs,
            clean_epochs=sft_clean_epochs,
            batch_size=64,
            lr=3e-3,
            max_length=24,
            seed=seed,
            device=device,
            splits=splits,
            sft_codes=splits["sft"],
            eval_pairs=eval_pairs,
        )
    else:
        LOGGER.info("Reusing existing SFT model at %s", sft_dir)

    tokenizer = load_tokenizer(str(sft_dir))
    if tokenizer.pad_token_id is None:
        raise RuntimeError("SFT tokenizer has no pad token.")

    kto_config = KTOConfig(
        model_name_or_path=str(sft_dir),
        tokenizer_name_or_path=str(sft_dir),
        beta=beta,
        loss_aversion=1.0,
        dpo_lr=dpo_lr,
        lr_multiplier=lr_multiplier,
        batch_size=batch_size,
        grad_accum=1,
        epochs=kto_epochs,
        weight_decay=0.0,
        grad_clip=1.0,
        warmup_ratio=0.03,
        seed=seed,
        device=device,
        dtype="float32",
        max_length=24,
        log_every=10,
        stability_patience=3,
        stability_factor=0.5,
        min_lr=1e-5,
        output_dir=str(work_dir / "round_01"),
    )
    flywheel_config = FlywheelConfig(
        rounds=rounds,
        min_rounds=2,
        accuracy_gain_threshold=0.005,
        feedback_samples=256,
        replay_fraction=0.25,
        min_examples_per_class=8,
        generation_temperature=0.8,
        generation_top_p=0.95,
        max_new_tokens=6,
        generation_batch_size=32,
        seed=seed,
    )

    LOGGER.info(
        "KTO config | lr=%.3g (%.1fx DPO %.3g) | beta=%.2f | batch=%d",
        kto_config.effective_lr,
        kto_config.lr_multiplier,
        kto_config.dpo_lr,
        kto_config.beta,
        kto_config.batch_size,
    )
    flywheel = KTOFlywheel(
        sft_model_path=sft_dir,
        seed_data=seed_data,
        eval_pairs=eval_pairs,
        feedback_prompts=feedback_prompts,
        anchor_codes=splits["anchor"],
        kto_config=kto_config,
        flywheel_config=flywheel_config,
        work_dir=work_dir,
        tokenizer_path=sft_dir,
    )
    summary = flywheel.run()
    return summary.to_dict()
