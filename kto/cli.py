"""Command line entry points."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from .config import KTOConfig
from .data import load_jsonl, validate_dataset
from .evaluate import implicit_preference_accuracy
from .factory import build_trainer
from .modeling import save_policy
from .synthetic import EvalPair


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _cmd_demo(args: argparse.Namespace) -> int:
    from .demo import run_demo

    summary = run_demo(
        artifacts_dir=args.artifacts_dir,
        force_sft=args.force_sft,
        sft_epochs=args.sft_epochs,
        sft_clean_epochs=args.sft_clean_epochs,
        rounds=args.rounds,
        kto_epochs=args.kto_epochs,
        batch_size=args.batch_size,
        dpo_lr=args.dpo_lr,
        lr_multiplier=args.lr_multiplier,
        beta=args.beta,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _load_eval_pairs(path: str) -> list[EvalPair]:
    pairs: list[EvalPair] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pairs.append(
                EvalPair(
                    prompt=obj["prompt"],
                    desirable=obj["desirable"],
                    undesirable=obj["undesirable"],
                )
            )
    return pairs


def _cmd_train(args: argparse.Namespace) -> int:
    examples = load_jsonl(args.train_jsonl)
    stats = validate_dataset(examples, batch_size=args.batch_size, context=str(args.train_jsonl))
    print(
        f"Loaded {stats.n_total} samples | n_D={stats.n_desirable} "
        f"n_U={stats.n_undesirable} | class ratio={stats.class_ratio:.4f}"
    )

    cfg = KTOConfig(
        model_name_or_path=args.model,
        tokenizer_name_or_path=args.tokenizer,
        beta=args.beta,
        loss_aversion=args.loss_aversion,
        lr=args.lr,
        dpo_lr=args.dpo_lr,
        lr_multiplier=args.lr_multiplier,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        max_steps=args.max_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
        max_length=args.max_length,
        use_peft=args.use_peft,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        log_every=args.log_every,
        stability_patience=args.stability_patience,
        min_lr=args.min_lr,
        output_dir=args.output_dir,
    )
    trainer, tokenizer = build_trainer(
        args.model,
        cfg,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
    )
    trainer.train(examples)
    out_dir = save_policy(trainer.policy, tokenizer, Path(args.output_dir) / "model")
    print(f"Saved KTO model to {out_dir}")

    if args.eval_pairs:
        pairs = _load_eval_pairs(args.eval_pairs)
        model = trainer.policy
        result = implicit_preference_accuracy(
            model,
            tokenizer,
            pairs,
            device=trainer.device,
            max_length=cfg.max_length,
        )
        print("Held-out implicit preference accuracy:", json.dumps(result, indent=2))
    return 0


def _cmd_make_sft(args: argparse.Namespace) -> int:
    from .sft import train_tiny_sft

    meta = train_tiny_sft(
        args.output_dir,
        n_sft_codes=args.n_sft_codes,
        noise_rate=args.noise_rate,
        systematic_bias=not args.no_systematic_bias,
        epochs=args.epochs,
        clean_epochs=args.clean_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(meta, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kto-flywheel",
        description="From-scratch KTO alignment with a binary-feedback flywheel.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Run the full offline CPU demo.")
    demo.add_argument("--artifacts-dir", default="artifacts")
    demo.add_argument("--force-sft", action="store_true")
    demo.add_argument("--sft-epochs", type=int, default=1)
    demo.add_argument("--sft-clean-epochs", type=int, default=2)
    demo.add_argument("--rounds", type=int, default=4)
    demo.add_argument("--kto-epochs", type=float, default=0.25)
    demo.add_argument("--batch-size", type=int, default=8)
    demo.add_argument("--dpo-lr", type=float, default=5e-6)
    demo.add_argument("--lr-multiplier", type=float, default=4.0)
    demo.add_argument("--beta", type=float, default=0.1)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--device", default="auto")
    demo.set_defaults(func=_cmd_demo)

    train = sub.add_parser("train", help="Run one KTO round on a JSONL dataset.")
    train.add_argument("--model", required=True)
    train.add_argument("--tokenizer", default=None)
    train.add_argument("--train-jsonl", required=True)
    train.add_argument("--eval-pairs", default=None)
    train.add_argument("--output-dir", default="artifacts/kto_run")
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--grad-accum", type=int, default=1)
    train.add_argument("--epochs", type=float, default=1.0)
    train.add_argument("--max-steps", type=int, default=-1)
    train.add_argument("--lr", type=float, default=None)
    train.add_argument("--dpo-lr", type=float, default=5e-6)
    train.add_argument("--lr-multiplier", type=float, default=4.0)
    train.add_argument("--beta", type=float, default=0.1)
    train.add_argument("--loss-aversion", type=float, default=1.0)
    train.add_argument("--weight-decay", type=float, default=0.0)
    train.add_argument("--grad-clip", type=float, default=1.0)
    train.add_argument("--warmup-ratio", type=float, default=0.03)
    train.add_argument("--max-length", type=int, default=512)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", default="auto")
    train.add_argument("--dtype", default="float32")
    train.add_argument("--use-peft", action="store_true")
    train.add_argument("--lora-r", type=int, default=16)
    train.add_argument("--lora-alpha", type=int, default=32)
    train.add_argument("--lora-dropout", type=float, default=0.05)
    train.add_argument("--log-every", type=int, default=1)
    train.add_argument("--stability-patience", type=int, default=3)
    train.add_argument("--min-lr", type=float, default=1e-7)
    train.set_defaults(func=_cmd_train)

    sft = sub.add_parser("make-sft", help="Build the tiny demo SFT model.")
    sft.add_argument("--output-dir", default="artifacts/sft_model")
    sft.add_argument("--n-sft-codes", type=int, default=3000)
    sft.add_argument("--noise-rate", type=float, default=0.30)
    sft.add_argument("--no-systematic-bias", action="store_true")
    sft.add_argument("--epochs", type=int, default=8)
    sft.add_argument("--clean-epochs", type=int, default=0)
    sft.add_argument("--batch-size", type=int, default=64)
    sft.add_argument("--lr", type=float, default=3e-3)
    sft.add_argument("--seed", type=int, default=42)
    sft.add_argument("--device", default="cpu")
    sft.set_defaults(func=_cmd_make_sft)
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    if torch.get_num_threads() > 8:
        torch.set_num_threads(8)
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
