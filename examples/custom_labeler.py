"""Wire your own binary feedback into the KTO flywheel.

This is a template, not a runnable demo. Point it at your own SFT checkpoint
and prompt pools. The only contract is that ``label_fn`` receives one
``(prompt, completion)`` pair at a time and returns a Python ``bool``.

The flywheel never asks the labeler to compare two completions, so any human
review queue, moderation API, or LLM judge that can emit a binary verdict can
drive training.

Run ``python examples/custom_labeler.py --help`` for the required inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kto.config import FlywheelConfig, KTOConfig
from kto.data import load_jsonl
from kto.flywheel import KTOFlywheel
from kto.synthetic import EvalPair


def llm_judge(prompt: str, completion: str) -> bool:
    """Replace this with your judge.

    Examples: an OpenAI/Anthropic call, a local grader model, or a moderation
    endpoint. Return ``True`` for desirable and ``False`` for undesirable.
    """
    raise NotImplementedError("Call your judge here and return a bool.")


def human_queue(prompt: str, completion: str) -> bool:
    """Block until a reviewer labels the response.

    A production worker would pull from a queue, wait for a thumbs-up/down,
    and return that verdict. Keep the call one-pair-at-a-time; do not batch a
    prompt's responses into an implicit preference pair.
    """
    raise NotImplementedError("Read from your review queue here.")


def load_eval_pairs(path: Path) -> list[EvalPair]:
    """Read measurement-only pairs; these must never enter KTO training."""
    pairs: list[EvalPair] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            pairs.append(
                EvalPair(
                    prompt=row["prompt"],
                    desirable=row["desirable"],
                    undesirable=row["undesirable"],
                )
            )
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-model", required=True, help="SFT checkpoint directory")
    parser.add_argument("--seed-jsonl", required=True, help="initial unpaired KTO rows")
    parser.add_argument(
        "--eval-pairs",
        required=True,
        help="measurement-only JSONL with prompt/desirable/undesirable",
    )
    parser.add_argument(
        "--feedback-prompts",
        required=True,
        help="JSON list of prompts, at least rounds * feedback_samples long",
    )
    parser.add_argument(
        "--anchor-codes",
        required=True,
        help="JSON list of extra prompt identifiers for single-class repair",
    )
    parser.add_argument("--work-dir", default="artifacts/custom")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--dpo-lr", type=float, default=5e-6)
    parser.add_argument("--lr-multiplier", type=float, default=4.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--beta", type=float, default=0.1)
    args = parser.parse_args()

    kto_config = KTOConfig(
        model_name_or_path=args.sft_model,
        tokenizer_name_or_path=args.sft_model,
        beta=args.beta,
        dpo_lr=args.dpo_lr,
        lr_multiplier=args.lr_multiplier,
        batch_size=args.batch_size,
        epochs=1.0,
        output_dir=str(Path(args.work_dir) / "round_01"),
    )
    flywheel_config = FlywheelConfig(rounds=args.rounds)

    flywheel = KTOFlywheel(
        sft_model_path=args.sft_model,
        seed_data=load_jsonl(args.seed_jsonl),
        eval_pairs=load_eval_pairs(Path(args.eval_pairs)),
        feedback_prompts=json.loads(Path(args.feedback_prompts).read_text(encoding="utf-8")),
        anchor_codes=json.loads(Path(args.anchor_codes).read_text(encoding="utf-8")),
        kto_config=kto_config,
        flywheel_config=flywheel_config,
        work_dir=args.work_dir,
        label_fn=llm_judge,
    )
    summary = flywheel.run()
    print(json.dumps(summary.to_dict(), indent=2))


if __name__ == "__main__":
    main()
