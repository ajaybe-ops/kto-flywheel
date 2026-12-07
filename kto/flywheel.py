"""Phase 5: the binary-feedback alignment flywheel.

Each round:
  1. The current policy generates responses on fresh prompts.
  2. A quality filter assigns independent thumbs-up / thumbs-down labels.
  3. Those unpaired labels (plus replay and, if necessary, fresh anchors) train
     a new KTO round.
  4. The reference model is reset to the model the round starts from.
  5. Held-out implicit preference accuracy is measured; stop when the marginal
     gain falls below a configured threshold.

No round ever creates a chosen/rejected pair for the same prompt.
"""

from __future__ import annotations

import gc
import json
import logging
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch

from .config import FlywheelConfig, KTOConfig
from .data import (
    KTOExample,
    dataset_stats,
    save_jsonl,
    validate_dataset,
)
from .evaluate import (
    implicit_preference_accuracy,
    kl_to_original_sft,
    mean_implicit_reward_by_class,
)
from .factory import build_trainer
from .modeling import (
    freeze_model,
    load_causal_lm,
    load_tokenizer,
    resolve_device,
    save_policy,
)
from .synthetic import (
    EvalPair,
    is_desirable_completion,
    make_missing_class_anchors,
)

LOGGER = logging.getLogger("kto.flywheel")
LabelFn = Callable[[str, str], bool]


@dataclass
class RoundResult:
    round_index: int
    accuracy: float
    accuracy_gain: float
    n_desirable: int
    n_undesirable: int
    class_ratio: float
    lambda_d: float
    lambda_u: float
    weighted_mass_ratio: float
    n_generated: int
    n_replay: int
    n_anchors: int
    model_path: str
    train_steps: int
    final_step_reward_gap: float | None = None
    accepted: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "round": self.round_index,
            "accuracy": self.accuracy,
            "accuracy_gain": self.accuracy_gain,
            "accepted": self.accepted,
            "n_desirable": self.n_desirable,
            "n_undesirable": self.n_undesirable,
            "class_ratio_desirable_over_undesirable": self.class_ratio,
            "lambda_d": self.lambda_d,
            "lambda_u": self.lambda_u,
            "weighted_mass_ratio": self.weighted_mass_ratio,
            "n_generated": self.n_generated,
            "n_replay": self.n_replay,
            "n_anchors": self.n_anchors,
            "model_path": self.model_path,
            "train_steps": self.train_steps,
            "final_step_reward_gap": self.final_step_reward_gap,
        }


def _safe_completion_text(text: str) -> str:
    text = text.strip()
    if text:
        return text
    # A blank generation is a failed response.  Give it a token so the dataset
    # contract still holds; the label will be False.
    return "<empty>"


@torch.no_grad()
def generate_and_label(
    policy: torch.nn.Module,
    tokenizer,
    prompts: Sequence[str],
    *,
    device: str | torch.device,
    max_new_tokens: int = 8,
    temperature: float = 0.8,
    top_p: float = 0.95,
    do_sample: bool = False,
    batch_size: int = 32,
    label_fn: LabelFn = is_desirable_completion,
) -> list[KTOExample]:
    """Sample one response per prompt and attach an independent binary label."""

    if not prompts:
        return []
    policy.eval()
    old_padding_side = tokenizer.padding_side
    old_use_cache = getattr(policy.config, "use_cache", False)
    tokenizer.padding_side = "left"
    policy.config.use_cache = True
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    rows: list[KTOExample] = []
    try:
        for start in range(0, len(prompts), batch_size):
            chunk = list(prompts[start : start + batch_size])
            enc = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            input_len = enc["input_ids"].shape[1]
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": pad_id,
                "eos_token_id": tokenizer.eos_token_id,
                "use_cache": True,
            }
            if do_sample:
                gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=0)
            outputs = policy.generate(**enc, **gen_kwargs)
            new_tokens = outputs[:, input_len:]
            texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for prompt, text in zip(chunk, texts, strict=True):
                completion = _safe_completion_text(text)
                rows.append(
                    KTOExample(
                        prompt=prompt,
                        completion=completion,
                        label=bool(label_fn(prompt, completion)),
                    )
                )
    finally:
        tokenizer.padding_side = old_padding_side
        policy.config.use_cache = old_use_cache
        policy.train()
    return rows


def _enforce_one_label_per_prompt(examples: Sequence[KTOExample]) -> list[KTOExample]:
    """Keep the flywheel unpaired: never train on two labels for one prompt."""
    seen: dict[str, bool] = {}
    kept: list[KTOExample] = []
    for ex in examples:
        if ex.prompt in seen:
            if seen[ex.prompt] != ex.label:
                # A conflict would smuggle a preference pair into the loss.
                continue
            continue  # duplicate prompt/label adds no independent signal
        seen[ex.prompt] = ex.label
        kept.append(ex)
    return kept


@dataclass
class FlywheelSummary:
    sft_model_path: str
    final_model_path: str | None
    rounds_completed: int
    accepted_rounds: int
    best_round: int
    stopped_reason: str
    accuracy_trajectory: list[dict[str, float | int]]
    per_round: list[dict[str, object]]
    final_mean_reward_gap: float | None
    final_mean_reward_desirable: float | None
    final_mean_reward_undesirable: float | None
    kl_final_vs_original_sft: dict[str, float] | None
    final_accuracy: float | None
    sft_accuracy: float | None
    total_accuracy_gain: float | None
    lambda_d: float | None
    lambda_u: float | None
    beta: float
    class_balance_justification: str
    config: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "sft_model_path": self.sft_model_path,
            "final_model_path": self.final_model_path,
            "rounds_completed": self.rounds_completed,
            "accepted_rounds": self.accepted_rounds,
            "best_round": self.best_round,
            "stopped_reason": self.stopped_reason,
            "accuracy_trajectory": self.accuracy_trajectory,
            "per_round": self.per_round,
            "final_mean_reward_gap": self.final_mean_reward_gap,
            "final_mean_reward_desirable": self.final_mean_reward_desirable,
            "final_mean_reward_undesirable": self.final_mean_reward_undesirable,
            "kl_final_vs_original_sft": self.kl_final_vs_original_sft,
            "final_accuracy": self.final_accuracy,
            "sft_accuracy": self.sft_accuracy,
            "total_accuracy_gain": self.total_accuracy_gain,
            "lambda_d": self.lambda_d,
            "lambda_u": self.lambda_u,
            "beta": self.beta,
            "class_balance_justification": self.class_balance_justification,
            "config": self.config,
        }


CLASS_BALANCE_JUSTIFICATION = (
    "lambda_D and lambda_U are inverse-frequency class weights normalised to sum "
    "to 1, with an optional loss-aversion multiplier on the undesirable class. "
    "This makes lambda_D*n_D and lambda_U*n_U nearly equal (default mass ratio "
    "1:1, configurable up to 4:3), so a 9:1 thumbs-up/thumbs-down stream cannot "
    "dominate the gradient while still using every signal. beta controls the "
    "sigmoid's risk aversion around the KL baseline z0; this run's exact "
    "lambda_D, lambda_U and beta are reported alongside this note."
)


class KTOFlywheel:
    def __init__(
        self,
        *,
        sft_model_path: str | Path,
        seed_data: Sequence[KTOExample],
        eval_pairs: Sequence[EvalPair],
        feedback_prompts: Sequence[str],
        anchor_codes: Sequence[str],
        kto_config: KTOConfig,
        flywheel_config: FlywheelConfig,
        work_dir: str | Path,
        tokenizer_path: str | Path | None = None,
        label_fn: LabelFn = is_desirable_completion,
    ) -> None:
        self.sft_model_path = str(sft_model_path)
        self.seed_data = [KTOExample.from_dict(e.to_dict()) for e in seed_data]
        self.eval_pairs = list(eval_pairs)
        self.feedback_prompts = list(feedback_prompts)
        self.anchor_codes = list(anchor_codes)
        self.kto_config = kto_config
        self.flywheel_config = flywheel_config
        self.work_dir = Path(work_dir)
        self.tokenizer_path = str(tokenizer_path or sft_model_path)
        self.label_fn = label_fn

        flywheel_config.validate()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        validate_dataset(self.seed_data, batch_size=kto_config.batch_size, context="seed KTO data")
        if len(self.eval_pairs) < 2:
            raise ValueError("Need at least two held-out evaluation pairs.")
        needed = flywheel_config.rounds * flywheel_config.feedback_samples
        if len(self.feedback_prompts) < needed:
            raise ValueError(
                f"Feedback prompt pool has {len(self.feedback_prompts)} prompts but "
                f"{needed} are needed for {flywheel_config.rounds} rounds."
            )
        self.device = resolve_device(kto_config.device)
        self.tokenizer = load_tokenizer(self.tokenizer_path)

    # ------------------------------------------------------------------
    # Data assembly
    # ------------------------------------------------------------------
    def _assemble_round_data(
        self,
        generated: Sequence[KTOExample],
        replay: Sequence[KTOExample],
        *,
        anchor_cursor: int,
        round_index: int,
    ) -> tuple[list[KTOExample], int, int, int]:
        rng = random.Random(self.flywheel_config.seed + 7919 * round_index)
        generated = _enforce_one_label_per_prompt(generated)
        if not generated:
            raise RuntimeError("Policy generated no usable responses.")

        data = list(generated)
        used_prompts = {e.prompt for e in data}
        n_replay_target = int(len(generated) * self.flywheel_config.replay_fraction)
        replay_candidates = [e for e in replay if e.prompt not in used_prompts]
        rng.shuffle(replay_candidates)
        replay_added: list[KTOExample] = []
        for ex in replay_candidates:
            if len(replay_added) >= n_replay_target:
                break
            if ex.prompt not in used_prompts:
                replay_added.append(ex)
                used_prompts.add(ex.prompt)
        data.extend(replay_added)

        n_d = sum(1 for e in data if e.label)
        n_u = len(data) - n_d
        min_per_class = self.flywheel_config.min_examples_per_class
        anchors_added = 0
        for want_label in (True, False):
            current = n_d if want_label else n_u
            missing = max(0, min_per_class - current)
            if missing == 0:
                continue
            codes = self.anchor_codes[anchor_cursor : anchor_cursor + missing]
            if len(codes) < missing:
                raise RuntimeError(
                    "Anchor pool exhausted while repairing a single-class round. "
                    "Provide more anchor codes or more feedback samples."
                )
            anchor_cursor += missing
            anchors = make_missing_class_anchors(
                codes,
                label=want_label,
                count=missing,
                seed=self.flywheel_config.seed + round_index,
            )
            data.extend(anchors)
            anchors_added += len(anchors)
            if want_label:
                n_d += len(anchors)
            else:
                n_u += len(anchors)

        data = _enforce_one_label_per_prompt(data)
        validate_dataset(
            data,
            batch_size=self.kto_config.batch_size,
            context=f"flywheel round {round_index} data",
        )
        return data, anchor_cursor, len(replay_added), anchors_added

    def _heldout_unpaired_examples(self) -> list[KTOExample]:
        """Disjoint-prompt desirable/undesirable examples for the reward gap.

        No prompt appears with both labels, so even the final diagnostic does
        not depend on paired preference data.
        """
        half = max(1, len(self.eval_pairs) // 2)
        desirable = [KTOExample(p.prompt, p.desirable, True) for p in self.eval_pairs[:half]]
        undesirable = [KTOExample(p.prompt, p.undesirable, False) for p in self.eval_pairs[half:]]
        return desirable + undesirable

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> FlywheelSummary:
        cfg = self.flywheel_config
        kto_cfg = self.kto_config
        original_sft = load_causal_lm(self.sft_model_path, device=self.device, dtype=kto_cfg.dtype)
        freeze_model(original_sft)

        LOGGER.info("Loading SFT policy for round-0 evaluation: %s", self.sft_model_path)
        current_policy = load_causal_lm(
            self.sft_model_path, device=self.device, dtype=kto_cfg.dtype
        )
        current_policy.eval()
        sft_eval = implicit_preference_accuracy(
            current_policy,
            self.tokenizer,
            self.eval_pairs,
            device=self.device,
            max_length=kto_cfg.max_length,
        )
        LOGGER.info(
            "Round 0 (SFT) held-out implicit preference accuracy: %.4f",
            sft_eval["accuracy"],
        )
        trajectory: list[dict[str, float | int]] = [
            {
                "round": 0,
                "accuracy": sft_eval["accuracy"],
                "accuracy_gain": 0.0,
                "mean_logp_gap": sft_eval["mean_logp_gap_desirable_minus_undesirable"],
            }
        ]
        del current_policy
        gc.collect()

        current_model_path = self.sft_model_path
        best_model_path = self.sft_model_path
        best_accuracy = sft_eval["accuracy"]
        best_round = 0
        lr_scale = 1.0
        replay_buffer: list[KTOExample] = []
        seen_data: list[KTOExample] = []
        round_results: list[RoundResult] = []
        anchor_cursor = 0
        stopped_reason = "max_rounds_reached"
        previous_accuracy = sft_eval["accuracy"]
        feedback_cursor = 0

        for round_index in range(1, cfg.rounds + 1):
            round_dir = self.work_dir / f"round_{round_index:02d}"
            round_dir.mkdir(parents=True, exist_ok=True)

            if round_index == 1:
                train_data = list(self.seed_data)
                generated_count = 0
                replay_count = 0
                anchor_count = 0
                # Keep replay seeded from the historical log for round 2.
                replay_buffer = list(self.seed_data)
            else:
                n_prompts = cfg.feedback_samples
                prompts = self.feedback_prompts[feedback_cursor : feedback_cursor + n_prompts]
                feedback_cursor += n_prompts
                current_policy = load_causal_lm(
                    current_model_path, device=self.device, dtype=kto_cfg.dtype
                )
                LOGGER.info(
                    "Round %d: generating %d responses with the current policy",
                    round_index,
                    len(prompts),
                )
                generated = generate_and_label(
                    current_policy,
                    self.tokenizer,
                    prompts,
                    device=self.device,
                    max_new_tokens=cfg.max_new_tokens,
                    temperature=cfg.generation_temperature,
                    top_p=cfg.generation_top_p,
                    do_sample=cfg.generation_do_sample,
                    batch_size=cfg.generation_batch_size,
                    label_fn=self.label_fn,
                )
                del current_policy
                gc.collect()
                n_gen_d = sum(1 for e in generated if e.label)
                LOGGER.info(
                    "Round %d generated labels: %d desirable / %d undesirable",
                    round_index,
                    n_gen_d,
                    len(generated) - n_gen_d,
                )
                train_data, anchor_cursor, replay_count, anchor_count = self._assemble_round_data(
                    generated,
                    replay_buffer,
                    anchor_cursor=anchor_cursor,
                    round_index=round_index,
                )
                generated_count = len(generated)

            stats = dataset_stats(train_data)
            weights = kto_cfg.resolved_weights(stats.n_desirable, stats.n_undesirable)
            save_jsonl(train_data, round_dir / "train.jsonl")

            LOGGER.info(
                "Round %d KTO data | n_D=%d n_U=%d ratio=%.3f | lambda_D=%.4f "
                "lambda_U=%.4f mass_ratio=%.3f | carried lr scale=%.3f",
                round_index,
                stats.n_desirable,
                stats.n_undesirable,
                stats.class_ratio,
                weights.lambda_d,
                weights.lambda_u,
                weights.mass_ratio,
                lr_scale,
            )

            round_cfg = replace(kto_cfg, output_dir=str(round_dir))
            trainer, tokenizer = build_trainer(
                current_model_path,
                round_cfg,
                tokenizer_path=self.tokenizer_path,
                weights=weights,
                output_dir=round_dir,
                initial_lr_scale=lr_scale,
            )
            history = trainer.train(train_data, weights=weights)
            final_train_metrics = history[-1] if history else {}
            round_lr_scale = trainer.lr_scale
            candidate_path = str(round_dir / "model")
            save_policy(trainer.policy, tokenizer, candidate_path)
            if cfg.keep_round_checkpoints:
                save_jsonl(train_data, round_dir / "train.jsonl")

            current_policy = trainer.policy
            current_policy.eval()
            eval_result = implicit_preference_accuracy(
                current_policy,
                tokenizer,
                self.eval_pairs,
                device=self.device,
                max_length=round_cfg.max_length,
            )
            accuracy = eval_result["accuracy"]
            gain = accuracy - previous_accuracy
            # A lower held-out score means this round's update was harmful.
            # Roll back to the best checkpoint rather than shipping a
            # regression.  Exact ties are accepted (then the gain threshold
            # normally stops the loop).
            accepted = accuracy + cfg.rollback_tolerance + 1e-12 >= previous_accuracy
            LOGGER.info(
                "Round %d held-out accuracy: %.4f (gain %+.4f, %d/%d pairs)%s",
                round_index,
                accuracy,
                gain,
                round(accuracy * len(self.eval_pairs)),
                len(self.eval_pairs),
                "" if accepted else " -- REJECTED, rolling back",
            )

            result = RoundResult(
                round_index=round_index,
                accuracy=accuracy,
                accuracy_gain=gain,
                n_desirable=stats.n_desirable,
                n_undesirable=stats.n_undesirable,
                class_ratio=stats.class_ratio,
                lambda_d=weights.lambda_d,
                lambda_u=weights.lambda_u,
                weighted_mass_ratio=weights.mass_ratio,
                n_generated=generated_count,
                n_replay=replay_count,
                n_anchors=anchor_count,
                model_path=candidate_path,
                train_steps=len(history),
                final_step_reward_gap=(
                    float(final_train_metrics.get("reward_gap_desirable_minus_undesirable"))
                    if final_train_metrics
                    else None
                ),
                accepted=accepted,
            )
            round_results.append(result)
            trajectory.append(
                {
                    "round": round_index,
                    "accuracy": accuracy,
                    "accuracy_gain": gain,
                    "accepted": accepted,
                    "mean_logp_gap": eval_result["mean_logp_gap_desirable_minus_undesirable"],
                }
            )

            del trainer
            gc.collect()

            if not accepted:
                stopped_reason = (
                    f"round {round_index} regressed from {previous_accuracy:.4f} to "
                    f"{accuracy:.4f}; rolled back to round {best_round} "
                    f"({best_accuracy:.4f})"
                )
                LOGGER.warning("Stopping flywheel: %s", stopped_reason)
                break

            current_model_path = candidate_path
            lr_scale = round_lr_scale
            if accuracy > best_accuracy + 1e-12:
                best_accuracy = accuracy
                best_model_path = candidate_path
                best_round = round_index
            previous_accuracy = accuracy

            seen_data.extend(train_data)
            seen_data = _enforce_one_label_per_prompt(seen_data)
            replay_target = max(1, int(cfg.feedback_samples * cfg.replay_fraction))
            rng = random.Random(cfg.seed + 104729 * round_index)
            candidates = list(seen_data)
            rng.shuffle(candidates)
            replay_buffer = candidates[:replay_target]
            if not replay_buffer:
                replay_buffer = list(train_data[:replay_target])

            if round_index >= cfg.min_rounds and gain < cfg.accuracy_gain_threshold:
                stopped_reason = (
                    f"marginal accuracy gain {gain:+.4f} < threshold "
                    f"{cfg.accuracy_gain_threshold:.4f}"
                )
                LOGGER.info("Stopping flywheel: %s", stopped_reason)
                break

        # ------------------------------------------------------------------
        # Final diagnostics use the best accepted checkpoint, not a regression.
        # ------------------------------------------------------------------
        if best_model_path != current_model_path:
            LOGGER.info(
                "Using best checkpoint %s (round %d, accuracy %.4f) for final diagnostics",
                best_model_path,
                best_round,
                best_accuracy,
            )
        final_policy = load_causal_lm(best_model_path, device=self.device, dtype=kto_cfg.dtype)
        final_policy.eval()
        final_eval = implicit_preference_accuracy(
            final_policy,
            self.tokenizer,
            self.eval_pairs,
            device=self.device,
            max_length=kto_cfg.max_length,
        )
        heldout = self._heldout_unpaired_examples()
        reward = mean_implicit_reward_by_class(
            final_policy,
            original_sft,
            self.tokenizer,
            heldout,
            device=self.device,
            max_length=kto_cfg.max_length,
        )
        kl = kl_to_original_sft(
            final_policy,
            original_sft,
            self.tokenizer,
            self.eval_pairs,
            device=self.device,
            max_length=kto_cfg.max_length,
        )

        accepted_results = [r for r in round_results if r.accepted]
        last_weights = (
            (accepted_results[-1].lambda_d, accepted_results[-1].lambda_u)
            if accepted_results
            else (None, None)
        )
        summary = FlywheelSummary(
            sft_model_path=self.sft_model_path,
            final_model_path=best_model_path,
            rounds_completed=len(round_results),
            accepted_rounds=len(accepted_results),
            best_round=best_round,
            stopped_reason=stopped_reason,
            accuracy_trajectory=trajectory,
            per_round=[r.to_dict() for r in round_results],
            final_mean_reward_gap=reward["reward_gap_desirable_minus_undesirable"],
            final_mean_reward_desirable=reward["mean_reward_desirable"],
            final_mean_reward_undesirable=reward["mean_reward_undesirable"],
            kl_final_vs_original_sft=kl,
            final_accuracy=final_eval["accuracy"],
            sft_accuracy=sft_eval["accuracy"],
            total_accuracy_gain=final_eval["accuracy"] - sft_eval["accuracy"],
            lambda_d=last_weights[0],
            lambda_u=last_weights[1],
            beta=kto_cfg.beta,
            class_balance_justification=CLASS_BALANCE_JUSTIFICATION,
            config={
                "kto": kto_cfg.to_dict(),
                "flywheel": cfg.to_dict(),
            },
        )
        summary_path = self.work_dir / "flywheel_summary.json"
        summary_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
        self._print_summary(summary, reward, kl)
        LOGGER.info("Wrote flywheel summary to %s", summary_path)
        return summary

    def _print_summary(self, summary: FlywheelSummary, reward: dict, kl: dict) -> None:
        print()
        print("=" * 78)
        print("KTO ALIGNMENT FLYWHEEL — FINAL SUMMARY")
        print("=" * 78)
        print(f"SFT model              : {summary.sft_model_path}")
        print(f"Final model            : {summary.final_model_path}")
        print(
            f"Rounds                : {summary.rounds_completed} attempted, "
            f"{summary.accepted_rounds} accepted; best round {summary.best_round}"
        )
        print(f"Stopped because        : {summary.stopped_reason}")
        print("-" * 78)
        print("Held-out implicit preference accuracy (desirable > undesirable):")
        for row in summary.accuracy_trajectory:
            marker = "" if row.get("accepted", True) else "  [REJECTED]"
            print(
                f"  round {row['round']}: {row['accuracy']:.4f} "
                f"(gain {row['accuracy_gain']:+.4f}){marker}"
            )
        print("-" * 78)
        print(
            f"Final mean reward gap  : {summary.final_mean_reward_gap:+.6f} "
            "(mean r_desirable - mean r_undesirable)"
        )
        print(f"  r_desirable          : {summary.final_mean_reward_desirable:+.6f}")
        print(f"  r_undesirable        : {summary.final_mean_reward_undesirable:+.6f}")
        print(
            "KL(final || original SFT): "
            f"{kl['kl_nats_per_token']:.6f} nats/token "
            f"({kl['kl_nats_total']:.4f} nats over {kl['kl_tokens']} tokens)"
        )
        print("-" * 78)
        print(
            f"Final lambda_D={summary.lambda_d}, lambda_U={summary.lambda_u}, beta={summary.beta}"
        )
        print(f"Class-balance rationale: {summary.class_balance_justification}")
        print("=" * 78)
        if summary.final_mean_reward_gap is not None and summary.final_mean_reward_gap <= 0:
            print("WARNING: final reward gap is not positive; alignment failed.")
        print()
