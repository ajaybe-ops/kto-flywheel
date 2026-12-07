"""Held-out evaluation: implicit preference accuracy, reward gap, and KL."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .data import KTOExample
from .modeling import encode_batch, sequence_logprobs, token_level_kl
from .synthetic import EvalPair


@torch.no_grad()
def implicit_preference_accuracy(
    model: torch.nn.Module,
    tokenizer,
    pairs: Sequence[EvalPair],
    *,
    device: str | torch.device = "cpu",
    max_length: int = 512,
    batch_size: int = 16,
) -> dict[str, float]:
    """Fraction of held-out prompts where log pi(good|x) > log pi(bad|x).

    Pairing here is only a *measurement* device: each side was labelled
    independently, and no pair is ever passed to the KTO loss.
    """
    if not pairs:
        raise ValueError("No evaluation pairs.")

    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    gaps: list[float] = []
    good_all: list[float] = []
    bad_all: list[float] = []

    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        prompts = [p.prompt for p in chunk for _ in (0, 1)]
        completions = [c for p in chunk for c in (p.desirable, p.undesirable)]
        batch = encode_batch(
            tokenizer,
            prompts,
            completions,
            max_length=max_length,
            device=device,
        )
        logp, _ = sequence_logprobs(model, batch)
        logp = logp.detach().cpu()
        for k in range(len(chunk)):
            good = float(logp[2 * k].item())
            bad = float(logp[2 * k + 1].item())
            correct += int(good > bad)
            total += 1
            gaps.append(good - bad)
            good_all.append(good)
            bad_all.append(bad)

    if was_training:
        model.train()
    return {
        "accuracy": correct / total,
        "n_pairs": total,
        "mean_logp_desirable": sum(good_all) / total,
        "mean_logp_undesirable": sum(bad_all) / total,
        "mean_logp_gap_desirable_minus_undesirable": sum(gaps) / total,
        "fraction_desirable_preferred": correct / total,
    }


@torch.no_grad()
def mean_implicit_reward_by_class(
    policy: torch.nn.Module,
    reference: torch.nn.Module,
    tokenizer,
    examples: Sequence[KTOExample],
    *,
    device: str | torch.device = "cpu",
    max_length: int = 512,
    batch_size: int = 16,
) -> dict[str, float]:
    """Mean r(x,y) = log pi_policy - log pi_ref, split by binary label."""
    if not examples:
        raise ValueError("No examples.")
    if not any(e.label for e in examples) or all(e.label for e in examples):
        raise ValueError("Need both classes to compute a reward gap.")

    was_training = policy.training
    policy.eval()
    reference.eval()
    rewards: list[float] = []
    labels: list[bool] = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        batch = encode_batch(
            tokenizer,
            [e.prompt for e in chunk],
            [e.completion for e in chunk],
            max_length=max_length,
            device=device,
        )
        p_logp, _ = sequence_logprobs(policy, batch)
        r_logp, _ = sequence_logprobs(reference, batch)
        rewards.extend((p_logp - r_logp).detach().cpu().tolist())
        labels.extend(e.label for e in chunk)
    if was_training:
        policy.train()

    d = [r for r, label in zip(rewards, labels, strict=True) if label]
    u = [r for r, label in zip(rewards, labels, strict=True) if not label]
    return {
        "mean_reward_desirable": sum(d) / len(d),
        "mean_reward_undesirable": sum(u) / len(u),
        "reward_gap_desirable_minus_undesirable": sum(d) / len(d) - sum(u) / len(u),
        "n_desirable": len(d),
        "n_undesirable": len(u),
    }


@torch.no_grad()
def kl_to_original_sft(
    policy: torch.nn.Module,
    original_sft: torch.nn.Module,
    tokenizer,
    pairs: Sequence[EvalPair],
    *,
    device: str | torch.device = "cpu",
    max_length: int = 512,
    batch_size: int = 8,
) -> dict[str, float]:
    """Token-level KL(final policy || original SFT) on held-out completions."""
    if not pairs:
        raise ValueError("No evaluation pairs.")
    was_training = policy.training
    policy.eval()
    original_sft.eval()
    total_kl = 0.0
    total_tokens = 0
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        batch = encode_batch(
            tokenizer,
            [p.prompt for p in chunk],
            [p.desirable for p in chunk],
            max_length=max_length,
            device=device,
        )
        kl_sum, n = token_level_kl(policy, original_sft, batch)
        total_kl += kl_sum
        total_tokens += n
    if was_training:
        policy.train()
    return {
        "kl_nats_total": total_kl,
        "kl_tokens": total_tokens,
        "kl_nats_per_token": total_kl / max(1, total_tokens),
    }
