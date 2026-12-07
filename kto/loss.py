"""The KTO loss, implemented directly from the specification.

For a batch of size B >= 2:

    r_theta(x, y) = log pi_theta(y | x) - log pi_ref(y | x)

    z0 = max(0, mean_i [ log pi_theta(y_{i+1} | x_i)
                         - log pi_ref(y_{i+1} | x_i) ])

    v = lambda_D * sigmoid(beta * (r - z0))          if label is desirable
        lambda_U * sigmoid(beta * (z0 - r))          if label is undesirable

    L_KTO = mean( lambda_y - v )

Only the policy receives gradients.  The reference log-probs, the mismatched
policy log-probs used to estimate z0, and z0 itself are detached.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .config import ClassWeights, KTOConfig
from .data import KTOExample
from .modeling import (
    concat_batches,
    encode_batch,
    sequence_logprobs_from_logits,
)


@dataclass
class KTOLossOutput:
    loss: torch.Tensor
    z0: torch.Tensor
    rewards: torch.Tensor
    mismatch_rewards: torch.Tensor
    labels: torch.Tensor
    desirable_reward: float
    undesirable_reward: float

    def metrics(self) -> dict[str, float]:
        return {
            "loss": float(self.loss.detach().item()),
            "z0": float(self.z0.detach().item()),
            "mean_reward_desirable": self.desirable_reward,
            "mean_reward_undesirable": self.undesirable_reward,
            "reward_gap_desirable_minus_undesirable": (
                self.desirable_reward - self.undesirable_reward
            ),
            "mean_implicit_reward": float(self.rewards.detach().mean().item()),
            "mean_mismatch_reward": float(self.mismatch_rewards.detach().mean().item()),
        }


def kto_loss_from_logprobs(
    policy_logp: torch.Tensor,
    reference_logp: torch.Tensor,
    policy_mismatch_logp: torch.Tensor,
    reference_mismatch_logp: torch.Tensor,
    labels: torch.Tensor | Sequence[bool],
    *,
    beta: float,
    lambda_d: float,
    lambda_u: float,
) -> KTOLossOutput:
    """Pure KTO loss on precomputed sequence log-probabilities.

    Keeping this function free of model/tokenizer details makes the algebra
    auditable and unit-testable.  ``policy_logp`` must be differentiable;
    everything reference- or mismatch-related is explicitly detached below.
    """
    if not isinstance(labels, torch.Tensor):
        labels = torch.tensor(labels, dtype=torch.bool)
    labels = labels.to(device=policy_logp.device, dtype=torch.bool)

    b = policy_logp.shape[0]
    if b < 2:
        raise ValueError(
            "KTO requires batch size >= 2 so that the mismatched-completion KL "
            f"baseline is defined; got {b}."
        )
    if labels.shape[0] != b:
        raise ValueError("labels and log-probabilities must have the same length.")
    if any(
        t.shape[0] != b for t in (reference_logp, policy_mismatch_logp, reference_mismatch_logp)
    ):
        raise ValueError("All log-probability tensors must have the same batch size.")
    if labels.all() or (~labels).all():
        raise ValueError(
            "This batch contains only one class. KTO's batch-level contrast is "
            "degenerate; use a sampler that guarantees both classes per batch."
        )
    if beta <= 0:
        raise ValueError("beta must be positive")

    # r_theta(x, y): differentiable w.r.t. the policy only.
    rewards = policy_logp - reference_logp.detach()

    # z0: estimated from completions that belong to *different* prompts.
    # Detach both the policy and reference sides.
    mismatch_rewards = policy_mismatch_logp.detach() - reference_mismatch_logp.detach()
    z0 = torch.clamp(mismatch_rewards.mean(), min=0.0).detach()

    v_desirable = lambda_d * torch.sigmoid(beta * (rewards - z0))
    v_undesirable = lambda_u * torch.sigmoid(beta * (z0 - rewards))
    values = torch.where(labels, v_desirable, v_undesirable)

    targets = torch.where(
        labels,
        torch.full_like(rewards, float(lambda_d)),
        torch.full_like(rewards, float(lambda_u)),
    ).detach()

    # Label selects the target constant and the value branch.  This is NOT
    # CrossEntropyLoss and there is no paired comparison anywhere in it.
    loss = (targets - values).mean()

    with torch.no_grad():
        d_mask = labels
        u_mask = ~labels
        d_reward = float(rewards[d_mask].mean().item())
        u_reward = float(rewards[u_mask].mean().item())

    return KTOLossOutput(
        loss=loss,
        z0=z0,
        rewards=rewards,
        mismatch_rewards=mismatch_rewards,
        labels=labels,
        desirable_reward=d_reward,
        undesirable_reward=u_reward,
    )


def build_mismatch_indices(prompts: Sequence[str]) -> list[int]:
    """For each i, choose j != i with a *different* prompt.

    A cyclic roll is the common implementation, but it silently produces a
    paired comparison when the batch contains duplicate prompts.  We skip over
    duplicates until a genuinely different prompt is found.
    """
    n = len(prompts)
    if n < 2:
        raise ValueError("KTO needs at least two examples to build mismatched pairs.")
    if len(set(prompts)) < 2:
        raise ValueError(
            "KTO needs at least two distinct prompts in the batch; otherwise the "
            "mismatched completion comes from the same prompt and the loss becomes "
            "a paired preference objective in disguise."
        )
    indices: list[int] = []
    for i in range(n):
        j = (i + 1) % n
        for _ in range(n):
            if j != i and prompts[j] != prompts[i]:
                break
            j = (j + 1) % n
        else:
            raise ValueError(f"Could not find a mismatched prompt for batch row {i}.")
        indices.append(j)
    return indices


def compute_kto_loss(
    policy: torch.nn.Module,
    reference: torch.nn.Module,
    tokenizer,
    examples: Sequence[KTOExample],
    *,
    weights: ClassWeights,
    config: KTOConfig,
    device: str | torch.device = "cpu",
) -> tuple[KTOLossOutput, dict[str, object]]:
    """Model-level KTO forward with the mandated mismatched-pair KL estimate."""

    if len(examples) < 2:
        raise ValueError("KTO batch size must be >= 2.")
    prompts = [ex.prompt for ex in examples]
    completions = [ex.completion for ex in examples]
    labels = [ex.label for ex in examples]
    if not any(labels) or all(labels):
        raise ValueError("Every KTO batch must contain both desirable and undesirable examples.")

    mismatch_indices = build_mismatch_indices(prompts)
    mismatch_prompts = [prompts[i] for i in range(len(examples))]
    mismatch_completions = [completions[j] for j in mismatch_indices]

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    matched = encode_batch(
        tokenizer,
        prompts,
        completions,
        max_length=config.max_length,
        device=device,
    )
    mismatched = encode_batch(
        tokenizer,
        mismatch_prompts,
        mismatch_completions,
        max_length=config.max_length,
        device=device,
    )
    combined = concat_batches(matched, mismatched, pad_id=pad_id)

    # The policy sees matched and mismatched sequences in one forward pass.
    # Gradients from the mismatched half are cut immediately after scoring.
    outputs = policy(
        input_ids=combined.input_ids,
        attention_mask=combined.attention_mask,
        use_cache=False,
    )
    all_policy_logp, _ = sequence_logprobs_from_logits(
        outputs.logits,
        combined.input_ids,
        combined.completion_mask,
        combined.attention_mask,
    )
    b = len(examples)
    policy_logp = all_policy_logp[:b]
    policy_mismatch_logp = all_policy_logp[b:].detach()

    with torch.no_grad():
        if any(p.requires_grad for p in reference.parameters()):
            raise RuntimeError("Reference model has trainable parameters.")
        reference.eval()
        ref_outputs = reference(
            input_ids=combined.input_ids,
            attention_mask=combined.attention_mask,
            use_cache=False,
        )
        all_ref_logp, _ = sequence_logprobs_from_logits(
            ref_outputs.logits,
            combined.input_ids,
            combined.completion_mask,
            combined.attention_mask,
        )
        reference_logp = all_ref_logp[:b].detach()
        reference_mismatch_logp = all_ref_logp[b:].detach()

    out = kto_loss_from_logprobs(
        policy_logp,
        reference_logp,
        policy_mismatch_logp,
        reference_mismatch_logp,
        labels,
        beta=config.beta,
        lambda_d=weights.lambda_d,
        lambda_u=weights.lambda_u,
    )
    meta: dict[str, object] = {
        "mismatch_indices": mismatch_indices,
        "mismatch_prompt_pairs": [
            (
                prompts[i],
                prompts[mismatch_indices[i]],
                completions[i],
                completions[mismatch_indices[i]],
            )
            for i in range(b)
        ],
        "policy_logp": policy_logp.detach(),
        "reference_logp": reference_logp.detach(),
        "policy_mismatch_logp": policy_mismatch_logp,
        "reference_mismatch_logp": reference_mismatch_logp,
    }
    return out, meta
