"""Model loading, tokenisation, sequence log-probabilities, and KL probes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers

# Importing these here keeps the rest of the package independent of the
# trainer implementation (we never import trl.KTOTrainer).
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def resolve_dtype(name: str) -> torch.dtype:
    if name not in _DTYPES:
        raise ValueError(f"Unsupported dtype {name!r}; choose from {sorted(_DTYPES)}")
    return _DTYPES[name]


def load_tokenizer(name_or_path: str) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})
    return tokenizer


def load_causal_lm(
    name_or_path: str,
    *,
    device: str | torch.device = "cpu",
    dtype: str | torch.dtype = "float32",
) -> AutoModelForCausalLM:
    torch_dtype = resolve_dtype(dtype) if isinstance(dtype, str) else dtype
    major = int(transformers.__version__.split(".")[0])
    dtype_kwarg = "dtype" if major >= 5 else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(
        name_or_path,
        **{dtype_kwarg: torch_dtype},
    )
    model.to(device)
    model.config.use_cache = False
    return model


def freeze_model(model: torch.nn.Module) -> None:
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def assert_frozen(model: torch.nn.Module, name: str = "reference") -> None:
    bad = [n for n, p in model.named_parameters() if p.requires_grad]
    if bad:
        raise RuntimeError(f"{name} is not frozen; trainable parameters: {bad[:5]}")
    if model.training:
        raise RuntimeError(f"{name} must be in eval() mode")


def attach_lora(model: torch.nn.Module, *, r: int, alpha: int, dropout: float):
    """Attach LoRA adapters to the trainable policy.

    The reference must be loaded *before* this call: it stays the unadapted
    base model, which is exactly the initial SFT policy when LoRA's B matrix is
    zero-initialised.
    """
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=None,  # let PEFT choose for the architecture
    )
    return get_peft_model(model, config)


@dataclass
class TokenizedBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    completion_mask: torch.Tensor

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    def to(self, device: str | torch.device) -> TokenizedBatch:
        return TokenizedBatch(
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            completion_mask=self.completion_mask.to(device),
        )


def _special_id(tokenizer: PreTrainedTokenizerBase, kind: str) -> int | None:
    return getattr(tokenizer, f"{kind}_token_id", None)


def tokenize_pair(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    completion: str,
    *,
    max_length: int = 512,
) -> tuple[list[int], list[int]]:
    """Tokenise prompt+completion and mark only completion targets.

    The completion token sum is the quantity KTO needs; prompt tokens provide
    context but are never part of the log-probability sum.
    """

    if not completion.strip():
        raise ValueError("completion is empty after stripping")
    separator = "" if prompt.endswith((" ", "\n", "\t")) else " "
    text = prompt + separator + completion
    completion_start = len(prompt) + len(separator)

    enc = tokenizer(
        text,
        add_special_tokens=False,
        return_attention_mask=False,
        return_offsets_mapping=True,
    )
    ids = list(enc["input_ids"])
    offsets = list(enc["offset_mapping"])
    if len(ids) != len(offsets):
        raise RuntimeError("Tokenizer returned inconsistent offsets.")

    completion_mask = [
        1 if (end > completion_start and start < len(text)) else 0 for start, end in offsets
    ]

    # A tokenizer that normalises whitespace may leave no overlap marker; fall
    # back to tokenizing the completion separately.
    if not any(completion_mask):
        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
        ids = list(p_ids) + list(c_ids)
        completion_mask = [0] * len(p_ids) + [1] * len(c_ids)

    p_ids = [tok for tok, m in zip(ids, completion_mask, strict=True) if m == 0]
    c_ids = [tok for tok, m in zip(ids, completion_mask, strict=True) if m == 1]
    if not c_ids:
        raise ValueError(
            "Completion produced zero tokens; KTO needs at least one completion "
            "token to compute a log-probability."
        )

    eos_id = _special_id(tokenizer, "eos")
    if eos_id is not None:
        c_ids = [*c_ids, eos_id]

    # Keep the completion intact; if the sequence is too long, drop prompt
    # tokens from the left first.  If the completion alone is too long, keep
    # its prefix and the EOS.
    if len(c_ids) > max_length:
        c_ids = c_ids[: max_length - 1] + ([eos_id] if eos_id is not None else [])
        p_ids = []
    prompt_budget = max_length - len(c_ids)
    p_ids = [] if prompt_budget < 1 else p_ids[-prompt_budget:]

    if not p_ids:
        # Causal LMs need at least one context token to predict the first
        # completion token.  Prefer BOS, then EOS/pad.
        context = _special_id(tokenizer, "bos")
        if context is None:
            context = eos_id
        if context is None:
            context = _special_id(tokenizer, "pad")
        if context is None:
            raise ValueError("Tokenizer has no BOS/EOS/PAD token for empty prompt.")
        p_ids = [context]

    ids = p_ids + c_ids
    completion_mask = [0] * len(p_ids) + [1] * len(c_ids)
    if len(ids) > max_length:
        raise RuntimeError(
            f"Internal tokenisation error: length {len(ids)} > max_length={max_length}"
        )
    return ids, completion_mask


def encode_batch(
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[str],
    completions: Sequence[str],
    *,
    max_length: int = 512,
    device: str | torch.device = "cpu",
) -> TokenizedBatch:
    if len(prompts) != len(completions):
        raise ValueError("prompts and completions must have the same length")
    if not prompts:
        raise ValueError("Cannot encode an empty batch")
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer has neither pad nor eos token.")

    rows: list[tuple[list[int], list[int]]] = [
        tokenize_pair(tokenizer, p, c, max_length=max_length)
        for p, c in zip(prompts, completions, strict=True)
    ]
    width = max(len(ids) for ids, _ in rows)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
    completion_mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, (ids, cmask) in enumerate(rows):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, : len(ids)] = 1
        completion_mask[i, : len(ids)] = torch.tensor(cmask, dtype=torch.long)

    batch = TokenizedBatch(input_ids, attention_mask, completion_mask)
    return batch.to(device)


def concat_batches(a: TokenizedBatch, b: TokenizedBatch, pad_id: int) -> TokenizedBatch:
    width = max(a.input_ids.shape[1], b.input_ids.shape[1])

    def pad(t: torch.Tensor) -> torch.Tensor:
        if t.shape[1] == width:
            return t
        return F.pad(t, (0, width - t.shape[1]), value=pad_id)

    return TokenizedBatch(
        input_ids=torch.cat([pad(a.input_ids), pad(b.input_ids)], dim=0),
        attention_mask=torch.cat([pad(a.attention_mask), pad(b.attention_mask)], dim=0),
        completion_mask=torch.cat([pad(a.completion_mask), pad(b.completion_mask)], dim=0),
    )


def sequence_logprobs_from_logits(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum next-token log-probs over completion tokens for each sequence."""
    if logits.shape[1] < 2:
        raise ValueError("Sequence is too short to score any token.")
    logits = logits[:, :-1, :].float()
    targets = input_ids[:, 1:].clone()
    active = completion_mask[:, 1:].bool() & attention_mask[:, 1:].bool()
    log_probs = F.log_softmax(logits, dim=-1)
    safe_targets = targets.masked_fill(~active, 0)
    token_logp = log_probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    token_logp = token_logp * active.float()
    sums = token_logp.sum(dim=-1)
    counts = active.sum(dim=-1)
    if torch.any(counts == 0):
        raise ValueError("At least one sequence has zero completion tokens.")
    return sums, counts


@torch.no_grad()
def sequence_logprobs(
    model: torch.nn.Module,
    batch: TokenizedBatch,
) -> tuple[torch.Tensor, torch.Tensor]:
    was_training = model.training
    model.eval()
    outputs = model(
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        use_cache=False,
    )
    if was_training:
        model.train()
    return sequence_logprobs_from_logits(
        outputs.logits, batch.input_ids, batch.completion_mask, batch.attention_mask
    )


@torch.no_grad()
def token_level_kl(
    policy: torch.nn.Module,
    reference: torch.nn.Module,
    batch: TokenizedBatch,
) -> tuple[float, int]:
    """Mean per-token KL(policy || reference) on completion tokens.

    This is a token-level divergence in nats, not a full sequence KL.  It is
    stable, cheap enough to run on CPU, and has the same units regardless of
    completion length.
    """
    policy_was_training = policy.training
    ref_was_training = reference.training
    policy.eval()
    reference.eval()
    p_logits = (
        policy(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            use_cache=False,
        )
        .logits[:, :-1, :]
        .float()
    )
    q_logits = (
        reference(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            use_cache=False,
        )
        .logits[:, :-1, :]
        .float()
    )
    active = batch.completion_mask[:, 1:].bool() & batch.attention_mask[:, 1:].bool()
    p_logits = p_logits[active]
    q_logits = q_logits[active]
    log_p = F.log_softmax(p_logits, dim=-1)
    log_q = F.log_softmax(q_logits, dim=-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
    if policy_was_training:
        policy.train()
    if ref_was_training:
        reference.train()
    return float(kl.sum().item()), int(kl.numel())


def save_policy(
    policy: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    output_dir: str | Path,
    *,
    merge_lora: bool = True,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_to_save = policy
    if merge_lora and hasattr(policy, "merge_and_unload"):
        model_to_save = policy.merge_and_unload()
    model_to_save.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir
