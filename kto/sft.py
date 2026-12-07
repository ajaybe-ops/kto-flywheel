"""Build a tiny SFT model + tokenizer for the offline demo.

This is *not* part of the KTO loss.  It exists so the repository can run a
complete alignment experiment on CPU without downloading a pretrained model.
The same KTO code works with any Hugging Face causal LM checkpoint.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Sequence
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
)

from .evaluate import implicit_preference_accuracy
from .modeling import load_tokenizer, resolve_device
from .synthetic import (
    DIGITS,
    EvalPair,
    make_code_splits,
    make_eval_pairs,
    make_sft_examples,
)


def build_wordlevel_tokenizer(output_dir: str | Path) -> PreTrainedTokenizerFast:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    words = ["<pad>", "<unk>", "<bos>", "<eos>", "code", "repeat", ":", *DIGITS]
    vocab = {word: i for i, word in enumerate(words)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.decoder = decoders.WordPiece()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        model_max_length=32,
    )
    tokenizer.padding_side = "right"
    tokenizer.save_pretrained(output_dir)
    return tokenizer


def _encode_sft_row(
    tokenizer,
    prompt: str,
    completion: str,
    *,
    max_length: int,
) -> tuple[list[int], list[int]]:
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    c_ids = [*list(c_ids), tokenizer.eos_token_id]
    budget = max_length - len(c_ids)
    if budget < 1:
        c_ids = [*c_ids[: max_length - 1], tokenizer.eos_token_id]
        p_ids = []
    else:
        p_ids = list(p_ids)[-budget:]
    if not p_ids:
        p_ids = [tokenizer.bos_token_id]
    ids = list(p_ids) + list(c_ids)
    labels = [-100] * len(p_ids) + list(c_ids)
    return ids, labels


def _make_sft_batch(
    tokenizer,
    rows: Sequence[dict[str, str]],
    *,
    max_length: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    encoded = [
        _encode_sft_row(tokenizer, r["prompt"], r["completion"], max_length=max_length)
        for r in rows
    ]
    width = max(len(ids) for ids, _ in encoded)
    input_ids = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long)
    attention = torch.zeros((len(rows), width), dtype=torch.long)
    labels = torch.full((len(rows), width), -100, dtype=torch.long)
    for i, (ids, labs) in enumerate(encoded):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        attention[i, : len(ids)] = 1
        labels[i, : len(labs)] = torch.tensor(labs)
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention.to(device),
        "labels": labels.to(device),
    }


def train_tiny_sft(
    output_dir: str | Path,
    *,
    n_sft_codes: int = 3000,
    noise_rate: float = 0.30,
    systematic_bias: bool = True,
    epochs: int = 8,
    clean_epochs: int = 0,
    batch_size: int = 64,
    lr: float = 3e-3,
    max_length: int = 24,
    n_embd: int = 64,
    n_layer: int = 4,
    n_head: int = 4,
    seed: int = 42,
    device: str | torch.device = "cpu",
    splits: dict[str, list[str]] | None = None,
    sft_codes: Sequence[str] | None = None,
    eval_pairs: Sequence[EvalPair] | None = None,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device) if isinstance(device, str) else torch.device(device)
    torch.manual_seed(seed)
    random.seed(seed)

    if splits is None:
        splits = make_code_splits(n_sft=n_sft_codes, seed=seed)
    if sft_codes is None:
        sft_codes = splits["sft"]
    if eval_pairs is None:
        eval_pairs = make_eval_pairs(splits["eval"], seed=seed)
    sft_rows = make_sft_examples(
        sft_codes,
        noise_rate=noise_rate,
        seed=seed,
        systematic_bias=systematic_bias,
    )
    clean_rows = (
        make_sft_examples(
            sft_codes,
            noise_rate=0.0,
            seed=seed,
            systematic_bias=False,
        )
        if clean_epochs > 0
        else []
    )
    tokenizer = build_wordlevel_tokenizer(output_dir)

    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=max_length,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    model = GPT2LMHeadModel(config).to(dev)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = random.Random(seed)
    steps_per_epoch = max(1, len(sft_rows) // batch_size)
    total_epochs = clean_epochs + epochs
    total_steps = steps_per_epoch * total_epochs
    warmup = max(1, int(0.1 * total_steps))
    global_step = 0
    started = time.time()

    print(
        f"SFT: {len(sft_rows)} noisy examples, noise_rate={noise_rate}, "
        f"{sum(p.numel() for p in model.parameters()):,} params, "
        f"{clean_epochs} clean + {epochs} biased epochs on {dev}"
    )

    def run_epoch(rows: Sequence[dict[str, str]], tag: str, index: int) -> None:
        nonlocal global_step
        order = rng.sample(range(len(rows)), len(rows))
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, len(order) - batch_size + 1, batch_size):
            batch_rows = [rows[i] for i in order[start : start + batch_size]]
            batch = _make_sft_batch(tokenizer, batch_rows, max_length=max_length, device=dev)
            out = model(**batch)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lr_now = lr * min(1.0, (global_step + 1) / warmup)
            for group in optimizer.param_groups:
                group["lr"] = lr_now
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            epoch_loss += float(loss.detach().item())
            n_batches += 1
            global_step += 1
        model.eval()
        eval_result = implicit_preference_accuracy(
            model,
            tokenizer,
            eval_pairs,
            device=dev,
            max_length=max_length,
            batch_size=64,
        )
        model.train()
        print(
            f"  {tag} epoch {index} | loss={epoch_loss / max(1, n_batches):.4f} "
            f"| held-out preference acc={eval_result['accuracy']:.4f} "
            f"| gap={eval_result['mean_logp_gap_desirable_minus_undesirable']:+.4f}"
        )

    # Stage 1: learn to copy the code cleanly.  Without this warmup the
    # systematic corruption so thoroughly dominates a 200k-parameter model that
    # it never learns the base task and the demo has no headroom to recover.
    for epoch in range(clean_epochs):
        run_epoch(clean_rows, "clean", epoch + 1)
    # Stage 2: inject the learnable SFT flaw the KTO flywheel must remove.
    for epoch in range(epochs):
        run_epoch(sft_rows, "biased", epoch + 1)

    model.eval()
    final_eval = implicit_preference_accuracy(
        model,
        tokenizer,
        eval_pairs,
        device=dev,
        max_length=max_length,
        batch_size=64,
    )
    model.config.use_cache = True
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    meta = {
        "kind": "synthetic_sft_demo",
        "task": "copy a four-digit code from the prompt",
        "n_sft_examples": len(sft_rows),
        "noise_rate": noise_rate,
        "systematic_bias": systematic_bias,
        "epochs": epochs,
        "clean_epochs": clean_epochs,
        "batch_size": batch_size,
        "lr": lr,
        "parameters": sum(p.numel() for p in model.parameters()),
        "final_heldout_preference_accuracy": final_eval["accuracy"],
        "final_heldout_mean_logp_gap": final_eval["mean_logp_gap_desirable_minus_undesirable"],
        "seed": seed,
        "elapsed_seconds": time.time() - started,
    }
    (output_dir / "sft_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"SFT saved to {output_dir} | final accuracy {final_eval['accuracy']:.4f}")
    return meta


def load_tiny_tokenizer(path: str | Path):
    return load_tokenizer(str(path))


def make_demo_eval_pairs(n_codes: int = 200, seed: int = 42) -> list[EvalPair]:
    splits = make_code_splits(n_eval=n_codes, seed=seed)
    return make_eval_pairs(splits["eval"], seed=seed)
