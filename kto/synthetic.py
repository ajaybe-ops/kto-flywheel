"""A tiny, fully offline synthetic task used by the CPU demo.

Task: copy a four-digit code from the prompt.  The "SFT" model is trained on a
noisy corpus in which a fraction of completions contain a single wrong digit.
The KTO flywheel then receives *unpaired* thumbs-up / thumbs-down signals: a
completion is desirable iff it reproduces the prompt's code exactly.

The task is deliberately simple so a ~200k-parameter transformer can learn it
on CPU, but it preserves the important structure: sequence-level completions,
a reference model, class imbalance, and a quality checker that can label fresh
model generations without any paired preference data.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .data import KTOExample

DIGITS = "0123456789"
_CODE_RE = re.compile(r"^\d$")


def prompt_for_code(code: str) -> str:
    if len(code) != 4 or not all(c in DIGITS for c in code):
        raise ValueError(f"code must be 4 digits, got {code!r}")
    return f"code : {' '.join(code)} repeat :"


def completion_for_code(code: str) -> str:
    return " ".join(code)


def parse_prompt_code(prompt: str) -> str | None:
    tokens = prompt.strip().split()
    # Format: code : d d d d repeat :
    try:
        start = tokens.index("code")
        if tokens[start + 1] != ":":
            return None
        digits = tokens[start + 2 : start + 6]
    except (ValueError, IndexError):
        return None
    if len(digits) == 4 and all(_CODE_RE.match(t) for t in digits):
        return "".join(digits)
    return None


def corrupt_code(code: str, rng: random.Random, mode: str = "mixed") -> str:
    """Flip exactly one digit so the completion is unambiguously undesirable."""
    if mode == "mixed":
        mode = "last" if rng.random() < 0.35 else "random"
    pos = 3 if mode == "last" else rng.randrange(4)
    original = code[pos]
    choices = [d for d in DIGITS if d != original]
    replacement = rng.choice(choices)
    return code[:pos] + replacement + code[pos + 1 :]


def is_biased_prompt(code: str) -> bool:
    """Half the prompts trigger a systematic (learnable) SFT flaw.

    The synthetic "SFT" corpus was produced by a process that, for codes
    beginning with 0-4, reliably increments the final digit.  A model trained
    on it learns that rule and therefore prefers the wrong completion on those
    prompts.  This gives KTO a real, measurable bias to remove.
    """
    return code[0] in "01234"


def biased_completion_for_code(code: str) -> str:
    last = (int(code[-1]) + 1) % 10
    return code[:-1] + str(last)


def is_desirable_completion(prompt: str, completion: str) -> bool:
    """Rule-based binary quality check: exactly the four-digit code copy.

    Strictness matters: a response that copies the first four digits and then
    rambles is still a bad response.  Allowing trailing tokens would teach KTO
    that extra generation after EOS is desirable, which corrupts the next
    round's sampling distribution.

    This is the demo's "simple quality filter" from Phase 5.  It is
    intentionally pluggable: swap it for a human thumbs-up/down stream or a
    stronger model's binary judgment and the flywheel is unchanged.
    """
    code = parse_prompt_code(prompt)
    if code is None:
        return False
    tokens = completion.strip().split()
    if len(tokens) != 4:
        return False
    if not all(_CODE_RE.match(t) for t in tokens):
        return False
    return "".join(tokens) == code


def make_code_splits(
    *,
    n_sft: int = 3000,
    n_seed_desirable: int = 400,
    n_seed_undesirable: int = 400,
    n_eval: int = 200,
    n_feedback: int = 1200,
    n_anchor: int = 400,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Disjoint prompt pools for SFT, seed KTO, eval, and flywheel feedback.

    Disjointness matters: it keeps the evaluation honest, and it prevents the
    flywheel from accidentally constructing a prompt that appears with both a
    desirable and an undesirable label in the same round (which would be a
    paired comparison in disguise).
    """

    sizes = {
        "eval": n_eval,
        "feedback": n_feedback,
        "anchor": n_anchor,
        "seed_desirable": n_seed_desirable,
        "seed_undesirable": n_seed_undesirable,
        "sft": n_sft,
    }
    total = sum(sizes.values())
    if total > 10_000:
        raise ValueError(f"Requested {total} codes but only 10,000 exist.")

    # Draw each pool from its own deterministic RNG so that changing, say, the
    # SFT corpus size does not move the held-out evaluation codes.  Pools are
    # kept disjoint by rejecting codes already claimed by an earlier pool.
    used: set[str] = set()
    splits: dict[str, list[str]] = {}
    for name, n in sizes.items():
        rng = random.Random(f"{seed}:{name}")
        pool: list[str] = []
        guard = 0
        while len(pool) < n:
            code = f"{rng.randrange(10_000):04d}"
            if code not in used:
                used.add(code)
                pool.append(code)
            guard += 1
            if guard > 1_000_000:
                raise RuntimeError(f"Could not allocate {n} disjoint codes for {name}.")
        splits[name] = pool
    return splits


@dataclass(frozen=True)
class EvalPair:
    prompt: str
    desirable: str
    undesirable: str

    def to_dict(self) -> dict[str, str]:
        return {
            "prompt": self.prompt,
            "desirable": self.desirable,
            "undesirable": self.undesirable,
        }


def make_eval_pairs(
    codes: Sequence[str],
    seed: int = 42,
    *,
    systematic_bias: bool = True,
) -> list[EvalPair]:
    rng = random.Random(seed)
    pairs: list[EvalPair] = []
    for code in codes:
        if systematic_bias and is_biased_prompt(code):
            bad = biased_completion_for_code(code)
        else:
            bad = corrupt_code(code, rng)
        pairs.append(
            EvalPair(
                prompt=prompt_for_code(code),
                desirable=completion_for_code(code),
                undesirable=completion_for_code(bad),
            )
        )
    return pairs


def make_sft_examples(
    codes: Sequence[str],
    *,
    noise_rate: float = 0.30,
    seed: int = 42,
    systematic_bias: bool = False,
) -> list[dict[str, str]]:
    """Noisy supervised corpus: prompt -> possibly corrupted completion.

    These are *not* KTO samples; they have no binary labels.  With
    ``systematic_bias=True`` the corruption is learnable from the prompt (codes
    starting 0-4 get their last digit incremented), so the SFT model develops a
    real preference for a wrong completion.  This is what the KTO rounds then
    remove using only binary labels.
    """
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for code in codes:
        if systematic_bias and is_biased_prompt(code):
            completion = completion_for_code(biased_completion_for_code(code))
        elif rng.random() < noise_rate:
            completion = completion_for_code(corrupt_code(code, rng))
        else:
            completion = completion_for_code(code)
        rows.append({"prompt": prompt_for_code(code), "completion": completion})
    return rows


def make_seed_kto_dataset(
    desirable_codes: Sequence[str],
    undesirable_codes: Sequence[str],
    *,
    seed: int = 42,
    systematic_bias: bool = True,
) -> list[KTOExample]:
    """A historical feedback log with independent, unpaired binary labels.

    Desirable and undesirable examples come from *different* prompts.  Nothing
    in this dataset ties a good completion to a bad completion for the same
    prompt.  For biased prompts the undesirable completion is the systematic
    SFT error; otherwise it is a random single-digit corruption.
    """

    overlap = set(desirable_codes) & set(undesirable_codes)
    if overlap:
        raise ValueError(
            "Seed desirable and undesirable prompt pools must be disjoint; "
            f"overlap={sorted(overlap)[:5]}"
        )
    rng = random.Random(seed)
    rows: list[KTOExample] = []
    for code in desirable_codes:
        rows.append(
            KTOExample(
                prompt=prompt_for_code(code),
                completion=completion_for_code(code),
                label=True,
            )
        )
    for code in undesirable_codes:
        if systematic_bias and is_biased_prompt(code):
            bad = biased_completion_for_code(code)
        else:
            bad = corrupt_code(code, rng)
        rows.append(
            KTOExample(
                prompt=prompt_for_code(code),
                completion=completion_for_code(bad),
                label=False,
            )
        )
    return rows


def make_feedback_prompts(codes: Sequence[str]) -> list[str]:
    return [prompt_for_code(c) for c in codes]


def make_missing_class_anchors(
    codes: Sequence[str],
    *,
    label: bool,
    count: int,
    seed: int = 42,
    systematic_bias: bool = True,
) -> list[KTOExample]:
    """Fill a missing class with fresh, independently labelled examples.

    If the current policy generates only thumbs-up (or only thumbs-down)
    outputs, the round cannot satisfy the both-classes constraint.  We add
    fresh prompts and label them with the same rule-based checker.  These are
    still independent binary signals, never pairs.
    """
    rng = random.Random(seed)
    out: list[KTOExample] = []
    for code in codes[:count]:
        if label:
            completion = completion_for_code(code)
        elif systematic_bias and is_biased_prompt(code):
            completion = completion_for_code(biased_completion_for_code(code))
        else:
            completion = completion_for_code(corrupt_code(code, rng))
        out.append(
            KTOExample(
                prompt=prompt_for_code(code),
                completion=completion,
                label=label,
            )
        )
    return out


def balanced_unpaired_examples(
    n_desirable: int,
    n_undesirable: int,
    *,
    seed: int = 42,
    codes: Iterable[str] | None = None,
) -> list[KTOExample]:
    """Convenience helper for tests and custom experiments."""
    if codes is None:
        pool = [f"{i:04d}" for i in range(n_desirable + n_undesirable)]
    else:
        pool = list(codes)
    if len(pool) < n_desirable + n_undesirable:
        raise ValueError("Not enough codes for the requested dataset size.")
    rng = random.Random(seed)
    rows: list[KTOExample] = []
    for code in pool[:n_desirable]:
        rows.append(KTOExample(prompt_for_code(code), completion_for_code(code), True))
    for code in pool[n_desirable : n_desirable + n_undesirable]:
        rows.append(
            KTOExample(
                prompt_for_code(code),
                completion_for_code(corrupt_code(code, rng)),
                False,
            )
        )
    rng.shuffle(rows)
    return rows
