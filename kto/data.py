"""The KTO dataset contract and batch construction.

A KTO sample is *exactly* ``{"prompt": str, "completion": str, "label": bool}``.
No chosen/rejected pairs, no reward scores, no extra metadata: labels are
independent binary signals.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_KEYS = frozenset({"prompt", "completion", "label"})


@dataclass(frozen=True)
class KTOExample:
    prompt: str
    completion: str
    label: bool

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not isinstance(self.completion, str) or not self.completion.strip():
            raise ValueError("completion must be a non-empty string")
        # Deliberately reject 0/1: the label is a weight selector, not a
        # CrossEntropy class target.
        if type(self.label) is not bool:
            raise TypeError(
                "label must be a Python bool (True=desirable, False=undesirable); "
                f"got {type(self.label).__name__}={self.label!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "completion": self.completion,
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, obj: Any) -> KTOExample:
        if not isinstance(obj, dict):
            raise TypeError(f"KTO sample must be a dict, got {type(obj).__name__}")
        keys = set(obj.keys())
        if keys != REQUIRED_KEYS:
            missing = sorted(REQUIRED_KEYS - keys)
            extra = sorted(keys - REQUIRED_KEYS)
            raise ValueError(
                "KTO samples must have exactly keys "
                f"{sorted(REQUIRED_KEYS)}; missing={missing}, extra={extra}"
            )
        return cls(prompt=obj["prompt"], completion=obj["completion"], label=obj["label"])


@dataclass(frozen=True)
class DatasetStats:
    n_total: int
    n_desirable: int
    n_undesirable: int
    n_distinct_prompts: int

    @property
    def class_ratio(self) -> float:
        return self.n_desirable / self.n_undesirable

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_total": self.n_total,
            "n_desirable": self.n_desirable,
            "n_undesirable": self.n_undesirable,
            "n_distinct_prompts": self.n_distinct_prompts,
            "class_ratio_desirable_over_undesirable": self.class_ratio,
        }


def coerce_example(obj: Any) -> KTOExample:
    return obj if isinstance(obj, KTOExample) else KTOExample.from_dict(obj)


def load_jsonl(path: str | Path) -> list[KTOExample]:
    path = Path(path)
    examples: list[KTOExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                examples.append(KTOExample.from_dict(obj))
            except Exception as exc:
                raise ValueError(f"{path}:{line_no}: invalid KTO sample: {exc}") from exc
    if not examples:
        raise ValueError(f"{path} contains no KTO samples")
    return examples


def save_jsonl(examples: Iterable[KTOExample | dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for obj in examples:
            ex = coerce_example(obj)
            f.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")


def dataset_stats(examples: Sequence[KTOExample]) -> DatasetStats:
    n_d = sum(1 for ex in examples if ex.label)
    n_u = len(examples) - n_d
    return DatasetStats(
        n_total=len(examples),
        n_desirable=n_d,
        n_undesirable=n_u,
        n_distinct_prompts=len({ex.prompt for ex in examples}),
    )


def validate_dataset(
    examples: Sequence[KTOExample | dict[str, Any]],
    *,
    batch_size: int | None = None,
    context: str = "dataset",
) -> DatasetStats:
    """Enforce the Phase-1 hard constraints before any training happens."""

    if not examples:
        raise ValueError(f"{context} is empty")
    parsed = [coerce_example(ex) for ex in examples]
    stats = dataset_stats(parsed)

    if stats.n_desirable < 1 or stats.n_undesirable < 1:
        raise ValueError(
            f"{context} must contain at least one desirable and one undesirable "
            f"example; got n_desirable={stats.n_desirable}, "
            f"n_undesirable={stats.n_undesirable}. A single-class mix makes the "
            "KTO gradient degenerate."
        )
    if stats.n_distinct_prompts < 2:
        raise ValueError(
            f"{context} must contain at least two distinct prompts. The KTO KL "
            "baseline pairs each prompt with a completion from another prompt "
            "in the batch; duplicated prompts would create a paired loss."
        )
    if batch_size is not None:
        if batch_size < 2:
            raise ValueError(f"KTO requires per-device batch_size >= 2; got {batch_size}.")
        if len(parsed) < batch_size:
            raise ValueError(
                f"{context} has {len(parsed)} examples but batch_size={batch_size}; "
                "provide at least one full per-device batch."
            )
    return stats


@dataclass(frozen=True)
class KTOBatch:
    """A materialised batch. Its size is guaranteed to be >= 2."""

    examples: tuple[KTOExample, ...]
    indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.examples) < 2:
            raise ValueError("A KTO batch must contain at least 2 examples.")
        labels = {ex.label for ex in self.examples}
        if labels != {True, False}:
            raise ValueError(
                "Every KTO batch must contain both classes; got only "
                f"{'desirable' if labels == {True} else 'undesirable'} examples."
            )
        if len({ex.prompt for ex in self.examples}) < 2:
            raise ValueError("Every KTO batch must contain at least two distinct prompts.")

    @property
    def size(self) -> int:
        return len(self.examples)

    @property
    def prompts(self) -> list[str]:
        return [ex.prompt for ex in self.examples]

    @property
    def completions(self) -> list[str]:
        return [ex.completion for ex in self.examples]

    @property
    def labels(self) -> list[bool]:
        return [ex.label for ex in self.examples]

    @property
    def class_ratio(self) -> float:
        n_d = sum(self.labels)
        n_u = self.size - n_d
        return float("inf") if n_u == 0 else n_d / n_u


def _repair_batch(
    selected: list[int],
    examples: Sequence[KTOExample],
    rng: random.Random,
) -> list[int]:
    """Guarantee both classes and >=2 distinct prompts without discarding data.

    Random sampling from a heavily imbalanced pool can produce an all-positive
    batch even when the corpus contains negatives.  KTO can still compute a
    loss there, but the step contributes no contrast, so we repair the batch by
    swapping in an example of the missing class from elsewhere in the corpus.
    This is a sampling safeguard, not the class-balancing mechanism; the
    ``lambda`` weights still correct the gradient mass.
    """

    selected = list(selected)
    n = len(examples)
    chosen = set(selected)

    def swap_in(predicate) -> None:
        candidates = [i for i in range(n) if predicate(examples[i]) and i not in chosen]
        if not candidates:
            candidates = [i for i in range(n) if predicate(examples[i])]
        if not candidates:
            raise ValueError("Cannot repair batch: dataset lacks a required class.")
        replacement = rng.choice(candidates)
        # Replace a random slot, preferring one whose removal preserves the
        # other class.
        slots = list(range(len(selected)))
        rng.shuffle(slots)
        for slot in slots:
            trial = [*selected[:slot], replacement, *selected[slot + 1 :]]
            labels = {examples[i].label for i in trial}
            prompts = {examples[i].prompt for i in trial}
            if labels == {True, False} and len(prompts) >= 2:
                selected[:] = trial
                chosen.add(replacement)
                return
        selected[-1] = replacement
        chosen.add(replacement)

    labels = {examples[i].label for i in selected}
    if labels != {True, False}:
        missing = labels == {False}
        swap_in(lambda ex, m=missing: ex.label is m)

    if len({examples[i].prompt for i in selected}) < 2:
        # Pick a prompt different from the first selected prompt.
        first_prompt = examples[selected[0]].prompt
        candidates = [i for i in range(n) if examples[i].prompt != first_prompt and i not in chosen]
        if candidates:
            selected[-1] = rng.choice(candidates)
        else:
            candidates = [i for i in range(n) if examples[i].prompt != first_prompt]
            if not candidates:
                raise ValueError("Cannot repair batch: fewer than two distinct prompts.")
            selected[-1] = rng.choice(candidates)

    return selected


def iter_batches(
    examples: Sequence[KTOExample],
    batch_size: int,
    *,
    seed: int = 42,
    epoch: int = 0,
    shuffle: bool = True,
) -> Iterator[KTOBatch]:
    """Yield class-complete, prompt-distinct batches of size >= 2.

    A trailing singleton is merged into the previous batch rather than dropped,
    so no feedback signal is silently lost.  Merged batches can exceed
    ``batch_size``; that is harmless for KTO (the mismatch roll scales with the
    actual batch size).
    """

    if batch_size < 2:
        raise ValueError("KTO batch_size must be >= 2.")
    if len(examples) < batch_size:
        raise ValueError(f"Need at least batch_size={batch_size} examples, got {len(examples)}.")

    rng = random.Random(seed + 1_000_003 * epoch)
    order = list(range(len(examples)))
    if shuffle:
        rng.shuffle(order)

    chunks: list[list[int]] = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if len(chunks) > 1 and len(chunks[-1]) < 2:
        chunks[-2].extend(chunks[-1])
        chunks.pop()

    for chunk in chunks:
        repaired = _repair_batch(chunk, examples, rng)
        if len(repaired) < 2:
            continue
        yield KTOBatch(
            examples=tuple(examples[i] for i in repaired),
            indices=tuple(repaired),
        )


def num_batches(n_examples: int, batch_size: int) -> int:
    if n_examples < batch_size:
        raise ValueError("Dataset smaller than one batch.")
    return math.ceil(n_examples / batch_size)
