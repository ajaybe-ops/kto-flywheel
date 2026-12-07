"""Tests for the flywheel's data-hygiene guarantees and label rule."""

import pytest

from kto.config import FlywheelConfig
from kto.data import KTOExample
from kto.flywheel import _enforce_one_label_per_prompt
from kto.synthetic import is_desirable_completion, prompt_for_code


def test_enforce_one_label_per_prompt_drops_conflicting_signal():
    rows = [
        KTOExample("p1", "a", True),
        KTOExample("p1", "b", False),  # would be a preference pair in disguise
        KTOExample("p2", "c", False),
        KTOExample("p2", "d", False),  # duplicate prompt/label adds no signal
    ]
    kept = _enforce_one_label_per_prompt(rows)
    assert [(e.prompt, e.completion) for e in kept] == [("p1", "a"), ("p2", "c")]


def test_label_rule_requires_exactly_four_matching_digits():
    prompt = prompt_for_code("0421")
    assert is_desirable_completion(prompt, "0 4 2 1")
    assert not is_desirable_completion(prompt, "0 4 2 2")
    assert not is_desirable_completion(prompt, "0 4 2 1 9")  # trailing ramble
    assert not is_desirable_completion(prompt, "0 4 2")
    assert not is_desirable_completion("not a code prompt", "0 4 2 1")


def test_flywheel_config_rejects_inconsistent_round_settings():
    FlywheelConfig(rounds=4, min_rounds=2, rollback_tolerance=0.01).validate()
    with pytest.raises(ValueError, match="min_rounds"):
        FlywheelConfig(rounds=2, min_rounds=3).validate()
    with pytest.raises(ValueError, match="rollback_tolerance"):
        FlywheelConfig(rollback_tolerance=1.0).validate()
    with pytest.raises(ValueError, match="accuracy_gain_threshold"):
        FlywheelConfig(accuracy_gain_threshold=-0.1).validate()


def test_generate_and_label_returns_one_independent_row_per_prompt(tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel

    from kto.flywheel import generate_and_label
    from kto.sft import build_wordlevel_tokenizer

    tok = build_wordlevel_tokenizer(tmp_path)
    cfg = GPT2Config(
        vocab_size=len(tok),
        n_positions=24,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    model = GPT2LMHeadModel(cfg)
    prompts = [prompt_for_code("1234"), prompt_for_code("5678")]
    rows = generate_and_label(
        model,
        tok,
        prompts,
        device="cpu",
        max_new_tokens=4,
        batch_size=2,
    )
    assert len(rows) == len(prompts)
    assert [r.prompt for r in rows] == prompts
    assert all(isinstance(r.label, bool) for r in rows)
    assert all(r.completion.strip() for r in rows)
