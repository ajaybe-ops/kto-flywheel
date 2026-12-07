import math

import pytest
import torch

from kto.config import (
    ClassWeights,
    KTOConfig,
    compute_class_weights,
)
from kto.data import (
    KTOExample,
    iter_batches,
    validate_dataset,
)
from kto.loss import (
    build_mismatch_indices,
    compute_kto_loss,
    kto_loss_from_logprobs,
)
from kto.modeling import (
    encode_batch,
    freeze_model,
    sequence_logprobs,
    tokenize_pair,
)
from kto.sft import build_wordlevel_tokenizer
from kto.synthetic import (
    completion_for_code,
    make_seed_kto_dataset,
    prompt_for_code,
)


# ---------------------------------------------------------------------------
# Phase 3: exact algebra
# ---------------------------------------------------------------------------
def test_kto_loss_matches_hand_computed_reference():
    policy_logp = torch.tensor([-2.0, -3.0, -1.0, -4.0], requires_grad=True)
    ref_logp = torch.tensor([-2.5, -2.5, -1.5, -3.5])
    policy_mm = torch.tensor([-3.0, -2.0, -4.0, -1.0], requires_grad=True)
    ref_mm = torch.tensor([-3.5, -2.5, -3.5, -1.5])
    labels = [True, False, True, False]
    beta, ld, lu = 0.1, 0.6, 0.4

    out = kto_loss_from_logprobs(
        policy_logp,
        ref_logp,
        policy_mm,
        ref_mm,
        labels,
        beta=beta,
        lambda_d=ld,
        lambda_u=lu,
    )

    # r = [0.5, -0.5, 0.5, -0.5]
    # mismatch r = [0.5, 0.5, -0.5, 0.5], mean 0.25
    assert out.z0.item() == pytest.approx(0.25)
    v_d = ld * (1.0 / (1.0 + math.exp(-beta * (0.5 - 0.25))))
    v_u = lu * (1.0 / (1.0 + math.exp(-beta * (0.25 - (-0.5)))))
    expected = ((ld - v_d) + (lu - v_u) + (ld - v_d) + (lu - v_u)) / 4.0
    assert out.loss.item() == pytest.approx(expected, rel=1e-6)

    out.loss.backward()
    # z0 and the mismatched policy log-probs are detached.
    assert policy_mm.grad is None
    assert policy_logp.grad is not None
    assert ref_logp.grad is None
    assert ref_mm.grad is None


def test_z0_is_clamped_at_zero():
    policy = torch.tensor([-5.0, -5.0], requires_grad=True)
    ref = torch.tensor([-1.0, -1.0])
    policy_mm = torch.tensor([-4.0, -4.0], requires_grad=True)
    ref_mm = torch.tensor([-1.0, -1.0])
    out = kto_loss_from_logprobs(
        policy,
        ref,
        policy_mm,
        ref_mm,
        [True, False],
        beta=0.1,
        lambda_d=0.5,
        lambda_u=0.5,
    )
    assert out.z0.item() == 0.0
    assert torch.isfinite(out.loss).all()


def test_kto_loss_rejects_batch_size_one():
    with pytest.raises(ValueError, match="batch size >= 2"):
        kto_loss_from_logprobs(
            torch.tensor([-1.0], requires_grad=True),
            torch.tensor([-1.0]),
            torch.tensor([-1.0]),
            torch.tensor([-1.0]),
            [True],
            beta=0.1,
            lambda_d=0.5,
            lambda_u=0.5,
        )


def test_kto_loss_rejects_single_class_batches():
    with pytest.raises(ValueError, match="only one class"):
        kto_loss_from_logprobs(
            torch.tensor([-1.0, -2.0], requires_grad=True),
            torch.tensor([-1.0, -2.0]),
            torch.tensor([-1.0, -2.0]),
            torch.tensor([-1.0, -2.0]),
            [True, True],
            beta=0.1,
            lambda_d=0.5,
            lambda_u=0.5,
        )


# ---------------------------------------------------------------------------
# Phase 1: dataset contract and class balance
# ---------------------------------------------------------------------------
def test_dataset_contract_is_exact():
    ex = KTOExample.from_dict({"prompt": "q", "completion": "a", "label": True})
    assert ex.to_dict() == {"prompt": "q", "completion": "a", "label": True}

    with pytest.raises(ValueError, match="exactly keys"):
        KTOExample.from_dict({"prompt": "q", "completion": "a", "label": True, "score": 1.0})
    with pytest.raises(ValueError, match="exactly keys"):
        KTOExample.from_dict({"prompt": "q", "label": True})
    with pytest.raises(TypeError, match="Python bool"):
        KTOExample.from_dict({"prompt": "q", "completion": "a", "label": 1})
    with pytest.raises(ValueError, match="prompt"):
        KTOExample.from_dict({"prompt": "", "completion": "a", "label": True})
    with pytest.raises(ValueError, match="completion"):
        KTOExample.from_dict({"prompt": "q", "completion": "  ", "label": True})


def test_validate_dataset_requires_both_classes_and_two_prompts():
    both = [
        KTOExample("p1", "a", True),
        KTOExample("p2", "b", False),
    ]
    assert validate_dataset(both, batch_size=2).n_total == 2
    with pytest.raises(ValueError, match="at least one desirable"):
        validate_dataset([KTOExample("p1", "a", True), KTOExample("p2", "b", True)])
    with pytest.raises(ValueError, match="two distinct prompts"):
        validate_dataset([KTOExample("p1", "a", True), KTOExample("p1", "b", False)])
    with pytest.raises(ValueError, match="batch_size >= 2"):
        validate_dataset(both, batch_size=1)


def test_class_weights_equalise_mass_and_respect_cap():
    w = compute_class_weights(900, 100)
    assert w.lambda_d * 900 == pytest.approx(w.lambda_u * 100)
    assert w.mass_ratio == pytest.approx(1.0)
    assert w.lambda_u > w.lambda_d

    w2 = compute_class_weights(100, 900, loss_aversion=4 / 3)
    assert w2.mass_ratio == pytest.approx(4 / 3)
    assert w2.lambda_d > w2.lambda_u

    with pytest.raises(ValueError):
        compute_class_weights(10, 0)
    with pytest.raises(ValueError):
        compute_class_weights(10, 10, loss_aversion=1.5)
    with pytest.raises(ValueError):
        ClassWeights(0.5, 0.5, 10, 0)


def test_config_rejects_batch_one_and_bad_lr_multiplier():
    with pytest.raises(ValueError, match="batch_size >= 2"):
        KTOConfig(batch_size=1)
    with pytest.raises(ValueError, match=r"2x..10x"):
        KTOConfig(lr_multiplier=1.5)
    with pytest.raises(ValueError, match=r"2x..10x"):
        KTOConfig(lr_multiplier=11.0)
    cfg = KTOConfig(dpo_lr=5e-6, lr_multiplier=4.0)
    assert cfg.effective_lr == pytest.approx(2e-5)


def test_batches_always_contain_both_classes_and_distinct_prompts():
    examples = [KTOExample(f"p{i}", "c", i % 20 == 0) for i in range(100)]
    # 95 undesirable, 5 desirable, batch size 8.
    batches = list(iter_batches(examples, 8, seed=1))
    assert batches
    for batch in batches:
        assert batch.size >= 2
        assert {e.label for e in batch.examples} == {True, False}
        assert len({e.prompt for e in batch.examples}) >= 2


def test_mismatch_pairs_never_use_the_same_prompt():
    idx = build_mismatch_indices(["a", "a", "b", "c"])
    prompts = ["a", "a", "b", "c"]
    for i, j in enumerate(idx):
        assert i != j
        assert prompts[i] != prompts[j]
    with pytest.raises(ValueError, match="distinct prompts"):
        build_mismatch_indices(["a", "a", "a"])


# ---------------------------------------------------------------------------
# Model-level integration: reference frozen, z0 has no gradient path
# ---------------------------------------------------------------------------
def _tiny_model_and_tokenizer(tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel

    tok = build_wordlevel_tokenizer(tmp_path)
    cfg = GPT2Config(
        vocab_size=len(tok),
        n_positions=24,
        n_embd=32,
        n_layer=2,
        n_head=4,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    policy = GPT2LMHeadModel(cfg)
    reference = GPT2LMHeadModel(cfg)
    reference.load_state_dict(policy.state_dict())
    freeze_model(reference)
    return policy, reference, tok


def test_model_level_loss_keeps_reference_frozen(tmp_path):
    policy, reference, tok = _tiny_model_and_tokenizer(tmp_path)
    examples = make_seed_kto_dataset(["0000", "0001"], ["1000", "1001"], seed=7)
    cfg = KTOConfig(
        batch_size=4,
        lr=1e-3,
        lr_multiplier=4.0,
        max_length=24,
        beta=0.1,
    )
    weights = cfg.resolved_weights(2, 2)
    ref_before = [p.detach().clone() for p in reference.parameters()]

    out, meta = compute_kto_loss(
        policy,
        reference,
        tok,
        examples,
        weights=weights,
        config=cfg,
        device="cpu",
    )
    out.loss.backward()

    assert torch.isfinite(out.loss)
    assert out.z0.item() >= 0.0
    for p in reference.parameters():
        assert p.grad is None
    for p in policy.parameters():
        assert p.grad is not None
    for before, after in zip(ref_before, reference.parameters(), strict=True):
        assert torch.equal(before, after)
    # Every mismatched completion came from a different prompt.
    for p_i, p_j, _c_i, _c_j in meta["mismatch_prompt_pairs"]:
        assert p_i != p_j


def test_tokenize_pair_masks_only_completion():
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        tok = build_wordlevel_tokenizer(d)
        ids, mask = tokenize_pair(
            tok, prompt_for_code("6326"), completion_for_code("6326"), max_length=24
        )
        tokens = tok.convert_ids_to_tokens(ids)
        completion_tokens = [t for t, m in zip(tokens, mask, strict=True) if m]
        assert completion_tokens == ["6", "3", "2", "6", "<eos>"]
        assert mask[:8] == [0] * 8


def test_sequence_logprobs_are_finite(tmp_path):
    policy, _reference, tok = _tiny_model_and_tokenizer(tmp_path)
    batch = encode_batch(
        tok,
        [prompt_for_code("1234"), prompt_for_code("5678")],
        [completion_for_code("1234"), completion_for_code("5678")],
        max_length=24,
    )
    logp, counts = sequence_logprobs(policy, batch)
    assert logp.shape == (2,)
    assert torch.isfinite(logp).all()
    assert (counts == 5).all()
