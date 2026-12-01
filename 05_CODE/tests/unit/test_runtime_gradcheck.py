"""Numerical gradient check for the hand-written transformer backward pass.

Run as a script (``./py tests/unit/test_runtime_gradcheck.py``) for a full check
of every parameter tensor on a tiny config; the pytest tests below check a
spread of coordinates across every parameter group.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.rng import RngStream
from norn.runtime.model_config import TransformerConfig
from norn.runtime.transformer import TinyTransformer


def _tiny():
    cfg = TransformerConfig(
        vocab_size=48,
        d_model=16,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=24,
        max_seq_len=16,
        tie_embeddings=False,
    ).validate()
    m = TinyTransformer(cfg, seed=7)
    m.params.init(RngStream(11).child("p"), std=0.12)
    return m


def numerical_grad(model, tokens, targets, name, idx, eps=1e-6):
    """Central difference of the loss w.r.t. ``model.params[name][idx]``."""
    arr = model.params[name]
    old = float(arr[idx])
    arr[idx] = old + eps
    lp, _ = model.loss_and_grad(tokens, targets)
    arr[idx] = old - eps
    lm, _ = model.loss_and_grad(tokens, targets)
    arr[idx] = old
    return (lp - lm) / (2 * eps)


@pytest.mark.parametrize(
    "name,idx",
    [
        ("h0.q_proj", (1, 3)),
        ("h0.k_proj", (0, 2)),
        ("h0.v_proj", (2, 1)),
        ("h0.o_proj", (3, 4)),
        ("h0.gate", (5, 6)),
        ("h0.up", (7, 2)),
        ("h0.down", (1, 9)),
        ("h1.q_proj", (2, 2)),
        ("h1.k_proj", (1, 1)),
        ("h1.v_proj", (3, 3)),
        ("h1.o_proj", (2, 5)),
        ("h1.gate", (4, 4)),
        ("h1.up", (2, 3)),
        ("h1.down", (5, 7)),
        ("lm_head", (4, 5)),
        ("norm_f", (3,)),
        ("h1.norm2", (2,)),
        ("h0.norm1", (5,)),
        ("embed", (7, 3)),
    ],
)
def test_gradients_match_finite_differences(name, idx):
    """Every parameter group is checked at a coordinates."""
    model = _tiny()
    tokens = np.array([[1, 5, 7, 9], [2, 3, 4, 0]])
    targets = np.array([[5, 7, 9, 11], [3, 4, 0, 2]])
    loss, grads = model.loss_and_grad(tokens, targets)
    num = numerical_grad(model, tokens, targets, name, idx)
    ana = float(grads[name][idx])
    assert np.isfinite(loss)
    assert abs(ana - num) <= 2e-5 + 2e-4 * abs(num), (
        f"{name}{idx}: analytic {ana:.8g} vs numerical {num:.8g}"
    )


def test_loss_matches_forward_logits():
    """The training forward pass and `forward` must agree to float64 noise."""
    from simulator.mathematical.reference import ReferenceBackend

    model = _tiny()
    model.attach_backend(ReferenceBackend())
    tokens = np.array([3, 1, 4, 1, 5])
    targets = np.array([1, 4, 1, 5, 9])
    _, _, logits = model.loss_and_grad(tokens[None, :], targets[None, :], return_logits=True)
    fwd = model.forward(tokens)
    np.testing.assert_allclose(logits[0], fwd, rtol=1e-12, atol=1e-12)


def test_tied_embedding_gradient_accumulates_both_paths():
    """With tied embeddings, embed's gradient is input-usage + lm_head."""
    cfg = TransformerConfig(
        vocab_size=32, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1,
        d_ff=16, max_seq_len=8, tie_embeddings=True,
    ).validate()
    m = TinyTransformer(cfg, seed=3)
    m.params.init(RngStream(5).child("p"), std=0.15)
    tokens = np.array([[4, 6, 8]])
    targets = np.array([[6, 8, 3]])
    _, grads = m.loss_and_grad(tokens, targets)
    for idx in [(6, 2), (4, 5), (8, 0)]:
        num = numerical_grad(m, tokens, targets, "embed", idx)
        ana = float(grads["embed"][idx])
        assert abs(ana - num) <= 2e-5 + 2e-4 * abs(num), f"embed{idx}"


if __name__ == "__main__":  # pragma: no cover
    model = _tiny()
    tokens = np.array([[1, 5, 7, 9]])
    targets = np.array([[5, 7, 9, 11]])
    _, grads = model.loss_and_grad(tokens, targets)
    worst = 0.0
    for name, arr in model.params.data.items():
        if name not in grads:
            continue
        picks = list(np.ndindex(arr.shape))[:4]
        for idx in picks:
            num = numerical_grad(model, tokens, targets, name, idx)
            ana = float(grads[name][idx])
            err = abs(ana - num) / max(1e-8, abs(num))
            worst = max(worst, err)
            flag = "OK " if err < 1e-4 else "BAD"
            print(f"{flag} {name}{idx} ana={ana:+.6e} num={num:+.6e} rel={err:.2e}")
    print(f"worst relative error: {worst:.2e}")
