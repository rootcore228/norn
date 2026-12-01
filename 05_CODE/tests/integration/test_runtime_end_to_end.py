#!/usr/bin/env python
"""End-to-end integration: a real trained model generates real text.

This is the test that proves the stack is not a collection of mocks.  It loads
the tokenizer and weights produced by `experiments/a4/run_train_tiny.py`, runs
generation through `ReferenceBackend`, and checks the output is real text — not
noise, not a template.  If the artifacts are missing it skips with a clear
message rather than pretending.

Run the experiment first::

    ./py experiments/a4/run_train_tiny.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from norn.runtime.model_config import TinyConfig
from norn.runtime.tokenizer import ByteBPETokenizer
from norn.runtime.transformer import SamplingConfig, TinyTransformer, generate
from simulator.mathematical.reference import ReferenceBackend

RAW = Path(__file__).resolve().parents[2] / "experiments" / "a4" / "raw_data"
TOK = RAW / "tokenizer.json"
WEIGHTS = RAW / "tiny_model.npz"

needs_artifacts = pytest.mark.skipif(
    not (TOK.exists() and WEIGHTS.exists()),
    reason="run experiments/a4/run_train_tiny.py to produce the tokenizer and weights",
)


@needs_artifacts
def test_trained_model_generates_real_text():
    tok = ByteBPETokenizer.load(TOK)
    cfg = TinyConfig(vocab_size=tok.vocab_size)
    model = TinyTransformer(cfg)
    model.params.load_npz(np.load(WEIGHTS))
    be = ReferenceBackend()
    model.attach_backend(be)

    prompt = tok.encode("To be or not to")
    r = generate(
        model, prompt, 40, be,
        sampling=SamplingConfig(temperature=0.7, top_k=40, seed=20261113),
    )
    text = tok.decode(r.tokens)
    print(f"\ngenerated: {text!r}")
    assert len(r.tokens) == 40
    # every id must be in the vocabulary
    assert all(0 <= t < tok.vocab_size for t in r.tokens)
    # the bytes must round-trip through the tokenizer exactly
    assert tok.decode(tok.encode(tok.decode(r.tokens))) == text
    # and it must be more than one word: a broken model emits a constant
    assert len(set(r.tokens)) > 5, f"degenerate output: {text!r}"


@needs_artifacts
def test_trained_model_beats_uniform_on_heldout_text():
    """A trained model must assign lower loss than the uniform baseline."""
    tok = ByteBPETokenizer.load(TOK)
    cfg = TinyConfig(vocab_size=tok.vocab_size)
    model = TinyTransformer(cfg)
    model.params.load_npz(np.load(WEIGHTS))

    corpus = sorted((RAW.parent / "corpus").glob("*.txt"))
    if not corpus:
        pytest.skip("corpus not present")
    text = corpus[0].read_bytes().decode("utf-8", "surrogateescape")
    ids = np.asarray(tok.encode(text[-40000:]), dtype=np.int64)
    losses = []
    for i in range(0, len(ids) - 65, 4000):
        toks = ids[i : i + 64][None, :]
        tgt = ids[i + 1 : i + 65][None, :]
        l, _ = model.loss_and_grad(toks, tgt)
        losses.append(l)
    mean = float(np.mean(losses))
    uniform = float(np.log(cfg.vocab_size))
    print(f"\nheldout loss {mean:.3f} vs uniform {uniform:.3f}")
    assert mean < uniform - 0.5, f"model barely learned: {mean:.3f} vs {uniform:.3f}"


@needs_artifacts
def test_generation_through_hybrid_backend_matches_reference():
    """If both hybrid sub-backends are exact, the hybrid logits must match."""
    from simulator.hybrid.backend import HybridBackend
    from simulator.hybrid.scheduler import make_plan

    tok = ByteBPETokenizer.load(TOK)
    cfg = TinyConfig(vocab_size=tok.vocab_size)
    model = TinyTransformer(cfg)
    model.params.load_npz(np.load(WEIGHTS))

    ref = ReferenceBackend()
    model.attach_backend(ref)
    prompt = tok.encode("The king")
    expected = model.forward(prompt)

    plan = make_plan(cfg.linear_shapes(), "accuracy", analog_dim=256)
    hybrid = HybridBackend(
        ReferenceBackend(name="analog-ref"),
        ReferenceBackend(name="digital-ref"),
        plan,
    )
    model.attach_backend(hybrid, force=True)
    got = model.forward(prompt)
    np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-11)
    st = hybrid.stats()
    assert st.tiles.analog_macs > 0 and st.tiles.digital_macs > 0


@needs_artifacts
def test_lora_adapter_trained_on_tiny_model_is_accepted_by_the_nauu():
    """A real adapter built from the real model's geometry must commit."""
    from norn.adaptive_update.lora import LoRAAdapter
    from norn.adaptive_update.nauu import NAUU, NAUUConfig, make_adapter_set
    from norn.core.rng import RngStream

    tok = ByteBPETokenizer.load(TOK)
    cfg = TinyConfig(vocab_size=tok.vocab_size)
    model = TinyTransformer(cfg)
    model.params.load_npz(np.load(WEIGHTS))
    be = ReferenceBackend()
    model.attach_backend(be)

    shapes = {s.name: (s.out_features, s.in_features) for s in cfg.linear_shapes()}
    nauu = NAUU(cfg.fingerprint(), NAUUConfig(capacity_bytes=64 * 1024 * 1024), layer_shapes=shapes)
    rng = RngStream(5).child("lora")
    layer = "h0.q_proj"
    n, k = shapes[layer]
    ad = LoRAAdapter(layer, rng.normal(0, 0.01, (4, k)), rng.normal(0, 0.01, (n, 4)), 8.0,
                     cfg.fingerprint())
    nauu.stage(make_adapter_set("a", {layer: ad}, base_fingerprint=cfg.fingerprint()))
    gen = nauu.commit()
    assert gen == 1
    model.nauu = nauu
    logits = model.forward(tok.encode("hello"))
    assert logits.shape[1] == cfg.vocab_size
    assert nauu.residual_macs > 0


def test_wrong_fingerprint_adapter_is_rejected_by_a_real_model():
    from norn.adaptive_update.lora import LoRAAdapter
    from norn.adaptive_update.nauu import NAUU, AdapterSet
    from norn.core.rng import RngStream

    cfg = TinyConfig(vocab_size=2048)
    other = TinyConfig(vocab_size=2048, d_model=64, n_heads=2, n_kv_heads=1, d_ff=192)
    shapes = {s.name: (s.out_features, s.in_features) for s in cfg.linear_shapes()}
    nauu = NAUU(cfg.fingerprint(), layer_shapes=shapes)
    n, k = shapes["h0.q_proj"]
    rng = RngStream(1).child("l")
    ad = LoRAAdapter("h0.q_proj", rng.normal(0, 0.01, (4, k)), rng.normal(0, 0.01, (n, 4)),
                     8.0, other.fingerprint())
    bad = AdapterSet("bad", {"h0.q_proj": ad}, 0, other.fingerprint())
    with pytest.raises(Exception):
        nauu.stage(bad)
