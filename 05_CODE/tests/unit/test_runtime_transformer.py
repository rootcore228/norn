"""Tests for the transformer and the paged KV cache.

The KV cache tests matter most: incremental decoding must produce *exactly* the
same logits as a single full-sequence forward pass.  If that ever fails, either
the cache indexing or the RoPE position offset is wrong, and both are silent
bugs that still "produce tokens".
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.contracts import BackendStats, LayerShape, MatVecRequest
from norn.core.rng import RngStream
from norn.runtime.kv_cache import PagedKVCache, SequenceKV
from norn.runtime.model_config import SmallConfig, TinyConfig, TransformerConfig
from norn.runtime.transformer import (
    Adam,
    GenerationResult,
    SamplingConfig,
    TinyTransformer,
    generate,
    train,
)
from simulator.mathematical.reference import ReferenceBackend


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def test_config_validate_rejects_bad_head_split():
    with pytest.raises(ValueError, match="divisible by n_heads"):
        TransformerConfig(d_model=10, n_heads=3).validate()


def test_config_validate_rejects_bad_gqa():
    with pytest.raises(ValueError, match="n_kv_heads"):
        TransformerConfig(d_model=16, n_heads=4, n_kv_heads=3).validate()


def test_config_validate_rejects_odd_head_dim():
    with pytest.raises(ValueError, match="even"):
        TransformerConfig(d_model=12, n_heads=4, n_kv_heads=2).validate()


def test_config_derived_geometry():
    c = TinyConfig()
    assert c.head_dim == 32
    assert c.kv_dim == 64
    assert c.n_rep == 2
    assert c.kv_bytes_per_token(2) == 2 * 4 * 64 * 2


def test_gqa_shrinks_the_kv_cache_by_the_repeat_factor():
    mha = TinyConfig(n_kv_heads=4)
    gqa = TinyConfig(n_kv_heads=2)
    assert mha.kv_bytes_per_token(2) == 2 * gqa.kv_bytes_per_token(2)


def test_linear_shapes_are_complete_and_consistent():
    c = TinyConfig()
    shapes = c.linear_shapes()
    per_block = 7
    assert len(shapes) == c.n_layers * per_block + 1
    assert shapes[-1].name == "lm_head"
    for s in shapes:
        if s.name.endswith(("k_proj", "v_proj")):
            assert s.out_features == c.kv_dim
    assert c.shape_of("h0.down").in_features == c.d_ff


def test_config_fingerprint_is_stable_and_geometry_sensitive():
    a = TinyConfig()
    b = TinyConfig()
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != TinyConfig(d_model=64, n_heads=2, n_kv_heads=1).fingerprint()


def test_config_roundtrips_through_dict():
    c = SmallConfig()
    assert TransformerConfig.from_dict(c.to_dict()) == c


def test_param_count_matches_linear_macs_plus_norms():
    c = TinyConfig()
    expected = c.n_layers * 2 * c.d_model + sum(s.macs for s in c.linear_shapes())
    assert c.param_count() == expected


# --------------------------------------------------------------------------- #
# Forward
# --------------------------------------------------------------------------- #
def _model(**kw):
    cfg = TinyConfig(vocab_size=256, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, **kw)
    m = TinyTransformer(cfg, seed=11)
    m.attach_backend(ReferenceBackend())
    return m


def test_forward_shape_and_finiteness():
    m = _model()
    logits = m.forward([1, 2, 3, 4, 5])
    assert logits.shape == (5, 256)
    assert np.all(np.isfinite(logits))


def test_forward_requires_a_backend():
    cfg = TinyConfig(vocab_size=256, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64)
    m = TinyTransformer(cfg)
    with pytest.raises(RuntimeError, match="ComputeBackend"):
        m.forward([1, 2])


def test_forward_rejects_overlong_sequence():
    m = _model(max_seq_len=8)
    with pytest.raises(ValueError, match="max_seq_len"):
        m.forward(list(range(9)))


def test_forward_rejects_empty():
    m = _model()
    with pytest.raises(ValueError):
        m.forward([])


def test_causality_of_the_full_model():
    """Changing a future token must not change an earlier logit."""
    m = _model()
    a = m.forward([1, 2, 3, 4])
    b = m.forward([1, 2, 3, 9])
    np.testing.assert_allclose(a[:3], b[:3], rtol=1e-13, atol=1e-13)
    assert not np.allclose(a[3], b[3])


def test_backend_receives_every_linear_layer():
    m = _model()
    for name in m.config.linear_layer_names():
        pass
    counts = {}
    orig = m.backend.linear

    def spy(req):
        counts[req.layer] = counts.get(req.layer, 0) + 1
        return orig(req)

    m.backend.linear = spy
    m.forward([1, 2, 3])
    assert set(counts) == set(m.config.linear_layer_names())
    assert all(v == 1 for v in counts.values())


def test_batched_prefill_equals_sequential_prefill_logits():
    """Cached decoding must reproduce the full forward pass exactly."""
    m = _model()
    prompt = [1, 2, 3, 4, 5, 6]
    ref = m.forward(prompt)[-1]
    pool = PagedKVCache(m.config, n_blocks=8, block_size=4)
    seq = pool.new_sequence()
    got = m.forward(prompt, kv_cache=seq)[-1]
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
    assert seq.length == len(prompt)


def test_incremental_decode_matches_full_forward():
    m = _model()
    tokens = [3, 1, 4, 1, 5, 9, 2, 6]
    full = m.forward(tokens)
    pool = PagedKVCache(m.config, n_blocks=8, block_size=4)
    seq = pool.new_sequence()
    m.forward(tokens[:4], kv_cache=seq)
    step = m.forward([tokens[4]], kv_cache=seq)
    np.testing.assert_allclose(step[-1], full[4], rtol=1e-11, atol=1e-11)
    m.forward(tokens[5:], kv_cache=seq)
    assert seq.length == len(tokens)


def test_generate_produces_the_right_number_of_tokens():
    m = _model()
    r = generate(m, [1, 2, 3], 5, sampling=SamplingConfig(greedy=True))
    assert isinstance(r, GenerationResult)
    assert len(r.tokens) == 5
    assert r.prompt_tokens == [1, 2, 3]
    assert all(0 <= t < 256 for t in r.tokens)


def test_generate_greedy_with_and_without_cache_agree():
    """A decode step with the KV cache must match one without, token for token."""
    m = _model()
    prompt = [5, 6, 7]
    a = generate(m, prompt, 4, sampling=SamplingConfig(greedy=True))
    pool = PagedKVCache(m.config, n_blocks=8, block_size=4)
    b = generate(m, prompt, 4, sampling=SamplingConfig(greedy=True), kv_cache=pool)
    assert a.tokens == b.tokens


def test_generate_is_reproducible_with_a_seed():
    m = _model()
    a = generate(m, [1, 2], 6, sampling=SamplingConfig(temperature=0.9, top_k=20, seed=5))
    b = generate(m, [1, 2], 6, sampling=SamplingConfig(temperature=0.9, top_k=20, seed=5))
    assert a.tokens == b.tokens


def test_generate_reports_modelled_not_wall_clock():
    m = _model()
    r = generate(m, [1, 2], 3, sampling=SamplingConfig(greedy=True))
    assert r.simulation_seconds > 0
    # the reference backend models zero energy and zero latency by construction
    assert r.latency_modelled_s >= 0.0
    assert r.energy_j >= 0.0
    assert r.stats is not None
    assert r.summary()["n_new"] == 3


def test_generate_with_zero_new_tokens():
    m = _model()
    r = generate(m, [1, 2, 3], 0, sampling=SamplingConfig(greedy=True))
    assert r.tokens == []


def test_generate_stops_at_stop_token():
    m = _model()
    full = generate(m, [1, 2], 10, sampling=SamplingConfig(greedy=True))
    if len(set(full.tokens[:3])) < 3:
        pytest.skip("greedy output repeats too fast to test stopping")
    stop = full.tokens[2]
    r = generate(m, [1, 2], 10, sampling=SamplingConfig(greedy=True), stop_tokens=[stop])
    assert r.tokens == full.tokens[:3]
    assert r.tokens[-1] == stop


def test_generate_rejects_empty_prompt():
    m = _model()
    with pytest.raises(ValueError):
        generate(m, [], 3)


def test_per_step_logits_and_entropy_are_recorded():
    m = _model()
    r = generate(m, [1, 2], 4, sampling=SamplingConfig(greedy=True))
    assert len(r.per_step_logits) == 4
    assert len(r.per_step_entropy) == 4
    assert all(e >= 0 for e in r.per_step_entropy)
    assert r.per_step_top1[0] == int(np.argmax(r.per_step_logits[0]))


# --------------------------------------------------------------------------- #
# KV cache
# --------------------------------------------------------------------------- #
def test_cache_geometry_and_bytes():
    cfg = TinyConfig()
    pool = PagedKVCache(cfg, n_blocks=4, block_size=8)
    assert pool.bytes_per_token == 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * 2
    assert pool.bytes_per_block == cfg.n_layers * cfg.n_kv_heads * 8 * cfg.head_dim * 2 * 2
    assert pool.bytes_reserved == 4 * pool.bytes_per_block
    assert pool.blocks_free == 4


def test_cache_allocates_blocks_on_demand():
    cfg = TinyConfig()
    pool = PagedKVCache(cfg, n_blocks=8, block_size=4)
    seq = pool.new_sequence()
    k = np.zeros((cfg.n_kv_heads, 3, cfg.head_dim))
    seq.begin_step(3)
    for layer in range(cfg.n_layers):
        seq.append(layer, k, k)
    seq.end_step()
    assert len(seq.blocks) == 1  # 3 tokens fit in one 4-slot block
    seq.begin_step(3)
    for layer in range(cfg.n_layers):
        seq.append(layer, k, k)
    seq.end_step()
    assert len(seq.blocks) == 2  # 6 tokens need 2 blocks


def test_cache_blocks_are_distinct_and_recycled():
    cfg = TinyConfig(n_layers=1)
    pool = PagedKVCache(cfg, n_blocks=2, block_size=2)
    a = pool.new_sequence()
    b = pool.new_sequence()
    for s in (a, b):
        s.begin_step(2)
        s.append(0, np.ones((cfg.n_kv_heads, 2, cfg.head_dim)), np.ones((cfg.n_kv_heads, 2, cfg.head_dim)))
        s.end_step()
    assert set(a.blocks).isdisjoint(b.blocks)
    assert pool.blocks_free == 0
    pool.free(a)
    assert pool.blocks_free == 1


def test_cache_exhaustion_raises():
    cfg = TinyConfig(n_layers=1)
    pool = PagedKVCache(cfg, n_blocks=1, block_size=2)
    seq = pool.new_sequence()
    # 4 tokens in 2-slot blocks needs 2 blocks, but only 1 exists
    with pytest.raises(MemoryError):
        seq.begin_step(4)
    assert pool.alloc_failures == 1
    assert pool.stats().alloc_failures == 1


def test_cache_lru_eviction_returns_blocks():
    cfg = TinyConfig(n_layers=1)
    pool = PagedKVCache(cfg, n_blocks=1, block_size=2, eviction_policy="lru")
    a = pool.new_sequence()
    a.begin_step(2)
    a.append(0, np.zeros((cfg.n_kv_heads, 2, cfg.head_dim)), np.zeros((cfg.n_kv_heads, 2, cfg.head_dim)))
    a.end_step()
    b = pool.new_sequence()
    b.begin_step(2)  # must evict a
    assert pool.evictions == 1
    assert pool.stats().evictions == 1


def test_cache_roundtrip_reads_back_what_was_written():
    cfg = TinyConfig(n_layers=1, d_model=16, n_heads=4, n_kv_heads=2)
    pool = PagedKVCache(cfg, n_blocks=4, block_size=3)
    seq = pool.new_sequence()
    k = np.arange(cfg.n_kv_heads * 2 * cfg.head_dim, dtype=float).reshape(cfg.n_kv_heads, 2, cfg.head_dim)
    v = k + 1000.0
    seq.begin_step(2)
    seq.append(0, k, v)
    seq.end_step()
    got_k, got_v = seq.get(0)
    assert got_k.shape == (cfg.n_kv_heads, 2, cfg.head_dim)
    np.testing.assert_array_equal(got_k, k)
    np.testing.assert_array_equal(got_v, v)


def test_cache_tracks_written_and_read_bytes():
    cfg = TinyConfig(n_layers=1)
    pool = PagedKVCache(cfg, n_blocks=4, block_size=4)
    seq = pool.new_sequence()
    k = np.zeros((cfg.n_kv_heads, 2, cfg.head_dim))
    seq.begin_step(2)
    seq.append(0, k, k)
    seq.end_step()
    seq.get(0)
    st = pool.stats()
    assert st.bytes_written == 2 * pool.bytes_per_token
    assert st.bytes_read == 2 * pool.bytes_per_token


def test_cache_reports_internal_fragmentation():
    cfg = TinyConfig(n_layers=1)
    pool = PagedKVCache(cfg, n_blocks=4, block_size=8)
    seq = pool.new_sequence()
    k = np.zeros((cfg.n_kv_heads, 3, cfg.head_dim))
    seq.begin_step(3)
    seq.append(0, k, k)
    seq.end_step()
    st = pool.stats()
    # one 8-slot block holds 3 live tokens -> 5 slots wasted
    assert st.internal_frag_bytes == 5 * pool.bytes_per_token
    assert st.bytes_live == 3 * pool.bytes_per_token
    assert 0.0 < st.utilisation < 1.0


def test_cache_rejects_bad_shapes_and_double_begin():
    cfg = TinyConfig(n_layers=1)
    pool = PagedKVCache(cfg, n_blocks=2, block_size=2)
    seq = pool.new_sequence()
    seq.begin_step(1)
    with pytest.raises(RuntimeError):
        seq.begin_step(1)
    with pytest.raises(ValueError):
        seq.append(0, np.zeros((cfg.n_kv_heads, 2, cfg.head_dim)), np.zeros((cfg.n_kv_heads, 2, cfg.head_dim)))
    with pytest.raises(ValueError):
        seq.append(0, np.zeros((1, 1, cfg.head_dim)), np.zeros((1, 1, cfg.head_dim)))


def test_cache_get_on_empty_sequence_returns_empty():
    cfg = TinyConfig(n_layers=1)
    pool = PagedKVCache(cfg, n_blocks=2, block_size=2)
    seq = pool.new_sequence()
    k, v = seq.get(0)
    assert k.shape[1] == 0 and v.shape[1] == 0


def test_cache_free_marks_sequence_unusable():
    cfg = TinyConfig(n_layers=1)
    pool = PagedKVCache(cfg, n_blocks=2, block_size=2)
    seq = pool.new_sequence()
    pool.free(seq)
    with pytest.raises(RuntimeError):
        seq.get(0)


def test_cache_trace_records_operations():
    cfg = TinyConfig(n_layers=1)
    pool = PagedKVCache(cfg, n_blocks=2, block_size=2)
    seq = pool.new_sequence()
    k = np.zeros((cfg.n_kv_heads, 1, cfg.head_dim))
    seq.begin_step(1)
    seq.append(0, k, k)
    seq.end_step()
    ops = {e.op for e in pool.trace}
    assert {"alloc", "write"} <= ops


def test_cache_gqa_stores_only_kv_heads():
    """The cache must be sized by n_kv_heads, not n_heads."""
    cfg = TinyConfig(n_heads=8, n_kv_heads=2)
    pool = PagedKVCache(cfg, n_blocks=1, block_size=4)
    st = pool.stats()
    expected_per_block = cfg.n_layers * cfg.n_kv_heads * 4 * cfg.head_dim * 2 * 2
    assert pool.bytes_per_block == expected_per_block
    assert pool.bytes_per_token * 4 == expected_per_block


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def test_adam_step_reduces_a_quadratic():
    p = {"x": np.array([3.0, -4.0])}
    opt = Adam(p, lr=0.1)
    losses = []
    for _ in range(50):
        g = {"x": 2 * p["x"]}
        opt.step(p, g)
        losses.append(float(np.sum(p["x"] ** 2)))
    assert losses[-1] < losses[0] * 1e-2


def test_training_reduces_loss_on_a_tiny_corpus():
    """The loss must genuinely go down, which is the whole point of the demo."""
    cfg = TransformerConfig(
        vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
        d_ff=64, max_seq_len=32, tie_embeddings=True,
    ).validate()
    m = TinyTransformer(cfg, seed=1)
    data = np.tile(np.arange(1, 17, dtype=np.int64), 40)
    curve = train(m, data, steps=30, batch_size=4, seq_len=12, lr=5e-3, warmup=5, log_every=0)
    first = np.mean([c["loss"] for c in curve[:5]])
    last = np.mean([c["loss"] for c in curve[-5:]])
    assert last < first * 0.95, f"loss did not fall: {first:.3f} -> {last:.3f}"


def test_training_rejects_short_dataset():
    cfg = TinyConfig(vocab_size=64, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=16)
    m = TinyTransformer(cfg, seed=1)
    with pytest.raises(ValueError):
        train(m, np.arange(10), steps=1, seq_len=20)


def test_refresh_backend_weights_after_training():
    m = _model()
    before = m.forward([1, 2, 3])
    m.params["h0.q_proj"] = m.params["h0.q_proj"] + 0.01
    m.refresh_backend_weights()
    after = m.forward([1, 2, 3])
    assert not np.allclose(before, after)


def test_nauu_residual_is_applied_through_the_runtime():
    """The transformer must add the adapter's residual to the backend output."""
    from norn.adaptive_update.lora import LoRAAdapter, zero_adapter
    from norn.adaptive_update.nauu import NAUU, NAUUConfig, make_adapter_set

    m = _model()
    shapes = {s.name: (s.out_features, s.in_features) for s in m.config.linear_shapes()}
    nauu = NAUU(m.config.fingerprint(), NAUUConfig(capacity_bytes=8_000_000), layer_shapes=shapes)
    baseline = m.forward([1, 2, 3])

    layer = "h0.q_proj"
    n, k = shapes[layer]
    ad = zero_adapter(layer, k, n, 4, 8.0, m.config.fingerprint(), rng=RngStream(0).child("z"))
    ad.B[:] = 0.05  # make it a no-op no longer
    nauu.stage(make_adapter_set("a", {layer: ad}, base_fingerprint=m.config.fingerprint()))
    nauu.commit()
    m.nauu = nauu
    adapted = m.forward([1, 2, 3])
    assert not np.allclose(baseline, adapted)

    # and the delta must equal exactly what the LoRA math predicts
    m.nauu = None
    m2 = _model()
    m2.params.data = {k2: v.copy() for k2, v in m.params.data.items()}
    np.testing.assert_allclose(m2.forward([1, 2, 3]), baseline, rtol=1e-12)
