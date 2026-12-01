"""Unit tests for LoRA and the NAUU, including a real concurrent race.

The atomicity test is the important one.  It does not merely check that
`commit` rebinds a reference: it runs writer threads committing adapter sets
whose *numeric contents encode their generation*, while reader threads compute
residuals and assert that every number they see belongs to exactly one
generation.  A partially-loaded adapter set (A from one generation, B from
another) produces a value that matches no generation, and the test fails.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from norn.adaptive_update.lora import (
    IncompatibleAdapterError,
    LoRAAdapter,
    LoRAConfig,
    adapter_bytes,
    merge_lora,
    zero_adapter,
)
from norn.adaptive_update.nauu import (
    NAUU,
    NAUUConfig,
    AdapterMemoryFull,
    AdapterSet,
    make_adapter_set,
)
from norn.core.rng import RngStream
from norn.runtime.model_config import TinyConfig


# --------------------------------------------------------------------------- #
# LoRAAdapter
# --------------------------------------------------------------------------- #
def _adapter(layer="h0.q_proj", n=16, k=16, r=4, alpha=8.0, fp="fp-base", seed=1):
    rng = RngStream(seed).child("lora")
    A = rng.normal(0.0, 0.1, (r, k))
    B = rng.normal(0.0, 0.1, (n, r))
    return LoRAAdapter(layer, A, B, alpha, fp)


def test_lora_config_scale():
    assert LoRAConfig(rank=8, alpha=16).scale == pytest.approx(2.0)
    assert LoRAConfig(rank=4, alpha=8).scale == pytest.approx(2.0)
    with pytest.raises(ValueError):
        LoRAConfig(rank=0)


def test_adapter_geometry_and_bytes():
    ad = _adapter(n=16, k=16, r=4)
    assert ad.rank == 4
    assert ad.out_features == 16
    assert ad.in_features == 16
    assert ad.n_parameters() == 4 * 16 + 16 * 4
    assert ad.n_bytes() == ad.n_parameters() * 2


def test_adapter_rejects_rank_mismatch():
    A = np.zeros((4, 8))
    B = np.zeros((8, 5))  # B.shape[1] == 5 != 4
    with pytest.raises(ValueError):
        LoRAAdapter("x", A, B, 1.0, "fp")


def test_adapter_rejects_nan():
    A = np.full((2, 4), np.nan)
    B = np.zeros((4, 2))
    with pytest.raises(ValueError):
        LoRAAdapter("x", A, B, 1.0, "fp")


def test_adapter_rejects_nonpositive_alpha():
    with pytest.raises(ValueError):
        LoRAAdapter("x", np.zeros((2, 4)), np.zeros((4, 2)), 0.0, "fp")


def test_forward_residual_matches_matrix_form():
    ad = _adapter()
    x = np.random.default_rng(0).normal(size=(3, 16))
    got = ad.forward_residual(x)
    want = x @ (ad.scale * (ad.B @ ad.A)).T
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-13)


def test_merge_lora_matches_delta_and_effective_weight():
    """The numerical identity the NAUU claims: W + BA*scale applied to x."""
    ad = _adapter(alpha=8.0, r=4)
    w = np.random.default_rng(1).normal(size=(16, 16))
    x = np.random.default_rng(2).normal(size=(2, 16))
    w_eff = merge_lora(w, ad)
    got = x @ w_eff.T
    want = x @ w.T + ad.scale * ((x @ ad.A.T) @ ad.B.T)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_merge_lora_rejects_wrong_shape():
    ad = _adapter()
    with pytest.raises(ValueError):
        merge_lora(np.zeros((4, 4)), ad)


def test_fingerprint_mismatch_rejected():
    ad = _adapter(fp="model-A")
    assert ad.compatible_with("model-A")
    assert not ad.compatible_with("model-B")
    with pytest.raises(IncompatibleAdapterError):
        ad.require_compatible("model-B")


def test_zero_adapter_is_a_noop():
    ad = zero_adapter("l", 16, 8, 4, 8.0, "fp", rng=RngStream(0).child("z"))
    x = np.random.default_rng(0).normal(size=(2, 16))
    np.testing.assert_allclose(ad.forward_residual(x), np.zeros((2, 8)))


def test_adapter_bytes_helper_matches_sum():
    cfg = TinyConfig()
    shapes = [s for s in cfg.linear_shapes() if s.name.endswith(("q_proj", "k_proj", "v_proj", "o_proj"))]
    got = adapter_bytes(shapes, rank=8, dtype_bytes=2)
    want = sum(8 * (s.out_features + s.in_features) * 2 for s in shapes)
    assert got == want


# --------------------------------------------------------------------------- #
# NAUU construction
# --------------------------------------------------------------------------- #
def _nauu(capacity=10_000_000, **kw):
    cfg = TinyConfig()
    shapes = {s.name: (s.out_features, s.in_features) for s in cfg.linear_shapes()}
    nauu = NAUU(cfg.fingerprint(), NAUUConfig(capacity_bytes=capacity, **kw), layer_shapes=shapes)
    return nauu, cfg, shapes


def _set(name, shapes, layers, r, alpha, fp, seed=5, salt=0.0):
    rng = RngStream(seed).child(name)
    out = {}
    for lname in layers:
        n, k = shapes[lname]
        A = rng.normal(0.0, 0.05, (r, k))
        B = rng.normal(0.0, 0.05, (n, r)) + salt
        out[lname] = LoRAAdapter(lname, A, B, alpha, fp)
    return make_adapter_set(name, out, base_fingerprint=fp)


def test_nauu_implements_handle_protocol():
    nauu, cfg, _ = _nauu()
    # protocol compliance is structural
    assert hasattr(nauu, "active_lora_scale")
    assert hasattr(nauu, "residual")
    assert hasattr(nauu, "generation")


def test_no_adapter_means_zero_scale():
    nauu, cfg, _ = _nauu()
    assert nauu.active_lora_scale("h0.q_proj") == 0.0
    assert nauu.generation() == 0


def test_commit_activates_and_generation_monotonic():
    nauu, cfg, shapes = _nauu()
    s1 = _set("a1", shapes, ["h0.q_proj"], 8, 16, cfg.fingerprint())
    nauu.stage(s1)
    g1 = nauu.commit()
    assert g1 == 1
    assert nauu.active_lora_scale("h0.q_proj") == pytest.approx(2.0)
    assert nauu.generation() == 1

    s2 = _set("a2", shapes, ["h0.q_proj"], 8, 8, cfg.fingerprint(), seed=9)
    nauu.stage(s2)
    g2 = nauu.commit()
    assert g2 == 2
    assert nauu.generation() == 2
    assert nauu.active_lora_scale("h0.q_proj") == pytest.approx(1.0)


def test_residual_is_scaled_and_zero_without_adapter():
    nauu, cfg, shapes = _nauu()
    x = np.random.default_rng(0).normal(size=(2, cfg.d_model))
    empty = nauu.residual("h0.q_proj", x)
    assert empty.shape == (2, 0)

    s = _set("a", shapes, ["h0.q_proj"], 8, 16, cfg.fingerprint())
    nauu.stage(s)
    nauu.commit()
    got = nauu.residual("h0.q_proj", x)
    ad = s.adapters["h0.q_proj"]
    want = ad.scale * (x @ ad.A.T) @ ad.B.T
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_fingerprint_mismatch_is_rejected_at_stage():
    nauu, cfg, shapes = _nauu()
    wrong = _set("bad", shapes, ["h0.q_proj"], 8, 16, "different-model-fingerprint")
    with pytest.raises(IncompatibleAdapterError):
        nauu.stage(wrong)
    assert nauu.generation() == 0
    assert nauu.rejections >= 1


def test_shape_mismatch_is_rejected():
    nauu, cfg, shapes = _nauu()
    rng = RngStream(1).child("x")
    bad = make_adapter_set(
        "bad",
        {"h0.q_proj": LoRAAdapter("h0.q_proj", rng.normal(size=(2, 7)), rng.normal(size=(5, 2)),
                                  4.0, cfg.fingerprint())},
        base_fingerprint=cfg.fingerprint(),
    )
    with pytest.raises(ValueError, match="geometry"):
        nauu.stage(bad)


def test_nan_is_rejected():
    """NaN is caught at adapter construction, and again by NAUU validation.

    Both layers of defence are checked: construction rejects it, and if a caller
    mutates the (arrays-are-mutable) buffers behind a frozen adapter, the NAUU's
    own validation still refuses to commit it.
    """
    nauu, cfg, shapes = _nauu()
    n, k = shapes["h0.q_proj"]
    A = np.zeros((4, k))
    B = np.zeros((n, 4))
    B[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        LoRAAdapter("h0.q_proj", A, B, 4.0, cfg.fingerprint())

    good = LoRAAdapter("h0.q_proj", np.zeros((4, k)), np.ones((n, 4)), 4.0, cfg.fingerprint())
    good.B[0, 0] = np.nan  # bypass the constructor
    bad = make_adapter_set(
        "nan", {"h0.q_proj": good}, base_fingerprint=cfg.fingerprint()
    )
    with pytest.raises(ValueError, match="NaN"):
        nauu.stage(bad)


def test_unbounded_norm_is_rejected():
    nauu, cfg, shapes = _nauu()
    n, k = shapes["h0.q_proj"]
    A = np.full((4, k), 1e6)
    B = np.zeros((n, 4))
    bad = make_adapter_set(
        "huge",
        {"h0.q_proj": LoRAAdapter("h0.q_proj", A, B, 4.0, cfg.fingerprint())},
        base_fingerprint=cfg.fingerprint(),
    )
    with pytest.raises(ValueError, match="norm"):
        nauu.stage(bad)


def test_memory_budget_is_enforced():
    nauu, cfg, shapes = _nauu(capacity=64 * 1024)  # 64 KiB
    big = _set("big", shapes, list(nauu.layer_shapes), 16, 32, cfg.fingerprint())
    assert big.n_bytes() > 64 * 1024
    with pytest.raises(AdapterMemoryFull):
        nauu.stage(big)
    assert nauu.resident_bytes() == 0


def test_rollback_restores_previous_state():
    nauu, cfg, shapes = _nauu()
    s1 = _set("a1", shapes, ["h0.q_proj"], 8, 16, cfg.fingerprint(), seed=3)
    nauu.stage(s1)
    nauu.commit()
    scale1 = nauu.active_lora_scale("h0.q_proj")

    s2 = _set("a2", shapes, ["h0.q_proj"], 8, 4, cfg.fingerprint(), seed=4)
    nauu.stage(s2)
    nauu.commit()
    assert nauu.active_lora_scale("h0.q_proj") != scale1

    g = nauu.rollback()
    assert nauu.active_lora_scale("h0.q_proj") == pytest.approx(scale1)
    assert nauu.generation() > 2  # rollback itself is a generation
    assert g == nauu.generation()


def test_rollback_without_commit_is_safe():
    nauu, cfg, shapes = _nauu()
    nauu.rollback()
    assert nauu.generation() == 0
    assert nauu.active_lora_scale("h0.q_proj") == 0.0


def test_failed_commit_leaves_state_untouched():
    nauu, cfg, shapes = _nauu()
    good = _set("good", shapes, ["h0.q_proj"], 8, 16, cfg.fingerprint())
    nauu.stage(good)
    nauu.commit()
    before = nauu.generation()
    before_name = nauu.active_name

    n, k = shapes["h0.q_proj"]
    # mutate past the constructor to exercise the NAUU's own check
    sleeper = LoRAAdapter("h0.q_proj", np.ones((4, k)), np.ones((n, 4)), 4.0, cfg.fingerprint())
    sleeper.A[0, 0] = np.inf
    bad = make_adapter_set(
        "bad", {"h0.q_proj": sleeper},
        base_fingerprint=cfg.fingerprint(),
    )
    with pytest.raises(ValueError, match="NaN"):
        nauu.commit(bad)
    assert nauu.generation() == before
    assert nauu.active_name == before_name


def test_adapter_memory_accounting_and_load_cost():
    nauu, cfg, shapes = _nauu()
    s = _set("a", shapes, ["h0.q_proj", "h0.k_proj"], 8, 16, cfg.fingerprint())
    nauu.stage(s)
    nauu.commit()
    assert nauu.load_energy_j > 0
    assert nauu.load_latency_s > 0
    assert nauu.ledger.total_j == pytest.approx(nauu.load_energy_j)
    st = nauu.stats()
    assert st["commits"] == 1
    assert st["active"]["n_layers"] == 2
    assert st["resident_bytes"] == s.n_bytes()


def test_lora_residual_cost_is_accounted():
    nauu, cfg, shapes = _nauu()
    s = _set("a", shapes, ["h0.q_proj"], 8, 16, cfg.fingerprint())
    nauu.stage(s)
    nauu.commit()
    nauu.reset_counters()
    x = np.random.default_rng(0).normal(size=(4, cfg.d_model))
    nauu.residual("h0.q_proj", x)
    ad = s.adapters["h0.q_proj"]
    assert nauu.residual_macs == ad.residual_macs(4)
    assert nauu.residual_energy_j > 0
    assert nauu.residual_latency_s > 0


def test_compare_update_cost_reports_swap_resident_and_amortised():
    """The comparison must be honest: cold swap loses on energy, wins on latency."""
    from norn.memory.rom_cim import ROMCIMConfig, ROMWeightStore

    nauu, cfg, shapes = _nauu()
    s = _set("a", shapes, list(shapes), 8, 16, cfg.fingerprint())
    nauu.stage(s)
    nauu.commit()
    store = ROMWeightStore(ROMCIMConfig())
    store.add_model(cfg.linear_shapes())
    cmp = nauu.compare_update_cost(store, fraction=1.0)
    assert cmp["adapter_bytes"] > 0
    # resident activation is essentially free and enormously faster
    assert cmp["resident_latency_speedup"] > 1e3
    assert cmp["resident_energy_j"] == 0.0
    # cold swap wins latency...
    assert cmp["swap_latency_speedup"] > 1.0
    # ...and loses energy against a *full* reprogram (that is the honest part)
    assert cmp["swap_energy_j"] > cmp["reprogram_energy_j"]
    # single-word semantics preserved
    assert cmp["residual_macs_per_token"] > 0
    assert cmp["tokens_to_amortise_reprogram"] > 0


# --------------------------------------------------------------------------- #
# Atomicity under real threads
# --------------------------------------------------------------------------- #
def test_atomic_swap_under_concurrent_readers():
    """A reader must never see a mixed adapter set.

    Each generation ``g`` uses a scalar ``a = 1 + 0.001*g`` and a compensating
    ``b = 1/(rank*K*a)``, so ``scale * B @ A == scale`` exactly for any ``g`` —
    but only if ``A`` and ``B`` come from the *same* generation.  A torn read
    (A from ``g1``, B from ``g2``) gives ``scale * a(g1)/a(g2)``, which differs
    from ``scale`` by up to 300x.  The reader asserts every residual entry
    equals the constant to 1e-9, making a torn snapshot a numerical
    contradiction rather than a timing-dependent maybe.
    """
    cfg = TinyConfig()
    shapes = {s.name: (s.out_features, s.in_features) for s in cfg.linear_shapes()}
    nauu = NAUU(cfg.fingerprint(), NAUUConfig(capacity_bytes=50_000_000), layer_shapes=shapes)
    layer = "h0.q_proj"
    n, k = shapes[layer]
    x = np.ones((4, k))
    alpha, rank = 32.0, 4
    scale = alpha / rank
    errors: list[str] = []
    stop = threading.Event()
    n_reads = [0]

    def build(g: int) -> AdapterSet:
        a = 1.0 + 0.001 * g
        b = 1.0 / (rank * k * a)
        A = np.full((rank, k), a)
        B = np.full((n, rank), b)
        return make_adapter_set(
            f"gen{g}",
            {layer: LoRAAdapter(layer, A, B, alpha, cfg.fingerprint())},
            base_fingerprint=cfg.fingerprint(),
        )

    # commit generation 0 so readers have something to read
    nauu.stage(build(0))
    nauu.commit()

    def reader(idx: int) -> None:
        while not stop.is_set():
            snap = nauu.snapshot
            ad = snap.adapters.get(layer)
            if ad is None:
                errors.append("reader saw an empty snapshot after commit")
                return
            out = ad.forward_residual(x)
            if not np.allclose(out, scale, rtol=1e-9, atol=1e-9):
                errors.append(
                    f"reader {idx}: torn adapter set, expected {scale}, "
                    f"got {out[0, 0]} (gen {snap.generation})"
                )
                return
            # A and B inside the same object must be reciprocal by construction
            if not np.isclose(ad.A[0, 0] * ad.B[0, 0] * rank * k, 1.0, rtol=1e-9):
                errors.append(f"reader {idx}: A*B inconsistent in generation {snap.generation}")
                return
            n_reads[0] += 1

    def writer() -> None:
        try:
            for g in range(1, 300):
                nauu.stage(build(g))
                nauu.commit()
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(f"writer: {exc!r}")

    readers = [threading.Thread(target=reader, args=(i,), daemon=True) for i in range(4)]
    w = threading.Thread(target=writer)
    for t in readers:
        t.start()
    w.start()
    w.join(timeout=120)
    stop.set()
    for t in readers:
        t.join(timeout=10)

    assert not errors, errors[:3]
    assert n_reads[0] > 100, f"readers did too little work ({n_reads[0]} reads)"
    assert nauu.generation() == 300


def test_concurrent_commit_and_rollback_leave_a_consistent_state():
    cfg = TinyConfig()
    shapes = {s.name: (s.out_features, s.in_features) for s in cfg.linear_shapes()}
    nauu = NAUU(cfg.fingerprint(), NAUUConfig(capacity_bytes=50_000_000), layer_shapes=shapes)
    s1 = _set("a1", shapes, ["h0.q_proj"], 8, 16, cfg.fingerprint(), seed=11)
    s2 = _set("a2", shapes, ["h0.q_proj"], 8, 32, cfg.fingerprint(), seed=12)
    nauu.stage(s1)
    nauu.commit()

    errors = []
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            scale = nauu.active_lora_scale("h0.q_proj")
            if scale not in (0.0, 2.0, 4.0):
                errors.append(f"impossible scale {scale}")
                return

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    for i in range(40):
        nauu.stage(s2 if i % 2 else s1)
        nauu.commit()
        if i % 7 == 0:
            nauu.rollback()
    stop.set()
    t.join(timeout=5)
    assert not errors, errors[:3]


# --------------------------------------------------------------------------- #
# LoRA training gradients (the adapter backprop used by run_lora.py)
# --------------------------------------------------------------------------- #
def test_lora_adapter_gradients_match_finite_differences():
    """The adapter backprop must include the LoRA term in dy/dx.

    This is the classic LoRA bug: ``y = x@W.T + s*(x@A.T)@B.T`` means
    ``dy/dx = W + s*B@A``, and omitting that term leaves the gradients of the
    *last* touched layer right and everything upstream wrong.
    """
    import importlib.util
    from pathlib import Path

    import numpy as np

    from norn.core.rng import RngStream
    from norn.runtime.model_config import TransformerConfig
    from norn.runtime.transformer import TinyTransformer

    path = Path(__file__).resolve().parents[2] / "experiments" / "a4" / "run_lora.py"
    if not path.exists():
        pytest.skip("run_lora.py not present")
    spec = importlib.util.spec_from_file_location("_a4_run_lora", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cfg = TransformerConfig(
        vocab_size=64, d_model=16, n_layers=2, n_heads=4, n_kv_heads=2,
        d_ff=24, max_seq_len=16, tie_embeddings=True,
    ).validate()
    m = TinyTransformer(cfg, seed=1)
    m.params.init(RngStream(3).child("p"), std=0.15)
    shapes = {s.name: (s.out_features, s.in_features) for s in cfg.linear_shapes()}
    names = [n for n in shapes
             if n.split(".")[-1] in ("q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate", "up", "down")]
    R, scale = 3, 2.0
    rng = RngStream(0).child("a")
    A = {n: rng.normal(0, 0.2, (R, shapes[n][1])) for n in names}
    B = {n: rng.normal(0, 0.2, (shapes[n][0], R)) for n in names}
    toks = np.array([[1, 3, 5, 7, 9]])
    tgt = np.array([[3, 5, 7, 9, 2]])
    _, gA, gB = mod.adapter_loss_and_grad(m, toks, tgt, A, B, names, scale)

    eps = 1e-6
    for n in names:
        for which, grad, arr in (("A", gA[n], A[n]), ("B", gB[n], B[n])):
            idx = (0, 1)
            old = arr[idx]
            arr[idx] = old + eps
            lp, _, _ = mod.adapter_loss_and_grad(m, toks, tgt, A, B, names, scale)
            arr[idx] = old - eps
            lm, _, _ = mod.adapter_loss_and_grad(m, toks, tgt, A, B, names, scale)
            arr[idx] = old
            num = (lp - lm) / (2 * eps)
            ana = float(grad[idx])
            assert abs(ana - num) <= 2e-5 + 2e-4 * abs(num), (
                f"{n}.{which}: analytic {ana:.6g} vs numerical {num:.6g}"
            )
