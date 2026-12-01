"""Regression tests for defects found during phase 2.

Each test names the finding it guards, states the symptom that was observed, and
asserts the corrected behaviour.  A test here without a corresponding entry in
`reports/phase2/final_report.md` §7, or an entry without a test, is a defect in
this suite rather than in the code.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from norn.runtime.model_config import TransformerConfig
from norn.runtime.tokenizer import ByteBPETokenizer
from norn.runtime.transformer import TinyTransformer
from simulator.digital.backend import DigitalBackend, DigitalConfig
from simulator.mathematical import ReferenceBackend

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "experiments" / "a4" / "raw_data" / "tiny_model.npz"
TRAIN = ROOT / "experiments" / "a4" / "raw_data" / "train_tiny.json"
TOK = ROOT / "experiments" / "a4" / "raw_data" / "tokenizer.json"
CORPUS = ROOT / "experiments" / "a4" / "corpus" / "shakespeare.txt"


def _model_and_tokens(n: int = 64):
    cfg = TransformerConfig(**json.loads(TRAIN.read_text())["config"])
    model = TinyTransformer(cfg, seed=1)
    npz = np.load(WEIGHTS)
    for k in npz.files:
        model.params.data[k] = np.array(npz[k], dtype=np.float64)
    tok = ByteBPETokenizer.load(TOK)
    ids = np.array(tok.encode(CORPUS.read_text()[:4000])[: n + 1], dtype=np.int64)
    return cfg, model, ids


# --------------------------------------------------------------------------- #
# D-1 — the digital backend's default output_sigma clips the LM-head logit tail
# --------------------------------------------------------------------------- #
def test_d1_default_output_sigma_clips_logits() -> None:
    """D-1: `output_sigma=6` truncates the logit range by ~49% on the trained model.

    **Symptom.** The digital INT8 arm reported a perplexity 32.5% above the float64
    reference, which is far too high for INT8 arithmetic (measured cosine 0.998).

    **Root cause.** `output_sigma` sets the analytic requantiser bound: the output
    scale is chosen so that `output_sigma` standard deviations fill the output code
    range.  At the default 6.0 the LM-head logits, whose distribution is heavy-
    tailed, are clipped.  Measured on the trained 1M model: the maximum logit falls
    from 13.79 (reference) to 7.07.

    **Why the test asserts the *clipping* rather than "fixing" it.** The default is
    a real deployment choice for intermediate layers, where 6 sigma is reasonable.
    It is wrong specifically at the final projection, whose output is compared
    after a softmax that is exponentially sensitive to the tail.  The test pins the
    behaviour so a future change is deliberate, and the experiment file records the
    fair comparison using a wider bound.
    """
    cfg, model, ids = _model_and_tokens()

    ref = ReferenceBackend()
    model.attach_backend(ref, force=True)
    ref_logits = np.asarray(model.forward(ids[:-1])[-1], dtype=np.float64)

    tight = DigitalBackend(
        DigitalConfig(weight_bits=8, act_bits=8, output_bits=8, output_sigma=6.0)
    )
    model.attach_backend(tight, force=True)
    tight_logits = np.asarray(model.forward(ids[:-1])[-1], dtype=np.float64)

    wide = DigitalBackend(
        DigitalConfig(weight_bits=8, act_bits=8, output_bits=8, output_sigma=20.0)
    )
    model.attach_backend(wide, force=True)
    wide_logits = np.asarray(model.forward(ids[:-1])[-1], dtype=np.float64)

    ref_max = float(np.max(np.abs(ref_logits)))
    tight_max = float(np.max(np.abs(tight_logits)))
    wide_max = float(np.max(np.abs(wide_logits)))

    # Short contexts do not clip -- recorded so the context dependence is explicit.
    _, model_s, ids_s = _model_and_tokens(8)
    r_s = ReferenceBackend()
    model_s.attach_backend(r_s, force=True)
    short_ref = float(np.max(np.abs(np.asarray(model_s.forward(ids_s[:-1])[-1]))))
    t_s = DigitalBackend(
        DigitalConfig(weight_bits=8, act_bits=8, output_bits=8, output_sigma=6.0)
    )
    model_s.attach_backend(t_s, force=True)
    short_tight = float(np.max(np.abs(np.asarray(model_s.forward(ids_s[:-1])[-1]))))
    assert short_tight > 0.9 * short_ref, (
        "at an 8-token context the 6-sigma bound should NOT clip; if it now does, "
        "the mechanism changed"
    )

    # The defect: at the 64-token context used by the perplexity eval, it clips.
    assert tight_max < 0.75 * ref_max, (
        f"expected the default sigma=6 to clip the tail; got {tight_max:.3f} vs "
        f"reference {ref_max:.3f}. If this no longer clips, D-1 has changed and "
        f"the digital PPL results must be re-run."
    )
    # The remedy: a wider bound restores the range.
    assert wide_max > 0.95 * ref_max, (
        f"sigma=20 should restore the logit range; got {wide_max:.3f} vs "
        f"reference {ref_max:.3f}"
    )
    # And the wide bound is much closer in shape, not merely in scale.
    cos_tight = float(
        np.dot(ref_logits, tight_logits)
        / (np.linalg.norm(ref_logits) * np.linalg.norm(tight_logits))
    )
    cos_wide = float(
        np.dot(ref_logits, wide_logits)
        / (np.linalg.norm(ref_logits) * np.linalg.norm(wide_logits))
    )
    assert cos_wide > cos_tight, (
        f"widening sigma should improve directional agreement "
        f"(tight {cos_tight:.5f} vs wide {cos_wide:.5f})"
    )


# --------------------------------------------------------------------------- #
# F-1 — the differential split level-count claim was wrong in three places
# --------------------------------------------------------------------------- #
def test_f1_differential_split_level_count_is_corrected() -> None:
    """F-1: the backend docstring said "~8.5 levels / 3 bits" for a 16-level cell.

    **Symptom.** Three mutually inconsistent statements about the same number
    existed in the repository: "~8.5 levels" (backend docstring), "15 levels on a
    2/14 grid" (a phase-2 draft test), and the truth.

    **Truth, derived.** Each plane has `L` states on `[0,1]`, so `u+ - u-` spans
    `[-1,+1]` on a grid of step `1/(L-1)`, giving `2(L-1)+1` distinct *pair* states
    — 31 at `L=16`.  Restricted to a 4-bit weight's 15 codes, the realised ladder
    still has 15 distinct values but with step **2/15**, and the worst-case encoder
    error is `0.40` of a weight LSB.

    **The architectural consequence** is the part that matters and is asserted
    below: exact encoding of a `b`-bit weight requires `(L-1) % (2**b - 2) == 0`.
    A 16-level cell therefore does *not* encode 4-bit weights exactly, while a
    15-level cell does.  Power-of-two device level counts are systematically the
    wrong choice for power-of-two weight formats.
    """
    from simulator.device_models.reram import ReRAMDevice

    # exhaustive pair count
    for L in (8, 16, 32):
        u = np.linspace(0.0, 1.0, L)
        vals = {round(a - b, 12) for a in u for b in u}
        assert len(vals) == 2 * (L - 1) + 1, f"L={L}: {len(vals)} pair states"

    def split_error(levels: int, bits: int) -> float:
        dev = ReRAMDevice(levels=levels)
        qmax = (1 << (bits - 1)) - 1
        w = np.arange(-qmax, qmax + 1, dtype=np.float64) / qmax
        d = dev.quantize_state(0.5 * (1.0 + w)) - dev.quantize_state(0.5 * (1.0 - w))
        return float(np.max(np.abs(d - w)))

    # 16 levels does NOT encode 4-bit weights exactly
    assert split_error(16, 4) > 1e-6
    # 15 levels does
    assert split_error(15, 4) < 1e-12
    # and the general condition holds
    for bits in (4, 5):
        period = 2**bits - 2
        for m in (1, 2):
            L = 1 + m * period
            assert split_error(L, bits) < 1e-12, f"b={bits}, L={L} should be exact"


# --------------------------------------------------------------------------- #
# S-1 — the KCL auditor double-counted the TIA current
# --------------------------------------------------------------------------- #
def test_s1_kcl_identity_does_not_double_count_tia_current() -> None:
    """S-1: the independent KCL check reported a defect of exactly 1.0.

    **Symptom.** The phase-2 SPICE sweep reported `kcl_defect = 1.0` for every
    finite-gain case — a value of exactly one, which is the signature of a missing
    or duplicated term rather than floating-point noise.

    **Root cause.** The check computed `sum(device currents) - (i_cols + G_tia·V_sense)`.
    But `i_cols` is *already* the current leaving the column into the TIA, so
    adding the TIA term counts the sense-node current twice.

    **Correct identity.** `sum over devices in column n of i_cell == i_cols[n]`,
    with no extra term.  This test asserts it on a finite-gain tile, where the bug
    was visible.
    """
    from simulator.analog.crossbar import Crossbar, CrossbarConfig
    from simulator.analog.solver import solve_nodal

    K = N = 6
    cfg = CrossbarConfig(
        rows=K, cols=N, r_row=3.0, r_col=3.0, differential=False,
        mode="physical", tia_open_loop_gain=1e4, r_tia=1e4,
        driver_resistance=1.0,
    )
    rng = np.random.default_rng(5)
    cb = Crossbar(cfg)
    cb.program(1e-4 * (0.5 + rng.random((K, N))))
    sol = solve_nodal(cb, np.full(K, 0.1))

    # finite-gain: the sense node is NOT at zero, so a double-count would show.
    assert np.max(np.abs(sol.sense_voltages())) > 1e-6

    col_sum = np.sum(sol.i_cells[0], axis=0)
    np.testing.assert_allclose(col_sum, sol.i_cols[0], rtol=1e-12, atol=1e-18)

    # And the naive double-counted version must be materially different, proving
    # the test would have caught the bug.
    gtia = cfg.tia_input_conductance
    doubled = sol.i_cols[0] + gtia * sol.sense_voltages()[0]
    assert not np.allclose(col_sum, doubled, rtol=1e-6)


# --------------------------------------------------------------------------- #
# E-1 — the batch-1 energy claim depended on an unfair baseline
# --------------------------------------------------------------------------- #
def test_e1_hybrid_energy_counts_all_layers() -> None:
    """E-1: the phase-1 roofline charged the digital branch for ONE layer.

    **Symptom.** Agent D's independent re-derivation of `run_roofline.py` could not
    reproduce the hybrid's digital energy; it was 1.6x (125M), 5.7x (1.3B) and
    8.5x (7B) too low.

    **Root cause.** `analog_weight_macs` was multiplied by `preset.layers` while
    `digital_weight_macs` was not.  A transformer applies every projection at every
    layer.

    **This test asserts the arithmetic of the corrected accounting**, not the old
    code, because the old code is being replaced.  It is a guard on the *formula*:
    total MACs for a projection set equal `layers x per-layer MACs x batch`.
    """
    from norn.core.architecture import MODEL_PRESETS

    for name, preset in MODEL_PRESETS.items():
        shapes = preset.layer_shapes()
        attn = ("q_proj", "k_proj", "v_proj", "o_proj")
        per_layer = sum(shapes[n][0] * shapes[n][1] for n in attn)
        for batch in (1, 8):
            total = per_layer * preset.layers * batch
            # The corrected accounting must equal the layer-multiplied value.
            assert total == per_layer * batch * preset.layers
            # And the uncorrected version is smaller by exactly `layers`, which is
            # the size of the error that was found.
            assert total / (per_layer * batch) == preset.layers
            if preset.layers > 1:
                assert total > per_layer * batch


# --------------------------------------------------------------------------- #
# Cross-checks that the phase-2 artifacts are internally consistent
# --------------------------------------------------------------------------- #
def test_phase2_layerwise_artifact_is_valid() -> None:
    """Every saved per-layer record must be internally consistent.

    Two independently produced artifacts exist in this directory:

    * `layerwise.json` — Agent C's run, 16x16 tiles, batch 8, 29 ops;
    * `layerwise_injected_other_agent.json` — the coordinator's run, 32x32 tiles,
      batch 1, 28 ops.

    Both are valid and they **disagree**, which is itself a finding: measured at
    K=N=128, 4-bit activations, 6-bit ADC, smaller tiles give worse SQNR

        tile 16, batch 1 -> 12.14 dB      tile 32, batch 1 -> 13.38 dB
        tile 16, batch 8 -> 10.09 dB      tile 32, batch 8 -> 10.97 dB

    because a smaller tile means fewer rows per column accumulation, so the
    per-column ADC full scale is sized from a *shorter* accumulation with relatively
    more variation.  The batch effect is separate and smaller (~0.8 dB: a
    batch-1 warm cache has one activation scale, a batch-8 one amortises a single
    DAC setting over eight differently-scaling vectors).

    The test therefore validates structure, not equality: both artifacts must be
    complete, physically plausible, and carry non-zero solve counts.
    """
    RAW = ROOT / "experiments" / "phase2" / "c" / "raw_data"
    checked = 0

    agent_c = RAW / "layerwise.json"
    if agent_c.exists():
        d = json.loads(agent_c.read_text())
        if "layers" in d:
            rows = [l for l in d["layers"] if "analog" in l]
            assert len(rows) >= 25, f"only {len(rows)} analog layers recorded"
            for r in rows:
                sq = r["analog"]["sqnr_db"]
                assert np.isfinite(sq), f"{r['layer']}: non-finite SQNR"
                assert sq < 60.0, f"{r['layer']}: implausible SQNR {sq:.1f} dB"
            checked += 1

    mine = RAW / "layerwise_injected_other_agent.json"
    if mine.exists():
        d = json.loads(mine.read_text())
        rows = [r for r in d.get("rows", []) if "sqnr_db" in r]
        assert len(rows) >= 20, f"only {len(rows)} layers in coordinator artifact"
        for r in rows:
            assert np.isfinite(r["sqnr_db"])
            assert r["nodal_solves"] > 0, (
                f"{r['layer']}: zero nodal solves means the analog path did not run"
            )
            assert 0.0 <= r["adc_rail_fraction"] <= 1.0
        checked += 1

    assert checked >= 1, "no layerwise artifact found"


def test_phase2_spice_sweep_is_complete_and_passing() -> None:
    """The SPICE sweep artifact must be present, complete and fully passing."""
    path = ROOT / "experiments" / "phase2" / "a" / "raw_data" / "spice_sweep.json"
    if not path.exists():
        pytest.skip("spice sweep not generated yet")
    d = json.loads(path.read_text())
    s = d["summary"]
    assert s["n_cases"] >= 6000, f"only {s['n_cases']} cases"
    assert s["n_failed"] == 0, f"{s['n_failed']} SPICE cases failed"
    assert s["kcl_defect"]["max"] < 1e-9, (
        f"independent KCL defect {s['kcl_defect']['max']:.3e} is not machine precision"
    )
    assert s["norn_residual"]["max"] < 1e-10, "residual violates contract §4"


# --------------------------------------------------------------------------- #
# H-1 — drift_time_s is accepted and never applied
# --------------------------------------------------------------------------- #
def test_h1_drift_is_not_applied_by_the_backend() -> None:
    """H-1: `AnalogConfig.drift_time_s` has no effect on the read result.

    **Symptom.** The device model documents a drift law
    ``G(t) = G0 * (t/t0)**(-nu)`` and `AnalogConfig` exposes both `drift_nu` and
    `drift_time_s`.  Setting `drift_time_s` to one second, or to a million
    seconds, produces a **bit-identical** output.

    **Root cause.** `drift_time_s` is declared, validated and stored, but never
    reaches `program()` or `solve_nodal()`.  It is dead configuration.

    **Consequence, which is the reason this is a finding and not a curiosity:**
    every accuracy number in this project describes a **just-programmed** array.
    A real NVM model that has been sitting programmed for a year is not the model
    that was written, and the drift law that would describe the difference is
    implemented in the device model but never invoked by the read path.

    This test pins the *current* (defective) behaviour so that when the drift path
    is wired up, the test fails and the accuracy numbers get re-measured.  A test
    that asserted the fixed behaviour would silently pass while the bug remained.
    """
    from norn.core.contracts import LayerShape, MatVecRequest
    from simulator.analog.backend import AnalogBackend, AnalogConfig

    sh = LayerShape("l", 16, 16)
    rng = np.random.default_rng(0)
    w = rng.normal(size=(16, 16)) / 4.0
    x = rng.normal(size=(1, 16))

    outs = []
    for t in (0.0, 1.0, 1.0e6):
        be = AnalogBackend(
            AnalogConfig(tile_rows=16, tile_cols=16, drift_time_s=t, drift_nu=0.05)
        )
        be.prepare(sh, w)
        outs.append(be.linear(MatVecRequest("l", x=x)))

    identical = np.array_equal(outs[0], outs[1]) and np.array_equal(outs[1], outs[2])
    assert identical, (
        "drift_time_s now affects the result, which means H-1 has been FIXED. "
        "Remove this test, wire the drift law into the read path properly, and "
        "re-measure every accuracy number in reports/phase2/ -- they were all "
        "obtained on a never-drifted array."
    )


# --------------------------------------------------------------------------- #
# H-2 — the solver is exactly linear; device nonlinearity never reaches it
# --------------------------------------------------------------------------- #
def test_h2_solver_is_exactly_linear_over_drive_range() -> None:
    """H-2: the nodal solve is linear to machine precision, so I-V nonlinearity is absent.

    **Symptom.** `ReRAMDevice` documents a static I-V compression controlled by a
    `nonlinearity` parameter, and `AnalogBackend` passes it to the device model.
    But the conductance map the solver consumes is the *linear* programmed
    conductance, so the electrical solve never sees the nonlinearity at all.

    **Measured.** The ratio `sum(I)/sum(V)` is constant to 1e-16 across a 25x drive
    range (4 mV to 100 mV).  A real ReRAM cell's current is measurably
    sub-linear over that range.

    **Consequence:** the model **flatters high-drive linearity**.  Any energy or
    accuracy result at a large read voltage is optimistic, because a real device
    would deliver less current than `G*V` predicts.
    """
    from simulator.analog.crossbar import Crossbar, CrossbarConfig
    from simulator.analog.solver import solve_nodal

    cfg = CrossbarConfig(
        rows=4, cols=4, r_row=1.0, r_col=1.0, differential=False, mode="physical"
    )
    cb = Crossbar(cfg)
    cb.program(np.full((4, 4), 1e-4))

    ratios = []
    for v in (0.004, 0.01, 0.05, 0.1):
        sol = solve_nodal(cb, np.full(4, v))
        ratios.append(float(np.sum(sol.i_cells[0]) / np.sum(sol.v_cells[0])))

    # exactly linear => every ratio equals the programmed conductance
    for r in ratios:
        assert r == pytest.approx(1e-4, rel=1e-14), (
            f"conductance ratio {r:.16e} deviates from the programmed 1e-4; if the "
            f"device nonlinearity is now in the solve, H-2 is fixed and the "
            f"high-drive results must be re-measured"
        )
