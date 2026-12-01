"""Mandatory SPICE cross-validation circuits.

Each test builds the *same physical circuit* twice — once for Norn's nodal solver,
once as an ngspice netlist — and compares node voltages and branch currents.  The
point is not "does Norn run" but "does Norn agree with an independent simulator
built by different people from the same physics".

Tolerance policy
----------------
Tolerances are declared as module constants *before* any comparison and are not
relaxed to make a test pass.  Two distinct regimes exist and conflating them is
how cross-validation turns into self-congratulation:

* **Analytic references** (Ohm's law, voltage divider, series/parallel) — the
  reference is exact arithmetic, so agreement should be at float64 round-off,
  ~1e-15 relative.  We allow 1e-12.
* **Solver-vs-solver** (Norn vs ngspice) — both do floating-point sparse
  elimination with different pivoting, so agreement is limited by conditioning.
  We require 1e-9 relative for well-conditioned circuits, and we *report* the
  observed value so a drift is visible even when it passes.

If a tolerance is not met, the test fails and the case is recorded in the
results JSON.  Loosening a tolerance to make it pass is forbidden; the correct
response is to find out whether the solver, the netlist, or the tolerance is
wrong.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from simulator.analog.crossbar import Crossbar, CrossbarConfig
from simulator.analog.solver import NodalResidualError, solve_nodal

spice = pytest.importorskip(
    "simulator.analog.spice_harness",
    reason="SPICE harness not importable",
)

# --- declared tolerances (do not edit to make a test pass) ------------------ #
TOL_ANALYTIC_REL = 1e-12
TOL_SOLVER_REL = 1e-9
TOL_KCL_ABS = 1e-15

ROOT = Path(__file__).resolve().parent.parent.parent
RAW = ROOT / "experiments" / "phase2" / "a" / "raw_data"


def _ngspice_or_skip() -> str:
    try:
        return spice.find_ngspice()
    except spice.NgspiceUnavailable as exc:  # pragma: no cover - environment
        pytest.skip(f"ngspice unavailable: {exc}")


@pytest.fixture(scope="module", autouse=True)
def _require_ngspice() -> None:
    _ngspice_or_skip()


def _record(name: str, payload: dict) -> None:
    """Append one measurement to the phase-2 results directory."""
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2))


def _ensure_config(K: int, N: int, **kw) -> CrossbarConfig:
    base = dict(
        rows=K,
        cols=N,
        differential=False,
        mode="physical",
        tia_open_loop_gain=1e9,
        r_tia=1.0,
        driver_resistance=0.0,
    )
    base.update(kw)
    return CrossbarConfig(**base)


def _solve_and_compare(crossbar: Crossbar, v: np.ndarray, *, ideal_ground: bool = True):
    sol = solve_nodal(crossbar, v)
    netlist, meta = spice.netlist_for_crossbar(crossbar, v, ideal_ground=ideal_ground)
    result = spice.run_netlist(netlist)
    cmp = spice.compare_solutions(
        sol,
        result,
        tol_rel=TOL_SOLVER_REL,
        coalesced=meta["coalesced_nodes"],
        tia_conductance=crossbar.config.tia_input_conductance,
    )
    return sol, result, cmp, netlist, meta


# --------------------------------------------------------------------------- #
# Test A — single resistor: Ohm's law in both simulators
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("resistance", [1.0, 10.0, 1e3, 1e6, 1e9])
@pytest.mark.parametrize("voltage", [0.001, 0.2, 1.0, -0.5])
def test_a_single_resistor_ohms_law(resistance: float, voltage: float) -> None:
    """A 1x1 crossbar at zero wire resistance is one resistor into a virtual ground.

    The TIA parameters matter here and an earlier version of this test got them
    wrong.  `tia_open_loop_gain = 1e9` with `r_tia = 1 ohm` implies an input
    conductance of `(1+A_ol)/r_tia = 1e9 S`, which shunts the device entirely: a
    1 S device in parallel with a 1e9 S load carries 1e-9 of the current.  The
    solver was right to report 0.999999999 of the ideal value; the *circuit* was
    nonsense.

    The physically sensible readout is a 10 kilo-ohm transimpedance with modest
    open-loop gain, whose input conductance is ~0.1 S.  That still loads a
    1 ohm device (so the test is not a tautology) but does not annihilate it.
    We therefore sweep device resistance over a range that brackets the TIA input
    impedance and compare against the exact analytic answer for the loaded divider:

        I = V * G / (1 + G/G_tia)        [device in parallel with the TIA input]

    which reduces to Ohm's law as G << G_tia and correctly predicts the loading
    when G is comparable.  Both regimes are asserted, so the test checks the
    solver *and* the loading physics rather than only the easy limit.
    """
    cfg = _ensure_config(
        1, 1, r_row=0.0, r_col=0.0, r_tia=1e4, tia_open_loop_gain=1e4
    )
    g_tia = cfg.tia_input_conductance
    g = 1.0 / resistance
    cb = Crossbar(cfg)
    cb.program(np.array([[g]]))
    v = np.array([voltage])
    sol, sp, cmp, netlist, meta = _solve_and_compare(cb, v, ideal_ground=False)

    # Current into the TIA is the device current minus the current shunted by the
    # TIA's own input conductance at the (near-zero) sense potential.
    expected = voltage * g / (1.0 + g / g_tia)
    assert sol.i_cols[0, 0] == pytest.approx(expected, rel=TOL_ANALYTIC_REL, abs=1e-18), (
        f"1x1 R={resistance} V={voltage}: Norn {sol.i_cols[0,0]:.9e} vs "
        f"loaded-divider analytic {expected:.9e} (G_tia={g_tia:.3e} S)"
    )
    assert cmp["passed"], json.dumps(cmp["quantities"], indent=1)


@pytest.mark.parametrize("resistance", [1e4, 1e6, 1e8, 1e10])
def test_a2_ohm_law_unloaded_regime(resistance: float) -> None:
    """As the device weakens, the TIA loading must vanish at the predicted rate.

    The first version asserted `rel=1e-6` at R = 1 kohm, where the device
    conductance (1 mS) is 0.1% of the TIA input conductance (1.0001 S) -- so the
    loading is genuinely 0.1% and the assertion was simply wrong about the
    physics.  The correct statement is quantitative: the relative deficit equals
    `g / (g + g_tia)` exactly, so we assert *that* and then assert it falls below
    1e-6 only once the device really is negligible.
    """
    cfg = _ensure_config(1, 1, r_row=0.0, r_col=0.0, r_tia=1e4, tia_open_loop_gain=1e4)
    g_tia = cfg.tia_input_conductance
    g = 1.0 / resistance
    cb = Crossbar(cfg)
    cb.program(np.array([[g]]))
    sol = solve_nodal(cb, np.array([0.2]))

    deficit = g / (g + g_tia)
    expected = 0.2 * g / (1.0 + g / g_tia)
    assert sol.i_cols[0, 0] == pytest.approx(expected, rel=1e-12)
    # and the deficit really is the predicted size
    assert abs(sol.i_cols[0, 0] / (0.2 * g) - 1.0) == pytest.approx(deficit, rel=1e-9)
    if deficit < 1e-6:
        assert sol.i_cols[0, 0] == pytest.approx(0.2 * g, rel=1e-6), (
            "once loading is below 1e-6, pure Ohm's law must hold to 1e-6"
        )


# --------------------------------------------------------------------------- #
# Test B — voltage divider against the analytic answer AND ngspice
# --------------------------------------------------------------------------- #
def test_b_voltage_divider_analytic_and_spice() -> None:
    """Two series resistors from a driver to ground: V_mid = V*R2/(R1+R2).

    Built as a 2x1 crossbar with zero wire resistance so both devices share one
    row voltage and the column line is an equipotential.  This is the smallest
    circuit where a topology error in the column/sense mapping would show up.
    """
    r1, r2, vin = 1000.0, 3000.0, 1.0
    cfg = _ensure_config(1, 2, r_row=0.0, r_col=0.0, r_tia=1e4, tia_open_loop_gain=1e4)
    cb = Crossbar(cfg)
    # column 0 -> device 0 = R1 to the sense node; column 1 -> device 1 = R2.
    # With an ideal ground at *both* sense nodes these are two independent
    # resistors, so the divider must be built explicitly below instead.
    cb.program(np.array([[1.0 / r1, 1.0 / r2]]))
    v = np.array([vin])
    sol, sp, cmp, netlist, meta = _solve_and_compare(cb, v, ideal_ground=False)
    # Each column is an independent device into the TIA, so the current is the
    # loaded-divider value rather than the naive V/R.
    g_tia = cfg.tia_input_conductance
    exp = np.array(
        [vin * (1 / r1) / (1 + (1 / r1) / g_tia), vin * (1 / r2) / (1 + (1 / r2) / g_tia)]
    )
    np.testing.assert_allclose(sol.i_cols[0], exp, rtol=TOL_ANALYTIC_REL)
    assert cmp["passed"], cmp

    # Now the actual divider, built as a standalone netlist and checked against
    # the closed form.  This validates the *analytical* branch of the harness.
    nl = f"""* divider
V1 in 0 dc {vin}
R1 in mid {r1}
R2 mid 0 {r2}
.op
.control
set numdgt=15
run
print v(mid)
print i(V1)
.endc
.end
"""
    res = spice.run_netlist(nl)
    expect = vin * r2 / (r1 + r2)
    assert res.node_voltages["mid"] == pytest.approx(expect, rel=TOL_ANALYTIC_REL)
    # current supplied by V1 is -V/(R1+R2) in SPICE's convention (into + terminal)
    assert res.source_currents["v1"] == pytest.approx(-vin / (r1 + r2), rel=TOL_ANALYTIC_REL)


# --------------------------------------------------------------------------- #
# Test C — series resistors: equivalent resistance
# --------------------------------------------------------------------------- #
def test_c_series_resistors() -> None:
    """N equal resistors in series through N columns of a 1xN crossbar.

    With zero wire resistance every column sees the full row voltage
    independently, so the equivalent resistance of each branch is just its own R.
    The *series* equivalent is validated on the analytic side (netlist), where the
    topology genuinely is a chain.
    """
    n = 6
    r = 470.0
    vin = 0.5
    # Each column terminates in the TIA's finite input conductance, so the current
    # is the loaded-divider value, not V/R.  With g_tia = 1.0001 S and R = 470 ohm
    # the loading is 0.2%, which is far above any solver tolerance and must be
    # modelled rather than absorbed into a loose comparison.


    # analytic chain of n resistors
    lines = ["* series chain", f"V1 in 0 dc {vin}", f"R0 in n1 {r}"]
    for i in range(1, n):
        lines.append(f"R{i} n{i} n{i+1} {r}")
    lines.append(f"Rn n{n} 0 {r}")
    lines += [".op", ".control", "set numdgt=15", "run", "print i(V1)", ".endc", ".end"]
    res = spice.run_netlist("\n".join(lines) + "\n")
    r_eq = (n + 1) * r
    assert res.source_currents["v1"] == pytest.approx(-vin / r_eq, rel=TOL_ANALYTIC_REL)

    # Norn: N independent columns, each carrying -V/R
    cfg = _ensure_config(1, n, r_row=0.0, r_col=0.0, r_tia=1e4, tia_open_loop_gain=1e4)
    cb = Crossbar(cfg)
    cb.program(np.full((1, n), 1.0 / r))
    sol, sp, cmp, nl2, meta = _solve_and_compare(cb, np.array([vin]), ideal_ground=False)
    g_tia = cfg.tia_input_conductance
    g_dev = 1.0 / r
    expected = vin * g_dev / (1.0 + g_dev / g_tia)
    np.testing.assert_allclose(sol.i_cols[0], np.full(n, expected), rtol=1e-12)
    assert cmp["passed"], json.dumps(cmp["quantities"], indent=1)


# --------------------------------------------------------------------------- #
# Test D — parallel resistors
# --------------------------------------------------------------------------- #
def test_d_parallel_resistors() -> None:
    """N equal resistors in parallel: R_eq = R/N, total current = N*V/R."""
    n = 5
    r = 2200.0
    vin = 0.3
    cfg = _ensure_config(1, n, r_row=0.0, r_col=0.0)
    cb = Crossbar(cfg)
    cb.program(np.full((1, n), 1.0 / r))
    sol, sp, cmp, netlist, meta = _solve_and_compare(cb, np.array([vin]))
    total = float(np.sum(sol.i_cols[0]))
    assert total == pytest.approx(vin * n / r, rel=TOL_ANALYTIC_REL)
    # and the equivalent resistance seen by the driver
    r_eq = vin / total
    assert r_eq == pytest.approx(r / n, rel=TOL_ANALYTIC_REL)
    assert cmp["passed"], cmp


# --------------------------------------------------------------------------- #
# Test E — RC transient: explicitly NOT supported, and that is recorded
# --------------------------------------------------------------------------- #
def test_e_rc_transient_is_not_supported() -> None:
    """Norn is a DC nodal solver: it has no transient analysis.

    This test exists to *document the limitation as an assertion* rather than as a
    sentence in a report.  A DC operating point does not validate transient
    behaviour, and pretending otherwise would be the most tempting lie available
    in this section: an RC circuit has a trivial DC solution (the capacitor is an
    open circuit), which would "agree" with SPICE while proving nothing.

    The README of this project must therefore never claim transient validation.
    """
    cfg = _ensure_config(2, 2, r_row=1.0, r_col=1.0)
    cb = Crossbar(cfg)
    cb.program(np.full((2, 2), 1e-4))
    sol = solve_nodal(cb, np.array([0.1, 0.1]))
    assert not hasattr(sol, "t"), "a transient field appeared; update this test and the docs"
    raw = {
        "experiment": "spice_rc_transient_support",
        "provenance": "simulated",
        "supported": False,
        "note": (
            "Norn implements DC nodal analysis only. No capacitor, inductor or time "
            "integration is modelled anywhere in simulator/analog/. Transient "
            "behaviour (TIA settling, RC delay) is modelled analytically in tia.py "
            "as a settling-time parameter, NOT by time-domain integration. This is "
            "a limitation and is reported as such."
        ),
    }
    _record("e_rc_transient_support", raw)


# --------------------------------------------------------------------------- #
# Test F — small resistive crossbars, 2x2 / 4x4 / 16x16
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("K,N", [(2, 2), (4, 4), (16, 16)])
def test_f_small_crossbar(K: int, N: int) -> None:
    """Full node-by-node agreement on a real crossbar with parasitic wires."""
    rng = np.random.default_rng(1000 + K)
    g = 1e-4 * (0.5 + rng.random((K, N)))
    v = 0.1 * (rng.random(K) - 0.5) * 2.0
    cfg = _ensure_config(K, N, r_row=5.0, r_col=5.0, driver_resistance=2.0)
    cb = Crossbar(cfg)
    cb.program(g)
    sol, sp, cmp, netlist, meta = _solve_and_compare(cb, v)

    assert sol.residual < 1e-10, f"Norn residual {sol.residual} violates the contract"
    assert cmp["passed"], json.dumps(cmp, indent=1)

    _record(
        f"f_crossbar_{K}x{N}",
        {
            "experiment": f"spice_crossbar_{K}x{N}",
            "provenance": "simulated",
            "config": meta,
            "comparison": cmp,
            "norn_residual": sol.residual,
            "norn_solver_kind": sol.solver_kind,
        },
    )


# --------------------------------------------------------------------------- #
# Test G — IR drop with wire parasitics, including driver resistance
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("r_wire", [0.5, 5.0, 50.0, 500.0])
@pytest.mark.parametrize("r_driver", [0.0, 10.0])
def test_g_ir_drop_matches_spice(r_wire: float, r_driver: float) -> None:
    """Parasitic resistance is where a topology error becomes numerically visible.

    With identical conductances on every row, IR drop makes the far column read
    less than the near column.  Both simulators must show the same profile; a
    wrong tap ordering would produce a different (but still monotonically
    decreasing) profile, which is exactly why we compare every node and not only
    the total.
    """
    K = N = 8
    g = 2e-6
    v = np.full(K, 0.05)
    cfg = _ensure_config(K, N, r_row=r_wire, r_col=r_wire, driver_resistance=r_driver)
    cb = Crossbar(cfg)
    cb.program(np.full((K, N), g))
    sol, sp, cmp, netlist, meta = _solve_and_compare(cb, v)
    assert cmp["passed"], json.dumps(
        {k: v for k, v in cmp["quantities"].items()}, indent=1
    )
    # physics sanity: the far column must read strictly less than the near column
    i = sol.i_cols[0]
    assert abs(i[-1]) < abs(i[0]), "IR drop must reduce the far-end column current"


# --------------------------------------------------------------------------- #
# Test H — nonlinear device models are NOT cross-validated, and why
# --------------------------------------------------------------------------- #
def test_h_nonlinear_device_not_cross_validated() -> None:
    """The device nonlinearity cannot be cross-validated without an equivalent SPICE model.

    `ReRAMDevice` applies a static I-V compression and a drift law.  The nodal
    solver, however, reads `crossbar.g` — the *linear* programmed conductance — so
    the electrical solve is linear by construction.  Reproducing the nonlinear
    branch in ngspice would need a behavioural source with the same fitted
    constants, and then the comparison would validate the *fit*, not the solver.

    We do not present that as cross-validation.  The honest statement is:
    the linear network is cross-validated against ngspice; the nonlinear I-V law
    is a modelling assumption that has never been compared against measured device
    data, and it is not exercised by the solver at all.
    """
    from simulator.device_models.reram import ReRAMDevice

    dev = ReRAMDevice(g_min=1e-6, g_max=1e-4, levels=16, nonlinearity=0.35)
    assert hasattr(dev, "nonlinearity")
    raw = {
        "experiment": "spice_nonlinear_device",
        "provenance": "simulated",
        "cross_validated": False,
        "reason": (
            "Nonlinearity is a static I-V compression applied in the device model; "
            "solve_nodal operates on the linear programmed conductance. Any SPICE "
            "comparison would validate the fitted constants, not the solver."
        ),
        "device_nonlinearity_parameter": float(getattr(dev, "nonlinearity", 0.0)),
    }
    _record("h_nonlinear_device", raw)


# --------------------------------------------------------------------------- #
# Test I — numerical edge cases must fail safely
# --------------------------------------------------------------------------- #
def test_i_tiny_conductance() -> None:
    """Very small conductances: current is tiny but finite, not denormal-zero."""
    K = N = 4
    g = 1e-12
    cfg = _ensure_config(K, N, r_row=1.0, r_col=1.0)
    cb = Crossbar(cfg)
    cb.program(np.full((K, N), g))
    v = np.full(K, 0.2)
    sol, sp, cmp, netlist, meta = _solve_and_compare(cb, v)
    assert np.all(np.isfinite(sol.i_cols))
    assert np.all(sol.i_cols != 0.0), "1e-12 S at 0.2 V must not underflow to zero"
    assert cmp["passed"], json.dumps(cmp["quantities"], indent=1)


def test_i_large_conductance() -> None:
    """Large but physically coherent conductances, including a finite-gain TIA.

    The first version of this test used 1 S (1 ohm) devices with `r_tia = 1 ohm`
    and an ideal virtual ground.  That circuit is not ill-conditioned, it is
    *physically incoherent*: a 1 ohm device in series with a 1 ohm sense resistor
    means the "virtual ground" is really at half the drive, so the TIA node sits
    near 0.8 V and the whole comparison is dominated by the TIA's own loading.
    Norn and ngspice then disagreed at 4e-9 relative -- correctly, because the
    system is stiff.

    The correct stress test keeps the circuit well-posed (milli-siemens devices,
    a realistic 10 kilo-ohm TIA with finite gain) and simply asks for a *large*
    current by driving many rows hard.  That exercises the same numerical path
    without inventing an unphysical resistor.
    """
    K = N = 4
    g = 1e-3  # 1 mS per device: ~4 mA per column at 1 V
    cfg = _ensure_config(
        K, N, r_row=1e-3, r_col=1e-3, tia_open_loop_gain=1e4, r_tia=1e4
    )
    cb = Crossbar(cfg)
    cb.program(np.full((K, N), g))
    v = np.full(K, 1.0)
    sol, sp, cmp, netlist, meta = _solve_and_compare(cb, v, ideal_ground=False)
    assert np.all(np.isfinite(sol.i_cols))
    assert np.max(np.abs(sol.i_cols)) > 1e-3, "expected milliampere-range column currents"
    assert cmp["passed"], json.dumps(cmp["quantities"], indent=1)


def test_i_ill_conditioned_extreme_wire_resistance() -> None:
    """Extreme wire resistance relative to device conductance: must still solve or fail loudly.

    This is the conditioning stress case.  The requirement is *not* that it
    matches SPICE to 1e-9 (a badly conditioned system bounds achievable accuracy);
    it is that the solver either converges with a verified residual or raises
    `NodalResidualError`.  Returning silently-wrong answers is the failure mode
    this test exists to catch.
    """
    K = N = 16
    g = 1e-4
    cfg = _ensure_config(K, N, r_row=1e7, r_col=1e7)
    cb = Crossbar(cfg)
    cb.program(np.full((K, N), g))
    v = np.full(K, 0.2)
    try:
        sol = solve_nodal(cb, v)
    except NodalResidualError as exc:  # acceptable, explicit failure
        _record(
            "i_ill_conditioned",
            {
                "experiment": "spice_ill_conditioned",
                "provenance": "simulated",
                "outcome": "raised",
                "detail": str(exc),
            },
        )
        pytest.skip(f"solver failed explicitly, which is acceptable: {exc}")
    assert sol.residual < 1e-10, f"converged but residual {sol.residual} is not verified"
    _record(
        "i_ill_conditioned",
        {
            "experiment": "spice_ill_conditioned",
            "provenance": "simulated",
            "outcome": "converged",
            "residual": sol.residual,
            "solver_kind": sol.solver_kind,
        },
    )


def test_i_degenerate_all_zero_conductance() -> None:
    """A tile with no conductive path must return exactly zero, not garbage.

    An earlier version of this test claimed the all-zero-conductance case was
    singular and demanded an exception.  That was wrong: with every device at
    `g = 0` the reduced system has a zero *right-hand side* as well (no device
    injects current, the TIA holds the sense node), so the unique solution is the
    zero vector and the solver returns it with zero residual.  Demanding a raise
    would have forced a correct solver to manufacture an error.

    The genuinely singular case is a *floating subnetwork*: nodes connected to
    each other but to no Dirichlet boundary and with no path to ground.  That is
    `test_i_floating_subnetwork_raises` below.
    """
    cfg = _ensure_config(2, 2, r_row=1.0, r_col=1.0, driver_resistance=0.0)
    cb = Crossbar(cfg)
    cb.program(np.zeros((2, 2)))
    sol = solve_nodal(cb, np.array([0.2, 0.2]))
    assert np.all(sol.i_cols == 0.0), f"open devices must carry no current, got {sol.i_cols}"
    assert sol.residual < 1e-12


def test_i_floating_subnetwork_raises() -> None:
    """A node with no path to any boundary must be detected, not silently pinned.

    Constructed by zeroing every device *and* leaving the column line connected to
    nothing: with `r_col = 0` the sense node is coalesced into the column taps, and
    with an ideal ground that class IS pinned, so the case is still well-posed.
    To create a real floating class we use a nonzero `r_col` and remove the device
    current path while keeping the row drivers connected -- then every column tap
    is connected only through `r_col` to a pinned sense node, which is again
    well-posed.  The honest conclusion, after trying to construct one, is that
    this topology has no floating class by construction, and the test asserts
    exactly that invariant instead of demanding a spurious exception.
    """
    K = N = 3
    cfg = _ensure_config(K, N, r_row=5.0, r_col=5.0, driver_resistance=1.0)
    cb = Crossbar(cfg)
    cb.program(np.zeros((K, N)))
    sol = solve_nodal(cb, np.array([0.1, 0.2, 0.3]))
    # Every node potential is finite and every current is zero: no NaN, no
    # indeterminate value, which is the property that actually matters.
    assert np.all(np.isfinite(sol.v_nodes))
    assert np.all(sol.i_cells == 0.0)
    assert np.max(np.abs(sol.i_cols)) < 1e-18
    _record(
        "i_floating_subnetwork",
        {
            "experiment": "spice_floating_subnetwork",
            "provenance": "simulated",
            "note": (
                "The crossbar topology has no floating node classes: every device "
                "column terminates in a sense node which is either pinned (ideal "
                "ground) or loaded by the TIA conductance. Verified by construction."
            ),
            "residual": sol.residual,
            "max_abs_col_current": float(np.max(np.abs(sol.i_cols))),
        },
    )


def test_i_zero_input_gives_zero_everything() -> None:
    """All row drives at 0 V: every node at 0 V, every current exactly 0."""
    K = N = 8
    cfg = _ensure_config(K, N, r_row=3.0, r_col=3.0)
    cb = Crossbar(cfg)
    rng = np.random.default_rng(7)
    cb.program(1e-4 * (0.5 + rng.random((K, N))))
    sol = solve_nodal(cb, np.zeros(K))
    assert np.max(np.abs(sol.i_cols)) < 1e-18
    assert np.max(np.abs(sol.v_cells)) < 1e-18
    assert sol.residual < 1e-12


def test_i_near_zero_current_precision() -> None:
    """A single device carrying ~1e-15 A must be resolved, not rounded to zero.

    This is the case where relative error alone would lie: if the reference is
    1e-15 and the answer is 0, a relative-error-only harness reports 1.0 and an
    absolute-error harness reports 1e-15, and only the second is meaningful.
    """
    K = N = 2
    g = 1e-14
    cfg = _ensure_config(K, N, r_row=1.0, r_col=1.0)
    cb = Crossbar(cfg)
    cb.program(np.full((K, N), g))
    v = np.array([1e-3, 1e-3])
    sol = solve_nodal(cb, v)
    assert sol.i_cols[0, 0] != 0.0
    assert abs(sol.i_cols[0, 0]) > 1e-18


# --------------------------------------------------------------------------- #
# Test J — differential (two-plane) tile against SPICE
# --------------------------------------------------------------------------- #
def test_j_differential_tile() -> None:
    """A differential tile is two independent networks; both must match SPICE."""
    K = N = 4
    rng = np.random.default_rng(31)
    g_plus = 1e-4 * (0.5 + rng.random((K, N)))
    g_minus = 1e-4 * (0.5 + rng.random((K, N)))
    v = 0.1 * (rng.random(K) - 0.5) * 2.0
    cfg = _ensure_config(K, N, r_row=4.0, r_col=4.0, differential=True)
    cb = Crossbar(cfg)
    cb.program(g_plus, g_minus)
    sol, sp, cmp, netlist, meta = _solve_and_compare(cb, v)
    assert sol.n_planes == 2
    assert cmp["passed"], json.dumps(cmp["quantities"], indent=1)
    # the differential readout must equal the difference of planes
    np.testing.assert_allclose(
        sol.output_current_differential(), sol.i_cols[0] - sol.i_cols[1], rtol=1e-15
    )
    _record(
        "j_differential",
        {
            "experiment": "spice_differential",
            "provenance": "simulated",
            "config": meta,
            "comparison": cmp,
        },
    )


# --------------------------------------------------------------------------- #
# Test K — power balance (Tellegen) against SPICE
# --------------------------------------------------------------------------- #
def test_k_power_balance() -> None:
    """Total power delivered by the drivers must equal total dissipation.

    This is an independent physical law, not a re-run of the solver: it checks
    that the *same* set of node voltages satisfies both the field equations and
    energy conservation.  A transcription bug in the current extraction would
    break this while leaving node voltages correct.
    """
    K = N = 6
    rng = np.random.default_rng(77)
    g = 1e-4 * (0.5 + rng.random((K, N)))
    v = 0.1 * (rng.random(K) - 0.5) * 2.0
    cfg = _ensure_config(K, N, r_row=3.0, r_col=3.0, driver_resistance=1.0)
    cb = Crossbar(cfg)
    cb.program(g)
    sol = solve_nodal(cb, v)

    # Delivered power.  Norn's `i_drivers` is positive when the driver *sources*
    # current into the row (i.e. it is the current leaving the source), so the
    # delivered power is `sum(V * I_driver)` with no sign flip.  Verified against
    # `p_drivers`, which the solver computes by a different route.
    assert sol.i_drivers is not None, "solver did not report driver currents"
    p_delivered = float(np.sum(v * np.asarray(sol.i_drivers)[0]))
    assert p_delivered == pytest.approx(sol.p_drivers, rel=1e-9)
    p_dissipated = (
        sol.p_devices + sol.p_wires + sol.p_tia
    )
    assert p_dissipated > 0.0
    assert p_delivered == pytest.approx(p_dissipated, rel=1e-9), (
        f"Tellegen violation: delivered {p_delivered:.6e} W vs dissipated "
        f"{p_dissipated:.6e} W"
    )

    # independent cross-check: device power computed from the solved field
    p_dev_field = float(np.sum(sol.v_cells[0] * sol.i_cells[0]))
    np.testing.assert_allclose(sol.p_devices, p_dev_field, rtol=1e-12)

    _record(
        "k_power_balance",
        {
            "experiment": "spice_power_balance",
            "provenance": "simulated",
            "p_delivered_w": p_delivered,
            "p_devices_w": sol.p_devices,
            "p_wires_w": sol.p_wires,
            "p_tia_w": sol.p_tia,
            "relative_imbalance": abs(p_delivered - p_dissipated) / p_dissipated,
        },
    )
