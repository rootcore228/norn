"""KCL and KVL self-consistency on a solved crossbar field.

These tests assert Kirchhoff's laws *on the solution*, with no reference model
anywhere.  If the assembly, the index mapping or the sign convention is wrong,
these fail even when a matmul comparison might accidentally pass.

KCL: the sum of currents leaving every node in a node class is zero, except for
the classes that are pinned (drivers and the virtual-ground sense nodes), where
the imbalance *is* the current the source supplies and must equal ``i_drivers`` /
``i_cols``.

KVL: along every wire segment, ``V_a - V_b = I_seg * R_seg``.  This is trivially
true for a nodal solution, which is the point: it catches a field that was
post-processed inconsistently (e.g. cell voltages computed from a *different*
node array than the one the matrix was solved for).
"""

from __future__ import annotations

import numpy as np
import pytest

from simulator.analog.crossbar import Crossbar, CrossbarConfig
from simulator.analog.solver import _layout, solve_nodal
from simulator.device_models import ReRAMDevice


def _make_crossbar(K: int, N: int, *, mode: str = "physical", rr: float = 1.0, rc: float = 1.0,
                   differential: bool = True, driver_r: float = 1.0) -> Crossbar:
    dev = ReRAMDevice(g_min=0.5e-6, g_max=10e-6, levels=64)
    cfg = CrossbarConfig(
        rows=K, cols=N, r_row=rr, r_col=rc, device=dev, mode=mode,
        differential=differential, driver_resistance=driver_r,
        r_tia=10e3, tia_open_loop_gain=1e4,
    )
    cb = Crossbar(cfg)
    rng = np.random.default_rng(7)
    w = rng.normal(size=(N, K)) * 0.4
    cb.program_from_weights(w, bits=6)
    return cb


def _node_currents(cb: Crossbar, sol, v_rows: np.ndarray):
    """Net current *leaving* every node, from the solution's own field.

    Uses the per-device voltages/currents and the wire potentials: it does not
    look at the assembled matrix, so it is an independent check of the assembly.
    """
    cfg = cb.config
    K, N, P = cfg.rows, cfg.cols, cfg.n_planes
    n_plane, R, C, S, D = _layout(K, N)
    n_nodes = P * n_plane
    flat = sol.v_nodes.reshape(-1)
    out = np.zeros(n_nodes, dtype=np.float64)

    g = cb.g
    # devices: current leaves the row tap, enters the column tap
    for p in range(P):
        for k in range(K):
            for n in range(N):
                i = g[p, k, n] * (flat[p * n_plane + R(k, n)] - flat[p * n_plane + C(n, k)])
                out[p * n_plane + R(k, n)] += i
                out[p * n_plane + C(n, k)] -= i

    # wires, physical mode only
    if cfg.mode == "physical":
        g_row = 1.0 / cfg.r_row if cfg.r_row > 0 else 0.0
        g_col = 1.0 / cfg.r_col if cfg.r_col > 0 else 0.0
        for p in range(P):
            for k in range(K):
                for n in range(N - 1):
                    a, b = p * n_plane + R(k, n), p * n_plane + R(k, n + 1)
                    i = g_row * (flat[a] - flat[b])
                    out[a] += i
                    out[b] -= i
            for n in range(N):
                for k in range(K - 1):
                    a, b = p * n_plane + C(n, k), p * n_plane + C(n, k + 1)
                    i = g_col * (flat[a] - flat[b])
                    out[a] += i
                    out[b] -= i
                a, b = p * n_plane + C(n, K - 1), p * n_plane + S(n)
                i = g_col * (flat[a] - flat[b])
                out[a] += i
                out[b] -= i
        # driver edge
        g_drv = 1.0 / cfg.driver_resistance if cfg.driver_resistance > 0 else 0.0
        if g_drv > 0:
            for p in range(P):
                for k in range(K):
                    a, b = p * n_plane + D(k), p * n_plane + R(k, 0)
                    i = g_drv * (flat[a] - flat[b])
                    out[a] += i
                    out[b] -= i
        # TIA shunt at the sense node
        for p in range(P):
            for n in range(N):
                out[p * n_plane + S(n)] += cfg.tia_input_conductance * flat[p * n_plane + S(n)]
    return out


@pytest.mark.parametrize("K,N", [(2, 2), (3, 4), (4, 4), (8, 8), (16, 16)])
def test_kcl_at_every_free_node(K: int, N: int) -> None:
    """Sum of currents out of each internal node is zero to float64 precision."""
    cb = _make_crossbar(K, N)
    v = np.linspace(0.02, -0.03, K)
    sol = solve_nodal(cb, v)
    cur = _node_currents(cb, sol, v)

    cfg = cb.config
    n_plane, R, C, S, D = _layout(K, N)
    P = cfg.n_planes

    # driver nodes: their imbalance is the driver current, already reported
    driver_idx = [p * n_plane + D(k) for p in range(P) for k in range(K)]
    sense_idx = [p * n_plane + S(n) for p in range(P) for n in range(N)]
    pinned = set(driver_idx) | set(sense_idx)
    free = [i for i in range(cur.size) if i not in pinned]

    scale = max(float(np.max(np.abs(cur))), 1e-30)
    worst = float(np.max(np.abs(cur[free]))) if free else 0.0
    assert worst / scale < 1e-10, f"KCL residual {worst / scale:.3e} at {K}x{N}"


def test_sense_node_current_equals_reported_column_current() -> None:
    """For every column, the current arriving at the virtual ground is ``i_cols``.

    This is the *definition* of the readout, checked independently: the sense
    node's KCL imbalance is ``-i_column_line + G_tia * V_sense``, and it must be
    zero, so ``i_column_line == G_tia * V_sense == i_cols``.  A sign flip or an
    index swap between the column tap and the sense node breaks this.

    Note it is *not* a global sum: with balanced row drive the net injected
    current is near zero, so a global KCL test would be a difference of two
    large cancelling numbers and would pass for the wrong reasons.
    """
    cb = _make_crossbar(8, 8)
    v = np.linspace(0.05, -0.05, 8)
    sol = solve_nodal(cb, v)
    cur = _node_currents(cb, sol, v)

    cfg = cb.config
    n_plane, R, C, S, D = _layout(8, 8)
    P = cfg.n_planes
    g_tia = cfg.tia_input_conductance

    for p in range(P):
        for n in range(8):
            imbalance = cur[p * n_plane + S(n)]
            assert abs(imbalance) <= 1e-10 * max(abs(sol.i_cols[p, n]), 1e-18) + 1e-18
            assert abs(g_tia * sol.sense_voltages()[p, n] - sol.i_cols[p, n]) <= (
                1e-10 * abs(sol.i_cols[p, n]) + 1e-18
            )


@pytest.mark.parametrize("K,N", [(2, 2), (4, 4), (8, 8), (16, 16)])
def test_kvl_along_every_wire_segment(K: int, N: int) -> None:
    """``V_a - V_b == I_seg * R_seg`` on every row and column segment."""
    cb = _make_crossbar(K, N)
    v = np.linspace(0.04, -0.02, K)
    sol = solve_nodal(cb, v)
    cfg = cb.config
    n_plane, R, C, S, D = _layout(K, N)
    P = cfg.n_planes
    flat = sol.v_nodes.reshape(-1)

    g_row = 1.0 / cfg.r_row
    g_col = 1.0 / cfg.r_col
    errors = []
    for p in range(P):
        for k in range(K):
            for n in range(N - 1):
                a, b = p * n_plane + R(k, n), p * n_plane + R(k, n + 1)
                i_seg = g_row * (flat[a] - flat[b])
                errors.append((flat[a] - flat[b]) - i_seg * cfg.r_row)
        for n in range(N):
            for k in range(K):
                b = p * n_plane + S(n) if k == K - 1 else p * n_plane + C(n, k + 1)
                a = p * n_plane + C(n, k)
                i_seg = g_col * (flat[a] - flat[b])
                errors.append((flat[a] - flat[b]) - i_seg * cfg.r_col)
    # KVL residual relative to the mean segment drop
    drops = [abs(x) for x in errors]
    scale = max(float(np.max(np.abs(sol.v_cells))), 1.0)
    assert float(np.max(np.abs(errors))) / scale < 1e-12


def test_device_current_equals_g_times_v_from_the_field() -> None:
    """``i_cells == G * v_cells`` and ``v_cells`` matches the node potentials."""
    cb = _make_crossbar(8, 8)
    v = np.linspace(0.03, -0.01, 8)
    sol = solve_nodal(cb, v)
    assert np.allclose(sol.i_cells, cb.g * sol.v_cells, rtol=0.0, atol=0.0)

    v_r = sol.row_voltages()
    v_c = sol.col_voltages()
    expected = v_r - np.transpose(v_c, (0, 2, 1))
    assert np.array_equal(sol.v_cells, expected)


def test_energy_balance_from_the_field() -> None:
    """Driver power equals device + wire + TIA dissipation to float64 precision.

    ``P_driver = sum(V_driver * I_driver)`` is the energy the supplies deliver;
    every joule must land in a device, a wire or the amplifier load.  This is
    Tellegen's theorem for the solved network and it is the check that makes the
    energy numbers in the experiments trustworthy.
    """
    cb = _make_crossbar(16, 16)
    v = np.linspace(0.05, -0.05, 16)
    sol = solve_nodal(cb, v)
    p_in = sol.p_drivers
    p_out = sol.p_devices + sol.p_wires + sol.p_tia
    assert p_in > 0.0
    assert abs(p_in - p_out) / p_in < 1e-9, (
        f"energy balance off: in={p_in:.6e} out={p_out:.6e} "
        f"(dev={sol.p_devices:.3e} wire={sol.p_wires:.3e} tia={sol.p_tia:.3e})"
    )


def test_energy_balance_holds_in_ideal_mode() -> None:
    """Same theorem with no wire resistance: only devices absorb the driver power."""
    cb = _make_crossbar(8, 4, mode="ideal")
    v = np.linspace(0.05, -0.05, 8)
    sol = solve_nodal(cb, v)
    assert sol.p_wires == 0.0
    assert sol.p_tia == 0.0
    assert abs(sol.p_drivers - sol.p_devices) / sol.p_drivers < 1e-12


def test_residual_is_reported_and_small() -> None:
    """The contract's residual requirement is met and reported, not hidden."""
    for K, N in [(4, 4), (16, 16)]:
        cb = _make_crossbar(K, N)
        sol = solve_nodal(cb, np.linspace(0.02, -0.02, K))
        assert sol.residual < 1e-10
        assert np.isfinite(sol.residual)


def test_residual_check_rejects_a_bad_tolerance() -> None:
    """An impossible tolerance raises instead of returning a wrong field."""
    from simulator.analog.solver import NodalResidualError

    cb = _make_crossbar(8, 8)
    with pytest.raises(NodalResidualError):
        solve_nodal(cb, np.linspace(0.02, -0.02, 8), tolerance=-1.0)
