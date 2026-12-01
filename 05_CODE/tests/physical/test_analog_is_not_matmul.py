"""The differential proof: the analog path is an electrical solve, not a matmul.

Three claims, each depending on the previous:

1. **Control — ideal mode equals a matmul.**  With all wires shorted and an ideal
   virtual ground the mesh degenerates into equipotential rows and grounded
   columns, so ``i_cols = G.T @ v`` exactly.  If the solver misses this, it is
   broken.

2. **Physical mode deviates, in the right direction.**  Wire resistance drops
   voltage along a line, so devices further from the driver see less and the
   column current is *reduced*.  A result above the matmul would mean the solver
   injects current.

3. **The deviation matches a closed form derived from the same discrete
   equations.**  The 1D row ladder is solved exactly below and compared at 1e-12;
   the 2D tile's extra error (the column line's own drop) is shown to be
   sign-definite and is quantified, not hand-waved.

A fourth test closes the loophole in a "poison the matmul" guard: instead of
monkeypatching (which a library or an alias can defeat), it perturbs one device's
conductance and checks that the column-current response equals ``v_cell * dG``
from the *solved field* rather than ``v_rows * dG`` from the drive.  A hidden
matmul would get that wrong by exactly the IR drop, and the test asserts the gap
is large enough to discriminate.
"""

from __future__ import annotations

import numpy as np
import pytest

from simulator.analog.crossbar import Crossbar, CrossbarConfig
from simulator.analog.solver import solve_nodal
from simulator.device_models import ReRAMDevice

REL_BOUND_CONTROL = 1e-14  # ideal mode must be exact to float64 round-off


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _uniform_crossbar(
    K: int,
    N: int,
    g: float,
    *,
    override: tuple[int, int, float] | None = None,
    **kw,
) -> Crossbar:
    """Crossbar with every device at conductance ``g`` S (optionally one override)."""
    dev = ReRAMDevice(g_min=0.5e-6, g_max=10e-6, levels=64)
    cfg = CrossbarConfig(
        rows=K,
        cols=N,
        device=dev,
        r_tia=1e3,
        tia_open_loop_gain=1e12,  # effectively ideal virtual ground
        differential=False,
        **kw,
    )
    g_arr = np.full((K, N), float(g))
    if override is not None:
        k0, n0, g_new = override
        g_arr[k0, n0] = g_new
    cb = Crossbar(cfg)
    cb.program(g_arr)
    return cb


def _signed_crossbar(K: int, N: int, seed: int = 3, **kw) -> tuple[Crossbar, np.ndarray]:
    dev = ReRAMDevice(g_min=0.5e-6, g_max=10e-6, levels=64)
    cfg = CrossbarConfig(rows=K, cols=N, device=dev, differential=True, r_tia=10e3, **kw)
    cb = Crossbar(cfg)
    w = np.random.default_rng(seed).normal(size=(N, K)) * 0.4
    cb.program_from_weights(w, bits=8)
    return cb, w


def _row_ladder_voltage(
    g_dev: float, r_seg: float, n_taps: int, v0: float = 1.0
) -> np.ndarray:
    """Exact node voltages of a 1D resistive ladder, driven at one end.

    Derivation
    ----------
    Node ``j`` (``j = 0..n-1``) is joined to its neighbours by ``r_seg`` and loaded
    to ground (the column is an ideal virtual ground, so each device is a resistor
    ``1/g_dev`` to 0 V).  Node 0 is pinned at ``V0``.  KCL at an interior node::

        (2 V_j - V_{j-1} - V_{j+1}) / r + g V_j = 0

    which is the linear recurrence ``V_{j+1} = (2 + gr) V_j - V_{j-1}`` with
    ``gr = g r``.  Its characteristic equation ``x^2 - (2+gr) x + 1 = 0`` has roots

        lambda = 1 + gr/2 - sqrt(gr + gr^2/4)   (< 1, decaying)
        mu     = 1 + gr/2 + sqrt(gr + gr^2/4)   (> 1, growing)

    so ``V_j = A lambda^j + B mu^j``.  The far end has a *different* boundary
    condition — one fewer neighbour — namely ``(V_{n-1} - V_{n-2})/r + g V_{n-1} = 0``,
    i.e. ``V_{n-1} = V_{n-2} / (1 + gr)``.  That condition fixes ``A`` and ``B``
    together with ``A + B = V0``.

    The far-end condition is *not* ``lambda^{n-1}``: that would be the answer for a
    ladder terminated in an open *wire* rather than in a device, and it
    over-predicts the drop by an order of magnitude at small ``gr`` (0.979 vs
    0.99976 for the 16-tap case).  Getting this wrong is why the first version of
    this test failed against a correct solver — the closed form was wrong, not the
    solver.
    """
    gr = g_dev * r_seg
    s = float(np.sqrt(gr + 0.25 * gr * gr))
    lam = 1.0 + 0.5 * gr - s
    mu = 1.0 + 0.5 * gr + s

    lhs = lam ** (n_taps - 1) - lam ** (n_taps - 2) / (1.0 + gr)
    rhs = mu ** (n_taps - 2) / (1.0 + gr) - mu ** (n_taps - 1)
    ratio_b_over_a = lhs / rhs if rhs != 0.0 else 0.0
    a = v0 / (1.0 + ratio_b_over_a)
    b = v0 - a
    j = np.arange(n_taps)
    return a * lam**j + b * mu**j


# --------------------------------------------------------------------------- #
# 1. Control: ideal mode is exactly a matmul
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("K,N", [(2, 2), (3, 5), (4, 4), (8, 8), (16, 16), (32, 32)])
def test_ideal_mode_reproduces_matmul_exactly(K: int, N: int) -> None:
    """With all wires shorted, the mesh *is* a matmul, to float64 round-off."""
    cb, _ = _signed_crossbar(K, N, mode="ideal")
    x = np.random.default_rng(K * 100 + N).normal(size=K) * 0.1
    sol = solve_nodal(cb, x)

    expected = cb.programmed_conductance().T @ x
    got = sol.output_current_differential()
    scale = max(float(np.max(np.abs(expected))), 1e-30)
    rel = float(np.max(np.abs(got - expected))) / scale
    assert rel < REL_BOUND_CONTROL, (
        f"ideal mode must equal the matmul exactly; relative error {rel:.3e}"
    )


def test_ideal_mode_cell_voltages_are_the_row_drives() -> None:
    """In ideal mode every device in row ``k`` sees exactly ``v_rows[k]``."""
    K, N = 8, 6
    cb, _ = _signed_crossbar(K, N, mode="ideal")
    x = np.linspace(0.08, -0.06, K)
    sol = solve_nodal(cb, x)
    for k in range(K):
        assert np.allclose(sol.v_cells[:, k, :], x[k], rtol=0.0, atol=1e-16)


def test_ideal_mode_has_no_wire_dissipation() -> None:
    cb, _ = _signed_crossbar(8, 8, mode="ideal")
    sol = solve_nodal(cb, np.linspace(0.05, -0.05, 8))
    assert sol.p_wires == 0.0
    assert sol.p_tia == 0.0


# --------------------------------------------------------------------------- #
# 2. Physical mode deviates, in the physically correct direction
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("K,N", [(4, 4), (8, 8), (16, 16), (32, 32)])
def test_physical_mode_underestimates_a_positive_uniform_array(K: int, N: int) -> None:
    """IR drop can only *reduce* the current of a uniformly positive array."""
    g = 2e-6
    cb = _uniform_crossbar(K, N, g, mode="physical", r_row=2.0, r_col=0.0)
    v = np.full(K, 0.05)
    sol = solve_nodal(cb, v)
    ideal = g * K * 0.05

    col = sol.i_cols[0]
    assert np.all(col < ideal), "IR drop must reduce every column current"
    assert np.all(col > 0.0)


def test_drop_worsens_monotonically_with_row_length() -> None:
    """A longer row means more segments before the last device: strictly worse."""
    g, K, N = 2e-6, 2, 16
    v = np.full(K, 0.05)
    prev_ratio = 1.0
    for NN in (2, 4, 8, 16):
        cb = _uniform_crossbar(K, NN, g, mode="physical", r_row=2.0, r_col=0.0)
        sol = solve_nodal(cb, v)
        ratio = float(sol.i_cols[0, -1]) / (g * 0.05 * K)
        assert ratio < prev_ratio + 1e-12, "drop must worsen with array width"
        prev_ratio = ratio
    assert prev_ratio < 1.0 - 1e-9


def test_ir_drop_grows_with_wire_resistance() -> None:
    """More segment resistance, less current in the *far* column.  Strictly monotone.

    The far column matters: the tap of column ``n`` sits at row position ``n``, so
    column 0 is at the driver itself and sees no row drop at all regardless of
    ``r_row``.  Testing column 0 would pass for the wrong reason.
    """
    g, K, N = 2e-6, 8, 16
    v = np.full(K, 0.05)
    prev = None
    for rr in (0.0, 0.5, 1.0, 2.0, 5.0, 10.0):
        cb = _uniform_crossbar(K, N, g, mode="physical", r_row=rr, r_col=0.0)
        sol = solve_nodal(cb, v)
        cur = float(sol.i_cols[0, N - 1])
        if prev is not None:
            assert cur < prev, f"far-column current did not fall at r={rr}"
        prev = cur
    # and column 0 is at the driver, so it must be unaffected
    cb = _uniform_crossbar(K, N, g, mode="physical", r_row=10.0, r_col=0.0)
    assert float(solve_nodal(cb, v).i_cols[0, 0]) == pytest.approx(g * K * 0.05, rel=1e-12)


def test_physical_mode_converges_to_matmul_as_resistance_vanishes() -> None:
    """Physical mode is a continuous deformation of the matmul, not another code path."""
    K, N, g = 8, 8, 2e-6
    v = np.full(K, 0.05)
    exact = g * K * 0.05
    prev_err = None
    for rr in (1.0, 0.1, 0.01, 1e-3, 1e-4):
        cb = _uniform_crossbar(K, N, g, mode="physical", r_row=rr, r_col=rr)
        sol = solve_nodal(cb, v)
        err = abs(float(sol.i_cols[0, 0]) - exact) / exact
        if prev_err is not None:
            assert err < prev_err, "error must shrink with resistance"
        prev_err = err
    assert prev_err < 1e-3


# --------------------------------------------------------------------------- #
# 3. Closed form: the discrete row ladder, exactly
# --------------------------------------------------------------------------- #
def test_row_ladder_closed_form_matches_the_solver() -> None:
    """The solver reproduces the exact 1D ladder profile to 1e-12 relative.

    Configuration where the 1D formula is *exact* rather than approximate:
    ``r_col = 0`` (column is an ideal wire, so each device really is a resistor to
    ground), ``driver_resistance = 0``, and ``K = 1``.  The only physics present is
    the row ladder, and both sides solve the same discrete equations — so a
    disagreement would be a bug, not a modelling gap.
    """
    g_dev, r_seg, N = 2e-6, 1.0, 16
    cb = _uniform_crossbar(1, N, g_dev, mode="physical", r_row=r_seg, r_col=0.0)
    sol = solve_nodal(cb, np.array([0.05]))

    row_v = sol.row_voltages()[0, 0, :]
    expected = _row_ladder_voltage(g_dev, r_seg, N, v0=0.05)
    for j in range(N):
        assert row_v[j] == pytest.approx(expected[j], rel=1e-12), (
            f"node {j}: solver {row_v[j]:.15e} vs ladder {expected[j]:.15e}"
        )
    # the drop is real, and its size is what the closed form says
    assert row_v[-1] < 0.05 * (1.0 - 1e-6)


def test_ladder_closed_form_is_self_consistent_with_a_direct_linear_solve() -> None:
    """The closed form itself is checked against a dense solve, not just the solver.

    Without this, a wrong closed form and a wrong solver could agree.  The known
    trap is using ``lambda**(n-1)`` for the far end, which forgets that the last
    node has one fewer neighbour: that predicts a 2.1% drop where the true drop is
    0.024%, a factor of 87.
    """
    g_dev, r_seg, N = 2e-6, 1.0, 16
    gr = g_dev * r_seg
    n = N - 1
    A = np.zeros((n, n))
    b = np.zeros(n)
    for j in range(n):
        node = j + 1
        A[j, j] = (2.0 if node < N - 1 else 1.0) + gr
        if j > 0:
            A[j, j - 1] = -1.0
        if j < n - 1:
            A[j, j + 1] = -1.0
    b[0] = 1.0
    dense = np.concatenate(([1.0], np.linalg.solve(A, b)))
    closed = _row_ladder_voltage(g_dev, r_seg, N)
    assert np.max(np.abs(dense - closed)) < 1e-12


def test_closed_form_predicts_every_column_of_a_thin_tile() -> None:
    """A 2-row tile with no column resistance obeys the row ladder column by column.

    Column ``n``'s current is ``sum_k g * V[row_k, tap_n]``.  In this uniform tile
    every row is identical, so it is ``K * g * ladder[n]``.  (It is easy to
    over-count here: a row drives *every* column, so the ``K`` factor multiplies
    each column individually, it does not sum the columns together.)
    """
    g_dev, r_seg, K, N = 2e-6, 1.0, 2, 16
    v = np.full(K, 0.05)
    cb = _uniform_crossbar(K, N, g_dev, mode="physical", r_row=r_seg, r_col=0.0)
    sol = solve_nodal(cb, v)

    profile = _row_ladder_voltage(g_dev, r_seg, N, v0=0.05)
    for n in range(N):
        predicted = K * g_dev * float(profile[n])
        assert float(sol.i_cols[0, n]) == pytest.approx(predicted, rel=1e-12), (
            f"column {n}: {float(sol.i_cols[0, n]):.6e} vs ladder {predicted:.6e}"
        )

    # The naive open-wire formula gets the *drop* wrong by two orders of magnitude:
    # it predicts a 2.1% drop where the true drop is 0.024%, because it omits the
    # last node's terminating device.
    gr = g_dev * r_seg
    naive_far = 0.05 * (1.0 + 0.5 * gr - np.sqrt(gr + 0.25 * gr * gr)) ** (N - 1)
    drop_true = 0.05 - float(profile[-1])
    drop_naive = 0.05 - float(naive_far)
    assert drop_naive > 10.0 * drop_true, (
        f"the open-wire formula predicts a {drop_naive:.3e} V drop against the true "
        f"{drop_true:.3e} V; if it is not much worse, the documented derivation of "
        f"the far-end boundary condition is suspect"
    )


def test_column_resistance_adds_error_in_the_expected_direction() -> None:
    """Turning the column line on makes the read error strictly worse.

    The 1D row formula cannot predict the 2D magnitude (the column line drops too),
    so this test asserts the *direction* and reports the size, which is what the
    report quotes.
    """
    g_dev, r_seg, K, N = 2e-6, 1.0, 8, 16
    v = np.full(K, 0.05)
    exact = g_dev * K * 0.05
    drops = {}
    for rc in (0.0, 0.5, 1.0, 2.0):
        cb = _uniform_crossbar(K, N, g_dev, mode="physical", r_row=r_seg, r_col=rc)
        sol = solve_nodal(cb, v)
        drops[rc] = abs(float(sol.i_cols[0, 0]) - exact) / exact
    assert drops[0.0] < drops[0.5] < drops[1.0] < drops[2.0], drops
    assert drops[2.0] > 1.5 * drops[0.0], (
        f"column resistance contributed only {drops[2.0] / drops[0.0]:.2f}x the "
        f"row-only error; the test would not discriminate"
    )


# --------------------------------------------------------------------------- #
# 4. The loophole: a hidden matmul gets this wrong
# --------------------------------------------------------------------------- #
def test_column_current_responds_to_the_solved_field_not_the_input_voltage() -> None:
    """Perturb one cell; the response must match the *field*, not the drive.

    A hidden matmul computes ``dI/dG[k0,n0] = v_rows[k0]``.  The network computes
    ``v_cell[k0,n0]``, which is smaller because of the IR drop along the row *and*
    the column.  That gap is sign-definite and measurable, so this test
    distinguishes "solved the network" from "multiplied the matrix" without
    monkeypatching anything.

    The wire resistance is chosen so the array is in a *realistic* operating
    regime: ``g * r_row = 2e-6 * 2.5e5 = 0.5``, i.e. a segment drop comparable to
    a device current, which is where CIM arrays actually live.  At ``r_row = 5``
    ohm the array is essentially ideal and the test could not discriminate — that
    would be a vacuous test, so the resistance is set deliberately.
    """
    K, N, g = 8, 8, 2e-6
    v = np.full(K, 0.05)
    rr, rc = 2.5e5, 5.0e4  # g*r_row = 0.5: a realistic IR-drop regime

    base = _uniform_crossbar(K, N, g, mode="physical", r_row=rr, r_col=rc)
    sol = solve_nodal(base, v)

    dg = 1e-11
    k0, n0 = K - 1, N // 2  # far from the driver on the row axis
    pert = _uniform_crossbar(
        K, N, g, override=(k0, n0, g + dg), mode="physical", r_row=rr, r_col=rc
    )
    sol_p = solve_nodal(pert, v)

    empirical = float(sol_p.i_cols[0, n0] - sol.i_cols[0, n0])
    from_field = float(sol.v_cells[0, k0, n0] * dg)
    from_drive = float(v[k0] * dg)

    # the gap between the two predictions must be big enough to discriminate
    assert abs(from_drive - from_field) / abs(from_drive) > 0.05, (
        f"IR drop at this operating point changes the prediction by only "
        f"{abs(from_drive - from_field) / abs(from_drive):.3%}; "
        f"the test would not prove anything"
    )
    # the field-based estimate is much closer than the drive-based one
    err_field = abs(empirical - from_field)
    err_drive = abs(empirical - from_drive)
    assert err_field < 0.5 * err_drive, (
        f"field estimate {from_field:.6e} is not clearly better than the "
        f"drive-based {from_drive:.6e} (empirical {empirical:.6e})"
    )


def test_ideal_and_physical_differ_by_more_than_roundoff_at_large_size() -> None:
    """The two modes are genuinely different computations at realistic size."""
    K, N = 32, 32
    cb_i, _ = _signed_crossbar(K, N, mode="ideal")
    cb_p, _ = _signed_crossbar(K, N, mode="physical", r_row=1.0, r_col=1.0)
    x = np.random.default_rng(99).normal(size=K) * 0.1
    y_i = solve_nodal(cb_i, x).output_current_differential()
    y_p = solve_nodal(cb_p, x).output_current_differential()
    rel = float(np.max(np.abs(y_i - y_p))) / max(float(np.max(np.abs(y_i))), 1e-30)
    assert rel > 1e-3, f"modes differ by only {rel:.3e}, too little to be meaningful"


# --------------------------------------------------------------------------- #
# 5. Supplementary guard: no matmul in the compute path
# --------------------------------------------------------------------------- #
def test_solver_does_not_use_matmul_or_dot(monkeypatch) -> None:
    """Poison ``np.dot``/``np.matmul``; a nodal solve still works.

    ``numpy.ndarray.__matmul__`` is immutable on this numpy build, so it cannot be
    patched; ``np.dot`` and ``np.matmul`` can.  This is a *supplementary* guard —
    passing does not prove there is no contraction (``einsum`` would slip through),
    which is why the substantive proof is the field-perturbation test above.
    """
    K, N = 8, 8
    cb, _ = _signed_crossbar(K, N, mode="physical")

    def _boom(*_a, **_k):
        raise AssertionError("dot/matmul called in the analog compute path")

    monkeypatch.setattr(np, "dot", _boom, raising=False)
    monkeypatch.setattr(np, "matmul", _boom, raising=False)
    monkeypatch.setattr(np, "vdot", _boom, raising=False)

    sol = solve_nodal(cb, np.linspace(0.05, -0.05, K))
    assert sol.i_cols.shape == (2, N)
    assert sol.residual < 1e-10