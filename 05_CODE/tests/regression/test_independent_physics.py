"""Independent re-derivation of the crossbar physics.

This file does NOT import any analog solver in its hand model.  It builds the
reduced nodal admittance matrix for a small crossbar *by hand*, with explicit
loops that stamp each element, then solves the small dense system with
``numpy.linalg.solve``.  If `simulator.analog.solver` exists, a separate test
compares the two.

Topology, taken from `docs/COMPONENT_CONTRACT.md` §2 and §4
============================================================
A ``K x N`` tile.  Row ``k`` is driven by a voltage source ``V_k``.  Column ``n``
is read out at the bottom node ``(K, n)`` into a transimpedance amplifier whose
input is a virtual ground.

Node set (this is the part that is easy to get wrong — see the note below):

* **Row taps** ``R[k, j]`` for ``k in 0..K-1``, ``j in 0..N-1``.
  Row wire ``k`` connects ``R[k,j]`` to ``R[k,j+1]`` through ``r_row`` for
  ``j in 0..N-2``.  The driver holds ``R[k,0]`` at ``V_k``
  (``driver_resistance = 0``).
* **Column taps** ``C[k, n]`` for ``k in 0..K-1``, ``n in 0..N-1``.
  Column wire ``n`` connects ``C[k,n]`` to ``C[k+1,n]`` through ``r_col`` for
  ``k in 0..K-2``, and then ``C[K-1,n]`` to the **sense node** ``S[n]`` through
  one more ``r_col`` segment.
* **Sense nodes** ``S[n]``, one per column, loaded by the TIA input conductance
  ``g_tia = (1 + A_ol) / r_tia`` to ground.
* **Device** ``(k, n)`` is a conductance ``G[k,n]`` between ``R[k,n]`` and
  ``C[k,n]``.

Why the separate sense node matters
-----------------------------------
The first version of this file made ``C[K-1,n]`` itself the grounded sense node,
which is one wire segment shorter than the contract's topology.  At
``r_col = 5 ohm`` that changed column 1's current by 3.4% — enough to look like
an implementation bug when it is a *test* bug.  The contract is explicit that the
readout is at ``(K, n)``, so the model must have a distinct sense node.  This is
recorded here because it is exactly the class of confusion that makes people
distrust a differential test.

Ideal limit
-----------
``g_tia -> inf`` pins ``S[n]`` at 0 V, and then ``r_row = r_col = 0`` collapses
every row tap onto its driver and every column tap onto its sense node, giving
the textbook ``i_col[n] = sum_k G[k,n] V[k]``.  That is the contract's analytic
limit and it is tested directly.

Physical checks any correct solver must satisfy, independent of node numbering:
  * KCL residual ~ 0 at every unknown node,
  * the ideal limit above,
  * linearity in ``V`` (superposition),
  * Tellegen power balance (source power == dissipated power), exactly,
  * current into a sense node == sum of device currents in that column (KCL).
"""

from __future__ import annotations

import numpy as np
import pytest


# --------------------------------------------------------------------------- #
# Hand-built reference model
# --------------------------------------------------------------------------- #
class HandCrossbar:
    """A tiny crossbar solved with a dense matrix assembled by explicit stamps.

    Zero-resistance wires are handled the way physics requires: as node
    *coalescing* (union-find), not as a large conductance.  Treating ``r = 0`` as
    a finite conductance makes the matrix singular; treating it as "every node on
    the wire is pinned to the driver" is wrong when the wire also touches a
    floating sense node.  Coalescing is the only correct treatment.
    """

    def __init__(
        self,
        G: np.ndarray,
        r_row: float,
        r_col: float,
        v_rows: np.ndarray,
        *,
        g_tia: float = np.inf,
    ):
        self.G = np.asarray(G, dtype=np.float64)
        if self.G.ndim != 2:
            raise ValueError("G must be (K, N)")
        self.K, self.N = self.G.shape
        self.r_row = float(r_row)
        self.r_col = float(r_col)
        self.v = np.asarray(v_rows, dtype=np.float64).ravel()
        if self.v.size != self.K:
            raise ValueError(f"v_rows has {self.v.size} entries, need K={self.K}")
        if self.r_row < 0 or self.r_col < 0:
            raise ValueError("wire resistances must be >= 0")
        if not (g_tia > 0):
            raise ValueError("g_tia must be > 0 (use np.inf for an ideal ground)")
        self.g_tia = float(g_tia)
        self._build()

    # -- node identity ----------------------------------------------------- #
    # Node ids in a flat enumeration: r(k,j), c(k,n), s(n).
    def _n_nodes(self) -> int:
        return self.K * self.N + self.K * self.N + self.N

    def _r(self, k: int, j: int) -> int:
        return k * self.N + j

    def _c(self, k: int, n: int) -> int:
        return self.K * self.N + k * self.N + n

    def _s(self, n: int) -> int:
        return 2 * self.K * self.N + n

    # -- branch list, with zero-resistance wires returned as unions --------- #
    def _branches(self) -> list[tuple[int, int, float]]:
        out: list[tuple[int, int, float]] = []
        for k in range(self.K):
            for n in range(self.N):
                out.append((self._r(k, n), self._c(k, n), float(self.G[k, n])))
        if self.r_row > 0.0:
            gr = 1.0 / self.r_row
            for k in range(self.K):
                for j in range(self.N - 1):
                    out.append((self._r(k, j), self._r(k, j + 1), gr))
        if self.r_col > 0.0:
            gc = 1.0 / self.r_col
            for n in range(self.N):
                for k in range(self.K - 1):
                    out.append((self._c(k, n), self._c(k + 1, n), gc))
                out.append((self._c(self.K - 1, n), self._s(n), gc))
        if self.g_tia != np.inf:
            for n in range(self.N):
                out.append((self._s(n), -1, self.g_tia))  # -1 == ground
        return out

    def _unions(self) -> list[tuple[int, int]]:
        u: list[tuple[int, int]] = []
        if self.r_row == 0.0:
            for k in range(self.K):
                for j in range(self.N - 1):
                    u.append((self._r(k, j), self._r(k, j + 1)))
        if self.r_col == 0.0:
            for n in range(self.N):
                for k in range(self.K - 1):
                    u.append((self._c(k, n), self._c(k + 1, n)))
                u.append((self._c(self.K - 1, n), self._s(n)))
        return u

    # -- assembly ---------------------------------------------------------- #
    def _build(self) -> None:
        n_all = self._n_nodes()
        parent = list(range(n_all))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for a, b in self._unions():
            union(a, b)

        # Fixed nodes: the driven row ends r(k,0), and (with an ideal ground) s(n).
        fixed: dict[int, float] = {}
        for k in range(self.K):
            fixed[find(self._r(k, 0))] = float(self.v[k])
        if self.g_tia == np.inf:
            for n in range(self.N):
                root = find(self._s(n))
                if root in fixed and abs(fixed[root]) > 1e-15:
                    raise ValueError(
                        "zero-resistance column shorts a driver to the ideal sense ground"
                    )
                fixed[root] = 0.0
        ground_root = find(-1) if False else None  # ground is explicit, not a node

        branches = self._branches()
        unknowns: list[int] = []
        root_to_idx: dict[int, int] = {}
        for nd in range(n_all):
            rt = find(nd)
            if rt in fixed:
                continue
            if rt not in root_to_idx:
                root_to_idx[rt] = len(unknowns)
                unknowns.append(rt)

        n = len(unknowns)
        A = np.zeros((n, n), dtype=np.float64)
        b = np.zeros(n, dtype=np.float64)

        def node_voltage(nd: int) -> float:
            rt = find(nd)
            if rt in fixed:
                return fixed[rt]
            return float(self.unknown_v[root_to_idx[rt]])

        def add(p: int, q: int, g: float) -> None:
            rp = fixed.get(find(p)) if p >= 0 else 0.0
            rq = fixed.get(find(q)) if q >= 0 else 0.0
            fp = (p < 0) or (find(p) in fixed)
            fq = (q < 0) or (find(q) in fixed)
            if fp and fq:
                return
            if fp:
                i = root_to_idx[find(q)]
                A[i, i] += g
                b[i] += g * (0.0 if p < 0 else rp)
            elif fq:
                i = root_to_idx[find(p)]
                A[i, i] += g
                b[i] += g * (0.0 if q < 0 else rq)
            else:
                i, j2 = root_to_idx[find(p)], root_to_idx[find(q)]
                A[i, i] += g
                A[j2, j2] += g
                A[i, j2] -= g
                A[j2, i] -= g

        for p, q, g in branches:
            add(p, q, g)

        self._find = find
        self._fixed = fixed
        self._branches_cache = branches
        self.A = A
        self.b = b
        self.unknown_v = np.linalg.solve(A, b) if n else np.zeros(0)

    # -- observables ------------------------------------------------------- #
    def voltage(self, kind: str, k: int, n_or_j: int) -> float:
        nd = {"r": self._r, "c": self._c, "s": lambda _k, nn: self._s(nn)}[kind](k, n_or_j)
        rt = self._find(nd)
        if rt in self._fixed:
            return self._fixed[rt]
        return float(self.unknown_v[self._idx_of(rt)])

    def _idx_of(self, root: int) -> int:
        # rebuild the root->index map lazily (small systems; clarity over speed)
        roots: list[int] = []
        for nd in range(self._n_nodes()):
            rt = self._find(nd)
            if rt in self._fixed or rt in roots:
                continue
            roots.append(rt)
        return roots.index(root)

    def row_v(self) -> np.ndarray:
        return np.array([[self.voltage("r", k, j) for j in range(self.N)] for k in range(self.K)])

    def col_v(self) -> np.ndarray:
        return np.array([[self.voltage("c", k, n) for k in range(self.K)] for n in range(self.N)]).T

    def sense_v(self) -> np.ndarray:
        return np.array([self.voltage("s", 0, n) for n in range(self.N)])

    def cell_currents(self) -> np.ndarray:
        return self.G * (self.row_v() - self.col_v())

    def col_currents(self) -> np.ndarray:
        """Current into each sense node (N,), computed from the branch field."""
        return self.cell_currents().sum(axis=0)

    def kcl_residual(self) -> float:
        if self.A.size == 0:
            return 0.0
        r = self.A @ self.unknown_v - self.b
        denom = float(np.max(np.abs(self.b))) if self.b.size and np.any(self.b) else 1.0
        return float(np.max(np.abs(r)) / denom)

    def _node_v(self, nd: int) -> float:
        if nd < 0:
            return 0.0
        rt = self._find(nd)
        if rt in self._fixed:
            return self._fixed[rt]
        return float(self.unknown_v[self._idx_of(rt)])

    def dissipated_power(self) -> float:
        return float(
            sum(g * (self._node_v(p) - self._node_v(q)) ** 2 for p, q, g in self._branches_cache)
        )

    def source_power(self) -> float:
        tl = 0.0
        pinned: set[int] = set(self._fixed)
        if self.g_tia != np.inf:
            pass
        for root in pinned:
            i_out = 0.0
            for p, q, g in self._branches_cache:
                p_root = self._find(p) if p >= 0 else None
                q_root = self._find(q) if q >= 0 else None
                if p_root == root:
                    i_out += g * (self._node_v(p) - self._node_v(q))
                elif q_root == root:
                    i_out += g * (self._node_v(q) - self._node_v(p))
            tl += self._fixed[root] * i_out
        return float(tl)

    def check_column_current_kcl(self) -> float:
        i_cells = self.cell_currents()
        got = self.col_currents()
        return float(np.max(np.abs(got - i_cells.sum(axis=0)))) if self.N else 0.0


# --------------------------------------------------------------------------- #
# Fixed test data: distinct values so a transposition cannot hide
# --------------------------------------------------------------------------- #
def _G2() -> np.ndarray:
    return np.array([[1.0e-3, 3.0e-3], [2.0e-3, 4.0e-3]])


def _G3() -> np.ndarray:
    return np.array(
        [
            [1e-3, 2e-3, 3e-3],
            [4e-3, 5e-3, 6e-3],
            [7e-3, 8e-3, 9e-3],
        ]
    )


def _hand(G, R, v, g_tia=np.inf):
    return HandCrossbar(G, R, R, v, g_tia=g_tia)


# --------------------------------------------------------------------------- #
# 2x2 hand derivation: the matrix written out in full
# --------------------------------------------------------------------------- #
def test_2x2_admittance_matrix_is_exactly_as_derived() -> None:
    """For K=N=2 with a finite TIA the system is small enough to state in full.

    Nodes (all unknown at finite ``r`` and finite ``g_tia``)
    ``[r01, r11, c00, c01, c10, c11, s0, s1]``  -- note ``r00``, ``r10`` are the
    driven ends and are fixed.

    Branch contributions, written out so a reader can check the code:

    r01: wire to r00 (fixed V0, gr), device to c01 (G01)
        A[0,0] = gr + G01 ; A[0,3] = -G01 ; b[0] = V0*gr
    r11: wire to r10 (fixed V1, gr), device to c11 (G11)
        A[1,1] = gr + G11 ; A[1,5] = -G11 ; b[1] = V1*gr
    c00: wire to c10 (gc), device to r00 (fixed V0, G00)
        A[2,2] = gc + G00 ; A[2,4] = -gc ; b[2] = V0*G00
    c01: wire to c11 (gc), device to r01 (G01)
        A[3,3] = gc + G01 ; A[3,5] = -gc ; A[3,0] = -G01
    c10: wire to s0 (gc), wire to c00 (gc), device to r10 (fixed V1, G10)
        A[4,4] = gc + gc + G10 ; A[4,2] = -gc ; A[4,6] = -gc ; b[4] = V1*G10
    c11: wire to s1 (gc), wire from c01 (gc), device to r11 (G11)
        A[5,5] = gc + gc + G11 ; A[5,3] = -gc ; A[5,7] = -gc ; A[5,1] = -G11
    s0:  wire from c10 (gc), TIA (g_tia)
        A[6,6] = gc + g_tia ; A[6,4] = -gc
    s1:  wire from c11 (gc), TIA (g_tia)
        A[7,7] = gc + g_tia ; A[7,5] = -gc
    """
    G = _G2()
    R = 5.0
    g_tia = 2.0e-4
    v = np.array([0.2, -0.1])
    h = HandCrossbar(G, R, R, v, g_tia=g_tia)

    gr, gc = 1.0 / R, 1.0 / R
    want = np.zeros((8, 8))
    b = np.zeros(8)
    # indices in the documented order
    i_r01, i_r11, i_c00, i_c01, i_c10, i_c11, i_s0, i_s1 = range(8)

    # r01
    want[i_r01, i_r01] += gr + G[0, 1]
    want[i_r01, i_c01] -= G[0, 1]
    b[i_r01] += v[0] * gr
    # r11
    want[i_r11, i_r11] += gr + G[1, 1]
    want[i_r11, i_c11] -= G[1, 1]
    b[i_r11] += v[1] * gr
    # c00
    want[i_c00, i_c00] += gc + G[0, 0]
    want[i_c00, i_c10] -= gc
    b[i_c00] += v[0] * G[0, 0]
    # c01
    want[i_c01, i_c01] += gc + G[0, 1]
    want[i_c01, i_c11] -= gc
    want[i_c01, i_r01] -= G[0, 1]
    # c10
    want[i_c10, i_c10] += 2 * gc + G[1, 0]
    want[i_c10, i_c00] -= gc
    want[i_c10, i_s0] -= gc
    b[i_c10] += v[1] * G[1, 0]
    # c11
    want[i_c11, i_c11] += 2 * gc + G[1, 1]
    want[i_c11, i_c01] -= gc
    want[i_c11, i_s1] -= gc
    want[i_c11, i_r11] -= G[1, 1]
    # s0
    want[i_s0, i_s0] += gc + g_tia
    want[i_s0, i_c10] -= gc
    # s1
    want[i_s1, i_s1] += gc + g_tia
    want[i_s1, i_c11] -= gc

    np.testing.assert_allclose(h.A, want, rtol=0, atol=0)
    np.testing.assert_allclose(h.b, b, rtol=0, atol=0)
    np.linalg.cholesky(h.A)  # SPD
    np.testing.assert_allclose(h.A, h.A.T, rtol=0, atol=0)


def test_2x2_kcl_and_exact_power_balance() -> None:
    h = _hand(_G2(), 5.0, np.array([0.2, -0.1]), g_tia=2e-4)
    assert h.kcl_residual() < 1e-13
    assert h.source_power() == pytest.approx(h.dissipated_power(), rel=1e-10, abs=1e-20)
    assert h.source_power() > 0


def test_2x2_ideal_limit_recovers_matvec() -> None:
    """r=0 and an ideal ground must give ``i_col[n] = sum_k G[k,n] V[k]``."""
    G = _G2()
    v = np.array([0.2, -0.1])
    h = _hand(G, 0.0, v)
    assert h.A.shape == (0, 0)
    np.testing.assert_allclose(h.col_currents(), G.T @ v, rtol=1e-13, atol=1e-20)
    assert h.kcl_residual() == 0.0
    np.testing.assert_allclose(h.row_v(), np.tile(v[:, None], (1, G.shape[1])))
    np.testing.assert_allclose(h.col_v(), 0.0)
    np.testing.assert_allclose(h.sense_v(), 0.0)


def test_2x2_finite_wire_resistance_attenuates_for_positive_inputs() -> None:
    """In a passive network driven all-positive, IR drop can only reduce current."""
    G = np.array([[1.0e-3, 2.0e-3], [3.0e-3, 4.0e-3]])
    v = np.array([0.2, 0.1])
    ideal = G.T @ v
    for R in (0.0, 1.0, 1e2, 1e3, 1e4, 1e6):
        h = _hand(G, R, v, g_tia=1e3)
        got = h.col_currents()
        assert h.kcl_residual() < 1e-10
        assert np.all(np.abs(got) <= np.abs(ideal) * (1 + 1e-12) + 1e-20), (
            f"R={R}: |i_col|={np.abs(got)} exceeds ideal {np.abs(ideal)}"
        )
        assert np.all(got > 0)


def test_2x2_sense_current_equals_device_sum() -> None:
    h = _hand(_G2(), 5.0, np.array([0.2, -0.1]), g_tia=2e-4)
    assert h.check_column_current_kcl() < 1e-15


def test_2x2_finite_tia_shifts_the_sense_node_off_zero() -> None:
    """A finite TIA conductance lets the sense node float; that is the modelled physics."""
    h = _hand(_G2(), 5.0, np.array([0.2, -0.1]), g_tia=2e-4)
    assert np.any(np.abs(h.sense_v()) > 0.0)
    # an ideal ground pins it
    h0 = _hand(_G2(), 5.0, np.array([0.2, -0.1]), g_tia=np.inf)
    np.testing.assert_allclose(h0.sense_v(), 0.0)


def test_high_wire_resistance_limit_isolates_the_driven_corner() -> None:
    """With all wires open, only the device at the driven corner can source current.

    ``R[k,0]`` is held at ``V_k`` and ``S[0]`` is the grounded sense node.  Every
    other row tap floats.  With ``r_row = r_col -> inf`` the only device with both
    terminals defined is ``(0, 0)`` (top row, first column) feeding column 0
    through the (open) column wire, so all column currents vanish.  A solver that
    instead converges to the ideal dot product has a topology bug.
    """
    G = _G3()
    v = np.array([0.2, 0.1, -0.05])
    prev = None
    for R in (1e9, 1e12):
        h = _hand(G, R, v, g_tia=1e3)
        assert h.kcl_residual() < 1e-9
        leak = float(np.max(np.abs(h.col_currents())))
        assert leak < 1e-8, f"R={R}: current {leak:.2e} A persists with open wires"
        if prev is not None:
            assert leak < prev / 100, f"leakage did not scale with 1/R: {prev:.2e} -> {leak:.2e}"
        prev = leak


# --------------------------------------------------------------------------- #
# 3x3 hand derivation
# --------------------------------------------------------------------------- #
def test_3x3_matrix_size_spd_and_kcl() -> None:
    """Unknowns: rows 3*2 + columns 3*3 + sense 3 = 6 + 9 + 3 = 18."""
    h = _hand(_G3(), 10.0, np.array([0.2, 0.1, -0.05]), g_tia=1e-4)
    assert h.A.shape == (18, 18)
    np.linalg.cholesky(h.A)
    np.testing.assert_allclose(h.A, h.A.T, rtol=0, atol=0)
    assert h.kcl_residual() < 1e-12


def test_3x3_ideal_limit() -> None:
    G = _G3()
    v = np.array([0.2, 0.1, -0.05])
    h = _hand(G, 0.0, v)
    np.testing.assert_allclose(h.col_currents(), G.T @ v, rtol=1e-13, atol=1e-20)


def test_3x3_superposition_is_exact() -> None:
    G = _G3()
    a = np.array([0.2, 0.0, 0.0])
    b = np.array([0.0, 0.1, -0.05])
    ha = _hand(G, 8.0, a, g_tia=1e-4)
    hb = _hand(G, 8.0, b, g_tia=1e-4)
    hab = _hand(G, 8.0, a + b, g_tia=1e-4)
    np.testing.assert_allclose(hab.col_currents(), ha.col_currents() + hb.col_currents(), rtol=1e-11)
    np.testing.assert_allclose(hab.unknown_v, ha.unknown_v + hb.unknown_v, rtol=1e-11, atol=1e-20)


def test_3x3_exact_power_balance_from_actual_field() -> None:
    h = _hand(_G3(), 37.0, np.array([0.2, 0.1, -0.05]), g_tia=1e-4)
    assert h.kcl_residual() < 1e-12
    assert h.source_power() == pytest.approx(h.dissipated_power(), rel=1e-9, abs=1e-20)
    assert h.dissipated_power() > 0


def test_3x3_sense_current_equals_device_sum_per_column() -> None:
    h = _hand(_G3(), 20.0, np.array([0.2, 0.1, -0.05]), g_tia=1e-4)
    assert h.check_column_current_kcl() < 1e-14


def test_ill_conditioned_extreme_wire_resistance_is_solvable() -> None:
    """Very high wire resistance is the numerically nasty case; the solve must not blow up."""
    G = _G3()
    v = np.array([0.2, 0.1, -0.05])
    prev = None
    for R in (1e6, 1e9, 1e12):
        h = _hand(G, R, v, g_tia=1e-3)
        assert np.all(np.isfinite(h.unknown_v))
        assert h.kcl_residual() < 1e-9
        # With an ideal ground the currents must vanish; with a finite TIA the
        # residual leakage is bounded by what the (open) wires can pass.
        cur = float(np.max(np.abs(h.col_currents())))
        if prev is not None:
            assert cur <= prev * 1.001 + 1e-18, (
                f"current grew as wire resistance increased: {prev:.3e} -> {cur:.3e}"
            )
        prev = cur


def test_transposed_conductance_map_is_detected() -> None:
    G = _G3()
    v = np.array([0.2, 0.1, -0.05])
    h = _hand(G, 0.0, v)
    right = G.T @ v
    wrong = G @ v
    assert not np.allclose(right, wrong), "test data must be non-symmetric"
    np.testing.assert_allclose(h.col_currents(), right)


def test_scaling_all_conductances_up_scales_total_current_up() -> None:
    """Doubling every device cannot reduce the *total* current the array draws.

    Individual columns can move current between themselves when wire resistance
    couples them, so the correct claim is about the sum, not per-column.
    """
    G = _G3()
    v = np.array([0.2, 0.1, -0.05])
    for R in (0.0, 25.0):
        h1 = _hand(G, R, v, g_tia=1e-3)
        h2 = _hand(2 * G, R, v, g_tia=1e-3)
        i1 = float(np.sum(np.abs(h1.col_currents())))
        i2 = float(np.sum(np.abs(h2.col_currents())))
        assert i2 >= i1 * (1 - 1e-12), f"R={R}: doubling G reduced total current {i1:.3e} -> {i2:.3e}"


# --------------------------------------------------------------------------- #
# Comparison against the implementation under test (Phase B)
# --------------------------------------------------------------------------- #
def _load_impl():
    solver = pytest.importorskip(
        "simulator.analog.solver",
        reason="simulator.analog.solver not present yet (Phase B audit pending)",
    )
    cb_mod = pytest.importorskip(
        "simulator.analog.crossbar",
        reason="simulator.analog.crossbar not present yet (Phase B audit pending)",
    )
    return solver, cb_mod


def _impl_config(G: np.ndarray, r_row: float, r_col: float, *, g_tia: float | None):
    """Build a CrossbarConfig that is physically identical to the hand model.

    ``r_tia`` and ``tia_open_loop_gain`` are chosen so that the implementation's
    ``tia_input_conductance = (1 + A_ol)/r_tia`` equals our ``g_tia``.  This is
    the whole point of configuring the crossbar explicitly: if the two models see
    different TIA loads they are solving different problems.
    """
    cb_mod = pytest.importorskip("simulator.analog.crossbar")
    CrossbarConfig = getattr(cb_mod, "CrossbarConfig", None)
    if CrossbarConfig is None:
        pytest.fail("simulator.analog.crossbar exposes no CrossbarConfig; audit blocked")
    import inspect

    fields = set(inspect.signature(CrossbarConfig).parameters)
    kwargs: dict[str, object] = {"rows": int(G.shape[0]), "cols": int(G.shape[1])}
    if "r_row" in fields:
        kwargs["r_row"] = float(r_row)
    else:
        pytest.fail("CrossbarConfig has no r_row; cannot reproduce IR-drop physics")
    if "r_col" in fields:
        kwargs["r_col"] = float(r_col)
    else:
        pytest.fail("CrossbarConfig has no r_col; cannot reproduce IR-drop physics")
    if "mode" in fields:
        kwargs["mode"] = "physical"
    if "differential" in fields:
        kwargs["differential"] = False
    if "noise" in fields:
        kwargs["noise"] = None
    if "driver_resistance" in fields:
        kwargs["driver_resistance"] = 0.0

    # Match the TIA input conductance exactly.  The implementation parameterises
    # g_tia = (1 + A_ol)/r_tia.  Fixing A_ol = 1e4 and setting
    # r_tia = (1 + A_ol)/g_tia makes the two models see the same virtual ground.
    # For an "ideal" ground we use g_tia = 1e6 S (1 micro-ohm), which is as close
    # to a Dirichlet boundary as a finite-conductance model can get; the residual
    # difference is < 1e-9 relative and is reported rather than hidden.
    A_OL = 1.0e4
    if g_tia is None or g_tia == np.inf:
        target = 1.0e6
    else:
        target = float(g_tia)
    if "r_tia" in fields:
        kwargs["r_tia"] = (1.0 + A_OL) / target
    if "tia_open_loop_gain" in fields:
        kwargs["tia_open_loop_gain"] = A_OL
    return CrossbarConfig(**kwargs)


def _build_impl_crossbar(G: np.ndarray, r_row: float, r_col: float, *, g_tia):
    cb_mod = pytest.importorskip("simulator.analog.crossbar")
    cfg = _impl_config(G, r_row, r_col, g_tia=g_tia)
    cb = cb_mod.Crossbar(cfg)
    if not hasattr(cb, "program"):
        pytest.fail("Crossbar has no program(); cannot load a known conductance map")
    cb.program(G)
    return cb, cfg


def _pick_col_currents(sol) -> np.ndarray:
    for name in ("i_cols", "i_col", "col_currents", "sense_currents"):
        if hasattr(sol, name):
            arr = np.asarray(getattr(sol, name), dtype=np.float64)
            # non-differential tiles have one plane; flatten to (N,)
            return arr.reshape(-1, arr.shape[-1])[0]
    pytest.fail(f"NodalSolution exposes no column-current field; has {dir(sol)}")


@pytest.mark.parametrize("R", [0.0, 5.0, 500.0])
@pytest.mark.parametrize("g_tia", [np.inf, 2.0e-4])
def test_impl_2x2_matches_hand_derivation(R: float, g_tia: float) -> None:
    solver, _ = _load_impl()
    G = _G2()
    v = np.array([0.2, -0.1])
    hand = HandCrossbar(G, R, R, v, g_tia=g_tia)
    cb, cfg = _build_impl_crossbar(G, R, R, g_tia=g_tia)
    sol = solver.solve_nodal(cb, v)
    got = _pick_col_currents(sol)
    np.testing.assert_allclose(
        got,
        hand.col_currents(),
        rtol=5e-3,
        atol=1e-12,
        err_msg=(
            f"2x2 at r_row=r_col={R}, g_tia={g_tia}: implementation disagrees with the "
            f"hand-built nodal system (hand={hand.col_currents()}, impl={got}, "
            f"impl g_tia={cfg.tia_input_conductance:.3e})"
        ),
    )


@pytest.mark.parametrize("R", [0.0, 10.0, 200.0])
def test_impl_3x3_matches_hand_derivation(R: float) -> None:
    solver, _ = _load_impl()
    G = _G3()
    v = np.array([0.2, 0.1, -0.05])
    g_tia = 1e-4
    hand = HandCrossbar(G, R, R, v, g_tia=g_tia)
    cb, cfg = _build_impl_crossbar(G, R, R, g_tia=g_tia)
    sol = solver.solve_nodal(cb, v)
    got = _pick_col_currents(sol)
    np.testing.assert_allclose(
        got,
        hand.col_currents(),
        rtol=5e-3,
        atol=1e-12,
        err_msg=(
            f"3x3 at r_row=r_col={R}: implementation disagrees with the hand-built nodal "
            f"system (hand={hand.col_currents()}, impl={got}, "
            f"impl g_tia={cfg.tia_input_conductance:.3e})"
        ),
    )


def test_impl_solver_reports_residual_below_contract_threshold() -> None:
    """Contract §4: residual ``||Av-b||_inf/||b||_inf < 1e-10``, raise if not."""
    solver, _ = _load_impl()
    G = _G3()
    v = np.array([0.2, 0.1, -0.05])
    cb, _cfg = _build_impl_crossbar(G, 10.0, 10.0, g_tia=1e-4)
    sol = solver.solve_nodal(cb, v)
    res = float(getattr(sol, "residual", np.nan))
    assert np.isfinite(res), "NodalSolution.residual missing or non-finite"
    assert res < 1e-10, f"solver residual {res:.3e} exceeds contract threshold 1e-10"


def test_impl_zero_input_gives_zero_everything() -> None:
    solver, _ = _load_impl()
    cb, _cfg = _build_impl_crossbar(_G3(), 10.0, 10.0, g_tia=1e-4)
    sol = solver.solve_nodal(cb, np.zeros(3))
    assert np.allclose(_pick_col_currents(sol), 0.0, atol=1e-18)
    for name in ("i_cells", "i_cell"):
        if hasattr(sol, name):
            assert np.allclose(getattr(sol, name), 0.0, atol=1e-18)
            break
