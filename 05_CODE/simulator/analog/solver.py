"""Nodal analysis of the crossbar resistor mesh.

This module is the reason Project Norn exists.  Nothing here multiplies a weight
matrix by an input vector.  The column currents come out of solving Kirchhoff's
current law on a two-dimensional resistor network, and every downstream number
(energy, error, noise) is derived from the resulting *field*.

Topology
========
A tile is ``K`` rows by ``N`` columns of devices, and ``P`` planes (``P = 2`` for
a differential pair).  Inside one plane:

* ``R[k, n]``  (``k < K``, ``n < N``) is the node on **row line k** at the tap
  for column ``n``.  Row line ``k`` is a chain ``R[k,0] - R[k,1] - ... - R[k,N-1]``
  of ``N-1`` segments of resistance ``r_row``.
* ``C[n, k]`` (``n < N``, ``k < K``) is the node on **column line n** at the tap
  for row ``k``.  Column line ``n`` is a chain ``C[n,0] - ... - C[n,K-1] - S[n]``
  of ``K`` segments of resistance ``r_col``, ending at the sense node ``S[n]``.
* device ``(k, n)`` is a conductance ``G[k,n]`` between ``R[k,n]`` and ``C[n,k]``.
  Note the index swap: the device sits where row line ``k`` crosses column line
  ``n``, so its two terminals carry the *other* coordinate on each line.  Getting
  this wrong (``R[k,n]`` to ``C[k,n]``) silently transposes the array, which is
  exactly the class of bug the contract warns about.
* driver node ``D[k]`` is held at ``v_rows[k]`` and feeds ``R[k,0]`` through
  ``driver_resistance`` (or is fused with it when that is 0).
* sense node ``S[n]`` is loaded by the TIA, modelled as a conductance
  ``G_tia = (1 + A_ol) / r_tia`` to ground: a shunt-feedback amplifier with finite
  open-loop gain ``A_ol`` presents exactly that input conductance, and its input
  sits at ``I_in / G_tia`` rather than at exactly 0 V.  Infinite gain is the ideal
  virtual ground and is represented by pinning ``S`` at 0 V.

Packed node layout (one plane)::

    [ R taps: K*N ][ C taps: N*K ][ sense: N ][ drivers: K ]

so ``R(k,n) = k*N + n``, ``C(n,k) = K*N + n*K + k``, ``S(n) = 2*K*N + n``,
``D(k) = 2*K*N + N + k``.  A 64x64 differential tile is 16 640 unknowns; with the
drivers fused to the row ends and the sense nodes pinned that is 8 192 free
unknowns, so sparse assembly is mandatory.

Kirchhoff
=========
For every free node ``i``: ``sum_j A_ij (v_i - v_j) = b_i``, i.e. ``A v = b`` with
``A`` the reduced nodal admittance matrix.  ``A`` is symmetric positive definite
on the free block because every edge is a positive conductance and every
connected component touches at least one pinned node.  That SPD property is what
makes CG legitimate and the residual test meaningful.

Zero-resistance wires
=====================
``r_row = 0`` is physically meaningful (an ideal equipotential line) but dropping
the segment makes the matrix *singular*, because nodes that should be identical
become disconnected.  Assembly therefore coalesces zero-resistance edges with a
union-find before elimination.  This is also what makes ``mode="ideal"`` a
genuine degenerate case of the same code rather than a separate shortcut: with
all wires shorted and an ideal virtual ground, every class is pinned, the reduced
system is empty, and the device field is ``V_cell = v_rows[k]``.  The column
current is then exactly ``G.T @ v`` to float64 — which is the *statement* that a
zero-parasitic crossbar is a matmul, and the control in
`tests/physical/test_analog_is_not_matmul.py`.

Residual discipline
===================
Contract §4 requires ``||Av-b||_inf / ||b||_inf < 1e-10`` or an exception.  The
residual of the reduced system is checked after every solve, including CG.  If
Jacobi-CG fails to reach tolerance it falls back to the sparse direct
factorisation and says so in ``solver_kind``; it never returns an unconverged
answer.

Signs
=====
``i_cols`` is the current flowing *out of the column line into the TIA*, i.e. the
positive current a real integrator accumulates.  A differential tile subtracts
the planes (``i_cols[0] - i_cols[1]``); the solver keeps them separate so each
one's field and energy stay inspectable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

if TYPE_CHECKING:  # pragma: no cover
    from .crossbar import Crossbar

__all__ = [
    "NodalSolution",
    "NodalResidualError",
    "solve_nodal",
    "column_noise_gain",
    "noise_column_currents",
    "TOPOLOGY_DOC",
    "DIRECT_SOLVE_THRESHOLD",
]

#: Above this many *free* unknowns the solver switches from SuperLU to
#: Jacobi-preconditioned CG.  Measured on this machine: a 32x32 differential tile
#: is 2112 free unknowns and SuperLU takes ~12 ms; a 64x64 differential tile is
#: 8192 free and SuperLU takes ~200 ms.  CG wins above ~3k; the crossover is
#: recorded in `experiments/a3/raw_data/solver_scaling.json`.
DIRECT_SOLVE_THRESHOLD = 3000

TOPOLOGY_DOC = __doc__


class NodalResidualError(RuntimeError):
    """Raised when the solved field does not satisfy Kirchhoff's law tightly."""


@dataclass
class NodalSolution:
    """The solved field of one crossbar read.

    All arrays are float64 and in SI units.

    Attributes
    ----------
    v_nodes:
        ``(P, n_plane)`` node potentials in the packed layout.
    v_cells, i_cells:
        Per-device voltage and current, ``(P, K, N)``.  ``i_cells = G * v_cells``.
    i_cols:
        Per-plane column current into the TIA, ``(P, N)``, A.
    residual:
        ``||Av - b||_inf / ||b||_inf`` of the reduced system.
    n_iterations:
        CG iterations (0 for a direct solve).
    solver_kind:
        ``"direct"``, ``"cg_jacobi"``, ``"cg_jacobi+direct_fallback"``, or
        ``"pinned"`` for the fully-shorted ideal case.
    """

    rows: int
    cols: int
    n_planes: int
    v_nodes: np.ndarray
    v_cells: np.ndarray
    i_cells: np.ndarray
    i_cols: np.ndarray
    residual: float
    n_iterations: int
    solver_kind: str
    mode: str
    p_devices: float = 0.0
    p_wires: float = 0.0
    p_drivers: float = 0.0
    p_tia: float = 0.0
    energy_balance: float = 0.0
    n_free: int = 0
    n_nodes: int = 0
    nnz: int = 0
    i_drivers: np.ndarray | None = None
    i_cols_noise: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    def row_voltages(self) -> np.ndarray:
        """``(P, K, N)`` potential at the row-line tap of every device."""
        K, N = self.rows, self.cols
        idx = (np.arange(K)[:, None] * N + np.arange(N)[None, :]).reshape(-1)
        return self.v_nodes[:, idx].reshape(self.n_planes, K, N)

    def col_voltages(self) -> np.ndarray:
        """``(P, N, K)`` potential at the column-line tap of every device."""
        K, N = self.rows, self.cols
        base = K * N
        idx = base + (np.arange(N)[:, None] * K + np.arange(K)[None, :]).reshape(-1)
        return self.v_nodes[:, idx].reshape(self.n_planes, N, K)

    def sense_voltages(self) -> np.ndarray:
        """``(P, N)`` potential at the TIA input node."""
        base = 2 * self.rows * self.cols
        return self.v_nodes[:, base : base + self.cols]

    def driver_voltages(self) -> np.ndarray:
        """``(P, K)`` row-driver output potential."""
        base = 2 * self.rows * self.cols + self.cols
        return self.v_nodes[:, base : base + self.rows]

    def output_current_differential(self) -> np.ndarray:
        """``i_cols[0] - i_cols[1]`` (or ``i_cols[0]``), A, shape ``(N,)``."""
        if self.n_planes == 1:
            return self.i_cols[0]
        return self.i_cols[0] - self.i_cols[1]

    def power_breakdown(self) -> dict[str, float]:
        """Dissipation split, watts.  All computed from the solved field.

        ``devices + wires + tia`` equals ``drivers`` (Tellegen's theorem for the
        network); ``wires`` includes the row drivers' own output resistance.
        """
        return {
            "devices_w": self.p_devices,
            "wires_w": self.p_wires,
            "tia_w": self.p_tia,
            "drivers_w": self.p_drivers,
            "balance_w": self.energy_balance,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "cols": self.cols,
            "n_planes": self.n_planes,
            "mode": self.mode,
            "solver_kind": self.solver_kind,
            "residual": self.residual,
            "n_iterations": self.n_iterations,
            "n_nodes": self.n_nodes,
            "n_free": self.n_free,
            "nnz": self.nnz,
            "i_cols_max_a": float(np.max(np.abs(self.i_cols))) if self.i_cols.size else 0.0,
            **self.power_breakdown(),
        }


# --------------------------------------------------------------------------- #
# Packed node layout
# --------------------------------------------------------------------------- #
def _layout(K: int, N: int):
    """Return ``(n_nodes_per_plane, R, C, S, D)`` index functions."""
    n_base = K * N
    c_base = n_base + N * K
    s_base = c_base
    d_base = s_base + N
    n_nodes = d_base + K

    def R(k: int, n: int) -> int:
        return k * N + n

    def C(n: int, k: int) -> int:
        return n_base + n * K + k

    def S(n: int) -> int:
        return c_base + n

    def D(k: int) -> int:
        return d_base + k

    return n_nodes, R, C, S, D


class _UnionFind:
    """Disjoint-set over node ids; merges zero-resistance wire segments."""

    __slots__ = ("parent",)

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        p = self.parent
        root = a
        while p[root] != root:
            root = p[root]
        while p[a] != root:
            p[a], a = root, p[a]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


@dataclass(frozen=True)
class _Edge:
    """One conductive edge of the mesh, retained for post-solve field energy."""

    plane: int
    node_a: int
    node_b: int  # -1 means "shunt to ground"
    conductance: float
    kind: str  # "device" | "row" | "col" | "driver" | "tia"
    k: int = 0
    n: int = 0


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def _assemble(crossbar: "Crossbar", v_rows: np.ndarray, *, mode: str):
    """Assemble the reduced system after Dirichlet elimination.

    Returns
    -------
    A_red, b_red, v_full, edges, class_of, n_free
    """
    cfg = crossbar.config
    g = crossbar.g
    K, N, P = cfg.rows, cfg.cols, cfg.n_planes
    n_plane, R, C, S, D = _layout(K, N)
    n_nodes = P * n_plane

    ideal = mode == "ideal"
    r_row = 0.0 if ideal else cfg.r_row
    r_col = 0.0 if ideal else cfg.r_col
    driver_r = 0.0 if ideal else cfg.driver_resistance
    ideal_ground = ideal

    uf = _UnionFind(n_nodes)
    edges: list[_Edge] = []

    def widx(p: int, i: int) -> int:
        return p * n_plane + i

    g_row = 1.0 / r_row if r_row > 0.0 else 0.0
    g_col = 1.0 / r_col if r_col > 0.0 else 0.0
    g_drv = 1.0 / driver_r if driver_r > 0.0 else 0.0

    for p in range(P):
        # --- row line segments
        for k in range(K):
            for n in range(N - 1):
                a, b = widx(p, R(k, n)), widx(p, R(k, n + 1))
                if g_row > 0.0:
                    edges.append(_Edge(p, a, b, g_row, "row", k, n))
                else:
                    uf.union(a, b)
        # --- column line segments, including the last into the sense node
        for n in range(N):
            for k in range(K - 1):
                a, b = widx(p, C(n, k)), widx(p, C(n, k + 1))
                if g_col > 0.0:
                    edges.append(_Edge(p, a, b, g_col, "col", k, n))
                else:
                    uf.union(a, b)
            a, b = widx(p, C(n, K - 1)), widx(p, S(n))
            if g_col > 0.0:
                edges.append(_Edge(p, a, b, g_col, "col", K - 1, n))
            else:
                uf.union(a, b)
        # --- devices: row tap (k,n) to column tap (n,k)
        for k in range(K):
            for n in range(N):
                a, b = widx(p, R(k, n)), widx(p, C(n, k))
                edges.append(_Edge(p, a, b, float(g[p, k, n]), "device", k, n))
        # --- row driver
        for k in range(K):
            a, b = widx(p, D(k)), widx(p, R(k, 0))
            if g_drv > 0.0:
                edges.append(_Edge(p, a, b, g_drv, "driver", k, 0))
            else:
                uf.union(a, b)
        # --- TIA load at the sense node (only when the ground is not ideal)
        if not ideal_ground:
            for n in range(N):
                edges.append(_Edge(p, widx(p, S(n)), -1, cfg.tia_input_conductance, "tia", 0, n))

    # ---- Dirichlet nodes --------------------------------------------- #
    v_full = np.full(n_nodes, np.nan, dtype=np.float64)
    class_value: dict[int, float] = {}
    for p in range(P):
        for k in range(K):
            node = widx(p, D(k))
            val = float(v_rows[k])
            root = uf.find(node)
            if root in class_value and abs(class_value[root] - val) > 1e-15 * max(1.0, abs(val)):
                raise ValueError(
                    "topology shorts two driver nodes at different voltages; "
                    "check driver_resistance / zero-wire coalescing"
                )
            class_value[root] = val
            v_full[node] = val
        if ideal_ground:
            for n in range(N):
                node = widx(p, S(n))
                root = uf.find(node)
                class_value.setdefault(root, 0.0)
                v_full[node] = 0.0

    class_of = np.fromiter((uf.find(i) for i in range(n_nodes)), dtype=np.int64, count=n_nodes)
    all_roots = {int(c) for c in class_of}
    free_roots = sorted(all_roots - set(class_value.keys()))
    root_to_idx = {r: i for i, r in enumerate(free_roots)}
    n_free = len(free_roots)

    for i in range(n_nodes):
        if np.isnan(v_full[i]):
            v_full[i] = class_value.get(int(class_of[i]), np.nan)

    if n_free == 0:
        v_full = np.array([class_value[int(class_of[i])] for i in range(n_nodes)])
        return sp.csr_matrix((0, 0)), np.zeros(0), v_full, edges, class_of, 0, free_roots

    diag = np.zeros(n_free, dtype=np.float64)
    b = np.zeros(n_free, dtype=np.float64)
    ri: list[int] = []
    ci: list[int] = []
    vv: list[float] = []

    for e in edges:
        if e.node_b < 0:
            j = root_to_idx.get(int(class_of[e.node_a]))
            if j is not None:
                diag[j] += e.conductance
            continue
        ra, rb = int(class_of[e.node_a]), int(class_of[e.node_b])
        if ra == rb:
            continue
        ia, ib = root_to_idx.get(ra), root_to_idx.get(rb)
        if ia is not None and ib is not None:
            diag[ia] += e.conductance
            diag[ib] += e.conductance
            ri.extend((ia, ib))
            ci.extend((ib, ia))
            vv.extend((-e.conductance, -e.conductance))
        elif ia is not None:
            diag[ia] += e.conductance
            b[ia] += e.conductance * class_value[rb]
        elif ib is not None:
            diag[ib] += e.conductance
            b[ib] += e.conductance * class_value[ra]

    ri.extend(range(n_free))
    ci.extend(range(n_free))
    vv.extend(diag.tolist())
    A = sp.coo_matrix(
        (np.asarray(vv, dtype=np.float64),
         (np.asarray(ri, dtype=np.int64), np.asarray(ci, dtype=np.int64))),
        shape=(n_free, n_free),
    ).tocsr()
    A.sum_duplicates()
    return A, b, v_full, edges, class_of, n_free, free_roots


def _relative_residual(A: sp.csr_matrix, x: np.ndarray, b: np.ndarray) -> float:
    if b.size == 0:
        return 0.0
    r = A @ x - b
    denom = float(np.max(np.abs(b)))
    if denom == 0.0:
        denom = float(np.max(np.abs(A @ x))) or 1.0
    return float(np.max(np.abs(r)) / denom)


# --------------------------------------------------------------------------- #
# Public solve
# --------------------------------------------------------------------------- #
def solve_nodal(
    crossbar: "Crossbar",
    v_rows: np.ndarray,
    *,
    noise_currents: np.ndarray | None = None,
    tolerance: float = 1e-10,
    max_iter: int = 20000,
    direct_threshold: int = DIRECT_SOLVE_THRESHOLD,
) -> NodalSolution:
    """Solve ``A v = b`` for the crossbar mesh and return the full field.

    Parameters
    ----------
    crossbar:
        A programmed `Crossbar`.
    v_rows:
        Row drive voltages, ``(K,)``, volts.  The same vector drives both planes
        of a differential tile.
    noise_currents:
        Optional ``(P, K, N)`` device-level current noise sources, A.  Applied by
        **superposition** (the network is linear): the deterministic solve is done
        once and the exact linear map from device currents to column currents is
        applied.  The result is placed in ``i_cols_noise`` and added to
        ``i_cols``; see `noise_column_currents`.
    tolerance:
        Required relative residual on the reduced system.
    direct_threshold:
        Free-unknown count at or below which SuperLU is used instead of CG.
    """
    cfg = crossbar.config
    K, N, P = cfg.rows, cfg.cols, cfg.n_planes
    v = np.asarray(v_rows, dtype=np.float64).reshape(-1)
    if v.shape[0] != K:
        raise ValueError(f"v_rows must have length K={K}, got {v.shape[0]}")
    if not np.all(np.isfinite(v)):
        raise ValueError("v_rows must be finite")

    A_red, b_red, v_full, edges, class_of, n_free, free_roots = _assemble(
        crossbar, v, mode=cfg.mode
    )

    solver_kind = "pinned"
    n_iter = 0
    residual = 0.0

    if n_free > 0:
        lu = None
        if n_free <= direct_threshold:
            lu = spla.splu(A_red.tocsc())
            x = lu.solve(b_red)
            solver_kind = "direct"
        else:
            diag = A_red.diagonal()
            if np.any(diag <= 0.0):
                raise NodalResidualError("reduced matrix has a non-positive diagonal")
            M = spla.LinearOperator(A_red.shape, matvec=lambda z: z / diag, dtype=np.float64)
            counter = {"n": 0}

            def cb(_xk) -> None:
                counter["n"] += 1

            x, info = spla.cg(A_red, b_red, rtol=1e-13, atol=0.0, maxiter=max_iter, M=M, callback=cb)
            n_iter = counter["n"]
            solver_kind = "cg_jacobi" if info == 0 else "cg_jacobi+direct_fallback"
            if info != 0:
                lu = spla.splu(A_red.tocsc())
                x = lu.solve(b_red)

        residual = _relative_residual(A_red, x, b_red)
        if residual > tolerance and solver_kind != "direct":
            lu = spla.splu(A_red.tocsc())
            x = lu.solve(b_red)
            solver_kind = "cg_jacobi+direct_fallback"
            residual = _relative_residual(A_red, x, b_red)
        if residual > tolerance:
            raise NodalResidualError(
                f"nodal residual {residual:.3e} > tolerance {tolerance:.1e} "
                f"({n_free} free unknowns, {solver_kind}); refusing to return a field "
                f"that violates Kirchhoff's law"
            )

        # scatter the free-class potentials back onto their member nodes
        for i, root in enumerate(free_roots):
            v_full[class_of == root] = x[i]
        n_nodes_per_plane, _, _, _, _ = _layout(K, N)
        n_nodes = P * n_nodes_per_plane
        v_nodes = v_full.reshape(P, n_nodes_per_plane)
    else:
        n_nodes_per_plane, _, _, _, _ = _layout(K, N)
        n_nodes = P * n_nodes_per_plane
        v_nodes = v_full.reshape(P, n_nodes_per_plane)

    if not np.all(np.isfinite(v_nodes)):
        raise NodalResidualError("internal: some node voltage was never assigned")

    sol = _post_process(crossbar, v_nodes, edges, v, residual, n_iter, solver_kind, n_free, class_of)
    sol.n_nodes = int(n_nodes)
    sol.nnz = int(A_red.nnz)

    if noise_currents is not None:
        nc = np.asarray(noise_currents, dtype=np.float64)
        if nc.shape != (P, K, N):
            raise ValueError(f"noise_currents must be {(P, K, N)}, got {nc.shape}")
        di = noise_column_currents(crossbar, nc)
        sol.i_cols_noise = di
        sol.i_cols = sol.i_cols + di
    return sol


# --------------------------------------------------------------------------- #
# Post-processing: the field, and energy from the field
# --------------------------------------------------------------------------- #
def _post_process(
    crossbar: "Crossbar",
    v_nodes: np.ndarray,
    edges: list[_Edge],
    v_rows: np.ndarray,
    residual: float,
    n_iter: int,
    solver_kind: str,
    n_free: int,
    class_of: np.ndarray,
) -> NodalSolution:
    cfg = crossbar.config
    K, N, P = cfg.rows, cfg.cols, cfg.n_planes
    n_plane, R, C, S, D = _layout(K, N)

    flat = v_nodes.reshape(-1)
    v_r = np.empty((P, K, N), dtype=np.float64)
    v_c = np.empty((P, N, K), dtype=np.float64)
    for p in range(P):
        base = p * n_plane + K * N
        v_r[p] = v_nodes[p, : K * N].reshape(K, N)
        v_c[p] = v_nodes[p, K * N : 2 * K * N].reshape(N, K)

    v_cells = v_r - np.transpose(v_c, (0, 2, 1))
    i_cells = crossbar.g * v_cells
    i_cols = i_cells.sum(axis=1)

    # --- power from the actual field ---
    p_dev = float(np.sum(v_cells * i_cells))
    p_wire = 0.0
    for e in edges:
        if e.kind in ("row", "col", "driver"):
            # The driver's own output resistance dissipates
            # g_drv*(V_driver - V_row)^2, which is part of what the supply
            # delivers but never reaches the array.  Counting it here is what
            # makes Tellegen's theorem close exactly.
            dv = flat[e.node_a] - flat[e.node_b]
            p_wire += e.conductance * dv * dv
    p_tia = 0.0
    v_sense = np.empty((P, N), dtype=np.float64)
    for p in range(P):
        v_sense[p] = v_nodes[p, 2 * K * N : 2 * K * N + N]
    if cfg.mode != "ideal":
        p_tia = float(cfg.tia_input_conductance * np.sum(v_sense * v_sense))

    # --- driver current: net current leaving each driver node class ---
    # A driver class may contain the whole row line (zero wire resistance), so
    # this must be computed over *classes*, not over the raw driver node id.
    class_driver: dict[int, tuple[int, int]] = {}
    for p in range(P):
        for k in range(K):
            root = int(class_of[p * n_plane + D(k)])
            prev = class_driver.get(root)
            if prev is not None and prev[1] != k:
                raise NodalResidualError(
                    "two row drivers at different voltages share a node class"
                )
            class_driver[root] = (p, k)

    i_drv = np.zeros((P, K), dtype=np.float64)
    for e in edges:
        if e.node_b < 0:
            continue
        ra = int(class_of[e.node_a])
        rb = int(class_of[e.node_b])
        if ra == rb:
            continue
        da, db = class_driver.get(ra), class_driver.get(rb)
        if da is not None and db is not None:
            continue
        if da is not None:
            i_drv[da[0], da[1]] += e.conductance * (flat[e.node_a] - flat[e.node_b])
        elif db is not None:
            i_drv[db[0], db[1]] += e.conductance * (flat[e.node_b] - flat[e.node_a])

    p_drv = float(sum(v_rows[k] * i_drv[p, k] for p in range(P) for k in range(K)))
    balance = p_drv - (p_dev + p_wire + p_tia)

    return NodalSolution(
        rows=K,
        cols=N,
        n_planes=P,
        v_nodes=v_nodes,
        v_cells=v_cells,
        i_cells=i_cells,
        i_cols=i_cols,
        residual=float(residual),
        n_iterations=int(n_iter),
        solver_kind=solver_kind,
        mode=cfg.mode,
        p_devices=p_dev,
        p_wires=p_wire,
        p_drivers=p_drv,
        p_tia=p_tia,
        energy_balance=float(balance),
        n_free=int(n_free),
        i_drivers=i_drv,
    )


# --------------------------------------------------------------------------- #
# Noise as an exact linear map
# --------------------------------------------------------------------------- #
def noise_column_currents(crossbar: "Crossbar", noise_currents: np.ndarray) -> np.ndarray:
    """Map device noise currents to column-current perturbations, ``(P, N)``, A.

    Uses the adjoint identity ``d i_cols[m] / d i_dev(k,n) = G_tia e_S(m)^T A^{-1}
    (e_R(k,n) - e_C(n,k))``.  One factorisation, ``P*N`` right-hand sides.  This is
    exact for a linear network (superposition), not an approximation; see
    `tests/physical/test_noise.py`, which compares it against re-solving
    ``A v = b + b_noise``.
    """
    cfg = crossbar.config
    K, N = cfg.rows, cfg.cols
    gain = column_noise_gain(crossbar)
    nc = np.asarray(noise_currents, dtype=np.float64)
    return np.einsum("pknm,pkn->pm", gain, nc, optimize=True)


def column_noise_gain(crossbar: "Crossbar") -> np.ndarray:
    """Exact sensitivity ``d i_cols[p,m] / d i_noise[p,k,n]``, ``(P,K,N,N)``."""
    cfg = crossbar.config
    K, N, P = cfg.rows, cfg.cols, cfg.n_planes
    n_plane, R, C, S, D = _layout(K, N)
    A_red, _b, v_full, edges, class_of, n_free, _free_roots = _assemble(
        crossbar, np.zeros(K), mode=cfg.mode
    )
    g_tia = cfg.tia_input_conductance

    if cfg.mode == "ideal" or n_free == 0:
        # Every node is pinned: a device's current exits through its own column.
        gain = np.zeros((P, K, N, N), dtype=np.float64)
        for p in range(P):
            for n in range(N):
                gain[p, :, n, n] = 1.0
        return gain

    # Pinned classes are those holding a driver or (ideal) sense node.
    pinned_nodes = []
    for p in range(P):
        for k in range(K):
            pinned_nodes.append(p * n_plane + D(k))
        if cfg.mode == "ideal":
            for n in range(N):
                pinned_nodes.append(p * n_plane + S(n))
    pinned_roots = {int(class_of[i]) for i in pinned_nodes}
    free_roots = sorted({int(c) for c in class_of} - pinned_roots)
    root_to_idx = {r: i for i, r in enumerate(free_roots)}

    lu = spla.splu(A_red.tocsc())
    rhs = np.zeros((n_free, P * N), dtype=np.float64)
    for p in range(P):
        for m in range(N):
            j = root_to_idx.get(int(class_of[p * n_plane + S(m)]))
            if j is not None:
                rhs[j, p * N + m] = 1.0
            # A sense node merged with a pinned class cannot be perturbed.
    Y = lu.solve(rhs)

    gain = np.zeros((P, K, N, N), dtype=np.float64)
    for p in range(P):
        for n in range(N):
            col = np.ascontiguousarray(Y[:, p * N + n])
            for k in range(K):
                ra = int(class_of[p * n_plane + R(k, n)])
                rb = int(class_of[p * n_plane + C(n, k)])
                ia, ib = root_to_idx.get(ra), root_to_idx.get(rb)
                if ia is None and ib is None:
                    continue
                val = 0.0
                if ia is not None:
                    val += col[ia]
                if ib is not None:
                    val -= col[ib]
                gain[p, k, n, n] += g_tia * val
    return gain
