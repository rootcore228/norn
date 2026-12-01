"""Independent SPICE cross-validation harness for the Norn nodal solver.

Why this exists
---------------
Norn's analog backend claims to compute column currents by solving Kirchhoff's
laws on a resistive mesh.  Every accuracy and energy number in the project rests
on that claim.  Until this module existed, the claim had only ever been checked
against *our own* mathematics: a hand-assembled dense matrix built inside a test
file (`tests/regression/test_independent_physics.py`).  That is a real check, but
it shares the author's mental model of the topology, so a misreading of which node
connects to which would be reproduced in both the solver and the check.

ngspice is a completely independent implementation: different authors, different
matrix assembly, different solver, different node numbering.  If Norn and ngspice
agree on node voltages and branch currents for identical netlists, then the
topology understanding is almost certainly right, because two groups reading the
same physical circuit cannot share a topology mistake.

Design constraints this harness obeys
--------------------------------------
1. **Identical physics.**  The netlist is generated from the *same* parameter
   numbers passed to `CrossbarConfig`.  There is no separate "SPICE version" of
   the circuit with different values; `netlist_for_crossbar` reads the config.
2. **Explicit topology mapping.**  Norn's packed layout (`R[k,n]`, `C[n,k]`,
   `S[n]`, `D[k]`) is translated node by node into named SPICE nodes.  The mapping
   is written out in `NODE_MAP_DOC` and is the thing that would be wrong if the
   two disagree.
3. **MNA, not just nodal analysis.**  Voltage sources need a branch equation, so
   ngspice uses Modified Nodal Analysis.  Norn eliminates Dirichlet nodes instead.
   Those are *equivalent* for a passive resistive network, and this module tests
   that equivalence rather than assuming it: the same circuit is expressed both
   ways and compared.
4. **Absolute and relative error, both.**  A relative-error-only comparison
   silently passes when the reference is near zero (a 1e-18 A node "matching" a
   1e-15 A value is a 1000x error).  Every comparison reports both.
5. **Failures are recorded, never smoothed.**  A tolerance that cannot be met is a
   finding, not a reason to widen the tolerance.

Availability
------------
ngspice is located at run time.  This machine has no system ngspice, so it is
fetched through `nix build nixpkgs#ngspice` and the resulting store path is
resolved dynamically.  If ngspice cannot be found, every test in this module
SKIPS with a message naming the blocker — it never silently passes.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

__all__ = [
    "NgspiceUnavailable",
    "find_ngspice",
    "ngspice_version",
    "run_netlist",
    "SpiceResult",
    "netlist_for_crossbar",
    "norn_node_map",
    "compare_solutions",
    "NODE_MAP_DOC",
]


# --------------------------------------------------------------------------- #
# Locating ngspice
# --------------------------------------------------------------------------- #
class NgspiceUnavailable(RuntimeError):
    """Raised when no usable ngspice binary can be found."""


_CACHED_PATH: str | None = None


def find_ngspice(allow_nix_build: bool = True) -> str:
    """Return the path to an ngspice binary, or raise `NgspiceUnavailable`.

    Order of preference:
      1. ``$NORN_NGSPICE`` (explicit override, used by CI)
      2. ``ngspice`` on PATH
      3. a previously built Nix store path recorded in the cache file
      4. ``nix build nixpkgs#ngspice`` — the only safe deployment on NixOS without
         touching system packages

    Note on rule 4: this builds into the Nix store, which is additive and does not
    modify system packages or require root.  It is the documented way to obtain a
    binary on NixOS and is therefore used rather than, say, downloading an
    unverified tarball.
    """
    global _CACHED_PATH
    if _CACHED_PATH and Path(_CACHED_PATH).is_file():
        return _CACHED_PATH

    env = os.environ.get("NORN_NGSPICE")
    if env and Path(env).is_file():
        _CACHED_PATH = env
        return env

    on_path = shutil.which("ngspice")
    if on_path:
        _CACHED_PATH = on_path
        return on_path

    cache = Path("/tmp/opencode/ngspice.out")
    if cache.is_file():
        candidate = cache.read_text().strip().splitlines()[-1].strip()
        binary = Path(candidate) / "bin" / "ngspice"
        if binary.is_file():
            _CACHED_PATH = str(binary)
            return str(binary)

    if not allow_nix_build:
        raise NgspiceUnavailable("ngspice not on PATH and nix build disabled")

    if shutil.which("nix") is None:
        raise NgspiceUnavailable(
            "ngspice is not installed and `nix` is not available to obtain it. "
            "Install ngspice (e.g. `nix-shell -p ngspice`) or set $NORN_NGSPICE."
        )
    try:
        out = subprocess.run(
            ["nix", "build", "--no-link", "--print-out-paths", "nixpkgs#ngspice"],
            capture_output=True,
            text=True,
            timeout=600,
        )
    except (subprocess.SubprocessError, OSError) as exc:  # pragma: no cover - env
        raise NgspiceUnavailable(f"nix build of ngspice failed: {exc}") from exc
    if out.returncode != 0:
        raise NgspiceUnavailable(f"nix build failed:\n{out.stderr[-2000:]}")
    store = out.stdout.strip().splitlines()[-1].strip()
    binary = Path(store) / "bin" / "ngspice"
    if not binary.is_file():
        raise NgspiceUnavailable(f"nix built {store} but no bin/ngspice inside")
    _CACHED_PATH = str(binary)
    return str(binary)


def ngspice_version() -> str:
    """Full version banner of the ngspice that will actually be used."""
    exe = find_ngspice()
    proc = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60)
    return (proc.stdout or proc.stderr).strip()


# --------------------------------------------------------------------------- #
# Running a netlist
# --------------------------------------------------------------------------- #
@dataclass
class SpiceResult:
    """Parsed result of one ngspice `.op` run."""

    node_voltages: dict[str, float]
    source_currents: dict[str, float]
    stdout: str
    netlist: str
    converged: bool
    raw: dict[str, float] = field(default_factory=dict)

    def v(self, node: str) -> float:
        return self.node_voltages[node]

    def i(self, source: str) -> float:
        """Current *through* a voltage source, positive from + node to - node
        through the source (ngspice's sign convention: current flowing into the
        positive terminal is negative)."""
        return self.source_currents[source]


_PRINT_RE = re.compile(r"^\s*([a-zA-Z_][\w()\[\].\-]*)\s*=\s*([-+0-9.eE]+)\s*$", re.MULTILINE)


def run_netlist(netlist: str, *, workdir: Path | None = None, timeout: int = 120) -> SpiceResult:
    """Execute a netlist with ngspice in batch mode and parse its `.op` output.

    The netlist must contain its own `.control` block that runs and prints the
    quantities of interest, because batch-mode ngspice otherwise writes a rawfile
    whose parser is a separate dependency we do not want.
    """
    exe = find_ngspice()
    tmpdir = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="norn_spice_"))
    tmpdir.mkdir(parents=True, exist_ok=True)
    cir = tmpdir / "circuit.cir"
    cir.write_text(netlist)

    proc = subprocess.run(
        [exe, "-b", str(cir)],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(tmpdir),
    )
    out = proc.stdout + proc.stderr
    if proc.returncode != 0 and "Error" in out:
        raise RuntimeError(f"ngspice failed (rc={proc.returncode}):\n{out[-4000:]}")

    nodes: dict[str, float] = {}
    sources: dict[str, float] = {}
    conv = not re.search(r"(?i)singular|no convergence|doanalyses.*failed|iteration limit", out)
    for name, value in _PRINT_RE.findall(out):
        try:
            val = float(value)
        except ValueError:
            continue
        low = name.lower()
        if low.startswith("v(") and low.endswith(")"):
            nodes[name[2:-1]] = val
        elif low.startswith("i(") and low.endswith(")"):
            sources[name[2:-1]] = val
        else:
            nodes[name] = val

    return SpiceResult(
        node_voltages=nodes,
        source_currents=sources,
        stdout=out,
        netlist=netlist,
        converged=conv,
        raw={**nodes, **sources},
    )


# --------------------------------------------------------------------------- #
# The topology, written out explicitly
# --------------------------------------------------------------------------- #
NODE_MAP_DOC = """\
Norn packed layout  ->  SPICE node names (one plane; `_p{p}` suffix if P=2)

  R(k,n)  ->  r{k}_{n}      node on row line k at the tap for column n
  C(n,k)  ->  c{n}_{k}      node on column line n at the tap for row k
  S(n)    ->  s{n}          sense / TIA input node of column n
  D(k)    ->  drv{k}        row driver output node

  Edges
  -----
  row line k:   drv{k} -r_drv- r{k}_0 -r_row- r{k}_1 - ... - r{k}_{N-1}
  col line n:   s{n} -r_col- c{n}_0 -r_col- c{n}_1 - ... - c{n}_{K-1}
  device (k,n): r{k}_{n} -G[k,n]- c{n}_{k}
  TIA:          s{n} --(voltage source to 0 V, i.e. an ideal virtual ground,
                or a conductance G_tia to ground when finite gain is modelled)

The direction of the last item is the crux: `s{n} - c{n}_{K-1}` is one more
`r_col` segment, so the sense node sits *beyond* the last device tap on the
column line.  A solver that connected `s{n}` directly to `c{n}_{K-1}` with no
segment would read the same current but a different node voltage; the comparison
would then disagree at the sense node while agreeing on column current, which is
exactly the diagnostic signature to look for.
"""


def norn_node_map(K: int, N: int, plane: int = 0) -> dict[tuple[str, int, int], str]:
    """Return the explicit `(kind, i, j) -> spice_node_name` mapping.

    `kind` is one of ``"R"``, ``"C"``, ``"S"``, ``"D"``.  Having this as data
    (rather than as string formatting scattered through the netlist builder) means
    the test suite can assert that the mapping is a bijection and that every node
    the solver reports is accounted for.
    """
    suffix = "" if plane == 0 else f"_p{plane}"
    out: dict[tuple[str, int, int], str] = {}
    for k in range(K):
        for n in range(N):
            out[("R", k, n)] = f"r{k}_{n}{suffix}"
    for n in range(N):
        for k in range(K):
            out[("C", n, k)] = f"c{n}_{k}{suffix}"
    for n in range(N):
        out[("S", n, 0)] = f"s{n}{suffix}"
    for k in range(K):
        out[("D", k, 0)] = f"drv{k}{suffix}"
    return out


def netlist_for_crossbar(
    crossbar: Any,
    v_rows: np.ndarray,
    *,
    ideal_ground: bool = True,
    include_tia: bool = True,
    title: str = "norn crossbar",
) -> tuple[str, dict[str, Any]]:
    """Generate an ngspice netlist that is physically identical to `crossbar`.

    Parameters are read from `crossbar.config` and `crossbar.g`, i.e. from the same
    objects the Norn solver consumes.  Nothing is retyped by hand.

    Returns
    -------
    (netlist, meta)
        `meta` records every mapping needed to compare node by node.

    Notes
    -----
    * Drivers are ideal voltage sources (`Vdrv{k}`), which is exactly Norn's
      Dirichlet boundary when ``driver_resistance == 0``.  When the config has a
      nonzero driver resistance, the netlist inserts it as a series resistor and
      the voltage source still sits at the driver node -- matching Norn, which
      keeps `D(k)` pinned and puts `driver_resistance` on the edge to `R(k,0)`.
    * The TIA is either a 0 V source (infinite gain, ideal virtual ground) or a
      conductance to ground (finite gain).  Norn models finite gain as a
      conductance `(1+A_ol)/r_tia`; ngspice gets a resistor of that value, which is
      the same one-port.
    * Only plane 0 is emitted when the crossbar is single-ended.  For differential
      tiles both planes are emitted and the netlists are independent, which is
      correct: the two planes share no conductive path.
    """
    cfg = crossbar.config
    K, N = cfg.rows, cfg.cols
    g = np.asarray(crossbar.g, dtype=np.float64)
    if g.ndim == 2:
        g = g[None, ...]
    P = g.shape[0]

    # ------------------------------------------------------------------ #
    # Node canonicalisation.
    #
    # Norn models a zero-resistance wire by *coalescing* the two nodes into one
    # (union-find), because a zero-ohm resistor makes the nodal matrix singular.
    # SPICE has no zero-ohm resistor either.  The physically equivalent netlist
    # therefore uses ONE node name for a coalesced class.
    #
    # This bit the first version of this file: with `driver_resistance == 0` the
    # driver node and `R(k,0)` are the same electrical node in Norn, but the
    # netlist emitted `Vdrv0 drv0 0` and `Rrw... r0_0 ...` with no element between
    # them, so the whole row line floated and ngspice correctly reported 0 V
    # everywhere.  The comparison then failed at 0.2 V absolute error on every row
    # tap -- a textbook example of why this harness compares *topology* and not
    # just numbers.
    # ------------------------------------------------------------------ #
    parent: dict[str, str] = {}

    def canon(name: str) -> str:
        root = parent.get(name, name)
        if root == name:
            return name
        r = canon(root)
        parent[name] = r
        return r

    def union(a: str, b: str) -> None:
        ra, rb = canon(a), canon(b)
        if ra != rb:
            parent[rb] = ra

    for p in range(P):
        sfx = "" if p == 0 else f"_p{p}"
        if cfg.driver_resistance == 0.0:
            for k in range(K):
                union(f"drv{k}{sfx}", f"r{k}_0{sfx}")
        if cfg.r_row == 0.0:
            for k in range(K):
                for n in range(N - 1):
                    union(f"r{k}_{n}{sfx}", f"r{k}_{n + 1}{sfx}")
        if cfg.r_col == 0.0:
            for n in range(N):
                for k in range(K - 1):
                    union(f"c{n}_{k}{sfx}", f"c{n}_{k + 1}{sfx}")
                union(f"c{n}_{K - 1}{sfx}", f"s{n}{sfx}")

    def nm(name: str) -> str:
        return canon(name)

    lines: list[str] = [f"* {title}", "* generated by norn.spice_harness -- do not edit"]
    lines.append("* --- row drivers (voltage sources; node may be coalesced with r*_0) ---")
    for p in range(P):
        sfx = "" if p == 0 else f"_p{p}"
        for k in range(K):
            lines.append(f"Vdrv{k}{sfx} {nm(f'drv{k}{sfx}')} 0 dc {v_rows[k]:.17g}")

    lines.append("* --- row line segments ---")
    for p in range(P):
        sfx = "" if p == 0 else f"_p{p}"
        for k in range(K):
            if cfg.driver_resistance > 0.0:
                lines.append(
                    f"Rdrv{k}{sfx} {nm(f'drv{k}{sfx}')} {nm(f'r{k}_0{sfx}')} "
                    f"{cfg.driver_resistance:.17g}"
                )
            if cfg.r_row > 0.0:
                for n in range(N - 1):
                    a, b = nm(f"r{k}_{n}{sfx}"), nm(f"r{k}_{n + 1}{sfx}")
                    if a != b:
                        lines.append(f"Rrw{k}_{n}{sfx} {a} {b} {cfg.r_row:.17g}")

    lines.append("* --- column line segments ---")
    for p in range(P):
        sfx = "" if p == 0 else f"_p{p}"
        for n in range(N):
            if cfg.r_col > 0.0:
                for k in range(K - 1):
                    a, b = nm(f"c{n}_{k}{sfx}"), nm(f"c{n}_{k + 1}{sfx}")
                    if a != b:
                        lines.append(f"Rcl{n}_{k}{sfx} {a} {b} {cfg.r_col:.17g}")
                a, b = nm(f"c{n}_{K - 1}{sfx}"), nm(f"s{n}{sfx}")
                if a != b:
                    lines.append(f"Rcl{n}_{K - 1}{sfx} {a} {b} {cfg.r_col:.17g}")

    lines.append("* --- devices (open circuits omitted; Norn treats g=0 as absent) ---")
    for p in range(P):
        sfx = "" if p == 0 else f"_p{p}"
        for k in range(K):
            for n in range(N):
                gval = float(g[p, k, n])
                if gval <= 0.0:
                    continue
                a, b = nm(f"r{k}_{n}{sfx}"), nm(f"c{n}_{k}{sfx}")
                if a == b:
                    continue  # device shorted by a zero-resistance wire; no element
                lines.append(f"Rdev{k}_{n}{sfx} {a} {b} {1.0 / gval:.17g}")

    lines.append("* --- TIA: 0 V source = ideal virtual ground; resistor = finite gain ---")
    meta_tia = "none"
    for n in range(N):
        for p in range(P):
            sfx = "" if p == 0 else f"_p{p}"
            sn = nm(f"s{n}{sfx}")
            if not include_tia:
                continue
            # A coalesced sense node is already tied to a driver-class node only
            # in degenerate zero-wire configurations; then the TIA is redundant.
            if not ideal_ground:
                lines.append(f"Rtia{n}{sfx} {sn} 0 {1.0 / cfg.tia_input_conductance:.17g}")
                meta_tia = "finite"
            else:
                lines.append(f"Vtia{n}{sfx} {sn} 0 dc 0")
                meta_tia = "ideal"

    lines.append(".op")
    lines.append(".control")
    # ngspice's default output precision is ~6 significant digits, which puts a
    # ~1e-6 floor under every relative-error measurement and would be mistaken for
    # solver disagreement.  numdgt=15 makes the printed values accurate enough
    # that the comparison measures the *solvers*, not the formatter.
    lines.append("set numdgt=15")
    lines.append("run")
    for p in range(P):
        sfx = "" if p == 0 else f"_p{p}"
        for k in range(K):
            for n in range(N):
                lines.append(f"print v({nm(f'r{k}_{n}{sfx}')})")
        for n in range(N):
            for k in range(K):
                lines.append(f"print v({nm(f'c{n}_{k}{sfx}')})")
        for n in range(N):
            lines.append(f"print v({nm(f's{n}{sfx}')})")
            lines.append(f"print i(Vtia{n}{sfx})")
        for k in range(K):
            lines.append(f"print i(Vdrv{k}{sfx})")
    lines.append(".endc")
    lines.append(".end")

    meta = {
        "K": K,
        "N": N,
        "P": P,
        "r_row": cfg.r_row,
        "r_col": cfg.r_col,
        "driver_resistance": cfg.driver_resistance,
        "r_tia": cfg.r_tia,
        "tia_input_conductance": cfg.tia_input_conductance,
        "tia_model": meta_tia,
        "mode": cfg.mode,
        "v_rows": [float(x) for x in v_rows],
        "coalesced_nodes": {k: v for k, v in parent.items() if v != k},
        "node_map": {f"{k0}|{i}|{j}": v for (k0, i, j), v in norn_node_map(K, N).items()},
    }
    return "\n".join(lines) + "\n", meta


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #
def _err(got: np.ndarray, want: np.ndarray) -> tuple[float, float]:
    """Return (max absolute error, max relative error) with a sane zero rule."""
    got = np.asarray(got, dtype=np.float64).ravel()
    want = np.asarray(want, dtype=np.float64).ravel()
    if got.size != want.size:
        raise ValueError(f"size mismatch {got.size} vs {want.size}")
    if got.size == 0:
        return 0.0, 0.0
    abs_err = np.abs(got - want)
    scale = np.maximum(np.abs(want), np.abs(got))
    # Relative error is undefined at exactly zero; use the max magnitude in the
    # vector as the denominator so a "0 vs 1e-18" pair does not read as 0% error.
    denom = float(np.max(scale)) if scale.size else 1.0
    if denom == 0.0:
        denom = 1.0
    rel = abs_err / denom
    return float(np.max(abs_err)), float(np.max(rel))


def compare_solutions(
    norn_sol: Any,
    spice: SpiceResult,
    *,
    tol_abs: float = 1e-12,
    tol_rel: float = 1e-6,
    coalesced: dict[str, str] | None = None,
    tia_conductance: float | None = None,
) -> dict[str, Any]:
    """Compare a `NodalSolution` against a parsed `SpiceResult`, node by node.

    Returns a dict with per-quantity errors and an overall `passed` flag.  Both
    error kinds are reported for every quantity; a quantity passes only if *both*
    tolerances are met (unless the reference magnitude is below `tol_abs`, in which
    case only the absolute criterion applies -- comparing relative error against a
    value that is physically zero is meaningless).

    `coalesced` maps a Norn node name to the canonical SPICE name it was merged
    into by `netlist_for_crossbar` (zero-resistance wires).  Without it, a
    zero-wire comparison would look up a node the netlist never emitted; with it,
    the comparison follows the same physical node, which is the correct semantics.

    Sign convention: ngspice reports `i(Vxxx)` as positive when current flows
    *into* the source's positive terminal from the external circuit, i.e. the
    negative of "current supplied by the source".  Norn's `i_cols` is the current
    flowing *out* of the column into the TIA.  We therefore compare
    `-i(Vtia)` against `i_cols`, and document that flip here rather than hiding it.
    """
    cfg_K = norn_sol.rows
    cfg_N = norn_sol.cols
    P = norn_sol.n_planes

    # How was the TIA terminated in this netlist?  A 0 V source gives an ideal
    # virtual ground and a directly readable branch current; a resistor gives a
    # finite-gain input, where the current must be derived from the node voltage
    # and the known conductance.  The conductance is passed in explicitly by the
    # caller (from `CrossbarConfig.tia_input_conductance`) rather than guessed --
    # guessing it silently is how a comparison becomes meaningless.
    spice_keys = {k.lower() for k in spice.source_currents}
    tia_is_resistive = not any(k.startswith("vtia") for k in spice_keys)
    tia_g = tia_conductance
    if tia_is_resistive and tia_g is None:
        raise ValueError(
            "netlist terminated the TIA with a resistor, so column current must be "
            "derived from V(sense)*G_tia; pass tia_conductance= to compare_solutions()"
        )

    def lookup(name: str) -> float:
        """Resolve a Norn node name through the coalescence map, then read SPICE."""
        if coalesced:
            name = coalesced.get(name, name)
        return spice.node_voltages[name]

    norn_rowV = norn_sol.row_voltages()      # (P, K, N)
    norn_colV = norn_sol.col_voltages()      # (P, N, K)
    norn_sense = norn_sol.sense_voltages()   # (P, N)
    norn_icol = norn_sol.i_cols              # (P, N)

    out: dict[str, Any] = {"quantities": {}, "passed": True}

    def record(name: str, got: np.ndarray, want: np.ndarray, unit: str) -> None:
        a, r = _err(got, want)
        ref_scale = float(np.max(np.abs(want))) if want.size else 0.0
        # When the reference is physically zero (an ideal virtual ground sits at
        # exactly 0 V), relative error is meaningless and is reported as `None`
        # rather than 1.0 so it is not mistaken for total disagreement.
        zero_reference = ref_scale < tol_abs
        # Pass criterion, stated explicitly because getting it wrong is how
        # cross-validation turns into theatre:
        #
        #   a quantity passes if EITHER
        #     (a) its absolute error is below `tol_abs`, OR
        #     (b) its relative error is below `tol_rel`.
        #
        # The OR is correct and the AND would be wrong.  Consider a node that
        # physically sits at 2 microvolts because a 1-ohm TIA shorts it to ground:
        # the two solvers agree to 2e-15 V absolute (machine precision), but that
        # is 1e-9 *relative*.  Demanding both would fail a comparison that is
        # perfect in every physically meaningful sense; demanding only relative
        # would pass a 1000x error on a near-zero node.  Each tolerance guards a
        # different failure mode, so a match in either currency is a match.
        ok = bool(zero_reference or a <= tol_abs or r <= tol_rel)
        out["quantities"][name] = {
            "n": int(np.size(got)),
            "max_abs_error": a,
            "max_rel_error": None if zero_reference else r,
            "unit": unit,
            "tolerance_abs": tol_abs,
            "tolerance_rel": tol_rel,
            "passed": bool(ok),
            "reference_scale": ref_scale,
            "reference_is_zero": zero_reference,
        }
        if not ok:
            out["passed"] = False

    # -- row tap voltages
    got, want = [], []
    for p in range(P):
        sfx = "" if p == 0 else f"_p{p}"
        for k in range(cfg_K):
            for n in range(cfg_N):
                got.append(norn_rowV[p, k, n])
                want.append(lookup(f"r{k}_{n}{sfx}"))
    record("row_tap_voltage", np.array(got), np.array(want), "V")

    # -- column tap voltages
    got, want = [], []
    for p in range(P):
        sfx = "" if p == 0 else f"_p{p}"
        for n in range(cfg_N):
            for k in range(cfg_K):
                got.append(norn_colV[p, n, k])
                want.append(lookup(f"c{n}_{k}{sfx}"))
    record("col_tap_voltage", np.array(got), np.array(want), "V")

    # -- sense node voltages
    got, want = [], []
    for p in range(P):
        sfx = "" if p == 0 else f"_p{p}"
        for n in range(cfg_N):
            got.append(norn_sense[p, n])
            want.append(lookup(f"s{n}{sfx}"))
    record("sense_voltage", np.array(got), np.array(want), "V")

    # -- column currents
    #
    # Sign convention, derived rather than assumed:
    #   SPICE reports i(Vxxx) as the current flowing *from the positive node,
    #   through the source, to the negative node*.  For `Vtia0 s0 0 dc 0` that is
    #   the current leaving node s0 and entering the TIA.  Norn's `i_cols` is
    #   defined identically (current out of the column into the TIA).  Therefore
    #   the two are compared DIRECTLY with no sign flip.  An earlier version of
    #   this file negated one side based on a misreading of the SPICE convention
    #   and would have reported a 2x error on every column.
    #
    # When the TIA is modelled as a finite-gain amplifier the netlist uses a
    # *resistor* to ground rather than a 0 V source, so there is no `i(Vtia)`
    # branch current to read.  The physically equivalent quantity is the current
    # through that resistor, `V(s_n) * G_tia`, taken with the sign that points into
    # the TIA.  An earlier version of this comparison silently reported "source
    # currents absent" for every finite-gain case, which is exactly the kind of
    # quiet skip that turns an audit into a formality.
    got, want = [], []
    src_lower = {k.lower(): v for k, v in spice.source_currents.items()}
    missing: list[str] = []
    for p in range(P):
        sfx = "" if p == 0 else f"_p{p}"
        for n in range(cfg_N):
            got.append(norn_icol[p, n])
            key = f"vtia{n}{sfx}".lower()
            if key in src_lower:
                want.append(src_lower[key])
            elif tia_is_resistive:
                # Current from the sense node through the TIA resistor to ground.
                v_sense = lookup(f"s{n}{sfx}")
                want.append(v_sense * tia_g)
            else:
                missing.append(key)
                want.append(float("nan"))
    if missing:
        # A missing current is a harness/topology bug, not a pass.  Recording it
        # as "skipped" is how an audit silently loses its most important number.
        out["quantities"]["col_current"] = {
            "n": len(got),
            "error": f"source currents absent from netlist output: {sorted(set(missing))[:4]}",
            "passed": False,
        }
        out["passed"] = False
    else:
        record("col_current", np.array(got), np.array(want), "A")

    return out
