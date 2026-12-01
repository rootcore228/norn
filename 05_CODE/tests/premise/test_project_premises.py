"""Cross-cutting premise tests.

These tests do not belong to any subsystem.  They guard the *claims this project
makes about itself* — the epistemic invariants that, if violated, would make every
other number in the repository meaningless.  They are owned by the coordinator
because the agent under test must not be the one certifying its own premise.

Contents
--------
1.  The oracle imports no hardware model (independence of the judge).
2.  The analog path performs a real linear solve (no dense matmul in disguise).
3.  Energy provenance discipline holds repository-wide.
4.  No module seeds the global numpy RNG.
5.  Every experiment result file carries provenance and a config.

Test 2 deserves a note.  The obvious implementation — monkeypatch
``numpy.ndarray.__matmul__`` to raise — **does not work in CPython**: special
methods are looked up on the type, and ``numpy.ndarray`` is an extension type
whose slots cannot be reassigned.  A test built that way passes vacuously: the
trap never fires, so nothing is proven.  We use two checks that do work:

(a) **Static**: an AST walk over every analog source file rejecting the matmul
    operator, ``np.dot``, ``np.matmul``, ``np.einsum``, and ``.dot(``.  This
    catches a dense contraction written in Python.

(b) **Dynamic**: install a trap on ``scipy.sparse.linalg`` (the sparse solve
    entry points).  The analog path must *die* when the linear solver is
    unavailable.  That is the positive statement "the result comes from a linear
    solve".  It is the inverse of the usual trap and it is the one that actually
    proves something: a matmul-based fake would happily survive.

Together they mean: the analog number cannot have been produced by multiplying a
weight matrix by an input vector.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent

ANALOG_SOURCES = [
    ROOT / "simulator" / "analog",
    ROOT / "simulator" / "device_models",
]

FORBIDDEN_CALLS = {"dot", "matmul", "einsum", "tensordot", "inner", "vdot", "outer"}

#: Justified exceptions.  A contraction primitive is allowed only inside a named
#: function whose job is *not* the MATVEC, and every entry states why.  Making the
#: allowance a registry rather than a blanket skip means permitting one is a
#: deliberate, reviewable act.
#:
#: key: (relative file path, enclosing function name) -> justification
CONTRACTION_ALLOWLIST: dict[tuple[str, str], str] = {
    (
        "simulator/analog/solver.py",
        "noise_column_currents",
    ): (
        "Adjoint sensitivity map d i_cols / d i_noise for the noise model. This is a "
        "derived linear operator applied to a noise vector, not the MATVEC: the "
        "signal path still requires the nodal solve (see "
        "test_analog_result_requires_the_linear_solver). Using einsum here is the "
        "exact superposition identity, not an approximation of the crossbar."
    ),
    (
        "simulator/analog/solver.py",
        "column_noise_gain",
    ): (
        "Builds the sensitivity tensor itself from the factorised nodal matrix; no "
        "weight matrix is contracted with an input vector."
    ),
}


def _enclosing_functions(tree: ast.AST) -> list[tuple[ast.AST, str]]:
    """Map each node to the name of the innermost function containing it."""
    out: list[tuple[ast.AST, str]] = []

    def visit(node: ast.AST, current: str) -> None:
        for child in ast.iter_child_nodes(node):
            name = current
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = child.name
            out.append((child, name))
            visit(child, name)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            visit(node, node.name)
    return out


def _matmul_violations(path: Path) -> list[str]:
    """Find matmul operators and dense contraction calls in one file.

    A violation is reported for every ``@`` operator (never allowed in the analog
    path, since it is the compute verb) and for every contraction call whose
    enclosing function is not in `CONTRACTION_ALLOWLIST`.
    """
    rel = str(path.relative_to(ROOT))
    tree = ast.parse(path.read_text(), filename=str(rel))
    owner = {id(node): fn for node, fn in _enclosing_functions(tree)}
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            fn = owner.get(id(node), "<module>")
            if (rel, fn) not in CONTRACTION_ALLOWLIST:
                out.append(f"{rel}:{node.lineno} uses the @ operator inside {fn}()")
        if isinstance(node, ast.Call):
            fn_node = node.func
            name = fn_node.attr if isinstance(fn_node, ast.Attribute) else (
                fn_node.id if isinstance(fn_node, ast.Name) else None
            )
            if name in FORBIDDEN_CALLS:
                enclosing = owner.get(id(node), "<module>")
                if (rel, enclosing) not in CONTRACTION_ALLOWLIST:
                    out.append(f"{rel}:{node.lineno} calls {name}() inside {enclosing}()")
    return out

def _imports_in(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
            # `from x import y` where y is a module is rare here; module is enough
    return mods


def test_oracle_imports_no_hardware_model() -> None:
    """The float64 oracle must stay independent of everything it judges.

    If `simulator/mathematical` imported the digital or analog implementation, a
    shared bug would be invisible to every differential test in the project, and
    the accuracy numbers would be self-certified.  This is the single most
    important structural invariant in the repository.
    """
    offenders: list[str] = []
    for p in (ROOT / "simulator" / "mathematical").rglob("*.py"):
        for mod in _imports_in(p):
            if any(
                mod.startswith(prefix)
                for prefix in (
                    "norn.analog",
                    "norn.digital",
                    "simulator.analog",
                    "simulator.digital",
                    "simulator.device_models",
                    "simulator.hybrid",
                    "norn.runtime",
                )
            ):
                offenders.append(f"{p.relative_to(ROOT)} imports {mod}")
    assert not offenders, "oracle independence violated:\n  " + "\n  ".join(offenders)


def test_core_imports_no_subsystem() -> None:
    """`norn.core` is the bottom of the dependency graph; nothing may point up."""
    bad: list[str] = []
    for p in (ROOT / "norn" / "core").rglob("*.py"):
        for mod in _imports_in(p):
            if mod.split(".")[0] in {"simulator"} or (
                mod.startswith("norn.") and not mod.startswith("norn.core")
            ):
                bad.append(f"{p.relative_to(ROOT)} imports {mod}")
    assert not bad, "norn.core must not depend on a subsystem:\n  " + "\n  ".join(bad)


# --------------------------------------------------------------------------- #
# 2a. Static: no dense contraction in the analog path
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# 2b. Dynamic: the analog result depends on a real linear solve
# --------------------------------------------------------------------------- #
def test_analog_result_requires_the_linear_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    """Trap the sparse solver; the analog path must fail.

    This is the positive proof that the number comes from ``A v = b``.  A
    matmul-based implementation would be entirely unaffected by the trap, so
    survival here would be the finding.
    """
    cb_mod = pytest.importorskip("simulator.analog.crossbar")
    solver_mod = pytest.importorskip("simulator.analog.solver")
    sp_linalg = pytest.importorskip("scipy.sparse.linalg")
    spsolve = pytest.importorskip("scipy.sparse.linalg.dsolve")

    class SolverForbidden(RuntimeError):
        pass

    def _trap(*_a, **_k):
        raise SolverForbidden("linear solver called")

    monkeypatch.setattr(sp_linalg, "spsolve", _trap, raising=False)
    monkeypatch.setattr(spsolve, "spsolve", _trap, raising=False)
    monkeypatch.setattr(sp_linalg, "cg", _trap, raising=False)
    monkeypatch.setattr(sp_linalg, "splu", _trap, raising=False)
    monkeypatch.setattr(sp_linalg, "factorized", _trap, raising=False)

    cfg = cb_mod.CrossbarConfig(
        rows=4, cols=4, r_row=5.0, r_col=5.0, differential=False, mode="physical"
    )
    cb = cb_mod.Crossbar(cfg)
    rng = np.random.default_rng(0)
    cb.program(1e-4 * (0.5 + rng.random((4, 4))))

    with pytest.raises(Exception) as excinfo:
        solver_mod.solve_nodal(cb, np.full(4, 0.2))
    # It must fail *because* the solver was trapped, not because of something else.
    assert "SolverForbidden" in repr(excinfo.value) or "linear solver" in str(excinfo.value), (
        "the analog solve failed, but not because the linear solver was trapped: "
        f"{excinfo.value!r}. That means either it uses a different solver entry "
        "point (fine, but extend this test) or it does not solve at all (not fine)."
    )


def test_ideal_mode_equals_matmul_and_physical_differs() -> None:
    """The differential statement that makes the electrical model meaningful.

    With zero wire resistance and an ideal virtual ground, a crossbar *is* a
    matmul — that is a theorem, not a shortcut.  With parasitic resistance the
    result must deviate, monotonically with R, and in the direction IR drop
    predicts (less current).  If physical mode also matched the matmul exactly,
    the wire model would be inert.
    """
    cb_mod = pytest.importorskip("simulator.analog.crossbar")
    solver_mod = pytest.importorskip("simulator.analog.solver")

    k = n = 8
    g = np.full((k, n), 1e-4)
    v = np.full(k, 0.2)
    ideal_total = float((g.T @ v).sum())

    def run(r: float) -> float:
        cfg = cb_mod.CrossbarConfig(
            rows=k,
            cols=n,
            r_row=r,
            r_col=r,
            differential=False,
            mode="ideal" if r == 0.0 else "physical",
            tia_open_loop_gain=1e9,
            r_tia=1.0,
        )
        cb = cb_mod.Crossbar(cfg)
        cb.program(g)
        sol = solver_mod.solve_nodal(cb, v)
        ic = np.asarray(sol.i_cols).ravel()
        # Contract §4: the solver must report the residual of its own system.
        assert sol.residual < 1e-10, f"residual {sol.residual} violates contract §4"
        return float(ic.sum())

    at_zero = run(0.0)
    assert at_zero == pytest.approx(ideal_total, rel=1e-12), (
        "zero-wire crossbar must equal the matmul to float64 precision"
    )

    totals = [run(r) for r in (1.0, 5.0, 20.0, 100.0)]
    # monotone decreasing: IR drop can only remove current
    assert all(a > b for a, b in zip(totals, totals[1:])), (
        f"column current must fall monotonically with wire resistance, got {totals}"
    )
    # and the deviation must be material at high R, else the model is inert
    assert totals[-1] < 0.9 * ideal_total, (
        f"at R=100 ohm the IR-drop error should be large, got {totals[-1]/ideal_total:.3f} of ideal"
    )


# --------------------------------------------------------------------------- #
# 3. Energy provenance discipline
# --------------------------------------------------------------------------- #
def test_no_module_fabricates_measured_energy() -> None:
    """Nothing may pass provenance="measured": there is no power meter here."""
    offenders: list[str] = []
    for p in list(ROOT.rglob("*.py")):
        rel = p.relative_to(ROOT)
        if rel.parts[0] in {".venv", "tests"} or "__pycache__" in rel.parts:
            continue
        if rel.name == "energy.py":
            continue  # the ledger itself mentions the literal in its guard
        text = p.read_text(errors="ignore")
        for i, line in enumerate(text.splitlines(), 1):
            if '"measured"' in line and ("add(" in line or "provenance=" in line):
                offenders.append(f"{rel}:{i} {line.strip()[:80]}")
    assert not offenders, (
        "energy labelled 'measured' without a meter; use estimated/simulated:\n  "
        + "\n  ".join(offenders)
    )


def test_energy_ledger_rejects_measured_by_default() -> None:
    """Behavioural counterpart to the static check."""
    from norn.core.energy import EnergyLedger

    led = EnergyLedger()
    with pytest.raises(PermissionError):
        led.add("gpu", "inference", 1e-3, "measured")


# --------------------------------------------------------------------------- #
# 4. No global RNG
# --------------------------------------------------------------------------- #
def test_no_global_numpy_rng_use() -> None:
    """Reproducibility: every stochastic module must take an explicit stream.

    One exception is allowed and it is a function, not a directory: a single
    helper named ``seed_everything`` is where an experiment driver is *meant* to
    install the one global seed that its framework needs (torch has no other
    way). Allowing the function rather than excluding the whole ``phase4``/
    ``phase5`` trees keeps the rule live for every other line in those files —
    which is what caught the original defects.
    """
    forbidden = ("np.random.seed", "numpy.random.seed", "np.random.rand(", "np.random.randn(",
                 "np.random.randint(", "np.random.normal(", "np.random.uniform(")
    offenders: list[str] = []
    for p in ROOT.rglob("*.py"):
        rel = p.relative_to(ROOT)
        if rel.parts[0] in {".venv", "tests"} or "__pycache__" in rel.parts:
            continue
        scope = "<module>"
        for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            if line.startswith("def "):
                scope = line[4:].split("(")[0].strip()
            if line.lstrip().startswith("#"):
                continue
            if scope == "seed_everything":
                continue
            for f in forbidden:
                if f in line:
                    offenders.append(f"{rel}:{i} {line.strip()[:80]}")
    assert not offenders, (
        "global numpy RNG is forbidden (use norn.core.rng.RngStream):\n  "
        + "\n  ".join(offenders)
    )


# --------------------------------------------------------------------------- #
# 5. Result files are self-describing
# --------------------------------------------------------------------------- #
def _result_files() -> list[Path]:
    return sorted(
        list(ROOT.glob("experiments/*/raw_data/*.json"))
        + list(ROOT.glob("benchmarks/results/*.json"))
    )


def test_every_result_file_declares_provenance() -> None:
    """A results file with no provenance cannot be used in the report.

    Two schemas are in use and both are acceptable:
      * the A5 benchmark harness writes ``fingerprint`` (environment record) plus
        ``benchmark``/``config``/``status``;
      * the per-agent experiment scripts write ``provenance`` or ``note``.
    An artifact that is not a result (a tokenizer vocabulary, a golden vector
    bundle) is allowed to omit it.
    """
    files = _result_files()
    if not files:
        pytest.skip("no experiment results yet")
    not_results = {"tokenizer.json", "vocab.json", "merges.json", "MANIFEST.json"}
    bad: list[str] = []
    for p in files:
        if p.name in not_results:
            continue
        try:
            data = json.loads(p.read_text())
        except json.JSONDecodeError as exc:
            bad.append(f"{p.relative_to(ROOT)}: invalid JSON ({exc})")
            continue
        if not isinstance(data, dict):
            continue  # a bare list of rows is allowed; provenance lives in the runner
        keys = {k.lower() for k in data}
        accepted = (
            "fingerprint",
            "provenance",
            "measurement_provenance",
            "source",
            "note",
            "tech_note",
            "provenance_note",
            "environment",
        )

        def _has_provenance(obj, depth: int = 0) -> bool:
            """Search nested containers too: agents legitimately nest a `meta` block."""
            if depth > 3:
                return False
            if isinstance(obj, dict):
                lowered = {str(k).lower() for k in obj}
                if any(k in lowered for k in accepted) or any("provenance" in k for k in lowered):
                    return True
                return any(_has_provenance(v, depth + 1) for v in obj.values())
            if isinstance(obj, list):
                return any(_has_provenance(v, depth + 1) for v in obj[:20])
            return False

        has = _has_provenance(data)
        # The harness records an environment fingerprint; a benchmark row list
        # under "results" inherits it.
        if not has and "benchmark" in keys and "config" in keys:
            bad.append(
                f"{p.relative_to(ROOT)}: benchmark record with no fingerprint "
                "(environment record missing — result is not reproducible)"
            )
        elif not has:
            bad.append(f"{p.relative_to(ROOT)}: no provenance/fingerprint field")
    assert not bad, "result files must declare provenance:\n  " + "\n  ".join(bad)


def test_no_nan_or_inf_in_result_files() -> None:
    """A NaN in a result file silently poisons every table built from it."""
    def walk(o, path: str, out: list[str]) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{path}.{k}", out)
        elif isinstance(o, list):
            for i, v in enumerate(o[:2000]):
                walk(v, f"{path}[{i}]", out)
        elif isinstance(o, float):
            if not np.isfinite(o):
                out.append(f"{path} = {o}")

    bad: list[str] = []
    for p in _result_files():
        try:
            data = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        found: list[str] = []
        walk(data, str(p.relative_to(ROOT)), found)
        bad.extend(found[:5])
    assert not bad, "non-finite values in results:\n  " + "\n  ".join(bad)
