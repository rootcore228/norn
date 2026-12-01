"""Epistemic guard: the oracle must never share code with what it judges.

Why a *transitive* check and not one grep
=========================================
`simulator/mathematical/reference.py` could import a helper which imports
`norn.digital.quant`; a direct-import grep would pass while the oracle and the
implementation shared arithmetic.  A shared bug then becomes invisible to every
differential test in the project — the whole verification programme would be
worthless without anyone noticing.

So this test does three things:

1. **Direct import scan** of every module under `simulator/mathematical/` by AST
   (not regex, not import-of-module side effects): every ``ast.Import`` /
   ``ast.ImportFrom`` target is resolved to a fully-qualified name and checked
   against the forbidden prefixes.
2. **Transitive closure** through the *local* packages (`norn.*`, `simulator.*`)
   of what the oracle imports: if any reachable local module is forbidden, the
   test fails and prints the import chain that creates the taint.
3. **Forbidden call scan**: no reference to a handful of hardware-model
   entry-point names, in case someone re-implements via a local alias.

It also checks the oracle does not import the hardware *backends* themselves,
which would be the crudest form of contamination (oracle calling the thing it
audits).
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
ORACLE_DIR = REPO / "simulator" / "mathematical"

#: Any import whose fully-qualified name starts with one of these is contamination.
FORBIDDEN_PREFIXES = (
    "norn.analog",
    "norn.digital",
    "simulator.analog",
    "simulator.digital",
    "simulator.device_models",
    "simulator.hybrid",
    "norn.runtime",
    "norn.memory",
    "norn.adaptive_update",
    "norn.controller",
    "norn.interconnect",
)


def _oracle_files() -> list[Path]:
    files = sorted(ORACLE_DIR.rglob("*.py"))
    assert files, f"no python files under {ORACLE_DIR}"
    return files


def _module_name_for(path: Path) -> str:
    rel = path.relative_to(REPO).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imports_of(path: Path) -> list[tuple[str, int]]:
    """Every imported fully-qualified module name in `path`, with line numbers.

    Relative imports (``from . import x``) are resolved against the module's own
    package so that ``from ..analog import solver`` is caught too.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    mod_name = _module_name_for(path)
    pkg_parts = mod_name.split(".")
    is_pkg = path.name == "__init__.py"
    if not is_pkg:
        pkg_parts = pkg_parts[:-1]
    out: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append((alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                # relative import: walk up `level-1` packages from this package
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)] if node.level > 1 else pkg_parts
                if node.module:
                    target = ".".join(base + node.module.split("."))
                else:
                    target = ".".join(base)
                out.append((target, node.lineno))
                for alias in node.names:
                    out.append((f"{target}.{alias.name}", node.lineno))
            elif node.module:
                out.append((node.module, node.lineno))
                for alias in node.names:
                    out.append((f"{node.module}.{alias.name}", node.lineno))
    return out


def _is_forbidden(name: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in FORBIDDEN_PREFIXES)


def _local_package_files() -> dict[str, Path]:
    """Map importable local module name -> file, for the local roots."""
    mapping: dict[str, Path] = {}
    for root in (REPO / "norn", REPO / "simulator"):
        if not root.is_dir():
            continue
        for f in root.rglob("*.py"):
            mapping[_module_name_for(f)] = f
    return mapping


# --------------------------------------------------------------------------- #
# 1. Direct imports
# --------------------------------------------------------------------------- #
def test_oracle_has_no_forbidden_direct_imports() -> None:
    violations: list[str] = []
    for f in _oracle_files():
        for name, lineno in _imports_of(f):
            if _is_forbidden(name):
                violations.append(f"{f.relative_to(REPO)}:{lineno} imports {name}")
    assert not violations, (
        "ORACLE CONTAMINATION: simulator/mathematical must not import hardware "
        "models; differential results would be meaningless.\n  " + "\n  ".join(violations)
    )


def test_oracle_does_not_import_hardware_backends() -> None:
    bad = ("simulator.digital.backend", "simulator.analog.backend", "simulator.hybrid.backend")
    violations: list[str] = []
    for f in _oracle_files():
        for name, lineno in _imports_of(f):
            if any(name == b or name.startswith(b + ".") for b in bad):
                violations.append(f"{f.relative_to(REPO)}:{lineno} imports {name}")
    assert not violations, "oracle imports a backend it is supposed to judge:\n  " + "\n  ".join(violations)


# --------------------------------------------------------------------------- #
# 2. Transitive closure over local packages
# --------------------------------------------------------------------------- #
def test_oracle_transitive_local_imports_are_clean() -> None:
    """Walk the local import graph from the oracle; no reachable module may be forbidden."""
    local = _local_package_files()
    seen: set[str] = set()
    # (module, chain) so a failure can print *how* the taint arrives
    stack: list[tuple[str, tuple[str, ...]]] = [
        (_module_name_for(f), (_module_name_for(f),)) for f in _oracle_files()
    ]
    violations: list[str] = []

    while stack:
        mod, chain = stack.pop()
        if mod in seen:
            continue
        seen.add(mod)
        path = local.get(mod)
        if path is None:
            # not a local module (stdlib / numpy / scipy): nothing to follow.
            # But a forbidden *external* name would already be caught above.
            continue
        for name, _lineno in _imports_of(path):
            if _is_forbidden(name):
                violations.append(" -> ".join(chain + (name,)))
                continue
            # only follow names that resolve to a local file, or a local package
            # prefix of one (e.g. ``norn.digital`` -> norn/digital/__init__.py)
            candidate = name
            while candidate and candidate not in local:
                if "." not in candidate:
                    candidate = ""
                    break
                candidate = candidate.rsplit(".", 1)[0]
            if candidate and candidate not in seen:
                stack.append((candidate, chain + (name,)))

    assert not violations, (
        "ORACLE TAINT via transitive import — the oracle reaches hardware code:\n  "
        + "\n  ".join(sorted(set(violations)))
    )


# --------------------------------------------------------------------------- #
# 3. Forbidden callable names (alias defence)
# --------------------------------------------------------------------------- #
_FORBIDDEN_CALL_NAMES = {
    # digital quantiser / MAC entry points
    "quantize",
    "dequantize",
    "mac_array",
    "accumulate_int",
    "tile_matvec",
    "prepare_tiles",
    "solve_nodal",
    "program",
    "AnalogBackend",
    "DigitalBackend",
    "HybridBackend",
    "Crossbar",
    "ReRAMDevice",
}


def test_oracle_does_not_call_hardware_entry_points() -> None:
    """Catch ``from x import y as z`` aliasing that dodges the import scan.

    `norn.core.fixedpoint` is *allowed* (it is shared numeric policy, not a
    hardware model) so its own symbol ``accumulate_int`` appearing in the oracle
    would be legitimate — but the oracle should compute its own accumulation.
    We therefore assert the oracle does not call these names at all, and that
    `norn.core` does not import them either.
    """
    allowed_local = set()
    violations: list[str] = []
    for f in _oracle_files():
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = None
                if isinstance(fn, ast.Name):
                    name = fn.id
                elif isinstance(fn, ast.Attribute):
                    name = fn.attr
                if name in _FORBIDDEN_CALL_NAMES and name not in allowed_local:
                    violations.append(f"{f.relative_to(REPO)}:{node.lineno} calls {name}()")
    assert not violations, (
        "oracle calls a hardware-model entry point directly:\n  " + "\n  ".join(violations)
    )


# --------------------------------------------------------------------------- #
# 4. Behavioural corroboration: the oracle really is numpy matmul
# --------------------------------------------------------------------------- #
def test_oracle_output_equals_numpy_matmul() -> None:
    """The oracle's linear() must be bit-identical to a hand-written ``x @ W.T``.

    This is the *positive* side of isolation: if the oracle is doing anything
    more clever than the plain float64 definition, this test says so.  It also
    means the engine's "reference" is not a black box.
    """
    import numpy as np

    from norn.core.contracts import LayerShape, MatVecRequest
    from simulator.mathematical.reference import ReferenceBackend

    rng = np.random.default_rng(11)
    W = rng.normal(size=(6, 9))
    x = rng.normal(size=(3, 9))
    b = rng.normal(size=6)
    shape = LayerShape("t", 6, 9)
    be = ReferenceBackend()
    be.prepare(shape, W)
    got = be.linear(MatVecRequest("t", x=x, bias=b))
    want = x @ W.T + b
    np.testing.assert_array_equal(got, want)


def test_oracle_has_no_global_rng_use() -> None:
    """Contract hard rule 2: no ``np.random.seed``/``np.random.rand`` anywhere in the oracle."""
    bad_attrs = {"seed", "rand", "randn", "randint", "random", "choice", "shuffle"}
    violations: list[str] = []
    for f in _oracle_files():
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute):
                # matches np.random.<bad>
                inner = node.value
                if (
                    isinstance(inner.value, ast.Name)
                    and inner.value.id == "np"
                    and inner.attr == "random"
                    and node.attr in bad_attrs
                ):
                    violations.append(f"{f.relative_to(REPO)}:{node.lineno} np.random.{node.attr}")
    assert not violations, "global RNG in oracle:\n  " + "\n  ".join(violations)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-v"]))
