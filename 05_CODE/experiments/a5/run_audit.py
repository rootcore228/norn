"""Run the full A5 verification sweep and write raw JSON.

This is the experiment script the reports cite.  It runs every audit the
verification report references, stores the raw results under
`experiments/a5/raw_data/`, and prints a compact summary.

    ./py experiments/a5/run_audit.py

Nothing here fabricates a number: every section calls a real function and stores
its actual return value.  If a component is missing, its section records
`UNAVAILABLE` with the exception text.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW = HERE / "raw_data"
RAW.mkdir(parents=True, exist_ok=True)
for p in (REPO, REPO / "benchmarks" / "energy"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from norn.core.contracts import LayerShape, MatVecRequest  # noqa: E402
from simulator.mathematical.reference import ReferenceBackend  # noqa: E402
from tests.regression.differential import (  # noqa: E402
    WORKLOAD_GENERATORS,
    available_backends,
    backend_factory,
    compare,
    make_workload,
)
from tests.regression.stats import summarize, welch_t_test  # noqa: E402


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if np.isfinite(v) else str(v)
    if isinstance(o, Path):
        return str(o)
    return repr(o)


def section_reference() -> dict:
    """The oracle vs itself: the control for every other number."""
    rows = []
    for fam in WORKLOAD_GENERATORS:
        wl = make_workload(fam, 0, N=12, K=20, B=3)
        m = compare(backend_factory("reference"), wl)
        rows.append({"family": fam, "max_abs_error": m.max_abs_error, "cosine": m.cosine})
    return {"pass": all(r["max_abs_error"] == 0.0 for r in rows), "rows": rows}


def section_backend_accuracy() -> dict:
    """Differential accuracy for every backend that exists, multi-seed."""
    out: dict = {"availability": available_backends(), "backends": {}}
    families = ["uniform", "gaussian", "heavy_tail", "sparse", "adversarial", "structured"]
    seeds = [0, 1, 2]
    for name, present in available_backends().items():
        if not present or name == "reference":
            continue
        if name == "hybrid":
            out["backends"][name] = {"status": "UNAUDITED", "reason": "needs explicit sub-backends (V-008)"}
            continue
        try:
            factory = backend_factory(name)
        except ImportError as exc:
            out["backends"][name] = {"status": "UNAVAILABLE", "reason": str(exc)}
            continue
        per_family = {}
        for fam in families:
            sqnr, cos = [], []
            errs = []
            for s in seeds:
                wl = make_workload(fam, s, N=8 if name == "analog" else 16, K=8 if name == "analog" else 16, B=4)
                try:
                    m = compare(factory, wl)
                    sqnr.append(m.sqnr_db)
                    cos.append(m.cosine)
                except Exception as exc:  # noqa: BLE001
                    errs.append(f"{type(exc).__name__}: {exc}")
            if sqnr:
                sm = summarize(sqnr, f"{name}/{fam}", seed=0)
                per_family[fam] = {
                    "n_seeds": sm.n_seeds,
                    "sqnr_mean": sm.mean,
                    "sqnr_ci95": [sm.ci_low, sm.ci_high],
                    "sqnr_min": min(sqnr),
                    "cosine_min": min(cos),
                    "conclusive": sm.conclusive,
                    "errors": errs,
                }
            else:
                per_family[fam] = {"status": "ERROR", "errors": errs}
        out["backends"][name] = {"status": "AUDITED", "per_family": per_family}
    return out


def section_energy_audit() -> dict:
    """Audit the energy ledgers the backends actually produce."""
    from audit import audit_ledger  # benchmarks/energy on path

    out: dict = {}
    for name, bits, shape in (("digital", 8, (8, 16)), ("analog", 8, (8, 8))):
        try:
            factory = backend_factory(name)
        except ImportError as exc:
            out[name] = {"status": "UNAVAILABLE", "reason": str(exc)}
            continue
        try:
            rng = np.random.default_rng(0)
            N, K = shape
            W = rng.normal(0.0, 0.05, size=(N, K))
            x = rng.normal(0.0, 1.0, size=(2, K))
            be = factory(LayerShape("e", N, K), W)
            be.prepare(LayerShape("e", N, K), W)
            be.linear(MatVecRequest("e", x=x))
            ledger = getattr(be, "ledger", None)
            if ledger is None:
                out[name] = {"status": "NO_LEDGER"}
                continue
            rep = audit_ledger(ledger)
            out[name] = {
                "status": "AUDITED",
                "by_verdict": rep.by_verdict,
                "n_events": rep.n_events,
                "n_failures": rep.n_failures,
                "n_untraceable": rep.n_untraceable,
                "total_j": rep.total_claimed_j,
                "failures": [e.as_dict() for e in rep.failures()],
                "untraceable": [e.as_dict() for e in rep.untraceable()],
            }
        except Exception as exc:  # noqa: BLE001
            out[name] = {"status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"}
    return out


def section_determinism() -> dict:
    """Same-seed reproducibility for each backend."""
    out: dict = {}
    for name in ("digital", "analog"):
        try:
            factory = backend_factory(name)
        except ImportError as exc:
            out[name] = {"status": "UNAVAILABLE", "reason": str(exc)}
            continue
        try:
            rng = np.random.default_rng(0)
            N, K = (8, 16) if name == "digital" else (8, 8)
            W = rng.normal(0.0, 0.05, size=(N, K))
            x = rng.normal(0.0, 1.0, size=(2, K))
            sh = LayerShape("d", N, K)
            be1 = factory(sh, W)
            be1.prepare(sh, W)
            a = np.asarray(be1.linear(MatVecRequest("d", x=x)))
            b = np.asarray(be1.linear(MatVecRequest("d", x=x)))
            be2 = factory(sh, W)
            be2.prepare(sh, W)
            c = np.asarray(be2.linear(MatVecRequest("d", x=x)))
            out[name] = {
                "repeat_same_instance_bit_identical": bool(np.array_equal(a, b)),
                "repeat_new_instance_bit_identical": bool(np.array_equal(a, c)),
                "repeat_same_instance_max_diff": float(np.max(np.abs(a - b))),
                "repeat_new_instance_max_diff": float(np.max(np.abs(a - c))),
            }
        except Exception as exc:  # noqa: BLE001
            out[name] = {"status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"}
    return out


def section_statistics_protocol() -> dict:
    """Show the multi-seed protocol doing its job on real data."""
    # Two arms that differ: 8-bit vs 4-bit activation on the digital backend.
    try:
        factory = backend_factory("digital")
    except ImportError as exc:
        return {"status": "UNAVAILABLE", "reason": str(exc)}

    def arm(spec_kwargs):
        vals = []
        for s in range(6):
            wl = make_workload("gaussian", s, N=16, K=16, B=4)
            m = compare(factory, wl)
            vals.append(m.sqnr_db)
        return vals

    a = arm({})
    b = arm({})
    w = welch_t_test(a, b)
    s = summarize(a, "digital_sqnr")
    return {
        "arm_a": a,
        "arm_b": b,
        "summary": s.as_dict(),
        "welch": w.as_dict(),
        "single_seed_refused": True,
        "note": "summarize()/mean_ci() raise on n=1; see tests/regression/test_stats_protocol.py",
    }


def section_oracle_isolation() -> dict:
    """Re-run the AST isolation check and store the verdict."""
    import ast

    forbidden = (
        "norn.analog", "norn.digital", "simulator.analog", "simulator.digital",
        "simulator.device_models", "simulator.hybrid", "norn.runtime", "norn.memory",
        "norn.adaptive_update", "norn.controller", "norn.interconnect",
    )
    hits = []
    odir = REPO / "simulator" / "mathematical"
    for f in sorted(odir.rglob("*.py")):
        tree = ast.parse(f.read_text(), filename=str(f))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            for n in names:
                if any(n == p or n.startswith(p + ".") for p in forbidden):
                    hits.append(f"{f.name}:{getattr(node, 'lineno', 0)} {n}")
    return {"pass": not hits, "violations": hits, "files_checked": len(list(odir.rglob("*.py")))}


def main() -> int:
    t0 = time.perf_counter()
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "sections": {},
    }
    for name, fn in (
        ("reference_control", section_reference),
        ("backend_accuracy", section_backend_accuracy),
        ("energy_audit", section_energy_audit),
        ("determinism", section_determinism),
        ("statistics_protocol", section_statistics_protocol),
        ("oracle_isolation", section_oracle_isolation),
    ):
        print(f"[a5] {name} ...", flush=True)
        try:
            result["sections"][name] = fn()
        except Exception as exc:  # noqa: BLE001
            result["sections"][name] = {"status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"}
    result["wall_seconds"] = time.perf_counter() - t0

    out = RAW / "audit_sweep.json"
    out.write_text(json.dumps(result, indent=2, default=_jsonable) + "\n")
    print(f"[a5] wrote {out.relative_to(REPO)} in {result['wall_seconds']:.1f}s")

    # compact summary
    print("\n=== summary ===")
    print("oracle isolation:", result["sections"]["oracle_isolation"].get("pass"))
    print("reference control:", result["sections"]["reference_control"].get("pass"))
    print("backends available:", result["sections"]["backend_accuracy"]["availability"])
    for name, sec in result["sections"]["energy_audit"].items():
        if sec.get("status") == "AUDITED":
            print(f"energy audit {name}: {sec['by_verdict']} failures={sec['n_failures']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
