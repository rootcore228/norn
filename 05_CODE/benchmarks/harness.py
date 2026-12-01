#!/usr/bin/env python
"""Norn benchmark harness.

Every benchmark in `benchmarks/*/` is a function registered here.  The harness
does the four things that make a number citable:

1. **Fingerprint** the machine and the code (CPU, cores, RAM, Python/numpy/scipy,
   git commit, timestamp, seed) and store it in the result file.
2. **Never overwrite**: every run writes
   ``benchmarks/results/<name>__<UTC timestamp>.json``.
3. **Reproduce**: ``--reproduce <file>`` re-runs the saved config and diffs the
   new results against the saved ones, reporting bit-identical / within-tolerance
   / divergent per metric.
4. **List**: ``--list`` shows every registered benchmark without running it.

Usage
=====
    ./py benchmarks/harness.py --list
    ./py benchmarks/harness.py arithmetic.mac_throughput
    ./py benchmarks/harness.py all --quick
    ./py benchmarks/harness.py --reproduce benchmarks/results/arithmetic__....json

Design note: this file imports benchmark modules lazily.  A benchmark whose
underlying component does not exist yet must be reportable as UNAVAILABLE rather
than crashing the whole suite, so `run_one` catches import/attribute errors and
records them.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

#: Bumped when the result schema changes, so --reproduce can warn.
SCHEMA_VERSION = 1

#: Metric keys compared by --reproduce; anything else is informational.
NUMERIC_KEYS_SCAN_DEPTH = 3


# --------------------------------------------------------------------------- #
# Environment fingerprint
# --------------------------------------------------------------------------- #
def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _mem_total_gib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                kb = float(line.split()[1])
                return round(kb / (1024.0 * 1024.0), 3)
    except OSError:
        pass
    return None


def _git_commit() -> dict[str, str | bool]:
    """Best-effort git identity.  A repo with no commits reports ``dirty`` honestly."""
    out: dict[str, str | bool] = {"commit": "unknown", "dirty": False, "branch": "unknown"}
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=10
        )
        if sha.returncode == 0 and sha.stdout.strip():
            out["commit"] = sha.stdout.strip()
        else:
            out["commit"] = "no-commits-yet"
        br = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if br.returncode == 0:
            out["branch"] = br.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True, timeout=10
        )
        out["dirty"] = bool(st.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def source_tree_hash() -> str:
    """SHA-256 over every tracked .py under norn/ and simulator/ (content, sorted).

    The git commit is not enough here: the repository may have uncommitted
    changes (as it does during development), and a benchmark result is only
    meaningful if we know exactly which source produced it.
    """
    h = hashlib.sha256()
    paths: list[Path] = []
    for root in (REPO / "norn", REPO / "simulator"):
        if root.is_dir():
            paths.extend(sorted(root.rglob("*.py")))
    for p in paths:
        h.update(str(p.relative_to(REPO)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def fingerprint(seed: int) -> dict[str, Any]:
    import numpy as np
    import scipy

    fp: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": int(seed),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "python_impl": platform.python_implementation(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cpu_model": _cpu_model(),
        "cpu_count_logical": os.cpu_count(),
        "mem_total_gib": _mem_total_gib(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "git": _git_commit(),
        "source_tree_sha256": source_tree_hash(),
        "norn_env": os.environ.get("NORN_ROOT", ""),
    }
    return fp


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
@dataclass
class BenchSpec:
    name: str
    module: str
    func: str
    description: str
    estimated_seconds: float = 1.0


@dataclass
class RunRecord:
    name: str
    config: dict[str, Any]
    fingerprint: dict[str, Any]
    status: str  # "OK" | "UNAVAILABLE" | "ERROR"
    results: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    wall_seconds: float = 0.0
    source: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "benchmark": self.name,
            "status": self.status,
            "config": self.config,
            "fingerprint": self.fingerprint,
            "results": self.results,
            "error": self.error,
            "wall_seconds": self.wall_seconds,
        }


REGISTRY: dict[str, BenchSpec] = {
    # arithmetic
    "arithmetic.mac_throughput": BenchSpec(
        "arithmetic.mac_throughput",
        "benchmarks.arithmetic.run_arithmetic",
        "mac_throughput",
        "Integer MAC throughput and energy model across bit widths and K",
        5.0,
    ),
    "arithmetic.acc_width": BenchSpec(
        "arithmetic.acc_width",
        "benchmarks.arithmetic.run_arithmetic",
        "acc_width_sweep",
        "Accumulator width: claimed formula vs measured worst-case partial sums",
        3.0,
    ),
    # crossbar
    "crossbar.accuracy_vs_size": BenchSpec(
        "crossbar.accuracy_vs_size",
        "benchmarks.crossbar.run_crossbar",
        "accuracy_vs_size",
        "Analog crossbar SQNR vs tile size (requires analog backend)",
        10.0,
    ),
    # quantization
    "quantization.sqnr_table": BenchSpec(
        "quantization.sqnr_table",
        "benchmarks.quantization.run_quantization",
        "sqnr_table",
        "SQNR of symmetric affine quantisation, 2..8 bits, all workload families",
        5.0,
    ),
    # memory
    "memory.footprint": BenchSpec(
        "memory.footprint",
        "benchmarks.memory.run_memory",
        "footprint_and_access_energy",
        "Weight-store footprint and access energy, SRAM vs DRAM vs crossbar",
        5.0,
    ),
    # llm
    "llm.tiny_end_to_end": BenchSpec(
        "llm.tiny_end_to_end",
        "benchmarks.llm.run_llm",
        "tiny_end_to_end",
        "End-to-end tiny transformer forward on the oracle backend (requires runtime)",
        15.0,
    ),
    # energy
    "energy.analog_breakdown": BenchSpec(
        "energy.analog_breakdown",
        "benchmarks.energy.run_analog_breakdown",
        "analog_energy_breakdown",
        "Per-component analog energy from the backend ledger (DAC/ADC/crossbar/TIA)",
        10.0,
    ),
    "energy.system_comparison": BenchSpec(
        "energy.system_comparison",
        "benchmarks.energy.run_energy",
        "system_comparison",
        "Whole-system joules for the same workload: analog vs SRAM-digital vs DRAM-digital",
        10.0,
    ),
}


def list_benchmarks() -> list[dict[str, Any]]:
    out = []
    for spec in REGISTRY.values():
        out.append(
            {
                "name": spec.name,
                "description": spec.description,
                "estimated_seconds": spec.estimated_seconds,
                "module": spec.module,
            }
        )
    return out


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #
def _resolve(spec: BenchSpec) -> Callable[..., dict[str, Any]]:
    mod = importlib.import_module(spec.module)
    fn = getattr(mod, spec.func, None)
    if fn is None:
        raise AttributeError(f"{spec.module} has no function {spec.func!r}")
    return fn


def run_one(name: str, *, seed: int = 20261113, quick: bool = False, **kwargs: Any) -> RunRecord:
    if name not in REGISTRY:
        raise KeyError(f"unknown benchmark {name!r}; use --list")
    spec = REGISTRY[name]
    fp = fingerprint(seed)
    config: dict[str, Any] = {"seed": seed, "quick": bool(quick), **kwargs}
    t0 = time.perf_counter()
    try:
        fn = _resolve(spec)
    except (ImportError, AttributeError) as exc:
        return RunRecord(
            name=name,
            config=config,
            fingerprint=fp,
            status="UNAVAILABLE",
            error=f"{type(exc).__name__}: {exc}",
            wall_seconds=time.perf_counter() - t0,
        )
    try:
        results = fn(seed=seed, quick=quick, **kwargs)
        if not isinstance(results, dict):
            raise TypeError(f"benchmark returned {type(results).__name__}, expected dict")
        return RunRecord(
            name=name,
            config=config,
            fingerprint=fp,
            status="OK",
            results=results,
            wall_seconds=time.perf_counter() - t0,
        )
    except Exception as exc:  # noqa: BLE001 - a crashing benchmark is a recorded result
        return RunRecord(
            name=name,
            config=config,
            fingerprint=fp,
            status="ERROR",
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            wall_seconds=time.perf_counter() - t0,
        )


def write_result(rec: RunRecord) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    safe = rec.name.replace("/", "_")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS / f"{safe}__{stamp}.json"
    # never overwrite: if two runs land in the same second, add a counter
    n = 1
    while path.exists():
        path = RESULTS / f"{safe}__{stamp}_{n}.json"
        n += 1
    path.write_text(json.dumps(rec.as_dict(), indent=2, default=_json_default) + "\n")
    return path


def _json_default(o: Any) -> Any:
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if v == v and abs(v) != float("inf") else str(v)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return repr(o)


# --------------------------------------------------------------------------- #
# Reproduction / diffing
# --------------------------------------------------------------------------- #
def _flatten_numeric(d: Any, prefix: str = "", depth: int = 0) -> dict[str, float]:
    """Flatten a nested result dict to metric-name -> float, for diffing."""
    out: dict[str, float] = {}
    if depth > NUMERIC_KEYS_SCAN_DEPTH:
        return out
    if isinstance(d, dict):
        for k, v in d.items():
            if k in ("fingerprint", "config"):
                continue
            out.update(_flatten_numeric(v, f"{prefix}{k}.", depth + 1))
    elif isinstance(d, (list, tuple)):
        for i, v in enumerate(d):
            out.update(_flatten_numeric(v, f"{prefix}{i}.", depth + 1))
    elif isinstance(d, bool):
        return out
    elif isinstance(d, (int, float)):
        v = float(d)
        if v == v and abs(v) != float("inf"):
            out[prefix.rstrip(".")] = v
    return out


def diff_results(saved: dict[str, Any], new: dict[str, Any], rtol: float = 1e-9, atol: float = 0.0) -> dict[str, Any]:
    a = _flatten_numeric(saved)
    b = _flatten_numeric(new)
    only_saved = sorted(set(a) - set(b))
    only_new = sorted(set(b) - set(a))
    identical: list[str] = []
    within: list[str] = []
    divergent: list[dict[str, Any]] = []
    for k in sorted(set(a) & set(b)):
        va, vb = a[k], b[k]
        if va == vb:
            identical.append(k)
        elif abs(va - vb) <= max(atol, rtol * max(abs(va), abs(vb))):
            within.append(k)
        else:
            divergent.append({"metric": k, "saved": va, "new": vb, "abs_diff": abs(va - vb)})
    verdict = "DIVERGENT" if divergent else ("BIT_IDENTICAL" if not within else "WITHIN_TOLERANCE")
    return {
        "verdict": verdict,
        "n_identical": len(identical),
        "n_within_tolerance": len(within),
        "n_divergent": len(divergent),
        "divergent": divergent,
        "only_saved": only_saved,
        "only_new": only_new,
    }


def reproduce(path: Path, *, rtol: float = 1e-9) -> dict[str, Any]:
    saved = json.loads(Path(path).read_text())
    name = saved.get("benchmark")
    cfg = dict(saved.get("config", {}))
    if name not in REGISTRY:
        return {"error": f"saved benchmark {name!r} is no longer registered", "file": str(path)}
    rec = run_one(name, **cfg)
    d = diff_results(saved.get("results", {}), rec.results, rtol=rtol)
    d.update(
        {
            "file": str(path),
            "benchmark": name,
            "reproduced_status": rec.status,
            "reproduced_error": rec.error,
            "config_saved": cfg,
            "save_fingerprint": saved.get("fingerprint", {}),
            "repro_fingerprint": rec.fingerprint,
            "same_source": saved.get("fingerprint", {}).get("source_tree_sha256")
            == rec.fingerprint.get("source_tree_sha256"),
        }
    )
    return d


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="benchmark names, or 'all'")
    ap.add_argument("--list", action="store_true", help="list registered benchmarks and exit")
    ap.add_argument("--quick", action="store_true", help="run reduced-size variants")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--reproduce", metavar="FILE", help="re-run a saved result and diff it")
    ap.add_argument("--rtol", type=float, default=1e-9, help="relative tolerance for --reproduce")
    ap.add_argument("--json", action="store_true", help="print the full result JSON to stdout")
    args = ap.parse_args(argv)

    if args.list:
        for row in list_benchmarks():
            print(f"{row['name']:<34} ~{row['estimated_seconds']:>5.1f}s  {row['description']}")
        return 0

    if args.reproduce:
        d = reproduce(Path(args.reproduce), rtol=args.rtol)
        print(json.dumps(d, indent=2, default=_json_default))
        return 0 if d.get("verdict") in ("BIT_IDENTICAL", "WITHIN_TOLERANCE") else 1

    names = args.names
    if not names:
        ap.error("specify a benchmark name, 'all', or --list")
    if names == ["all"]:
        names = list(REGISTRY)

    wrote: list[tuple[str, Path, str]] = []
    rc = 0
    for name in names:
        rec = run_one(name, seed=args.seed, quick=args.quick)
        path = write_result(rec)
        wrote.append((name, path, rec.status))
        if rec.status != "OK":
            rc = 1 if rec.status == "ERROR" else rc
        line = f"{rec.status:<12} {name:<34} {rec.wall_seconds:>7.2f}s  -> {path.name}"
        if rec.error and rec.status != "OK":
            line += f"\n             {rec.error.splitlines()[0][:160]}"
        print(line)
        if args.json:
            print(json.dumps(rec.as_dict(), indent=2, default=_json_default))
    print(f"\n{len(wrote)} result file(s) in {RESULTS.relative_to(REPO)}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
