"""Solver residual survey.

Records the *actual* residual distribution of the nodal solver across shapes and
wire resistances, so that the report's claim "residuals are at machine precision"
is backed by a saved measurement rather than an impression from a few runs.

The contract (`docs/COMPONENT_CONTRACT.md` §4) requires
``||Av - b||_inf / ||b||_inf < 1e-10``.  This script reports the observed maximum
and how many orders of magnitude of margin that leaves.

Run
---
    ./py experiments/a3/run_residual_survey.py
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from norn.core.contracts import Provenance  # noqa: E402,F401
from norn.core.rng import RngStream  # noqa: E402
from simulator.analog.crossbar import Crossbar, CrossbarConfig  # noqa: E402
from simulator.analog.solver import solve_nodal  # noqa: E402
from simulator.device_models.reram import ReRAMDevice  # noqa: E402

CONTRACT_LIMIT = 1e-10


def main() -> int:
    shapes = [(2, 2), (4, 4), (8, 8), (16, 16), (32, 32), (64, 32), (64, 64)]
    resistances = [0.0, 0.5, 2.0, 5.0, 20.0, 100.0]
    seeds = [1, 2, 3]

    rows: list[dict] = []
    t0 = time.perf_counter()
    for K, N in shapes:
        for r in resistances:
            for seed in seeds:
                rng = RngStream(seed).derive(f"res:{K}x{N}:{r}")
                g = 1e-6 * (0.5 + rng.generator.random((K, N)))
                device = ReRAMDevice(g_min=0.5e-6, g_max=10e-6, levels=32)
                cfg = CrossbarConfig(
                    rows=K,
                    cols=N,
                    r_row=r,
                    r_col=r,
                    device=device,
                    differential=False,
                    mode="ideal" if r == 0.0 else "physical",
                )
                cb = Crossbar(cfg)
                cb.program(g)
                v = 0.1 * (rng.generator.random(K) * 2.0 - 1.0)
                sol = solve_nodal(cb, v)
                rows.append(
                    {
                        "K": K,
                        "N": N,
                        "rn": int(K * N),
                        "r_wire_ohm": r,
                        "seed": seed,
                        "residual": float(sol.residual),
                        "solver_kind": getattr(sol, "solver_kind", "unknown"),
                        "n_unknowns": int(getattr(sol, "n_unknowns", 0) or 0),
                        "contract_limit": CONTRACT_LIMIT,
                        "passes_contract": bool(sol.residual < CONTRACT_LIMIT),
                    }
                )

    res = np.array([r["residual"] for r in rows])
    nonzero = res[res > 0]
    summary = {
        "n_solves": len(rows),
        "n_pass": int((res < CONTRACT_LIMIT).sum()),
        "n_exactly_zero": int((res == 0.0).sum()),
        "max_residual": float(res.max()),
        "median_nonzero_residual": float(np.median(nonzero)) if nonzero.size else 0.0,
        "contract_limit": CONTRACT_LIMIT,
        "orders_of_magnitude_margin": (
            float(np.log10(CONTRACT_LIMIT / res.max())) if res.max() > 0 else float("inf")
        ),
    }

    out = {
        "experiment": "solver_residual_survey",
        "provenance": "simulated",
        "note": (
            "Residual of our own sparse nodal solve ||Av-b||_inf/||b||_inf, measured on "
            "this machine. This is a self-consistency check of the linear system, not a "
            "comparison against physical hardware."
        ),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "config": {
            "shapes": shapes,
            "wire_resistances_ohm": resistances,
            "seeds": seeds,
            "device_levels": 32,
            "g_range_s": [0.5e-6, 10e-6],
        },
        "summary": summary,
        "rows": rows,
        "wall_seconds": time.perf_counter() - t0,
    }

    p = ROOT / "experiments/a3/raw_data/residual_survey.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))

    print(f"{summary['n_solves']} solves, {summary['n_pass']} pass the contract")
    print(f"  max residual          : {summary['max_residual']:.3e}")
    print(f"  median (nonzero)      : {summary['median_nonzero_residual']:.3e}")
    print(f"  exactly zero          : {summary['n_exactly_zero']}")
    print(f"  contract limit        : {CONTRACT_LIMIT:.1e}")
    print(f"  margin                : {summary['orders_of_magnitude_margin']:.2f} orders of magnitude")
    print(f"wrote {p.relative_to(ROOT)}")
    return 0 if summary["n_pass"] == summary["n_solves"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
