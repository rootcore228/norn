#!/usr/bin/env python
"""Run every phase-2 agent C experiment on ONE prepared set of backends.

Programming the full 1.05M model into `AnalogBackend` costs ~8 minutes (24 576
program-and-verify + characterisation nodal solves).  Re-paying that four times
would waste half an hour of the shared machine, so this orchestrator builds the
runtime once and hands it to each experiment module.

Each experiment writes its JSON as soon as it finishes, so a failure late in the
run still leaves the earlier results on disk and auditable.

Run::

    cd /home/meth/norn && ./py experiments/phase2/c/run_all.py
    ./py experiments/phase2/c/run_all.py --only perplexity,layerwise
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import runtime  # noqa: E402

STAGES = ("perplexity", "layerwise", "decode", "stability")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(STAGES))
    ap.add_argument("--policy", default="accuracy")
    ap.add_argument("--skip-prepare-proof", action="store_true", default=True)
    args = ap.parse_args()
    wanted = [s.strip() for s in args.only.split(",") if s.strip()]

    print("=" * 72)
    print("phase-2 agent C: LLM validation on the analog + hybrid backends")
    print("=" * 72, flush=True)
    t0 = time.perf_counter()
    rt = runtime.build(policy=args.policy)
    print(f"\n[runtime ready in {time.perf_counter() - t0:.1f}s]\n", flush=True)

    results: dict[str, str] = {}
    for name in wanted:
        mod = __import__(f"run_{name}")
        print("\n" + "#" * 72)
        print(f"# {name}")
        print("#" * 72, flush=True)
        t = time.perf_counter()
        try:
            mod.main(rt)
            results[name] = f"ok ({time.perf_counter() - t:.0f}s)"
        except Exception:  # noqa: BLE001 - a partial run must still report
            results[name] = "FAILED"
            traceback.print_exc()
        print(f"[{name}] {results[name]}", flush=True)

    print("\n" + "=" * 72)
    print("stage summary")
    for name in wanted:
        print(f"  {name:12s} {results[name]}")
    print(f"total wall {time.perf_counter() - t0:.0f}s")
    print(f"raw data: {common.OUT}")
    return 0 if all(v.startswith("ok") for v in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
