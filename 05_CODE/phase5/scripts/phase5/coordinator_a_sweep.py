"""Run Agent A's format sweep one format per process, resumably.

Two constraints shape this driver, both measured rather than guessed:

1. MEMORY.  `QuantizedFFN.__enter__` clones every FFN weight tensor to fp32 before
   overwriting it — 313,786,368 weights x 4 bytes = 1.25 GB — on top of the 2.4 GB
   model and the packed payload for the current format.  Two full-sweep runs died
   of memory exhaustion at the second format on a 13 GiB machine.  So each format
   runs in its own subprocess and the peak is released between formats.

2. AGENT A'S OUTPUT IS LAST-WRITE-WINS.  `_flush()` (`agent_a_quant.py:1583-1586`)
   opens the JSONL with mode "w" and writes only the rows accumulated in the
   current process.  A single shared output path would therefore erase the
   previous format's rows every time.  So each format gets its own `--out` and
   `--jsonl`, and `coordinator_a_aggregate.py` reads the whole directory.

This driver never invents a result: if a format fails, the failure is recorded and
the aggregate reports only rows that exist.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

PHASE5 = Path(__file__).resolve().parents[2]
RAW = PHASE5 / "raw_data" / "phase5"
PER_FORMAT = RAW / "a_per_format"
LOG = Path("/tmp/opencode")
SCRIPT = PHASE5 / "scripts" / "phase5" / "agent_a_quant.py"
PY = "/home/meth/norn/py"

#: Ordered cheapest-first so that if the budget runs out the formats whose answers
#: bear on the decision have already landed.  Lloyd and outlier-aware come last
#: because they refine the answer rather than gate it.
FORMATS = [
    "A_uniform_g128",       # the format the brief calls "4-bit"
    "B_uniform_g64",
    "D_asym_g32",           # does a zero-point rescue 4 bits?
    "E_superblock",         # Q4_K_M-class: sub-blocks + shared super-scale
    "E2_superblock_fp16scale",
    "C_uniform_g32",        # confirms the 1.1251 measured earlier
    "G_outlier_k4",
    "P_lloyd_g32",
    # Rate-axis probes, scored last: the brief asks where the 1.05 crossing
    # actually is, not merely that every 4.5 b/w format misses it.  They do not
    # gate the verdict, so they run after the formats that do.
    "P_uniform_g32_i5",
    "P_uniform_g32_i6",
]


def paths_for(fmt: str) -> tuple[Path, Path]:
    d = PER_FORMAT / fmt
    return d / "formats.json", d / "windows.jsonl"


def done_formats() -> dict[str, set[str]]:
    """Which (format, region) pairs already have rows on disk."""
    seen: dict[str, set[str]] = {}
    if not PER_FORMAT.exists():
        return seen
    for jl in PER_FORMAT.glob("*/windows.jsonl"):
        fmt = jl.parent.name
        for line in jl.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            seen.setdefault(fmt, set()).add(row["region"])
    return seen


def main() -> int:
    LOG.mkdir(parents=True, exist_ok=True)
    PER_FORMAT.mkdir(parents=True, exist_ok=True)
    results = []

    for fmt in FORMATS:
        have = done_formats().get(fmt, set())
        missing = {"region1", "region2"} - have
        if not missing:
            print(f"[skip] {fmt}: both regions already present", flush=True)
            results.append({"format": fmt, "status": "already_present",
                            "regions_present": sorted(have)})
            continue

        out, jl = paths_for(fmt)
        out.parent.mkdir(parents=True, exist_ok=True)
        log = LOG / f"a_quant_{fmt}.log"
        cmd = [
            PY, str(SCRIPT),
            "--stage", "all",
            "--formats", fmt,
            "--windows", "20",
            "--out", str(out),
            "--jsonl", str(jl),
        ]
        t0 = time.time()
        print(f"[run ] {fmt} (missing {sorted(missing)})", flush=True)
        with log.open("w") as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                  cwd=str(PHASE5))
        dt = time.time() - t0
        now = done_formats().get(fmt, set())
        status = "ok" if {"region1", "region2"} <= now else "partial"
        print(f"[{status:7s}] {fmt} in {dt:.0f}s "
              f"(exit {proc.returncode}, regions {sorted(now)})", flush=True)
        results.append({
            "format": fmt, "status": status, "exit_code": proc.returncode,
            "seconds": round(dt, 1), "log": log.name,
            "regions_present": sorted(now),
        })

    summary = {
        "provenance": (
            "SIMULATED. This driver writes no numbers of its own; every row is "
            "produced by agent_a_quant.py under raw_data/phase5/a_per_format/."
        ),
        "why_per_format": (
            "agent_a_quant._flush() opens the JSONL with mode 'w', so a shared "
            "path would erase the previous format. Peak RSS per format exceeds "
            "free memory when two formats run in one process."
        ),
        "formats_requested": FORMATS,
        "results": results,
        "rows_on_disk": sum(len(v) for v in done_formats().values()),
    }
    (RAW / "coord_a_sweep_status.json").write_text(json.dumps(summary, indent=1))
    print(f"\nrows on disk: {summary['rows_on_disk']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
