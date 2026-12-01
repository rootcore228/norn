"""Run every experiment in the repository, in dependency order, reproducibly.

This is the coordinator's script: it does not compute anything, it drives the
scripts each agent wrote and records what happened.  It exists so that the claim
"all results in the report are reproducible" can be checked with one command
instead of by reading prose.

    ./py experiments/run_all.py            # run everything
    ./py experiments/run_all.py --list     # show the plan
    ./py experiments/run_all.py --only a3  # only agent a3's scripts
    ./py experiments/run_all.py --dry-run

Output
------
experiments/logs/<timestamp>/<agent>/<script>.log      full stdout+stderr
experiments/logs/<timestamp>/manifest.json             what ran, exit codes, durations,
                                                       environment fingerprint, git state

Every script is expected to be idempotent: it overwrites its own
`experiments/<agent>/raw_data/*.json` deterministically given its seeds.  If a
script is slow, it is not skipped — it is recorded as TIMEOUT or FAILED, because a
silently skipped experiment is how a project ends up with numbers nobody can
reproduce.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "py"


@dataclass
class Step:
    agent: str
    script: str
    #: Seconds.  0 means "no limit" (only for interactive debugging).
    timeout: int = 900
    #: If true, a nonzero exit does not stop the run but is still recorded.
    optional: bool = False
    note: str = ""


# Order matters: cheap correctness first, then physics, then the expensive
# end-to-end runs, so a broken foundation is discovered before an hour is spent.
PLAN: list[Step] = [
    Step("unit", "tests/unit", timeout=900, note="fast contract + module tests (pytest)"),
    Step("a3", "experiments/a3/run_accuracy_budget.py", timeout=900, note="analog accuracy/error budget"),
    Step("a3", "experiments/a3/run_residual_survey.py", timeout=300, note="solver residual distribution"),
    Step("a2", "experiments/a2/run_digital_sweep.py", timeout=900, note="digital accuracy/energy sweep"),
    Step("a2", "experiments/a2/run_quant_study.py", timeout=600, note="quantisation study"),
    Step("a1", "experiments/a1/run_roofline.py", timeout=600, note="system cost model"),
    Step("a1", "experiments/a1/adc_readout_analysis.py", timeout=300, note="ADC readout architectures"),
    Step("a4", "experiments/a4/run_memory_footprint.py", timeout=300, note="weight/adapter footprint"),
    Step("a4", "experiments/a4/run_kv_cache.py", timeout=300, note="KV cache scaling"),
    Step("a4", "experiments/a4/run_generate.py", timeout=900, note="end-to-end generation"),
    Step("a4", "experiments/a4/run_lora.py", timeout=1200, note="NAUU adapter experiment"),
    Step("a4", "experiments/a4/run_multichip.py", timeout=600, note="chip-count scaling"),
    Step("a4", "experiments/a4/run_system.py", timeout=600, note="whole-system assembly"),
    Step("a5", "experiments/a5/run_audit.py", timeout=900, note="independent audit summary"),
]


def fingerprint() -> dict:
    """Environment fingerprint stamped into every manifest.

    Without this, a result JSON is unfalsifiable: you cannot tell whether a
    difference came from the code or the machine.
    """
    fp: dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "pid": os.getpid(),
    }
    for mod in ("numpy", "scipy"):
        try:
            m = __import__(mod)
            fp[f"{mod}_version"] = getattr(m, "__version__", "?")
        except Exception as exc:  # pragma: no cover - environment problem
            fp[f"{mod}_version"] = f"unavailable: {exc}"
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        for line in cpuinfo.splitlines():
            if line.startswith("model name"):
                fp["cpu_model"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        meminfo = Path("/proc/meminfo").read_text().splitlines()
        for line in meminfo:
            if line.startswith("MemTotal"):
                fp["mem_total_kib"] = int(line.split()[1])
                break
    except OSError:
        pass
    fp["git_head"] = _git("rev-parse HEAD")
    fp["git_dirty"] = bool(_git("status --porcelain"))
    return fp


def _git(args: str) -> str:
    try:
        out = subprocess.run(
            f"git {args}", cwd=ROOT, shell=True, capture_output=True, text=True, timeout=30
        )
        return out.stdout.strip() or "none"
    except Exception:
        return "unavailable"


def run_step(step: Step, logdir: Path) -> dict:
    agent_dir = logdir / step.agent
    agent_dir.mkdir(parents=True, exist_ok=True)

    if step.script.startswith("tests/"):
        cmd = [str(PY), "-m", "pytest", step.script, "-q"]
        name = "pytest"
    else:
        script = ROOT / step.script
        if not script.exists():
            return {
                "agent": step.agent,
                "script": step.script,
                "status": "MISSING",
                "note": "script not present at run time",
                "seconds": 0.0,
            }
        cmd = [str(PY), str(script)]
        name = script.stem

    logfile = agent_dir / f"{name}.log"
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True, timeout=step.timeout or None
        )
        status = "OK" if proc.returncode == 0 else "FAILED"
        logfile.write_text(
            f"$ {' '.join(cmd)}\n\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}\n"
        )
        tail = (proc.stdout or proc.stderr or "").strip().splitlines()[-3:]
        return {
            "agent": step.agent,
            "script": step.script,
            "status": status,
            "returncode": proc.returncode,
            "seconds": round(time.perf_counter() - t0, 2),
            "log": str(logfile.relative_to(ROOT)),
            "tail": tail,
        }
    except subprocess.TimeoutExpired:
        logfile.write_text(f"$ {' '.join(cmd)}\n\nTIMEOUT after {step.timeout}s\n")
        return {
            "agent": step.agent,
            "script": step.script,
            "status": "TIMEOUT",
            "seconds": float(step.timeout),
            "log": str(logfile.relative_to(ROOT)),
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print the plan and exit")
    ap.add_argument("--only", action="append", default=None, help="restrict to agents (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-going", action="store_true", help="continue after a non-optional failure")
    args = ap.parse_args(argv)

    plan = [s for s in PLAN if not args.only or s.agent in args.only]

    if args.list:
        for s in plan:
            flag = "optional" if s.optional else "required"
            print(f"{s.agent:6s} {s.script:52s} {s.timeout:5d}s  {flag:8s} {s.note}")
        return 0

    stamp = time.strftime("%Y%m%dT%H%M%S")
    logdir = ROOT / "experiments" / "logs" / stamp
    logdir.mkdir(parents=True, exist_ok=True)
    manifest = {"fingerprint": fingerprint(), "steps": [], "stamp": stamp}

    print(f"run_all: {len(plan)} steps -> {logdir.relative_to(ROOT)}")
    for s in plan:
        if args.dry_run:
            print(f"  would run {s.script}")
            continue
        print(f"  [{s.agent}] {s.script} ... ", end="", flush=True)
        res = run_step(s, logdir)
        manifest["steps"].append(res)
        print(f"{res['status']} ({res.get('seconds', 0)}s)")
        if res["status"] in {"FAILED", "TIMEOUT"} and not (s.optional or args.keep_going):
            print("  stopping: required step failed (use --keep-going to continue)")
            break

    (logdir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    counts: dict[str, int] = {}
    for r in manifest["steps"]:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("summary:", counts)
    print("manifest:", (logdir / "manifest.json").relative_to(ROOT))
    return 0 if counts.get("FAILED", 0) == 0 and counts.get("TIMEOUT", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
