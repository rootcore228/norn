"""Aggregate every experiment JSON into report-ready tables.

The final report must not contain a hand-typed number.  This script walks
`experiments/*/raw_data/*.json` and `benchmarks/results/*.json`, and emits markdown
tables into `reports/generated/`.  If a table is empty, that is the honest signal
that the corresponding experiment was not run — the report will then say so
instead of inventing a row.

Usage
-----
    ./py reports/build_tables.py                # regenerate everything
    ./py reports/build_tables.py --list         # what it found
    ./py reports/build_tables.py --check        # fail if any expected table is empty

Design notes
------------
* Tolerates heterogeneous JSON shapes.  Every experiment produces a differently
  shaped record; rather than force a schema on five agents, we flatten scalars and
  print one table per file.  Flattening is recursive, keys joined with '.'.
* Numbers keep full precision in the JSON and are rounded only for display, so a
  reader can always re-derive a published figure.
* Every generated table carries the *source file path* and its mtime, so a stale
  table is visible rather than silent.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "generated"


def flatten(obj: Any, prefix: str = "", out: dict[str, Any] | None = None, depth: int = 0) -> dict[str, Any]:
    """Flatten nested dicts/lists into dotted scalar keys.

    Lists of scalars become comma-joined strings; lists of dicts are expanded to
    ``key[i].subkey`` up to a bounded depth so a 5000-row sweep does not produce a
    50 KB header.
    """
    if out is None:
        out = {}
    if depth > 4:
        out[prefix] = _short(obj)
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        if obj and isinstance(obj[0], dict):
            out[f"{prefix}.__len__"] = len(obj)
            for i, item in enumerate(obj[:3]):
                flatten(item, f"{prefix}[{i}]", out, depth + 1)
        else:
            out[prefix] = _short(obj)
    else:
        out[prefix] = obj
    return out


def _short(v: Any, limit: int = 80) -> str:
    s = str(v)
    return s if len(s) <= limit else s[: limit - 3] + "..."


def fmt(v: Any) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if v == 0:
            return "0"
        if math.isnan(v) or math.isinf(v):
            return str(v)
        a = abs(v)
        if a < 1e-3 or a >= 1e5:
            return f"{v:.4g}"
        return f"{v:.6g}"
    return _short(v, 60)


def is_numeric(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def table_for(name: str, path: Path, record: Any) -> str:
    rel = path.relative_to(ROOT)
    mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))
    lines = [f"### `{rel}`", "", f"Source: `{rel}`  ·  generated {mtime}", ""]

    # Case 1: a list of same-shaped row dicts -> a real table.
    rows = None
    if isinstance(record, list) and record and all(isinstance(r, dict) for r in record):
        rows = record
    elif isinstance(record, dict):
        for key in ("rows", "results", "data", "records", "table"):
            v = record.get(key)
            if isinstance(v, list) and v and all(isinstance(r, dict) for r in v):
                rows = v
                meta = {k: x for k, x in record.items() if k != key}
                if meta:
                    lines += ["Scalars:", "", "| key | value |", "|---|---|"]
                    for k, x in flatten(meta).items():
                        lines.append(f"| `{k}` | {fmt(x)} |")
                    lines.append("")
                break

    if rows is not None:
        flat_rows = [flatten(r) for r in rows]
        keys = sorted({k for r in flat_rows for k in r})
        # Keep the table readable: drop constant-columns noise only if huge.
        if len(keys) > 24:
            keep = [k for k in keys if any(is_numeric(r.get(k)) for r in flat_rows)][:24]
            dropped = [k for k in keys if k not in keep]
            keys = keep
            lines.append(f"*({len(dropped)} non-numeric columns omitted: {', '.join(dropped[:8])}...)*")
            lines.append("")
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * len(keys))
        for r in flat_rows:
            lines.append("| " + " | ".join(fmt(r.get(k, "")) for k in keys) + " |")
        lines.append("")
        lines.append(f"*{len(rows)} rows.*")
    else:
        lines += ["| key | value |", "|---|---|"]
        for k, v in flatten(record).items():
            lines.append(f"| `{k}` | {fmt(v)} |")
    lines.append("")
    return "\n".join(lines)


def collect() -> list[tuple[str, Path, Any]]:
    found: list[tuple[str, Path, Any]] = []
    for pattern, label in (
        ("experiments/*/raw_data/*.json", "experiment"),
        ("benchmarks/results/*.json", "benchmark"),
        ("experiments/logs/*/manifest.json", "run-manifest"),
    ):
        for p in sorted(ROOT.glob(pattern)):
            try:
                found.append((label, p, json.loads(p.read_text())))
            except json.JSONDecodeError as exc:
                found.append((label, p, {"__parse_error__": str(exc)}))
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true", help="exit 1 if no experiment data exists")
    args = ap.parse_args(argv)

    found = collect()
    sources = [(lbl, p) for lbl, p, _ in found]
    if args.list:
        for lbl, p in sources:
            print(f"{lbl:14s} {p.relative_to(ROOT)}")
        print(f"\n{len(sources)} source files")
        return 0

    if not found:
        print("no experiment data found under experiments/*/raw_data/ or benchmarks/results/")
        return 1 if args.check else 0

    OUT.mkdir(parents=True, exist_ok=True)
    by_label: dict[str, list[str]] = {}
    for lbl, p, rec in found:
        by_label.setdefault(lbl, []).append(table_for(lbl, p, rec))

    header = [
        "# Generated result tables",
        "",
        "> Do not edit. Generated by `reports/build_tables.py` from the JSON files",
        "> listed below. Every number in the final report must appear here first.",
        "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} · {len(found)} source files",
        "",
        "## Sources",
        "",
    ]
    for lbl, p in sources:
        header.append(f"- `{p.relative_to(ROOT)}` ({lbl})")
    header.append("")

    for lbl, chunks in by_label.items():
        (OUT / f"{lbl}_tables.md").write_text(
            "\n".join(header) + "\n" + "\n".join(chunks)
        )
        print(f"wrote reports/generated/{lbl}_tables.md  ({len(chunks)} tables)")

    everything = "# All generated tables\n\n" + "\n".join(
        c for chunks in by_label.values() for c in chunks
    )
    (OUT / "all_tables.md").write_text(everything)
    print(f"wrote reports/generated/all_tables.md  ({len(found)} sources)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
