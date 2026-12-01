"""Traceability checker: every quantitative claim in a report must be backed by data.

The rule this enforces is the one that separates a research project from a
brochure: if the final report says "SQNR was 42.1 dB", then some JSON under
`experiments/*/raw_data/` or `benchmarks/results/` must contain a value that
rounds to 42.1, and the report must cite the file.

It is deliberately conservative.  It does not try to understand prose; it extracts
every decimal number of three or more significant digits from the markdown, looks
for it in the numeric leaves of every results file, and reports the ones it cannot
find.  False positives are expected (years, section numbers, constants like 6.02
in a formula, quoted literature values), so the tool produces a *review list*, not
a pass/fail gate — except in `--strict` mode on a named section.

Usage
-----
    ./py reports/trace_check.py                       # audit reports/final_report.md
    ./py reports/trace_check.py --file docs/analog_cim.md
    ./py reports/trace_check.py --tol 0.02            # relative tolerance
    ./py reports/trace_check.py --ignore 2026,6.02    # known-constant allowlist

Exit code 1 if any untraceable number is found and --strict is passed.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Numbers that are definitions, citations, or constants rather than results.
DEFAULT_IGNORE = {
    # physical / mathematical constants quoted in formulas
    "6.02", "1.76", "4.0", "0.5", "2.0", "1.0", "0.0", "100.0", "1000.0",
    # years and section numbers are filtered structurally too
}

NUM_RE = re.compile(r"(?<![\w.])-?\d+\.\d+(?:[eE][-+]?\d+)?(?![\w.])")
# Also catch bare integers that look like results (>= 3 digits)
INT_RE = re.compile(r"(?<![\w.])-?\d{3,}(?![\w.])")


def numeric_leaves(obj, out: list[float], depth: int = 0) -> None:
    if depth > 8:
        return
    if isinstance(obj, dict):
        for v in obj.values():
            numeric_leaves(v, out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            numeric_leaves(v, out, depth + 1)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        if math.isfinite(obj):
            out.append(float(obj))


def load_all_values() -> tuple[list[float], list[Path]]:
    vals: list[float] = []
    files: list[Path] = []
    for pat in (
        "experiments/*/raw_data/**/*.json",
        "experiments/phase2/*/raw_data/*.json",
        "benchmarks/results/*.json",
    ):
        for p in ROOT.glob(pat):
            try:
                data = json.loads(p.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            files.append(p)
            numeric_leaves(data, vals)
    return vals, files


def extract_claims(text: str) -> list[tuple[int, str, float]]:
    """Return (line_no, raw_token, value) for candidate quantitative claims."""
    claims: list[tuple[int, str, float]] = []
    for i, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith((">", "```", "|--", "#!")):
            continue
        # strip inline code and fenced blocks crudely
        scan = re.sub(r"`[^`]*`", " ", line)
        for m in NUM_RE.finditer(scan):
            tok = m.group(0)
            try:
                v = float(tok)
            except ValueError:
                continue
            claims.append((i, tok, v))
        for m in INT_RE.finditer(scan):
            tok = m.group(0)
            try:
                v = float(tok)
            except ValueError:
                continue
            if 1900 <= v <= 2100:  # years
                continue
            claims.append((i, tok, v))
    return claims


def matches(value: float, pool: list[float], tol: float) -> bool:
    for p in pool:
        if p == value:
            return True
        denom = max(abs(value), abs(p), 1e-30)
        if abs(p - value) / denom <= tol:
            return True
        # Also accept a rounded display of a longer number, e.g. 42.1 from 42.13
        if value != 0 and abs(abs(p) - abs(value)) / max(abs(value), 1e-30) <= tol:
            return True
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default="reports/final_report.md")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--ignore", default="")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--max-report", type=int, default=60)
    args = ap.parse_args(argv)

    target = ROOT / args.file
    if not target.exists():
        print(f"missing: {args.file}")
        return 1

    pool, files = load_all_values()
    print(f"data pool: {len(files)} result files, {len(pool)} numeric values")
    if not pool:
        print("WARNING: no experiment JSON found — nothing can be traced yet")

    ignore = set(DEFAULT_IGNORE) | {s.strip() for s in args.ignore.split(",") if s.strip()}
    text = target.read_text()
    claims = extract_claims(text)

    untraceable = [
        (ln, tok, v) for (ln, tok, v) in claims if tok not in ignore and not matches(v, pool, args.tol)
    ]

    print(f"claims scanned: {len(claims)}")
    print(f"untraceable:    {len(untraceable)}")
    if untraceable:
        print("\n--- review list (line, token, nearest data value if any) ---")
        for ln, tok, v in untraceable[: args.max_report]:
            nearest = min(pool, key=lambda p: abs(p - v) / max(abs(v), 1e-30)) if pool else float("nan")
            line = text.splitlines()[ln - 1].strip()[:90]
            print(f"  L{ln:<5d} {tok:>14s}  nearest={nearest:<14.6g}  | {line}")
        if len(untraceable) > args.max_report:
            print(f"  ... and {len(untraceable) - args.max_report} more")
        print(
            "\nNote: formula constants, cited literature values and section numbers\n"
            "will appear here. Add them to --ignore, or cite them explicitly in text."
        )
    else:
        print("all quantitative claims trace to a results file")

    return 1 if (untraceable and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
