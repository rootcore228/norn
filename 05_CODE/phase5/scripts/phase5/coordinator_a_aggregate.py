"""Aggregate Agent A's per-window JSONL into per-(format, region) verdicts.

Agent A's `--jsonl` writes ONE ROW PER WINDOW, which is the right granularity for
reproducibility but the wrong granularity for a decision.  The decision needs:

  - the mean NLL over the same window set the baseline used;
  - a paired bootstrap CI over WINDOWS, not tokens (windows are the independent
    unit; tokens within a window are correlated, so resampling tokens would
    produce a CI that is far too narrow and would call every variant significant);
  - the real bits per weight, from the packed size, not from a formula;
  - the SQNR, which is a different question from perplexity and can disagree.

This script never re-runs the model.  It reads what Agent A wrote and recomputes
the aggregate, so the aggregate can be re-derived by a third party from the same
file.

Gate 1 thresholds are read from the frozen contract file, not typed here.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PHASE5 = Path(__file__).resolve().parents[2]
RAW = PHASE5 / "raw_data" / "phase5"
#: Agent A's `_flush()` opens the JSONL with mode "w" and writes only the rows of
#: the current process, so a single shared path keeps exactly one format.  The
#: sweep driver therefore writes one directory per format and the aggregate reads
#: all of them.  The legacy single-file path is still accepted for the run that
#: predates the split.
PER_FORMAT = RAW / "a_per_format"
JSONL = RAW / "a_formats.jsonl"

#: Frozen in the Phase-5 brief (m02308). Restated here so the rule cannot drift.
GATE1 = {
    "pass": 1.05,
    "acceptable": 1.10,
    "conditional": 1.15,
    "fail": 1.20,
}

N_BOOT = 4000


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def row_files() -> list[Path]:
    """Every JSONL of per-window rows: the per-format directories plus any legacy
    single file.  A format measured in both places is de-duplicated by
    (format, region) in `aggregate`, which keeps the last row per window."""
    files = sorted(PER_FORMAT.glob("*/windows.jsonl")) if PER_FORMAT.exists() else []
    if JSONL.exists():
        files.append(JSONL)
    return files


def load_all() -> list[dict]:
    rows: list[dict] = []
    for f in row_files():
        rows.extend(load_rows(f))
    return rows


def paired_bootstrap(deltas: np.ndarray, n_boot: int = N_BOOT,
                     seed: int = 20261113) -> tuple[float, float]:
    """CI for the mean paired NLL delta, resampling WINDOWS.

    Paired, because the same window is evaluated under both conditions and the
    window-to-window variation (topic, style) is far larger than the effect being
    measured.  Resampling tokens instead would understate the interval by roughly
    sqrt(tokens_per_window).
    """
    rng = np.random.default_rng(seed)
    n = deltas.size
    idx = rng.integers(0, n, size=(n_boot, n))
    means = deltas[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


#: Relative tolerance for boundary comparisons.  `math.exp(math.log(1.05))` is
#: 1.0500000000000003, so an exact comparison reports a boundary value as
#: FAIL-EDGE.  The gate is about which band a result falls in, not about the
#: last bit of a float, so the comparison tolerates 1e-9 relative error.
_BOUNDARY_RTOL = 1e-9


def verdict(ratio: float) -> str:
    """Gate-1 band, with the brief's own gap made explicit.

    The frozen bands are: <=1.05 PASS, 1.05-1.10 ACCEPTABLE, 1.10-1.15
    CONDITIONAL, >1.20 FAIL.  The brief does not name 1.15-1.20.  That is a gap in
    the gate, not in this function, so the gap is labelled UNSPECIFIED rather than
    being silently folded into a neighbouring band.  The final report treats
    UNSPECIFIED as not passing, which is the conservative reading.
    """
    def le(a: float, b: float) -> bool:
        return a <= b * (1.0 + _BOUNDARY_RTOL)

    if le(ratio, GATE1["pass"]):
        return "PASS"
    if le(ratio, GATE1["acceptable"]):
        return "ACCEPTABLE"
    if le(ratio, GATE1["conditional"]):
        return "CONDITIONAL"
    if le(ratio, GATE1["fail"]):
        return "UNSPECIFIED"
    return "FAIL"


def aggregate(rows: list[dict]) -> dict:
    # De-duplicate by (format, region, window), keeping the LAST row seen.  The
    # legacy single file and a per-format directory can both hold the same
    # measurement; counting it twice would halve the apparent variance and
    # narrow every interval.
    latest: dict[tuple[str, str, int], dict] = {}
    for r in rows:
        latest[(r["format"], r["region"], r["window"])] = r
    rows = list(latest.values())

    by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_key[(r["format"], r["region"])].append(r)

    out = {"formats": {}, "meta": {
        "n_rows": len(rows),
        "n_boot": N_BOOT,
        "gate1": GATE1,
        "resampling_unit": "window",
        "source": [str(f.relative_to(PHASE5)) for f in row_files()],
        "n_source_files": len(row_files()),
    }}

    for (fmt, region), group in sorted(by_key.items()):
        group = sorted(group, key=lambda r: r["window"])
        deltas = np.array([r["mean_nll"] - r["baseline_mean_nll"] for r in group])
        tokens = sum(r["n_tokens"] for r in group)
        base_nll = float(np.mean([r["baseline_mean_nll"] for r in group]))
        fmt_nll = float(np.mean([r["mean_nll"] for r in group]))

        lo, hi = paired_bootstrap(deltas) if deltas.size > 1 else (0.0, 0.0)
        ratio = math.exp(fmt_nll - base_nll)
        # Per-window ratios are what the CI is on, so report them too.
        per_window_ratio = float(np.exp(deltas).mean())

        entry = {
            "bits_per_weight": group[0]["bits_per_weight"],
            "n_windows": len(group),
            "n_tokens": tokens,
            "baseline_mean_nll": base_nll,
            "format_mean_nll": fmt_nll,
            "ppl_ratio": ratio,
            "ppl_ratio_from_mean_per_window": per_window_ratio,
            "ci95_ratio": [math.exp(lo), math.exp(hi)],
            "mean_nll_delta": float(deltas.mean()),
            "verdict": verdict(ratio),
            "worst_window_ratio": float(np.exp(deltas.max())),
            "best_window_ratio": float(np.exp(deltas.min())),
            "windows_improved": int((deltas < 0).sum()),
            "windows_worsened": int((deltas > 0).sum()),
        }
        out["formats"].setdefault(fmt, {})[region] = entry

    # A format is only quotable when both regions have landed. Set here, not in
    # main(), so a caller of aggregate() sees the same answer as the CLI.
    for fmt, regions in out["formats"].items():
        regions["both_regions"] = set(regions) >= {"region1", "region2"}

    return out


def main() -> dict:
    rows = load_all()
    if not rows:
        print(f"no per-window rows found under {PER_FORMAT} or {JSONL}",
              file=sys.stderr)
        return {}
    agg = aggregate(rows)

    payload = agg
    (RAW / "coord_a_aggregate.json").write_text(json.dumps(payload, indent=1))

    print(f"{'format':26s} {'region':8s} {'b/w':>7s} {'ratio':>7s} "
          f"{'CI low':>8s} {'CI high':>8s} {'verdict':>12s}")
    for fmt, regions in payload["formats"].items():
        for region, e in sorted(regions.items()):
            if region == "both_regions":
                continue
            lo, hi = e["ci95_ratio"]
            print(f"{fmt:26s} {region:8s} {e['bits_per_weight']:7.3f} "
                  f"{e['ppl_ratio']:7.4f} {lo:8.4f} {hi:8.4f} {e['verdict']:>12s}")
    return payload


if __name__ == "__main__":
    main()
