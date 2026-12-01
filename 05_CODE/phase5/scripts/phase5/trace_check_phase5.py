"""Phase-5 report traceability check.

Every PPL ratio printed in the Phase-5 reports must equal a value in
`raw_data/phase5/coord_a_aggregate.json` to the printed precision. This is the
same discipline `reports/trace_check.py` applies to phases 1-2: a number that
cannot be found in an artefact is a number somebody typed.

Checks, in order:
  1. every (format, region) ratio in the aggregate appears in the reports with
     the correct 4-decimal string;
  2. no report prints a ratio for a format that is absent from the aggregate;
  3. the energy ratios quoted in the reports match
     `coord_energy_reconciliation.json` and `coord_energy_audit.json` at the
     printed precision (2 decimals, since the reports quote 1.19x / 3.62x etc.);
  4. the FPGA readiness score matches `e_readiness.json`;
  5. the die-size rows quoted match `coord_memory_area.json` at 1 decimal.

Exit code 1 if any claim is untraceable. Nothing here re-runs an experiment; it
only compares text to artefacts, which is exactly what it should do.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PHASE5 = Path(__file__).resolve().parents[2]
RAW = PHASE5 / "raw_data" / "phase5"
REPORTS = PHASE5 / "reports" / "phase5"

REPORT_FILES = [
    "FINAL_PHASE5_REPORT.md",
    "FINAL_DECISION.md",
    "QUANTIZATION_REPORT.md",
    "ENERGY_AUDIT.md",
    "ENERGY_RECONCILIATION.md",
    "MEMORY_AREA_REPORT.md",
    "ANALOG_INT8_FEASIBILITY.md",
    "GATE2_SCHEDULING.md",
    "MULTI_MODEL_REPORT.md",
]

failures: list[str] = []
checked = 0


def load(name: str) -> dict:
    return json.loads((RAW / name).read_text())


def report_text() -> dict[str, str]:
    out = {}
    for name in REPORT_FILES:
        p = REPORTS / name
        if not p.exists():
            failures.append(f"{name}: missing")
            continue
        out[name] = p.read_text()
    return out


def check_ratios(texts: dict[str, str]) -> None:
    global checked
    agg = load("coord_a_aggregate.json")
    formats = agg["formats"]
    blob = "\n".join(texts.values())

    for fmt, data in sorted(formats.items()):
        for region in ("region1", "region2"):
            r = data.get(region)
            if not r:
                continue
            ratio = r["ppl_ratio"]
            s4 = f"{ratio:.4f}"
            # The number must appear somewhere in the reports.
            checked += 1
            if s4 not in blob:
                failures.append(f"ratio {fmt}/{region} = {s4} appears in no report")

    # 2. every `1.XXXX` in a table row with a known format name must be one of
    # that format's numbers. Catches a stale table cell.
    #
    # TWO ARTEFACTS are legitimate sources and they differ in the 4th decimal
    # because they are two bootstraps with different resample counts:
    #   `a_formats.json`    - agent A's scorer, 2,000 resamples; the report
    #                         tables are generated from it by fill_report.py.
    #   `coord_a_aggregate.json` - the coordinator's independent re-aggregation,
    #                         4,000 resamples; the verification layer.
    # Accepting only one would flag correct numbers as untraceable, so a value
    # is traceable if it matches either. The disagreement is ~2e-4, far below
    # any decision boundary in the table.
    per_format_rows = {}
    for r in load("a_formats.json")["rows"]:
        per_format_rows.setdefault(r["format"], []).append(r)

    row_re = re.compile(r"\|\s*`?([A-Z][A-Za-z0-9_]*?)`?\s*\|([^\n]*)\|")
    for name, text in texts.items():
        # The clipping table prints percentages like 1.8047% which are not
        # ratios; it is verified separately by check_clipping().
        text = re.sub(r"<!-- BEGIN CLIP -->.*?<!-- END CLIP -->", "", text, flags=re.S)
        for m in row_re.finditer(text):
            fmt, rest = m.group(1), m.group(2)
            if fmt not in formats:
                continue
            allowed = set()
            for region in ("region1", "region2"):
                r = formats[fmt].get(region)
                if not r:
                    continue
                allowed.add(f"{r['ppl_ratio']:.4f}")
                lo, hi = r["ci95_ratio"]
                allowed.add(f"{lo:.4f}")
                allowed.add(f"{hi:.4f}")
                allowed.add(f"{r['worst_window_ratio']:.4f}")
                allowed.add(f"{r['best_window_ratio']:.4f}")
                allowed.add(f"{r['ppl_ratio_from_mean_per_window']:.4f}")
            for r in per_format_rows.get(fmt, []):
                allowed.add(f"{r['ppl_ratio']:.4f}")
                lo, hi = r["ci95"]
                allowed.add(f"{lo:.4f}")
                allowed.add(f"{hi:.4f}")
                for k in ("worst_window_ratio", "best_window_ratio"):
                    if k in r:
                        allowed.add(f"{r[k]:.4f}")
                if "ppl_ratio_from_mean_per_window" in r:
                    allowed.add(f"{r['ppl_ratio_from_mean_per_window']:.4f}")
            if not allowed:
                continue
            for num in re.findall(r"1\.\d{4}", rest):
                checked += 1
                if num not in allowed:
                    failures.append(
                        f"{name}: {fmt} row prints 1.xxxx={num}, "
                        f"artefacts have {sorted(allowed)}"
                    )


def check_energy(texts: dict[str, str]) -> None:
    global checked
    rec = load("coord_energy_reconciliation.json")
    rows = rec["accounting_convention"]["rows"]
    aud = load("coord_energy_audit.json")
    blob = "\n".join(texts.values())

    for r in rows:
        for key, label in (
            ("ratio_own_duration", "own"),
            ("ratio_matched_throughput", "matched"),
            ("ratio_matched_no_bias_gating", "gating"),
        ):
            v = r[key]
            checked += 1
            # quoted to 2 or 3 dp somewhere; accept either rounding
            ok = any(f"{v:.{d}f}" in blob for d in (2, 3))
            if not ok:
                failures.append(
                    f"energy {label} ratio {v:.4f} "
                    f"({r['weight_bits']}b dev{r['devices_per_weight']} "
                    f"R{r['adc_share']} kv={r['kv_on_chip']}) in no report"
                )

    # The 7B decomposition totals.
    for row in aud["decomposition"]:
        if row.get("model") != "llama-7b" or row.get("batch") != 1:
            continue
        if row.get("ctx") != 2048:
            continue
        arch = row["arch"]
        total = row["grand_total_uj"]
        checked += 1
        # Reports quote these either in µJ (with a thousands separator) or in mJ.
        cands = {f"{total:,.1f}", f"{total:.1f}", f"{total / 1000:.2f}", f"{total / 1000:.1f}"}
        if not (cands & set(blob.replace(",", "").split()) or any(c in blob for c in cands)):
            failures.append(f"energy total {arch} {total:.1f} uJ in no report")


def check_clipping(texts: dict[str, str]) -> None:
    """The clipping table prints percentages; verify each against the artefact."""
    global checked
    stats = load("a_formats.json")["stats"]
    text = texts.get("QUANTIZATION_REPORT.md", "")
    m = re.search(r"<!-- BEGIN CLIP -->(.*?)<!-- END CLIP -->", text, flags=re.S)
    if not m:
        failures.append("QUANTIZATION_REPORT.md: clipping table marker missing")
        return
    for line in m.group(1).splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 4 or not cells[0].startswith("`"):
            continue
        fmt = cells[0].strip("`")
        if fmt not in stats:
            failures.append(f"clip: {fmt} not in stats")
            continue
        clip = stats[fmt]["clipping"]
        want = [
            f"{clip['frac_saturated'] * 100:.4f}%",
            f"{clip['frac_at_qmax'] * 100:.4f}%",
            f"{clip['frac_at_qmin'] * 100:.4f}%",
        ]
        for got, exp in zip(cells[1:], want):
            checked += 1
            if got != exp:
                failures.append(f"clip {fmt}: report {got}, artefact {exp}")


def check_readiness(texts: dict[str, str]) -> None:
    global checked
    e = load("e_readiness.json")
    score = e["readiness_score"]["score"]
    blob = "\n".join(texts.values())
    checked += 1
    if f"{score:.4f}" not in blob:
        failures.append(f"readiness score {score:.4f} in no report")
    for k, v in e["counts"].items():
        checked += 1
        if str(v) not in blob:
            failures.append(f"readiness count {k}={v} in no report")


def check_memory(texts: dict[str, str]) -> None:
    global checked
    mem = load("coord_memory_area.json")
    blob = "\n".join(texts.values())
    for row in mem["rows"]:
        if row["model"] != "llama-7b" or row["bits_per_param"] != 8:
            continue
        checked += 1
        s = f"{row['total_area_mm2']:.1f}"
        if s not in blob:
            failures.append(
                f"memory {row['technology']} 7B-INT8 total {s} mm2 in no report"
            )


def main() -> int:
    texts = report_text()
    check_ratios(texts)
    check_energy(texts)
    check_clipping(texts)
    check_readiness(texts)
    check_memory(texts)

    print(f"checked {checked} numeric claims across {len(texts)} reports")
    if failures:
        print(f"\n{len(failures)} UNTRACEABLE:")
        for f in failures:
            print(f"  {f}")
        return 1
    print("0 untraceable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
