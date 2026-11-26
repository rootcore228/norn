#!/usr/bin/env python3
"""Collect every fixed-point result into one table.

Reads results/*.json produced by the three evaluation scripts and emits a
single JSON + CSV, so no number in the report is typed by hand.

Run: <py> code/collect_results.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"

rows = []
for p in sorted(RES.glob("*.json")):
    try:
        d = json.loads(p.read_text())
    except Exception:
        continue
    if "ratio" not in d:
        continue
    rows.append({
        "source": p.name,
        "format": d.get("format", "?"),
        "activation": d.get("activation_format", "fp32"),
        "scaling": d.get("scaling", "weight-only"),
        "windows": d.get("windows", "?"),
        "ppl_fp32": round(d.get("ppl_fp32", 0), 4),
        "ppl_q": round(d.get("ppl_integer", d.get("ppl_fixed", 0)), 4),
        "ratio": round(d["ratio"], 4),
        "verdict": d.get("verdict", "?"),
        "bits_per_weight": round(d.get("bits_per_weight", 0), 4),
    })

rows.sort(key=lambda r: (r["activation"], r["format"]))

print(f"{'format':12s} {'activ':10s} {'win':>4s} {'PPL fp32':>9s} {'PPL int':>9s} {'ratio':>7s} {'verdict':>9s} {'b/w':>6s}")
print("-" * 78)
for r in rows:
    print(f"{r['format']:12s} {r['activation']:10s} {str(r['windows']):>4s} "
          f"{r['ppl_fp32']:9.4f} {r['ppl_q']:9.4f} {r['ratio']:7.4f} "
          f"{r['verdict']:>9s} {r['bits_per_weight']:6.3f}")

(HERE / "results" / "SUMMARY.json").write_text(json.dumps(rows, indent=2) + "\n")
with (HERE / "results" / "SUMMARY.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"\nwrote SUMMARY.json and SUMMARY.csv ({len(rows)} rows)")
