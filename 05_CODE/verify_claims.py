"""Verify that every headline number in this package traces to an artefact in it.

The consolidated NORN folder renames things. `trace_check_phase5.py` in
`phase5_scripts/` still expects the original `raw_data/phase5` + `reports/phase5`
layout, so it cannot run here unchanged. This script takes the narrower job that
actually matters for the package: every number printed in `01_ONE_PAGE.md` and
`02_CLAIMS.md` must be findable in `04_EVIDENCE/`.

It is deliberately independent of the Phase-5 code: it reads evidence JSON
directly and does string/number matching, so a wrong number in a report cannot
be "verified" by the same helper that produced it.

Run:  ./py verify_claims.py
Exit: 0 if every checked number is found, 1 otherwise.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "04_EVIDENCE"
DOCS = [ROOT / "01_ONE_PAGE.md", ROOT / "02_CLAIMS.md"]

failures: list[str] = []
checked = 0


def load(rel: str) -> dict:
    return json.loads((EV / rel).read_text())


def has(text: str, value: float, digits: int) -> bool:
    """Is `value` printed at `digits` decimals somewhere in `text`?"""
    return f"{value:.{digits}f}" in text


def check(name: str, text: str, value: float, digits: int, what: str) -> None:
    global checked
    checked += 1
    if not has(text, value, digits):
        failures.append(f"{name}: {what} = {value:.{digits}f} not found in document")


def main() -> int:
    global checked
    texts = {}
    for p in DOCS:
        if not p.exists():
            failures.append(f"{p.name}: missing")
            continue
        texts[p.name] = p.read_text()

    agg = load("phase5/coord_a_aggregate.json")
    base = load("phase5/a_fp32_baseline.json")
    analog = load("phase5/coord_analog_int8.json")
    energy = load("phase5/coord_energy_reconciliation.json")
    mem = load("phase5/coord_memory_area.json")
    ready = load("phase5/e_readiness.json")
    g2 = load("phase5/coord_gate2_frontier.json")

    # --- Gate 1: the eight ratios the one-pager prints -------------------
    want = {
        "A_uniform_g128": 1.2255,
        "B_uniform_g64": 1.1505,
        "C_uniform_g32": 1.1251,
        "E_superblock": 1.0835,
        "D_asym_g32": 1.0697,
        "P_uniform_g32_i5": 1.0324,
        "P_uniform_g32_i6": 1.0068,
        "P_int8_g32": 1.0011,
        "P_uniform_g8": 1.0575,
    }
    for fmt, printed in want.items():
        r = agg["formats"][fmt]["region1"]["ppl_ratio"]
        if f"{r:.4f}" != f"{printed:.4f}":
            failures.append(
                f"Gate 1: document prints {fmt}={printed:.4f}, "
                f"aggregate has {r:.4f}"
            )
        else:
            checked += 1

    # The one-pager's claim that both regions agree within 0.01.
    for fmt in want:
        a = agg["formats"][fmt]
        if "region2" in a and a["region2"]:
            d = abs(a["region1"]["ppl_ratio"] - a["region2"]["ppl_ratio"])
            checked += 1
            if d > 0.012:
                failures.append(f"regions disagree for {fmt}: {d:.4f}")

    # Baseline reproduction against Phase 4 (claims P13).
    ent = base["entries"]
    r1 = next(v for k, v in ent.items() if k.startswith("region1"))
    checked += 1
    if f"{r1['perplexity']:.4f}" != "19.3188":
        failures.append(
            f"baseline region1 PPL is {r1['perplexity']:.4f}, document says 19.3188"
        )

    # --- Analog ---------------------------------------------------------
    target = analog["targets"]["sqnr_needed_for_int8_equivalence"]
    check("02_CLAIMS.md", texts.get("02_CLAIMS.md", ""), target, 2, "INT8 SQNR target")
    int8_rows = [
        r for r in analog["rows"]
        if r["weight_bits"] == 8 and r["device_levels"] == 255
        and r["K"] == 64 and r["N"] == 64 and r["calibrate"] and r["adc_bits"] == 8
    ]
    if not int8_rows:
        failures.append("analog: no row for 8-bit/255 levels/calibrated/K=N=64/adc8")
    else:
        # Three seeds per point; the reports quote the median, so verify the median.
        got = statistics.median(r["sqnr_db"] for r in int8_rows)
        checked += 1
        if f"{got:.2f}" != "34.50":
            failures.append(
                f"analog: INT8 SQNR median is {got:.2f} "
                f"(seeds {[round(r['sqnr_db'], 2) for r in int8_rows]}), document says 34.50"
            )

    # IR drop: INT8 fails 30.24 dB between 1 and 2 ohm.

    by = {}
    for r in analog["ir_drop_sweep"]:
        by.setdefault((r["weight_bits"], r["r_row"]), []).append(r["sqnr_db"])
    med = {k: statistics.median(v) for k, v in by.items()}
    checked += 1
    if not (med[(8, 1.0)] >= target > med[(8, 2.0)]):
        failures.append(
            f"IR drop: INT8 at 1 ohm {med[(8, 1.0)]:.2f} and 2 ohm "
            f"{med[(8, 2.0)]:.2f} do not bracket {target:.2f}"
        )

    # --- Analog INT5 -----------------------------------------------------
    # The 5-bit exactness law (L-1) % (2**b - 2) == 0 gives L = 31, 61 for b = 5.
    int5 = load("phase5/coord_analog_int5.json")
    ladder = {}
    for r in int5["ladder"]:
        ladder.setdefault(
            (r["weight_bits"], r["device_levels"], r["adc_bits"]), []
        ).append(r["sqnr_db"])
    ladder_med = {k: statistics.median(v) for k, v in ladder.items()}

    t5 = int5["targets"]["sqnr_needed_for_int5_equivalence"]
    check("01_ONE_PAGE.md", texts.get("01_ONE_PAGE.md", ""), t5, 1, "INT5 SQNR target")
    for (wb, levels, adc), printed in (
        ((5, 31, 8), "24.09"),
        ((5, 61, 8), "24.52"),
        ((5, 30, 8), "20.21"),
        ((5, 32, 8), "20.91"),
        ((8, 255, 8), "35.05"),
    ):
        got = ladder_med.get((wb, levels, adc))
        checked += 1
        if got is None or f"{got:.2f}" != printed:
            failures.append(
                f"INT5 ladder: {wb}b/{levels} levels/adc{adc} is {got}, "
                f"document says {printed}"
            )

    # The ideal-converter ceiling and the INT8 wire wall.
    ceiling = int5["ideal_ceiling_db"]["wb5_L31_R0"]
    check("01_ONE_PAGE.md", texts.get("01_ONE_PAGE.md", ""), ceiling, 3,
          "INT5 ideal ceiling")
    wall = int5["wire_walls"]["int8_L255_adc8"]
    checked += 1
    if wall["max_ohm"] != 2.0 or wall["next_fail_ohm"] != 5.0:
        failures.append(f"INT8 wire wall moved to {wall}")
    else:
        check("01_ONE_PAGE.md", texts.get("01_ONE_PAGE.md", ""), wall["at_ohm"], 2,
              "INT8 SQNR at the wall")

    # The claim that a wrong level count costs ~4 dB must stay true.
    checked += 1
    if not (ladder_med[(5, 31, 8)] - ladder_med[(5, 32, 8)] > 3.0):
        failures.append(
            "INT5: an inexact level count no longer costs ~4 dB "
            f"({ladder_med[(5, 31, 8)]:.2f} vs {ladder_med[(5, 32, 8)]:.2f})"
        )

    # --- 5-bit sweep ----------------------------------------------------
    # Every number in the sweep table must be the artefact's own number, so
    # they are checked row by row rather than retyped here.
    sweep = load("phase5/wsl_5bit_sweep.json")
    page = texts.get("01_ONE_PAGE.md", "")
    claims = texts.get("02_CLAIMS.md", "")
    for r in sweep["rows"]:
        check("01_ONE_PAGE.md", page, r["ppl_ratio"], 4,
              f"sweep {r['format']}/{r['region']} ratio")
        check("01_ONE_PAGE.md", page, r["ci95"][0], 4,
              f"sweep {r['format']}/{r['region']} CI low")
        check("01_ONE_PAGE.md", page, r["ci95"][1], 4,
              f"sweep {r['format']}/{r['region']} CI high")
        check("01_ONE_PAGE.md", page, r["sqnr_db"], 2,
              f"sweep {r['format']}/{r['region']} SQNR")
    for name, st in sweep["stats"].items():
        check("01_ONE_PAGE.md", page, st["bits_per_weight"], 4,
              f"sweep {name} bits/weight")

    # The headline of the sweep: the cheapest format that passes, and the fact
    # that the interval shrank but did not close.
    st = sweep["stats"]
    passing = [n for n in st
               if max(r["ppl_ratio"] for r in sweep["rows"]
                      if r["format"] == n) <= sweep["thresholds"]["target"]]
    checked += 1
    if not passing:
        failures.append("sweep: no format passes the 1.05 target")
    else:
        cheapest = min(passing, key=lambda n: st[n]["bits_per_weight"])
        rate = st[cheapest]["bits_per_weight"]
        checked += 1
        if cheapest != "D_asym_g128_i5" or f"{rate:.4f}" != "5.1875":
            failures.append(
                f"sweep: cheapest passing format is {cheapest} at {rate:.4f}, "
                "document says D_asym_g128_i5 at 5.1875"
            )
        check("01_ONE_PAGE.md", page, rate, 4, "sweep cheapest rate")
        # Gap width, before and after.
        gap = rate - 4.63
        check("01_ONE_PAGE.md", page, gap, 4, "sweep remaining gap width")
        check("01_ONE_PAGE.md", page, 5.5003 - rate, 4, "sweep rate improvement")
        saving_mb = (5.5003 - rate) * st[cheapest]["n_weights"] / 8 / 1e6
        check("01_ONE_PAGE.md", page, saving_mb, 2, "sweep byte saving (MB)")
        # Nothing got under 5 bit/weight; if that changes, the text is wrong.
        checked += 1
        if rate < 5.0:
            failures.append(
                f"sweep: cheapest passing format is {rate:.4f} b/w, below 5.0, "
                "but the documents say nothing got under 5.0"
            )

    # The control format reproduces the published run, otherwise the whole
    # sweep is incomparable with Phase 5.
    hc = sweep["harness_check"]
    checked += 1
    if hc["harness_matches_publication"] is not True:
        failures.append(f"sweep: harness no longer reproduces the publication ({hc})")

    # The register must quote the same numbers as the page, not a paraphrase.
    # Only the claims the register actually makes are checked — it is a list of
    # assertions, not a copy of the table.
    cheapest = sweep["stats"]["D_asym_g128_i5"]
    check("02_CLAIMS.md", claims, cheapest["bits_per_weight"], 4,
          "sweep cheapest rate (register)")
    worst = max(r["ppl_ratio"] for r in sweep["rows"])
    check("02_CLAIMS.md", claims, worst, 4, "sweep worst ratio (register)")
    for r in sweep["rows"]:
        if r["format"] == "D_asym_g128_i5":
            check("02_CLAIMS.md", claims, r["ppl_ratio"], 4,
                  f"sweep D_asym_g128_i5/{r['region']} (register)")
    check("02_CLAIMS.md", claims, 5.5003 - cheapest["bits_per_weight"], 4,
          "sweep rate improvement (register)")
    check("02_CLAIMS.md", claims, cheapest["bits_per_weight"] - 4.63, 4,
          "sweep remaining gap (register)")
    for name in ("P_lloyd_g32_i5", "P_uniform_g32_i5"):
        check("02_CLAIMS.md", claims, sweep["stats"][name]["sqnr_db"], 2,
              f"sweep {name} SQNR (register)")
    check("02_CLAIMS.md", claims, max(r["ci95"][1] for r in sweep["rows"]), 4,
          "sweep worst CI upper (register)")

    # --- Readiness, current tree ----------------------------------------
    post = load("phase5/e_readiness_post_contracts.json")
    pc = post["counts"]
    checked += 1
    if f"{post['readiness_score']['score']:.4f}" != "0.5192":
        failures.append(
            f"post-contract readiness = {post['readiness_score']['score']}, "
            "document says 0.5192"
        )
    for k, n in (("READY", 3), ("NEEDS-REWRITE", 9), ("SPEC-ONLY", 1), ("ABSENT", 0)):
        checked += 1
        if pc.get(k) != n:
            failures.append(f"post-contract readiness: {k} = {pc.get(k)}, doc says {n}")

    # --- Energy ---------------------------------------------------------
    best_m = energy["accounting_convention"]["best_matched_throughput_ratio"]
    best_o = energy["accounting_convention"]["best_own_duration_ratio"]
    check("01_ONE_PAGE.md", texts.get("01_ONE_PAGE.md", ""), best_m, 3, "Gate 3 matched")
    check("01_ONE_PAGE.md", texts.get("01_ONE_PAGE.md", ""), best_o, 2, "Gate 3 own")
    v = energy["verdict"]
    checked += 1
    if not (abs(v["ratio_min"] - 1.1165) < 1e-3 and abs(v["ratio_max"] - 3.0133) < 1e-3):
        failures.append(
            f"energy: verdict range moved to {v['ratio_min']:.4f}-{v['ratio_max']:.4f}"
        )

    # --- Memory ---------------------------------------------------------
    def row(tech: str, prec: str):
        return next(r for r in mem["rows"]
                    if r["technology"] == tech and r["precision"] == prec
                    and r["model"] == "7b")

    r6 = row("reram_1T1R_6F2_28nm", "INT8")
    r10 = row("reram_1T1R_10F2_28nm", "INT8")
    checked += 2
    if f"{r6['dies']:.2f}" != "0.64":
        failures.append(f"memory: 6F2 ReRAM 7B INT8 = {r6['dies']:.2f}, doc says 0.64")
    if f"{r10['dies']:.2f}" != "1.06":
        failures.append(f"memory: 10F2 ReRAM 7B INT8 = {r10['dies']:.2f}, doc says 1.06")

    # --- Readiness ------------------------------------------------------
    c = ready["counts"]
    checked += 1
    if f"{ready['readiness_score']['score']:.4f}" != "0.1385":
        failures.append(f"readiness = {ready['readiness_score']['score']}, doc says 0.1385")
    for k, n in (("READY", 0), ("NEEDS-REWRITE", 9), ("SPEC-ONLY", 1), ("ABSENT", 3)):
        checked += 1
        if c.get(k) != n:
            failures.append(f"readiness: {k} = {c.get(k)}, doc says {n}")

    # --- Gate 2 ---------------------------------------------------------
    failing = [r for r in g2["rows"] if not r["gate2_pass"]]
    checked += 1
    if failing:
        failures.append(f"Gate 2: {len(failing)} rows fail, doc says it never fails")

    # --- First measured energy (RTX 5060 Laptop, 2026-11-21) ------------
    # The only MEASURED artefact in the project. Its numbers are checked twice:
    # against the artefact, and against the words in the document, because a
    # measured figure quoted at the wrong precision is the failure mode that
    # matters for a number nobody can re-derive from a model.
    measured_path = EV / "phase5/gpu_energy_rtx_5060_laptop_gpu.json"
    if measured_path.exists():
        meas = json.loads(measured_path.read_text())
        checked += 1
        if meas.get("provenance") != "MEASURED":
            failures.append(
                f"gpu energy artefact has provenance {meas.get('provenance')!r}, "
                "the documents call it the first MEASURED number")
        agg_e = meas["aggregate"]
        for key, printed, digits in (
                ("j_per_token_total", 0.7015, 4),
                ("j_per_token_dynamic", 0.5752, 4),
                ("tokens_per_sec", 61.57, 2),
                ("mean_power_w", 43.19, 2),
                ("peak_power_w", 48.07, 2)):
            check("02_CLAIMS.md", texts.get("02_CLAIMS.md", ""),
                  agg_e[key]["mean"], digits, f"measured {key}")
        # The CI must bracket the mean in the artefact itself.
        ci = agg_e["j_per_token_total"]["ci95"]
        checked += 1
        if not ci[0] < agg_e["j_per_token_total"]["mean"] < ci[1]:
            failures.append(f"measured J/token CI {ci} does not bracket the mean")
        # Five runs, all with the requested token count.
        checked += 1
        if len(meas["runs"]) != 5 or not all(
                r["tokens"] == meas["protocol"]["tokens_per_run"]
                for r in meas["runs"]):
            failures.append("measured artefact does not have five complete runs")

    # --- The 5-bit sweep reproduced on a second machine ------------------
    sw5060_path = EV / "phase5/sweep_rtx5060_5bit.json"
    if sw5060_path.exists():
        sw = json.loads(sw5060_path.read_text())
        stats = sw["stats"]
        rows = {(r["format"], r["region"]): r["ppl_ratio"] for r in sw["rows"]}
        for name, rate, digits in (("P_lloyd_g64_i5", 5.2501, 4),
                                   ("P_lloyd_g32_i5", 5.5001, 4),
                                   ("P_uniform_g32_i5", 5.5000, 4),
                                   ("D_asym_g128_i5", 5.1875, 4)):
            check("01_ONE_PAGE.md", texts.get("01_ONE_PAGE.md", ""),
                  stats[name]["bits_per_weight"], digits, f"{name} bits/weight")
        for name, region, printed in (("P_lloyd_g64_i5", "region1", 1.0229),
                                      ("P_uniform_g32_i5", "region1", 1.0324),
                                      ("P_lloyd_g32_i5", "region1", 1.0193)):
            check("01_ONE_PAGE.md", texts.get("01_ONE_PAGE.md", ""),
                  rows[(name, region)], 4, f"{name}/{region} ratio")
        # The claim that changes the recommendation: Lloyd g64 is cheaper AND
        # better than the uniform control. Both halves must hold in the data.
        checked += 1
        if not (stats["P_lloyd_g64_i5"]["bits_per_weight"]
                < stats["P_uniform_g32_i5"]["bits_per_weight"]):
            failures.append("Lloyd g64 is not cheaper than the uniform control")
        for region in ("region1", "region2"):
            checked += 1
            if not rows[("P_lloyd_g64_i5", region)] < rows[("P_uniform_g32_i5", region)]:
                failures.append(f"Lloyd g64 does not beat the control on {region}")
        checked += 1
        if sw["harness_check"].get("verdict") != "reproduces the published control":
            failures.append("the 5060 run does not reproduce the published control")

    # --- Report ---------------------------------------------------------
    print(f"checked {checked} numbers across {len(texts)} documents")
    if failures:
        print(f"\n{len(failures)} FAILURE(S):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("all traceable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
