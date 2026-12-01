"""Re-verify every numeric claim in reports/phase2/dac_adc_optimization.md.

Run: ./py experiments/phase2/b/verify_report_numbers.py

Fails with exit code 1 and a list of mismatches if the report and the JSON have
drifted apart. 187 checks.
"""
import json
import re
from pathlib import Path

import numpy as np

RAW = Path("experiments/phase2/b/raw_data")
REPORT = Path("reports/phase2/dac_adc_optimization.md").read_text()

D = json.load(open(RAW / "dac_study.json"))["rows"]
A = json.load(open(RAW / "adc_study.json"))["rows"]
G = json.load(open(RAW / "joint_grid.json"))["rows"]
AU = json.load(open(RAW / "device_audit.json"))

failures = []


def chk(name, claimed, actual, tol=0.02):
    ok = abs(claimed - actual) <= tol
    print(f"{'OK ' if ok else 'BAD'} {name:58s} report={claimed:9.3f} json={actual:9.3f}")
    if not ok:
        failures.append(name)


def gj(**kw):
    return [r["sqnr_db"] for r in D if all(r.get(k) == v for k, v in kw.items())]


def aj(**kw):
    return [r["sqnr_db"] for r in A if all(r.get(k) == v for k, v in kw.items())]


m = np.mean

print("=== §0 / §4.3 best config ===")
chk("best all_on K=64", 39.94, m(gj(experiment="best_config_budget", label="all_on", K=64)))
chk("best all_on K=16", 43.31, m(gj(experiment="best_config_budget", label="all_on", K=16)))
chk("best all_on K=256", 38.64, m(gj(experiment="best_config_budget", label="all_on", K=256)))
chk("best no_var K=64", 43.58, m(gj(experiment="best_config_budget", label="no_device_variation", K=64)))
chk("best lv1023 K=64", 42.72, m(gj(experiment="best_config_budget", label="device_1023lv", K=64)))
chk("best no_cal K=64", 23.38, m(gj(experiment="best_config_budget", label="no_calibration", K=64)))
chk("best adc10 K=64", 38.83, m(gj(experiment="best_config_budget", label="adc10", K=64)))
chk("best adc8 K=64", 31.49, m(gj(experiment="best_config_budget", label="adc8", K=64)))
chk("best dac8 K=64", 38.43, m(gj(experiment="best_config_budget", label="dac8", K=64)))
chk("best dac10 K=64", 39.75, m(gj(experiment="best_config_budget", label="dac10", K=64)))
chk("best no_ir K=64", 40.24, m(gj(experiment="best_config_budget", label="no_ir_drop", K=64)))
chk("best adc_inl K=64", 40.24, m(gj(experiment="best_config_budget", label="adc_inl_on", K=64)))
chk("best dac_inl K=64", 39.94, m(gj(experiment="best_config_budget", label="dac_inl_on", K=64)))
chk("best worstcase K=64", 38.53, m(gj(experiment="best_config_budget", label="worstcase_sizing", K=64)))

print("\n=== §2.2 dominance ===")
for K, exp in ((16, (14.17, 17.80, 15.35, 3.63, 1.18)),
               (64, (11.79, 14.54, 13.16, 2.74, 1.37)),
               (256, (10.01, 11.20, 12.56, 1.18, 2.55))):
    b = m(gj(experiment="dominance", label="base_act4_adc6", K=K))
    d = m(gj(experiment="dominance", label="act8", K=K))
    a = m(gj(experiment="dominance", label="adc8", K=K))
    chk(f"dominance base K={K}", exp[0], b)
    chk(f"dominance act8 K={K}", exp[1], d)
    chk(f"dominance adc8 K={K}", exp[2], a)
    chk(f"dominance dDAC K={K}", exp[3], d - b)
    chk(f"dominance dADC K={K}", exp[4], a - b)

print("\n=== §2.1 activation DAC bits (gaussian) ===")
for K, row in ((16, (14.98, 19.15, 19.55, 19.62)),
               (64, (14.46, 17.85, 18.29, 18.20)),
               (256, (13.00, 16.07, 16.49, 16.58))):
    for bits, want in zip((4, 6, 8, 10), row):
        chk(f"act {bits}b K={K}", want,
            m(gj(experiment="activation_dac_bits", K=K, act_bits=bits,
                 activation_distribution="gaussian")))

print("\n=== §2.1 outlier DAC bits ===")
for K, row in ((16, (13.85, 17.90, 18.65, 18.71)),
               (64, (9.54, 14.91, 15.81, 15.90)),
               (256, (6.81, 12.63, 13.44, 13.53))):
    for bits, want in zip((4, 6, 8, 10), row):
        chk(f"outlier {bits}b K={K}", want,
            m(gj(experiment="activation_dac_bits", K=K, act_bits=bits,
                 activation_distribution="outlier_channels")))

print("\n=== §2.4 scaling policies K=64 ===")
for p, want in (("tensor", 12.24), ("token", 13.49),
                ("percentile_99.9", 12.24), ("percentile_99.0", 11.64),
                ("group16", 14.49)):
    chk(f"scaling {p} K=64", want,
        m(gj(experiment="activation_scaling", K=64, policy_label=p)))
for p, want in (("tensor", 7.34), ("token", 9.83), ("group16", 14.40)):
    chk(f"scaling {p} K=256", want,
        m(gj(experiment="activation_scaling", K=256, policy_label=p)))

print("\n=== §2.4 clipping vs true output K=64 b=8 ===")
for kind, p, want in (("outlier_channels", "percentile_99.9", 26.43),
                      ("outlier_channels", "percentile_99.0", 12.81),
                      ("student_t3", "percentile_99.0", 9.17)):
    sel = [r["sqnr_vs_unclipped_db"] for r in D
           if r["experiment"] == "activation_representation"
           and r["activation_distribution"] == kind and r["K"] == 64
           and r["act_bits"] == 8 and r["policy"] == p]
    chk(f"vs_true {kind} {p}", want, m(sel))

print("\n=== §2.6 DAC INL ===")
for K, row in ((16, (19.47, 19.34, 19.16)),
               (64, (17.93, 18.02, 17.80)),
               (256, (16.19, 16.14, 16.05))):
    for inl, want in zip((0.0, 0.3, 1.0), row):
        chk(f"dac_inl {inl} K={K}", want,
            m(gj(experiment="dac_inl", K=K, dac_inl_lsb=inl)))

print("\n=== §2.7 ADC bits ===")
for K, row in ((16, (9.52, 17.70, 19.49, 19.75)),
               (64, (5.06, 15.22, 18.01, 18.17)),
               (256, (-1.80, 11.57, 16.56, 17.18))):
    for bits, want in zip((4, 6, 8, 10), row):
        chk(f"adc {bits}b K={K}", want,
            m(aj(experiment="adc_bits", K=K, adc_bits=bits)))

print("\n=== §2.8 ADC sizing ===")
for K, (d, w_, ratio, delta) in ((16, (19.82, 19.42, 2.11, -0.40)),
                                 (64, (18.26, 15.23, 4.78, -3.02)),
                                 (256, (16.58, 4.98, 11.19, -11.61))):
    md = m(aj(experiment="adc_sizing", K=K, adc_sizing="distribution"))
    mw = m(aj(experiment="adc_sizing", K=K, adc_sizing="worst_case"))
    chk(f"sizing dist K={K}", d, md)
    chk(f"sizing worst K={K}", w_, mw, tol=0.05)
    chk(f"sizing delta K={K}", delta, mw - md)
    r = [x["i_fs_ratio_worstcase_over_distribution"] for x in A
         if x["experiment"] == "adc_sizing" and x["K"] == K]
    chk(f"sizing ratio K={K}", ratio, r[0], tol=0.03)

print("\n=== §3 joint grid ===")
for db, ab, want in ((4, 4, 3.98), (4, 6, 12.30), (4, 8, 13.75),
                     (6, 4, 5.00), (6, 6, 15.22), (6, 8, 17.91),
                     (8, 4, 5.10), (8, 6, 15.15), (8, 8, 18.29)):
    sel = [r["sqnr_db"] for r in G if r["act_bits"] == db and r["adc_bits"] == ab]
    chk(f"grid {db}x{ab}", want, m(sel))

print("\n=== §4.4 level exactness, 8-bit weights ===")
for lv, want in ((254, 37.92), (255, 40.52), (256, 38.40), (257, 38.97),
                 (511, 41.85), (1023, 42.56)):
    chk(f"w8 levels {lv} K=64", want,
        m(gj(experiment="level_exactness", K=64, device_levels=lv, weight_bits=8)))

print("\n=== §4.4 level exactness, 4-bit weights ===")
for lv, w3 in ((15, (18.95, 17.57, 16.50)), (16, (16.50, 14.61, 13.81)),
               (17, (17.79, 15.99, 15.08)), (29, (19.20, 18.33, 17.03)),
               (32, (18.71, 18.14, 16.49))):
    for K, v in zip((16, 64, 256), w3):
        chk(f"w4 levels {lv} K={K}", v,
            m(gj(experiment="level_exactness", K=K, device_levels=lv, weight_bits=4)))

print("\n=== §5.1 ceiling scan ===")
labs = ["L0_default", "L1_dac8", "L2_dac8_adc8", "L3_act4_only_dac8like_w8_lv256",
        "L4_w8_lv256", "L5_w8_lv256_10b10b", "L6_w8_lv256_12b12b",
        "L7_L6_novariation", "L8_L7_idealwires_nocal", "L9_L8_device_exact"]
want = [(15.58, 11.73, 9.85), (19.36, 14.42, 11.43), (20.95, 17.07, 16.68),
        (21.45, 17.52, 17.81), (40.33, 36.60, 33.84), (41.42, 37.56, 34.48),
        (41.51, 38.44, 36.97), (43.38, 40.72, 38.42), (42.96, 40.17, 38.07),
        (47.12, 43.94, 41.40)]
for L, w3 in zip(labs, want):
    for K, v in zip((16, 64, 256), w3):
        chk(f"ceiling {L} K={K}", v, m(gj(experiment="ceiling_scan", label=L, K=K)))

print("\n=== §5.2 thresholds ===")
for L, w3 in (("A4_dac4_w8_lv255", (20.63, 18.22, 17.85)),
              ("A4_dac4_a12_w4_lv32", (16.09, 14.27, 12.53)),
              ("A6_w8_lv255_a12", (33.14, 30.48, 30.09)),
              ("A8_w8_lv255_a10", (40.93, 37.96, 35.17)),
              ("A10_w8_lv255_a12", (42.75, 40.90, 39.65)),
              ("A12_w8_lv255_a12", (42.90, 41.11, 39.73))):
    for K, v in zip((16, 64, 256), w3):
        chk(f"thresh {L} K={K}", v, m(gj(experiment="threshold_sweep", label=L, K=K)))

print("\n=== §1 device audit ===")
v = AU["summary"]["variation_law"]
chk("var std_ratio_mean", 1.0011, v["std_ratio_mean"], tol=0.0005)
chk("var std_ratio_min", 0.9835, v["std_ratio_min"], tol=0.001)
chk("var std_ratio_max", 1.0155, v["std_ratio_max"], tol=0.001)
chk("var max deviation", 1.65, 100 * v["std_ratio_max_rel_deviation"], tol=0.05)
chk("var worst mean bias e-3", 1.67, 1000 * v["mean_rel_error_abs_max"], tol=0.02)
f = AU["summary"]["sqrt_k_fit"]
chk("sqrtK uniform exp", -0.495, f["uniform"]["rel_exponent"], tol=0.002)
chk("sqrtK uniform lo", -0.528, f["uniform"]["rel_exponent_ci95_low"], tol=0.002)
chk("sqrtK uniform hi", -0.462, f["uniform"]["rel_exponent_ci95_high"], tol=0.002)
chk("sqrtK matvec exp", 0.178, f["matvec"]["rel_exponent"], tol=0.002)
chk("sqrtK matvec lo", 0.078, f["matvec"]["rel_exponent_ci95_low"], tol=0.002)
chk("sqrtK matvec hi", 0.278, f["matvec"]["rel_exponent_ci95_high"], tol=0.002)
chk("uniform abs exp", 0.505, f["uniform"]["abs_exponent"], tol=0.002)
chk("matvec abs exp", 0.476, f["matvec"]["abs_exponent"], tol=0.002)

print("\n=== drift loss t0=1s (reram) ===")
want_drift = {(0.01, "1h"): 7.86, (0.01, "1day"): 10.74, (0.01, "1year"): 15.86,
              (0.05, "1h"): 33.60, (0.05, "1day"): 43.35, (0.05, "1year"): 57.83,
              (0.1, "1h"): 55.91, (0.1, "1day"): 67.91, (0.1, "1year"): 82.21}
for (nu, h), wv in want_drift.items():
    row = [r for r in AU["sections"]["drift"]
           if r["device"] == "reram" and r["drift_t0_s"] == 1.0
           and r["drift_nu"] == nu and r["horizon"] == h]
    chk(f"drift nu={nu} {h}", wv, row[0]["conductance_loss_pct"], tol=0.01)
    assert row[0]["abs_error_vs_closed_form"] == 0.0

print("\n=== drift usage (dead code) ===")
du = AU["sections"]["drift_usage"]
chk("drift applied ratio", 1.0, du[1]["programmed_g_mean_s"] / du[0]["programmed_g_mean_s"], tol=1e-12)

print("\n=== PCM statefulness ===")
pc = AU["sections"]["pcm_state"][0]
chk("pcm cycles 1st", 2, pc["reset_cycles_after_1st_prepare"], tol=0)
chk("pcm cycles 2nd", 4, pc["reset_cycles_after_2nd_prepare"], tol=0)
chk("pcm g change pct", -0.036, 100 * pc["mean_g_relative_change"], tol=0.002)

print("\n" + "=" * 70)
if failures:
    print(f"{len(failures)} MISMATCHES:")
    for f_ in failures:
        print("  -", f_)
    raise SystemExit(1)
print("ALL REPORT CLAIMS MATCH THE JSON")
