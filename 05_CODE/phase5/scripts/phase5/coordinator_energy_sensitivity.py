"""Agent C part 3 — sensitivity: where does Gate 3 actually cross 1.5x, and why.

The Phase-4 sweep varied model and batch. It did not vary the parameter that
turns out to decide the verdict: CONTEXT LENGTH. At ctx 2048 the 7B model's KV
cache is 131,072 bytes/token, and re-reading it every token dominates dynamic
energy in every architecture -- including the hybrids, which cannot touch it.
So Gate 3 at 7B is largely a measurement of the KV cache, not of the crossbar.

This script sweeps the parameters that matter, holding everything else at the
"realistic" preset, and reports for each one:
    - the Gate-3 total ratio at the baseline point and at each swept value
    - the value at which the ratio crosses 1.5x (linear interpolation), if any

It also computes the WEIGHT-SHARE law directly: the hybrid only reduces weight
traffic and non-FFN digital work, so

    ratio ~= (E_base) / (E_base - saved_weight - saved_digital)

which predicts the whole table from two numbers. Verifying that prediction
against the simulator is the second method.

Provenance: SIMULATED. Constants are ESTIMATED/ASSUMED. Nothing measured.

Run:  /home/meth/norn/py scripts/phase5/coordinator_energy_sensitivity.py
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

PHASE5 = Path(__file__).resolve().parents[2]
PHASE4 = PHASE5.parent / "phase4"
sys.path.insert(0, str(PHASE4 / "scripts"))

import agent4_energy as a4  # noqa: E402  (read-only use of the Phase-4 model)

OUT = PHASE5 / "raw_data" / "phase5" / "coord_energy_sensitivity.json"

PRESETS = {"qwen-0.5b": a4.PRESETS["qwen-0.5b"], "llama-7b": a4.PRESETS["llama-7b"]}


def ratio_at(preset_name: str, *, ctx: int = 2048, batch: int = 1,
             params=None) -> dict:
    """Gate-3 ratios at one operating point, from the Phase-4 model."""
    p = params or a4.REALISTIC
    return a4.compare(PRESETS[preset_name], batch, p, ctx)


def weight_share_law(preset_name: str, *, ctx: int, batch: int = 1) -> dict:
    """Predict the Gate-3 ratio from the weight-traffic share alone.

    The hybrid saves:
      * (1 - 1/nvm_multiple) of weight-read energy at the baseline's own traffic,
        replaced by the hybrid's smaller read (it reads fewer bits per weight
        because it stores 4-bit weights and reads them once per tile visit)
      * the digital MAC work for FFN
    Everything else -- KV traffic, controller, interconnect, leakage of
    non-converter logic -- is common to both. So the ratio is driven by how
    big the saved terms are relative to the total.
    """
    r = ratio_at(preset_name, ctx=ctx, batch=batch)
    steps = r["steps"]
    b = steps["nvm_digital"]
    h = steps["analog_multibit"]
    b_dyn = b["dynamic_j_per_step"]
    h_dyn = h["dynamic_j_per_step"]
    b_kv = b["dynamic_components_j_per_step"]["kv_read_j"]
    h_kv = h["dynamic_components_j_per_step"]["kv_read_j"]
    return {
        "ctx": ctx,
        "total_ratio": r["gate3"]["analog_multibit"]["total_ratio"],
        "weight_share_base": b["dynamic_components_j_per_step"]["weight_read_j"] / b_dyn,
        "weight_share_hybrid": h["dynamic_components_j_per_step"]["weight_read_j"] / h_dyn,
        "kv_share_base": b_kv / b_dyn,
        "kv_share_hybrid": h_kv / h_dyn,
        "base_total_j": b["dynamic_j_per_step"] + b["static_j_per_step"],
        "hybrid_total_j": h["dynamic_j_per_step"] + h["static_j_per_step"],
    }


def crossing(points: list[tuple[float, float]], target: float = 1.5):
    """Linear interpolation of the first x where y crosses `target` from below."""
    pts = sorted(points)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if (y0 - target) * (y1 - target) <= 0 and y0 != y1:
            return x0 + (target - y0) * (x1 - x0) / (y1 - y0)
    return None


def main() -> int:
    out = {
        "experiment": "phase5_energy_sensitivity",
        "provenance": "SIMULATED from ESTIMATED/ASSUMED constants; no measured energy",
        "model": "phase4/scripts/agent4_energy.py, realistic preset, batch 1",
        "gate3_threshold": 1.5,
        "sweeps": {},
    }

    # ---- 1. context length: the parameter that decides the verdict -------- #
    ctxs = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    for name in PRESETS:
        rows = [weight_share_law(name, ctx=c) for c in ctxs]
        out["sweeps"].setdefault("ctx", {})[name] = rows
        pts = [(r["ctx"], r["total_ratio"]) for r in rows]
        out.setdefault("crossings", {})[f"ctx_{name}"] = crossing(pts)

    # ---- 2. converter sharing -------------------------------------------- #
    shares = [1, 4, 16, 32, 64, 256, 1024]
    for name in PRESETS:
        rows = []
        for s in shares:
            p = dataclasses.replace(a4.REALISTIC, adc_share=s)
            r = ratio_at(name, params=p)
            rows.append({
                "adc_share": s,
                "multibit_total_ratio": r["gate3"]["analog_multibit"]["total_ratio"],
                "bitserial_total_ratio": r["gate3"]["analog_bitserial"]["total_ratio"],
                "multibit_area_mm2": r["steps"]["analog_multibit"]["area_mm2"],
                "multibit_conv_w": r["steps"]["analog_multibit"]["detail"]["converter_static_w"],
            })
        out["sweeps"].setdefault("adc_share", {})[name] = rows
        out["crossings"][f"adc_share_{name}"] = crossing(
            [(r["adc_share"], r["multibit_total_ratio"]) for r in rows])

    # ---- 3. converter energy FoM ----------------------------------------- #
    foms = [5e-15, 1e-14, 2e-14, 5e-14, 1e-13, 2e-13, 5e-13]
    for name in PRESETS:
        rows = []
        for f in foms:
            p = dataclasses.replace(a4.REALISTIC, fom_adc_j=f)
            r = ratio_at(name, params=p)
            rows.append({
                "fom_adc_j": f,
                "multibit_total_ratio": r["gate3"]["analog_multibit"]["total_ratio"],
                "adc_area_mm2": r["steps"]["analog_multibit"]["converter_area_mm2"],
            })
        out["sweeps"].setdefault("fom_adc", {})[name] = rows

    # ---- 4. leakage density: the static-power lever ----------------------- #
    leaks = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    for name in PRESETS:
        rows = []
        for lk in leaks:
            p = dataclasses.replace(a4.REALISTIC, leakage_density_w_per_mm2=lk)
            r = ratio_at(name, params=p)
            rows.append({
                "leakage_w_per_mm2": lk,
                "multibit_total_ratio": r["gate3"]["analog_multibit"]["total_ratio"],
                "base_static_fraction": r["steps"]["nvm_digital"]["static_fraction"],
            })
        out["sweeps"].setdefault("leakage", {})[name] = rows

    # ---- 4b. converter STATIC bias: where the converter's real cost lives --- #
    # The FoM sweep above does almost nothing (1.37-1.38 over a 100x range).
    # That is not a bug: ADC *dynamic* energy is 27.7 uJ of 14,144 uJ. The
    # converter's actual cost is its static bias, which is 11,328 uJ (34% of
    # total) for the multibit arm. So the parameter that matters is the bias
    # current per converter, not the Walden FoM the literature argues about.
    statics = [5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4]
    for name in PRESETS:
        rows = []
        for s in statics:
            p = dataclasses.replace(a4.REALISTIC, converter_static_w_per_6b=s)
            r = ratio_at(name, params=p)
            st = r["steps"]["analog_multibit"]
            rows.append({
                "converter_static_w_per_6b": s,
                "multibit_total_ratio": r["gate3"]["analog_multibit"]["total_ratio"],
                "converter_static_w": st["detail"]["converter_static_w"],
                "static_fraction": st["static_fraction"],
            })
        out["sweeps"].setdefault("converter_static", {})[name] = rows

    # ---- 4c. converter resolution: shared vs per-column -------------------- #
    for name in PRESETS:
        rows = []
        for bits in (4, 5, 6, 7, 8):
            p = dataclasses.replace(a4.REALISTIC, adc_bits=bits, dac_bits=bits)
            r = ratio_at(name, params=p)
            st = r["steps"]["analog_multibit"]
            rows.append({
                "adc_bits": bits,
                "multibit_total_ratio": r["gate3"]["analog_multibit"]["total_ratio"],
                "converter_area_mm2": st["converter_area_mm2"],
                "converter_static_w": st["detail"]["converter_static_w"],
                "e_adc_per_conv_j": st["detail"]["e_adc_per_conv_j"],
            })
        out["sweeps"].setdefault("adc_bits", {})[name] = rows

    # ---- 5. NVM read cost: the hybrid's own assumption -------------------- #
    mults = [1.0, 2.0, 4.0, 8.0, 16.0]
    for name in PRESETS:
        rows = []
        for m in mults:
            p = dataclasses.replace(a4.REALISTIC, nvm_read_multiple=m)
            r = ratio_at(name, params=p)
            rows.append({
                "nvm_read_multiple": m,
                "multibit_total_ratio": r["gate3"]["analog_multibit"]["total_ratio"],
            })
        out["sweeps"].setdefault("nvm_read_multiple", {})[name] = rows

    # ---- 6. SRAM budget: the arbitrary constant that flips the verdict ----- #
    # `kv_placement="auto"` keeps the KV cache on chip while it fits a declared
    # budget and pushes it to DRAM beyond that. The budget is 200 MB in the
    # Phase-4 preset. For 7B at ctx 2048 the cache is 131,072 B/token x 2048 =
    # 268 MB, so it spills -- and that single spill is what produces the
    # 1024->2048 cliff (2.098 -> 1.383). Writing an arbitrary budget and then
    # reporting the ratio as an architectural property would be dishonest, so
    # sweep the budget and report the cost of holding the cache.
    budgets = [64e6, 128e6, 200e6, 256e6, 320e6, 512e6, 1e9, 2e9]
    for name in PRESETS:
        rows = []
        for b in budgets:
            p = dataclasses.replace(a4.REALISTIC, sram_budget_bytes=b)
            r = ratio_at(name, params=p)
            st = r["steps"]["analog_multibit"]
            bs = r["steps"]["nvm_digital"]
            rows.append({
                "sram_budget_bytes": b,
                "sram_budget_mb": b / 1e6,
                "kv_on_chip": st["detail"]["kv_on_chip"],
                "multibit_total_ratio": r["gate3"]["analog_multibit"]["total_ratio"],
                "base_total_ratio_gap": (bs["dynamic_j_per_step"] + bs["static_j_per_step"])
                                        / (st["dynamic_j_per_step"] + st["static_j_per_step"]),
                "multibit_area_mm2": st["area_mm2"],
                "base_area_mm2": bs["area_mm2"],
            })
        out["sweeps"].setdefault("sram_budget", {})[name] = rows

    # ---- 6. what parameters reach the targets? --------------------------- #
    targets = {}
    for name in PRESETS:
        base = ratio_at(name)
        targets[name] = {
            "baseline_multibit": base["gate3"]["analog_multibit"]["total_ratio"],
            "needed_ctx_for_1.5x": crossing(
                [(r["ctx"], r["total_ratio"])
                 for r in out["sweeps"]["ctx"][name]]),
            "needed_adc_share_for_1.5x": crossing(
                [(r["adc_share"], r["multibit_total_ratio"])
                 for r in out["sweeps"]["adc_share"][name]]),
        }
    out["targets"] = targets

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    # ---- report ----------------------------------------------------------- #
    print("=" * 78)
    print("1. CONTEXT LENGTH — the parameter that decides Gate 3")
    print("=" * 78)
    print(f"{'ctx':>7s}", end="")
    for name in PRESETS:
        print(f" {name:>13s}", end="")
    print(f" {'kv share(b/h)':>16s}")
    for i, c in enumerate(ctxs):
        print(f"{c:7d}", end="")
        for name in PRESETS:
            r = out["sweeps"]["ctx"][name][i]
            print(f" {r['total_ratio']:13.3f}", end="")
        r7 = out["sweeps"]["ctx"]["llama-7b"][i]
        print(f" {r7['kv_share_base']:7.1%}/{r7['kv_share_hybrid']:<7.1%}")

    print("\ncrossing 1.5x:")
    for k, v in out["crossings"].items():
        if v is not None:
            print(f"   {k:28s} at {v:10.1f}")
    for k, v in out["crossings"].items():
        if v is None:
            print(f"   {k:28s} never in range")

    print("\n" + "=" * 78)
    print("2. CONVERTER SHARING — area/static vs ratio")
    print("=" * 78)
    for name in PRESETS:
        print(f"\n{name}")
        print(f"{'R':>5s} {'multibit':>9s} {'bitserial':>10s} {'area mm2':>9s} {'conv W':>8s}")
        for r in out["sweeps"]["adc_share"][name]:
            print(f"{r['adc_share']:5d} {r['multibit_total_ratio']:9.3f} "
                  f"{r['bitserial_total_ratio']:10.3f} {r['multibit_area_mm2']:9.0f} "
                  f"{r['multibit_conv_w']:8.2f}")

    print("\n" + "=" * 78)
    print("3. LEAKAGE DENSITY")
    print("=" * 78)
    for name in PRESETS:
        print(f"\n{name}: " + "  ".join(
            f"{r['leakage_w_per_mm2']:.3f}->{r['multibit_total_ratio']:.2f}"
            for r in out["sweeps"]["leakage"][name]))

    print("\n" + "=" * 78)
    print("4. FoM ADC (30x range: 5 fJ -> 150 fJ per step)")
    print("=" * 78)
    for name in PRESETS:
        print(f"\n{name}: " + "  ".join(
            f"{r['fom_adc_j']*1e15:.0f}fJ->{r['multibit_total_ratio']:.2f}"
            for r in out["sweeps"]["fom_adc"][name]))

    print("\n" + "=" * 78)
    print("4b. CONVERTER STATIC BIAS — where the converter's cost actually lives")
    print("=" * 78)
    for name in PRESETS:
        print(f"\n{name}")
        print(f"{'uW/6b':>8s} {'ratio':>7s} {'conv W':>9s} {'static frac':>12s}")
        for r in out["sweeps"]["converter_static"][name]:
            print(f"{r['converter_static_w_per_6b']*1e6:8.0f} "
                  f"{r['multibit_total_ratio']:7.3f} {r['converter_static_w']:9.2f} "
                  f"{r['static_fraction']:12.1%}")

    print("\n" + "=" * 78)
    print("4c. CONVERTER RESOLUTION")
    print("=" * 78)
    for name in PRESETS:
        print(f"\n{name}")
        print(f"{'bits':>5s} {'ratio':>7s} {'area mm2':>10s} {'conv W':>9s} {'fJ/conv':>9s}")
        for r in out["sweeps"]["adc_bits"][name]:
            print(f"{r['adc_bits']:5d} {r['multibit_total_ratio']:7.3f} "
                  f"{r['converter_area_mm2']:10.0f} {r['converter_static_w']:9.2f} "
                  f"{r['e_adc_per_conv_j']*1e15:9.0f}")

    print("\n" + "=" * 78)
    print("5. NVM READ MULTIPLE (the hybrid's own cost of reading weights)")
    print("=" * 78)
    for name in PRESETS:
        print(f"\n{name}: " + "  ".join(
            f"{r['nvm_read_multiple']:.0f}x->{r['multibit_total_ratio']:.2f}"
            for r in out["sweeps"]["nvm_read_multiple"][name]))

    print("\n" + "=" * 78)
    print("6. SRAM BUDGET — the arbitrary constant that flips the verdict")
    print("=" * 78)
    for name in PRESETS:
        print(f"\n{name}")
        print(f"{'budget MB':>10s} {'on-chip':>8s} {'ratio':>7s} {'base area':>10s} "
              f"{'hyb area':>9s}")
        for r in out["sweeps"]["sram_budget"][name]:
            print(f"{r['sram_budget_mb']:10.0f} {str(r['kv_on_chip']):>8s} "
                  f"{r['multibit_total_ratio']:7.3f} {r['base_area_mm2']:10.0f} "
                  f"{r['multibit_area_mm2']:9.0f}")

    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
