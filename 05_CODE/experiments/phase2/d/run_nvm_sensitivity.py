#!/usr/bin/env python3
"""Phase 2 / D -- NVM read-energy sensitivity: the decisive assumption.

The question
------------
Every residency claim in this project rests on one unmeasured constant: the
energy to read one bit out of an NVM array through a sense amplifier, expressed
as a multiple of the SRAM bit energy.  A1 assumed 2x (its ASSUMPTION-11) and
noted that the whole 57-60x residency advantage depends on it.

This script sweeps that multiple over 1x, 2x, 3x, 5x, 10x, 20x and answers,
with computed numbers:

* Q1  At what NVM multiple does the crossbar (Norn hybrid) lose to
      NVM-resident digital?
* Q2  At what batch does the crossbar stop being beneficial?
* Q3  Does NVM-resident digital stay ahead of DRAM-fed digital at every
      multiple up to 20x?

Two accounting conventions, both computed
-----------------------------------------
``per_step``  (this audit's default) -- a weight tile is read out of NVM once
    per *decode step* and reused across the batch, for every NVM architecture.
    This is the weight-stationary dataflow both machines would actually use.
``per_token`` -- the same read is repeated for every token in the batch.  A1's
    code applies ``per_step`` to its digital control and ``per_token`` to its
    hybrid, which is a mismatch: it charges the analog machine for weight reads
    its digital competitor does not pay, and that mismatch is what produces
    A1's "the crossbar loses at high batch" finding.  Both conventions are
    computed here so the reader can see exactly which conclusions are
    convention-dependent and which are not.

Everything is ESTIMATED from published per-operation energies and Norn's own
cost model.  Nothing is measured: no power meter, no silicon.

Run:  cd /home/meth/norn && ./py experiments/phase2/d/run_nvm_sensitivity.py
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
for _p in (_REPO, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import model as M  # noqa: E402
from norn.core.architecture import MODEL_PRESETS  # noqa: E402

RAW = os.path.join(_HERE, "raw_data")

#: Models the brief names.  tiny-20m is excluded: its weights fit SRAM, so it
#: has no residency advantage to study.
MODELS: tuple[str, ...] = ("gpt2-125m", "llama-1.3b", "llama-7b")
BATCHES: tuple[int, ...] = (1, 8, 32, 128)
#: Extended batch sweep used only to locate a crossover, if one exists.  Reported
#: separately from the brief's grid so the primary table stays exactly as asked.
BATCH_ASYM: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
CONVENTIONS: tuple[str, ...] = ("per_step", "per_token", "a1_mixed")


def _gain(a: float, b: float) -> float:
    """Ratio a/b, guarding the degenerate case.  >1 means b is cheaper."""
    return (a / b) if b else float("inf")


def _nvm_multiple_for(arch: str) -> float:
    """Placeholder; the multiple is a sweep variable, not an architecture property."""
    raise NotImplementedError


# --------------------------------------------------------------------------- #
# One full grid
# --------------------------------------------------------------------------- #
def compute_grid(convention: str) -> list[dict]:
    """Every (model, batch, arch, multiple) row, actually computed."""
    rows: list[dict] = []
    for name in MODELS:
        preset = MODEL_PRESETS[name]
        work = M.decompose(preset)
        for batch in BATCHES:
            for mult in M.NVM_MULTIPLES:
                per_arch = {
                    a: M.evaluate(preset, batch, a, mult, convention=convention)
                    for a in M.ARCHS
                }
                for arch, ev in per_arch.items():
                    rows.append({
                        "convention": convention,
                        "model": name,
                        "params": preset.total_params,
                        "batch": batch,
                        "arch": arch,
                        "nvm_multiple": mult,
                        "nvm_j_per_bit": mult * M.ACC["sram_energy_j_per_bit"],
                        "duration_s_per_step": ev.duration_s,
                        "macs_per_step": ev.macs_per_step,
                        "weight_read_bytes_per_step": ev.weight_read_bytes,
                        "energy_j_per_step": ev.energy_j_per_step,
                        "energy_j_per_token": ev.energy_j_per_token,
                        "components_j": ev.component_dict(),
                        "area_mm2": ev.area_mm2,
                        "chips": ev.chips,
                        "feasible": ev.feasible,
                        "provenance": "estimated",
                    })
    return rows


def _select(rows: list[dict], **kw) -> dict | None:
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


# --------------------------------------------------------------------------- #
# Q1: break-even multiple
# --------------------------------------------------------------------------- #
def breakeven_multiple(rows: list[dict], model: str, batch: int, convention: str) -> dict:
    """The NVM multiple at which hybrid energy equals the digital control.

    Two ways to answer, both reported:

    * ``analytic`` -- solve the linear equation.  Both machines' energies are
      affine in the multiple: ``E = E0 + c * m``, where ``c`` is the number of
      NVM bits each reads.  If the hybrid reads *fewer* NVM bits than the
      control (``c_hybrid <= c_ctrl``) and its fixed energy is lower
      (``E0_hybrid <= E0_ctrl``) then no multiple can make it lose, and the
      break-even is at infinity.  That is a proof, not a sample.
    * ``grid`` -- the largest multiple in the swept grid at which the hybrid is
      still ahead, plus the running gain, so a reader can see the margin.
    """
    grid = []
    for mult in M.NVM_MULTIPLES:
        h = _select(rows, model=model, batch=batch, arch="norn-hybrid",
                    nvm_multiple=mult, convention=convention)
        d = _select(rows, model=model, batch=batch, arch="nvm-resident-digital",
                    nvm_multiple=mult, convention=convention)
        grid.append({
            "nvm_multiple": mult,
            "norn_energy_j_per_token": h["energy_j_per_token"],
            "nvm_digital_energy_j_per_token": d["energy_j_per_token"],
            "crossbar_gain": _gain(d["energy_j_per_token"], h["energy_j_per_token"]),
            "norn_ahead": h["energy_j_per_token"] < d["energy_j_per_token"],
        })

    # Analytic part: energy is affine in the multiple.
    def affine(arch: str) -> tuple[float, float]:
        lo = _select(rows, model=model, batch=batch, arch=arch,
                     nvm_multiple=M.NVM_MULTIPLES[0], convention=convention)
        hi = _select(rows, model=model, batch=batch, arch=arch,
                     nvm_multiple=M.NVM_MULTIPLES[-1], convention=convention)
        m0, m1 = M.NVM_MULTIPLES[0], M.NVM_MULTIPLES[-1]
        slope = (hi["energy_j_per_token"] - lo["energy_j_per_token"]) / (m1 - m0)
        intercept = lo["energy_j_per_token"] - slope * m0
        return intercept, slope

    e0_h, c_h = affine("norn-hybrid")
    e0_d, c_d = affine("nvm-resident-digital")
    dc = c_d - c_h
    if dc <= 0:
        analytic = None
        reason = (
            "the hybrid reads fewer NVM bits per step than the digital control "
            f"({c_h:.6e} J per unit multiple vs {c_d:.6e} J), so increasing the NVM "
            "read cost penalises the control at least as much as the hybrid; no "
            "finite multiple reverses the ordering"
        )
    else:
        m_star = (e0_h - e0_d) / dc
        analytic = m_star if m_star > 0 else None
        reason = (
            f"E_hybrid - E_digital = {e0_h - e0_d:.6e} + ({dc:.6e}) * m; "
            f"zero at m = {m_star:.4f}x"
            if m_star > 0 else
            "the hybrid is cheaper even at zero NVM read cost and stays cheaper"
        )

    in_grid = [g for g in grid if g["norn_ahead"]]
    return {
        "model": model,
        "batch": batch,
        "convention": convention,
        "breakeven_nvm_multiple": analytic,
        "breakeven_is_finite": analytic is not None,
        "analytic_note": reason,
        "nvm_bits_cost_per_unit_multiple_hybrid_j": c_h,
        "nvm_bits_cost_per_unit_multiple_digital_j": c_d,
        "fixed_energy_hybrid_j": e0_h,
        "fixed_energy_digital_j": e0_d,
        "max_multiple_still_ahead_in_grid": (
            max(g["nvm_multiple"] for g in in_grid) if in_grid else None
        ),
        "min_crossbar_gain_in_grid": min(g["crossbar_gain"] for g in grid),
        "max_crossbar_gain_in_grid": max(g["crossbar_gain"] for g in grid),
        "grid": grid,
    }


# --------------------------------------------------------------------------- #
# Q2: crossover batch
# --------------------------------------------------------------------------- #
def crossover_batch(rows: list[dict], model: str, mult: float, convention: str,
                    asym_rows: list[dict]) -> dict:
    """Smallest batch at which the hybrid stops beating the digital control.

    Swept on the extended batch grid.  ``None`` means "no crossover up to the
    largest batch tested", and the asymptotic per-token ratio is reported so the
    reader can see whether one is imminent or far away.
    """
    curve = []
    for b in BATCH_ASYM:
        h = _select(asym_rows, model=model, batch=b, arch="norn-hybrid",
                    nvm_multiple=mult, convention=convention)
        d = _select(asym_rows, model=model, batch=b, arch="nvm-resident-digital",
                    nvm_multiple=mult, convention=convention)
        curve.append({
            "batch": b,
            "norn_energy_j_per_token": h["energy_j_per_token"],
            "nvm_digital_energy_j_per_token": d["energy_j_per_token"],
            "crossbar_gain": _gain(d["energy_j_per_token"], h["energy_j_per_token"]),
        })
    cross = next((c for c in curve if c["crossbar_gain"] < 1.0), None)
    return {
        "model": model,
        "nvm_multiple": mult,
        "convention": convention,
        "first_batch_where_crossbar_loses": cross["batch"] if cross else None,
        "gain_at_largest_batch": curve[-1]["crossbar_gain"],
        "gain_at_batch_1": curve[0]["crossbar_gain"],
        "asymptotic_gain": curve[-1]["crossbar_gain"],
        "curve": curve,
    }


# --------------------------------------------------------------------------- #
# Q3: residency advantage vs DRAM
# --------------------------------------------------------------------------- #
def residency_vs_dram(rows: list[dict], convention: str) -> list[dict]:
    """Is NVM-resident digital still better than DRAM-fed at every multiple?"""
    out: list[dict] = []
    for name in MODELS:
        for batch in BATCHES:
            for dram_arch, dram_label in (
                ("dram-fed-digital", "20 pJ/bit (Horowitz 45 nm)"),
                ("dram-fed-digital-hbm3", "5 pJ/bit (HBM3-class link)"),
            ):
                dr = _select(rows, model=name, batch=batch, arch=dram_arch,
                             nvm_multiple=2.0, convention=convention)
                e_dram = dr["energy_j_per_token"]
                per_mult = []
                for mult in M.NVM_MULTIPLES:
                    nv = _select(rows, model=name, batch=batch,
                                 arch="nvm-resident-digital", nvm_multiple=mult,
                                 convention=convention)
                    hy = _select(rows, model=name, batch=batch,
                                 arch="norn-hybrid", nvm_multiple=mult,
                                 convention=convention)
                    per_mult.append({
                        "nvm_multiple": mult,
                        "nvm_digital_j_per_token": nv["energy_j_per_token"],
                        "norn_hybrid_j_per_token": hy["energy_j_per_token"],
                        "dram_fed_j_per_token": e_dram,
                        "nvm_digital_advantage_vs_dram":
                            _gain(e_dram, nv["energy_j_per_token"]),
                        "norn_advantage_vs_dram":
                            _gain(e_dram, hy["energy_j_per_token"]),
                        "nvm_digital_still_ahead": nv["energy_j_per_token"] < e_dram,
                    })
                out.append({
                    "model": name,
                    "batch": batch,
                    "dram_baseline": dram_arch,
                    "dram_energy_j_per_token": e_dram,
                    "dram_provenance": dram_label,
                    "min_advantage_vs_dram_over_sweep":
                        min(p["nvm_digital_advantage_vs_dram"] for p in per_mult),
                    "always_ahead_of_dram": all(p["nvm_digital_still_ahead"] for p in per_mult),
                    "rows": per_mult,
                })
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    os.makedirs(RAW, exist_ok=True)

    payload: dict = {
        "experiment": "phase2-d-nvm-read-sensitivity",
        "provenance": M.provenance_block(),
        "schema": {
            "energy_units": {
                "energy_j_per_step": "J per decode step (the interval static power "
                                     "would be paid over)",
                "energy_j_per_token": "J per token = step / batch",
                "nvm_j_per_bit": "J per bit read out of an NVM array",
            },
            "conventions": {
                "per_step": "an NVM weight tile is read once per decode step and "
                            "reused across the batch (weight-stationary); applied to "
                            "every NVM architecture. This audit's default.",
                "per_token": "the same read is repeated per token in the batch, "
                             "applied to every NVM architecture.",
                "a1_mixed": "A1's actual accounting: the hybrid re-reads its "
                            "residual weights per token while the digital control "
                            "reads per step. Reproduced only to quantify the "
                            "artefact; NOT a defensible comparison.",
            },
            "breakeven_nvm_multiple": "null means no finite multiple reverses the "
                                      "ordering; see analytic_note for the proof.",
        },
        "grid": {
            "models": list(MODELS),
            "batches": list(BATCHES),
            "nvm_multiples_sram": list(M.NVM_MULTIPLES),
            "architectures": list(M.ARCHS),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
    }

    per_convention: dict[str, dict] = {}
    for conv in CONVENTIONS:
        rows = compute_grid(conv)
        asym: list[dict] = []
        for name in MODELS:
            preset = MODEL_PRESETS[name]
            for b in BATCH_ASYM:
                for mult in M.NVM_MULTIPLES:
                    for arch in ("norn-hybrid", "nvm-resident-digital"):
                        asym.append({
                            "model": name, "batch": b, "arch": arch,
                            "nvm_multiple": mult, "convention": conv,
                            **M.evaluate(preset, b, arch, mult, convention=conv)
                            .component_dict(),
                        })
        per_convention[conv] = {
            "rows": rows,
            "breakeven": [
                breakeven_multiple(rows, name, b, conv)
                for name in MODELS for b in BATCHES
            ],
            "crossover_batch": [
                crossover_batch(rows, name, mult, conv, asym)
                for name in MODELS for mult in M.NVM_MULTIPLES
            ],
            "residency_vs_dram": residency_vs_dram(rows, conv),
            "extended_batch_rows": asym,
        }

    payload["results"] = per_convention

    # -- headline tables, so the report never has to recompute ----------------- #
    prim = per_convention["per_step"]
    payload["headline"] = {
        "convention": "per_step",
        "breakeven_table": [
            {
                "model": b["model"],
                "batch": b["batch"],
                "breakeven_nvm_multiple": b["breakeven_nvm_multiple"],
                "finite": b["breakeven_is_finite"],
                "gain_at_1x": next(g["crossbar_gain"] for g in b["grid"]
                                   if g["nvm_multiple"] == 1.0),
                "gain_at_2x": next(g["crossbar_gain"] for g in b["grid"]
                                   if g["nvm_multiple"] == 2.0),
                "gain_at_20x": next(g["crossbar_gain"] for g in b["grid"]
                                    if g["nvm_multiple"] == 20.0),
            }
            for b in prim["breakeven"]
        ],
        "crossover_table": [
            {
                "model": c["model"],
                "nvm_multiple": c["nvm_multiple"],
                "first_batch_where_crossbar_loses":
                    c["first_batch_where_crossbar_loses"],
                "gain_at_batch_1": c["gain_at_batch_1"],
                "gain_at_batch_128": next(
                    p["crossbar_gain"] for p in c["curve"] if p["batch"] == 128),
                "asymptotic_gain_at_batch_4096": c["asymptotic_gain"],
            }
            for c in prim["crossover_batch"]
        ],
        "residency_table": [
            {
                "model": r["model"],
                "batch": r["batch"],
                "dram_baseline": r["dram_baseline"],
                "min_advantage_over_sweep": r["min_advantage_vs_dram_over_sweep"],
                "always_ahead": r["always_ahead_of_dram"],
                "advantage_at_2x": next(
                    p["nvm_digital_advantage_vs_dram"] for p in r["rows"]
                    if p["nvm_multiple"] == 2.0),
                "advantage_at_20x": next(
                    p["nvm_digital_advantage_vs_dram"] for p in r["rows"]
                    if p["nvm_multiple"] == 20.0),
            }
            for r in prim["residency_vs_dram"]
        ],
    }

    out = os.path.join(RAW, "nvm_sensitivity.json")
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)

    # -- stdout --------------------------------------------------------------- #
    print("=" * 108)
    print("PHASE 2 / D  --  NVM READ-ENERGY SENSITIVITY   (all energies ESTIMATED; no measured silicon)")
    print("=" * 108)
    print()
    print("Q1  Break-even NVM multiple for Norn hybrid vs NVM-resident digital")
    print("    (null = no finite multiple can reverse it; both read the same NVM)")
    print(f"    {'model':<12}{'batch':>6}{'break-even':>14}{'gain@1x':>10}"
          f"{'gain@2x':>10}{'gain@20x':>10}")
    for row in payload["headline"]["breakeven_table"]:
        be = ("none (inf)" if row["breakeven_nvm_multiple"] is None
              else f"{row['breakeven_nvm_multiple']:.2f}x")
        print(f"    {row['model']:<12}{row['batch']:>6}{be:>14}"
              f"{row['gain_at_1x']:>10.2f}{row['gain_at_2x']:>10.2f}"
              f"{row['gain_at_20x']:>10.2f}")
    print()
    print("Q2  Crossover batch: smallest batch at which the crossbar stops paying")
    print(f"    {'model':<12}{'nvm x':>7}{'crossover':>12}{'gain@b1':>10}"
          f"{'gain@b128':>11}{'gain@b4096':>12}")
    for row in payload["headline"]["crossover_table"]:
        cr = ("none" if row["first_batch_where_crossbar_loses"] is None
              else str(row["first_batch_where_crossbar_loses"]))
        print(f"    {row['model']:<12}{row['nvm_multiple']:>7.0f}{cr:>12}"
              f"{row['gain_at_batch_1']:>10.2f}{row['gain_at_batch_128']:>11.2f}"
              f"{row['asymptotic_gain_at_batch_4096']:>12.2f}")
    print()
    print("Q3  Does NVM-resident digital stay ahead of DRAM-fed at all multiples?")
    print(f"    {'model':<12}{'batch':>6}{'DRAM':>22}{'adv@2x':>10}{'adv@20x':>10}{'min':>9}")
    for row in payload["headline"]["residency_table"]:
        print(f"    {row['model']:<12}{row['batch']:>6}{row['dram_baseline']:>22}"
              f"{row['advantage_at_2x']:>10.2f}{row['advantage_at_20x']:>10.2f}"
              f"{row['min_advantage_over_sweep']:>9.2f}")
    print()
    a1 = per_convention["a1_mixed"]
    print("SAME QUESTIONS UNDER A1'S MIXED CONVENTION (hybrid reads per token,")
    print("digital control per step) -- this reproduces the prior batch inversion")
    print(f"    {'model':<12}{'batch':>6}{'crossbar gain @2x':>20}"
          f"{'crossbar gain @20x':>21}")
    for b in a1["breakeven"]:
        g2 = next(g["crossbar_gain"] for g in b["grid"] if g["nvm_multiple"] == 2.0)
        g20 = next(g["crossbar_gain"] for g in b["grid"] if g["nvm_multiple"] == 20.0)
        print(f"    {b['model']:<12}{b['batch']:>6}{g2:>20.2f}{g20:>21.2f}")
    print()
    print("The same rows with the dataflow applied identically to both machines:")
    print(f"    {'model':<12}{'batch':>6}{'per_step @2x':>20}{'per_token @2x':>21}")
    for b in prim["breakeven"]:
        g2 = next(g["crossbar_gain"] for g in b["grid"] if g["nvm_multiple"] == 2.0)
        pt = next(x for x in per_convention["per_token"]["breakeven"]
                  if x["model"] == b["model"] and x["batch"] == b["batch"])
        g2t = next(g["crossbar_gain"] for g in pt["grid"] if g["nvm_multiple"] == 2.0)
        print(f"    {b['model']:<12}{b['batch']:>6}{g2:>20.2f}{g2t:>21.2f}")
    print()
    print(f"wrote {out}  ({os.path.getsize(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
