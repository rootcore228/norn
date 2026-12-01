#!/usr/bin/env python3
"""Phase 2 / D -- does the batch-1 advantage survive plausible leakage?

The question, precisely
-----------------------
The prior study summed dynamic energy only.  At 0.05 W/mm^2 the reference
16-chip system (3373 mm^2) leaks ~169 W, which exceeds every dynamic figure in
the study.  So: at batch 1, does Norn's advantage over the other two
architectures survive once ``P_static x T`` is added?

Why the answer is not one number
--------------------------------
Static energy is a *power* times an *interval*, and the interval is ambiguous in
exactly the regime that matters.  Two defensible readings:

``compute``  The die is powered only for the modelled decode interval, i.e. the
    token stream is back-to-back at the roofline rate.  ``T = latency``.  This is
    the reading that a throughput benchmark implies, and it is the one that
    flatters every architecture.

``service``  The die is powered continuously while the service is up, so a token
    arriving every ``1/rate`` seconds is charged the full interval between
    arrivals.  ``T = 1/rate``, identical for all architectures.  This is the
    reading that a chat product implies at batch 1, where the machine sits
    ~99.99% idle.

The two readings give opposite answers, which is the single most important thing
this experiment reports: under ``compute`` exposure leakage penalises the
*slower* machine, so the crossbar gets relatively better; under ``service``
exposure leakage penalises the machine with *more silicon*, so weight residency
itself becomes the liability and the advantage can invert.  Neither reading is
"the" truth; both are computed and the inversion density is reported for each.

A third reading, ``power-gated``, is ``service`` with
``powered_fraction < 1``.  It is reported as the design response: how much of the
time may the die be powered if the advantage is to hold?

Area assignment (ASSUMPTION-D-A)
--------------------------------
Leakage needs an area, and only the NVM architectures have a modelled one:

* ``norn-hybrid`` -- ``n_chips x 210.84 mm^2``, from `DEFAULT_SYSTEM`.
* ``nvm-resident-digital`` -- the same NVM capacity, so the same die area.  Its
  converters are replaced by digital MAC arrays of comparable area; giving it the
  same area is neutral between the two and keeps the comparison about the
  arithmetic, not about a hand-picked floorplan.
* ``dram-fed-digital`` -- no resident weight store, so its die is the reference
  accelerator: 200 MB of on-chip SRAM plus logic.  A 6T SRAM bitcell at 45 nm is
  ~0.25 um^2, so 1 MiB is ~2.1 mm^2 and 200 MiB is ~420 mm^2.  Rounded to
  420 mm^2.  This is an assumption and it is swept (see ``dram_area_sweep``),
  because a smaller die for the DRAM-fed machine is exactly what makes leakage
  invert the residency advantage.

Everything is ESTIMATED.  No power meter, no silicon, no `measured` figure
anywhere in the output.

Run:  cd /home/meth/norn && ./py experiments/phase2/d/run_leakage_impact.py
"""

from __future__ import annotations

import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
for _p in (_REPO, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import model as M  # noqa: E402
from norn.core.architecture import DEFAULT_SYSTEM, MODEL_PRESETS  # noqa: E402
from norn.energy.leakage import (  # noqa: E402
    LEAKAGE_DENSITY_BAND_W_PER_MM2,
    LeakageConfig,
    WorkloadEnergy,
    converter_static_power_w,
    static_power_w,
)

RAW = os.path.join(_HERE, "raw_data")
A1_JSON = os.path.join(_REPO, "experiments", "a1", "raw_data", "roofline.json")

MODELS: tuple[str, ...] = ("gpt2-125m", "llama-1.3b", "llama-7b")
BATCH = 1
#: The densities the brief asks for, plus the two band edges for the report.
DENSITIES: tuple[float, ...] = (0.01, 0.05, 0.2)
#: Service rates, tokens/s.  A batch-1 chat workload sits in the 1-100 range; the
#: roofline rate is what ``compute`` exposure assumes.
SERVICE_RATES: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0, 10_000.0)
#: 200 MiB of 45 nm 6T SRAM at ~2.1 mm^2/MiB, plus logic.  ASSUMPTION-D-A.
DRAM_FED_AREA_MM2 = 420.0
#: Area sweep for the DRAM-fed machine, mm^2.  At the low end it is a small
#: accelerator; at the high end it is a reticle-sized die.
DRAM_AREA_SWEEP: tuple[float, ...] = (200.0, 420.0, 600.0, 800.0)


# --------------------------------------------------------------------------- #
# Areas
# --------------------------------------------------------------------------- #
def areas_mm2(model: str) -> dict[str, float]:
    """Die area per architecture, mm^2.  See ASSUMPTION-D-A in the module docstring."""
    preset = MODEL_PRESETS[model]
    n_chips = M.chips_needed(M.decompose(preset).stored_bytes)
    chip = DEFAULT_SYSTEM.chips[0]
    return {
        "norn-hybrid": n_chips * chip.total_area_mm2,
        "nvm-resident-digital": n_chips * chip.total_area_mm2,
        "dram-fed-digital": DRAM_FED_AREA_MM2,
        "dram-fed-digital-hbm3": DRAM_FED_AREA_MM2,
    }


def converters_per_model(model: str) -> int:
    preset = MODEL_PRESETS[model]
    n_chips = M.chips_needed(M.decompose(preset).stored_bytes)
    return n_chips * DEFAULT_SYSTEM.chips[0].n_adcs


# --------------------------------------------------------------------------- #
# Energies
# --------------------------------------------------------------------------- #
def dynamic_and_latency(model: str, arch: str, nvm_multiple: float = 2.0) -> tuple[float, float]:
    """(dynamic J per step, latency s per step) from this audit's fair model."""
    ev = M.evaluate(MODEL_PRESETS[model], BATCH, arch, nvm_multiple,
                    convention="per_step")
    return ev.energy_j_per_step, ev.duration_s


def prior_roofline_dynamic_and_latency(a1_rows: list[dict], model: str,
                                       arch: str) -> tuple[float, float] | None:
    """(dynamic J per token, latency s per token) straight out of A1's JSON."""
    for r in a1_rows:
        if (r["model"] == model and r["batch"] == BATCH and r["arch"] == arch
                and r["feasible"]):
            return float(r["energy_j_per_token"]), float(r["latency_s_per_token"])
    return None


def interval_energy(
    dynamic_j: float,
    area_mm2: float,
    density: float,
    duration_s: float,
    *,
    n_converters: int = 0,
    converter_model: str = "area",
    powered_fraction: float = 1.0,
    label: str = "estimated",
) -> WorkloadEnergy:
    """Wrap one interval's dynamic energy and its static term into a WorkloadEnergy."""
    cfg = LeakageConfig(density_w_per_mm2=density, converter_model=converter_model,
                        powered_fraction=powered_fraction)
    sp = static_power_w(area_mm2, cfg, n_converters=n_converters)
    return WorkloadEnergy.compose(
        duration_s=duration_s,
        static=sp,
        logic_dynamic_j=dynamic_j,
        label=label,
        note=("estimated: A1/Norn dynamic model + leakage density "
              f"{density} W/mm^2 x {area_mm2:.1f} mm^2 x {duration_s:.4e} s; "
              "no power meter"),
    )


def inversion_density(
    *,
    dyn_a: float, area_a: float, dur_a: float,
    dyn_b: float, area_b: float, dur_b: float,
) -> float | None:
    """Density at which design a stops being cheaper than design b.

    ``dyn_a + rho*A_a*T_a = dyn_b + rho*A_b*T_b``
    ->  ``rho* = (dyn_a - dyn_b) / (A_b*T_b - A_a*T_a)``.
    """
    denom = area_b * dur_b - area_a * dur_a
    if denom == 0.0:
        return None
    rho = (dyn_a - dyn_b) / denom
    return float(rho) if rho > 0 else None


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
def re_evaluate_prior_rows(a1_rows: list[dict]) -> list[dict]:
    """Task 3 as literally asked: A1's batch-1 rows plus a static term."""
    out: list[dict] = []
    for model in MODELS:
        a = areas_mm2(model)
        n_conv = converters_per_model(model)
        for arch in ("dram-fed-digital", "dram-fed-digital-hbm3",
                     "nvm-resident-digital", "norn-hybrid"):
            prior = prior_roofline_dynamic_and_latency(a1_rows, model, arch)
            if prior is None:
                out.append({"model": model, "arch": arch, "available": False,
                            "reason": "no feasible batch-1 row in A1 for this architecture"})
                continue
            dyn, latency = prior
            per_density = {}
            for rho in DENSITIES:
                # converter static is only charged to the architecture that has
                # converters: the hybrid's crossbar.  The digital machines are
                # modelled as MAC arrays with no column ADC bank.
                w = interval_energy(
                    dyn, a[arch], rho, latency,
                    n_converters=n_conv if arch == "norn-hybrid" else 0,
                )
                per_density[str(rho)] = {
                    "dynamic_j_per_token": w.dynamic_j,
                    "static_j_per_token": w.static_j,
                    "leakage_w": w.leakage_w,
                    "converter_static_j_per_token": w.converter_j,
                    "total_j_per_token": w.total_j,
                    "static_fraction": w.static_fraction,
                    "breakdown": w.breakdown(),
                }
            out.append({
                "model": model,
                "arch": arch,
                "available": True,
                "source": "experiments/a1/raw_data/roofline.json",
                "duration_s_per_token": latency,
                "duration_source": "latency_s_per_token from the A1 roofline row",
                "area_mm2": a[arch],
                "area_source": ("DEFAULT_SYSTEM chips" if "norn" in arch or "nvm" in arch
                                else "ASSUMPTION-D-A: 200 MiB SRAM at 2.1 mm^2/MiB"),
                "n_converters": n_conv if arch == "norn-hybrid" else 0,
                "per_density": per_density,
            })
    return out


def ratios_vs_baseline(rows: list[dict]) -> list[dict]:
    """Norn-vs-baseline energy ratio with static included, per density."""
    out: list[dict] = []
    for model in MODELS:
        by_arch = {r["arch"]: r for r in rows if r["model"] == model and r.get("available")}
        norn = by_arch.get("norn-hybrid")
        if not norn:
            continue
        for base in ("dram-fed-digital", "dram-fed-digital-hbm3", "nvm-resident-digital"):
            b = by_arch.get(base)
            if not b:
                continue
            entry = {
                "model": model, "baseline": base,
                "norn_dynamic_j": norn["per_density"][str(DENSITIES[1])]["dynamic_j_per_token"],
                "baseline_dynamic_j":
                    b["per_density"][str(DENSITIES[1])]["dynamic_j_per_token"],
                "ratio_dynamic_only":
                    b["per_density"][str(DENSITIES[1])]["dynamic_j_per_token"]
                    / norn["per_density"][str(DENSITIES[1])]["dynamic_j_per_token"],
                "per_density": {},
            }
            for rho in DENSITIES:
                e_n = norn["per_density"][str(rho)]["total_j_per_token"]
                e_b = b["per_density"][str(rho)]["total_j_per_token"]
                entry["per_density"][str(rho)] = {
                    "norn_total_j": e_n,
                    "baseline_total_j": e_b,
                    "ratio_with_static": e_b / e_n,
                    "ratio_change_factor": (e_b / e_n) / (
                        b["per_density"][str(rho)]["dynamic_j_per_token"]
                        / norn["per_density"][str(rho)]["dynamic_j_per_token"]),
                    "norn_ahead": e_n < e_b,
                }
            # inversion density, compute exposure
            rho_star = inversion_density(
                dyn_a=norn["per_density"][str(DENSITIES[1])]["dynamic_j_per_token"],
                area_a=norn["area_mm2"],
                dur_a=norn["duration_s_per_token"],
                dyn_b=b["per_density"][str(DENSITIES[1])]["dynamic_j_per_token"],
                area_b=b["area_mm2"],
                dur_b=b["duration_s_per_token"],
            )
            entry["inversion_density_w_per_mm2"] = rho_star
            entry["inverts_within_band"] = (
                rho_star is not None
                and LEAKAGE_DENSITY_BAND_W_PER_MM2[0] <= rho_star <= LEAKAGE_DENSITY_BAND_W_PER_MM2[1]
            )
            out.append(entry)
    return out


def service_exposure(a1_rows: list[dict]) -> list[dict]:
    """Static energy when the die is powered between token arrivals.

    The exposure interval is ``max(1/rate, latency)``.  The ``max`` matters: a
    machine cannot serve tokens faster than it decodes them, so at a rate above
    ``1/latency`` the interval the die is powered is its own latency, not the
    (shorter) inter-arrival time.  Rows above that rate are flagged
    ``saturated``, and the exposure collapses to the ``compute`` reading there --
    which is the honest limit, not a free lunch.
    """
    out: list[dict] = []
    for model in MODELS:
        a = areas_mm2(model)
        n_conv = converters_per_model(model)
        for arch in ("dram-fed-digital", "nvm-resident-digital", "norn-hybrid"):
            prior = prior_roofline_dynamic_and_latency(a1_rows, model, arch)
            if prior is None:
                continue
            dyn, latency = prior
            row = {
                "model": model, "arch": arch,
                "dynamic_j_per_token": dyn,
                "compute_latency_s": latency,
                "max_service_rate_tokens_per_s": 1.0 / latency,
                "area_mm2": a[arch],
                "per_rate": {},
            }
            for rate in SERVICE_RATES:
                unconstrained = 1.0 / rate
                t = max(unconstrained, latency)
                saturated = unconstrained < latency
                w = interval_energy(dyn, a[arch], 0.05, t,
                                    n_converters=n_conv if arch == "norn-hybrid" else 0)
                row["per_rate"][str(rate)] = {
                    "exposure_s": t,
                    "unconstrained_exposure_s": unconstrained,
                    "saturated_at_this_rate": saturated,
                    "static_j_per_token": w.static_j,
                    "total_j_per_token": w.total_j,
                    "static_fraction": w.static_fraction,
                    "static_over_dynamic": w.static_j / dyn if dyn else None,
                }
            out.append(row)
    return out


def service_ratios(service_rows: list[dict]) -> list[dict]:
    """Which architecture wins under service exposure, per rate."""
    out: list[dict] = []
    for model in MODELS:
        by_arch = {r["arch"]: r for r in service_rows if r["model"] == model}
        if "norn-hybrid" not in by_arch:
            continue
        for rate in SERVICE_RATES:
            n = by_arch["norn-hybrid"]["per_rate"][str(rate)]["total_j_per_token"]
            entry = {"model": model, "service_rate_tokens_per_s": rate,
                     "exposure_s": 1.0 / rate, "per_baseline": {}}
            for base in ("dram-fed-digital", "nvm-resident-digital"):
                if base not in by_arch:
                    continue
                b = by_arch[base]["per_rate"][str(rate)]["total_j_per_token"]
                entry["per_baseline"][base] = {
                    "norn_total_j": n, "baseline_total_j": b,
                    "ratio": b / n, "norn_ahead": n < b,
                }
            out.append(entry)
    return out


def powered_fraction_for_parity(a1_rows: list[dict]) -> list[dict]:
    """How much of the service interval may the die be powered at parity?

    At parity between the hybrid and a baseline under service exposure, the
    static terms cancel only if ``rho*A_h*T_h*u = rho*A_b*T``, so the critical
    powered fraction is ``u* = (A_b/A_h) * (dynamic_h/dynamic_b)`` when the
    dynamic terms are negligible, or solved exactly:

        dyn_h + rho*A_h*T*u = dyn_b + rho*A_b*T
        u* = (dyn_b - dyn_h + rho*A_b*T) / (rho*A_h*T)

    A value >= 1 means no gating is needed; a value < 1 means the die must be off
    for at least ``1-u*`` of the interval.
    """
    out: list[dict] = []
    for model in MODELS:
        a = areas_mm2(model)
        n_conv = converters_per_model(model)
        for base in ("dram-fed-digital", "nvm-resident-digital"):
            prior_h = prior_roofline_dynamic_and_latency(a1_rows, model, "norn-hybrid")
            prior_b = prior_roofline_dynamic_and_latency(a1_rows, model, base)
            if prior_h is None or prior_b is None:
                continue
            dyn_h, _ = prior_h
            dyn_b, _ = prior_b
            entry = {"model": model, "baseline": base,
                     "hybrid_area_mm2": a["norn-hybrid"],
                     "baseline_area_mm2": a[base],
                     "per_rate": {}}
            for rate in SERVICE_RATES:
                t = max(1.0 / rate, max(prior_h[1], prior_b[1]))
                cfg = LeakageConfig(density_w_per_mm2=0.05, converter_model="area")
                p_h = static_power_w(a["norn-hybrid"], cfg, n_converters=n_conv).total_w
                p_b = static_power_w(a[base], cfg).total_w
                denom = p_h * t
                if denom <= 0:
                    entry["per_rate"][str(rate)] = {"powered_fraction_for_parity": None}
                    continue
                u = (dyn_b - dyn_h + p_b * t) / denom
                entry["per_rate"][str(rate)] = {
                    "exposure_s": t,
                    "hybrid_static_w": p_h,
                    "baseline_static_w": p_b,
                    "powered_fraction_for_parity": u,
                    "must_be_off_fraction": max(0.0, 1.0 - u) if u < 1.0 else 0.0,
                    "parity_needs_no_gating": u >= 1.0,
                }
            out.append(entry)
    return out


def dram_area_sensitivity(a1_rows: list[dict]) -> list[dict]:
    """Inversion density vs the DRAM-fed machine's die area."""
    out: list[dict] = []
    for model in MODELS:
        a = areas_mm2(model)
        n_conv = converters_per_model(model)
        prior_h = prior_roofline_dynamic_and_latency(a1_rows, model, "norn-hybrid")
        prior_d = prior_roofline_dynamic_and_latency(a1_rows, model, "dram-fed-digital")
        if prior_h is None or prior_d is None:
            continue
        dyn_h, t_h = prior_h
        dyn_d, t_d = prior_d
        entry = {"model": model, "per_dram_area": {}}
        for area_d in DRAM_AREA_SWEEP:
            rho_star = inversion_density(
                dyn_a=dyn_h, area_a=a["norn-hybrid"], dur_a=t_h,
                dyn_b=dyn_d, area_b=area_d, dur_b=t_d,
            )
            entry["per_dram_area"][str(area_d)] = {
                "dram_area_mm2": area_d,
                "inversion_density_w_per_mm2": rho_star,
                "inverts_within_band": (
                    rho_star is not None
                    and LEAKAGE_DENSITY_BAND_W_PER_MM2[0] <= rho_star
                    <= LEAKAGE_DENSITY_BAND_W_PER_MM2[1]
                ),
            }
        out.append(entry)
    return out


def converter_parameterisation_check(a1_rows: list[dict]) -> list[dict]:
    """Area vs per-block converter leakage: do the two agree?"""
    out: list[dict] = []
    for model in MODELS:
        a = areas_mm2(model)
        n_conv = converters_per_model(model)
        for rho in DENSITIES:
            area_model = static_power_w(
                a["norn-hybrid"], LeakageConfig(density_w_per_mm2=rho,
                                                converter_model="area"),
                n_converters=n_conv)
            block_model = static_power_w(
                a["norn-hybrid"], LeakageConfig(density_w_per_mm2=rho,
                                                converter_model="per_block"),
                n_converters=n_conv)
            out.append({
                "model": model,
                "density_w_per_mm2": rho,
                "n_converters": n_conv,
                "area_mm2": a["norn-hybrid"],
                "area_model_total_w": area_model.total_w,
                "per_block_model_total_w": block_model.total_w,
                "ratio_per_block_over_area": block_model.total_w / area_model.total_w,
                "converter_share_area_model": area_model.converter_leakage_w / area_model.total_w,
                "converter_share_per_block_model":
                    block_model.converter_leakage_w / block_model.total_w,
                "converter_density_per_block_w_per_mm2":
                    block_model.converter_density_w_per_mm2,
                "agree_within_20pct": abs(block_model.total_w / area_model.total_w - 1) < 0.2,
            })
    return out


def notation_check(a1_rows: list[dict]) -> dict:
    """The brief's headline arithmetic, reproduced so the report can quote it."""
    chip = DEFAULT_SYSTEM.chips[0]
    ref16_area = 16 * chip.total_area_mm2
    return {
        "reference_16chip_area_mm2": ref16_area,
        "leakage_w_at_0.05": 0.05 * ref16_area,
        "leakage_w_at_0.01": 0.01 * ref16_area,
        "leakage_w_at_0.2": 0.2 * ref16_area,
        "per_chip_area_mm2": chip.total_area_mm2,
        "per_chip_adc_area_mm2": chip.adc_area_mm2,
        "adc_share_of_die_area": chip.adc_area_mm2 / chip.total_area_mm2,
        "n_converters_per_chip": chip.n_adcs,
        "converter_static_w_per_chip_at_50uW": chip.n_adcs * 50e-6,
        "note": "the 16-chip system is A1's reference product configuration; the "
                "1.3B model needs 14 chips, the 7B model 70",
    }


def _classify(rho_star: float | None) -> str:
    """Where a crossing sits relative to the plausible leakage band."""
    lo, hi = LEAKAGE_DENSITY_BAND_W_PER_MM2
    if rho_star is None:
        return "never_any_density"
    if rho_star < lo:
        return "below_band_always_inverts"
    if rho_star <= hi:
        return "inside_band"
    return "above_band_never_inverts"


def residency_inversion(a1_rows: list[dict]) -> list[dict]:
    """At what density does weight *residency itself* stop paying?

    This is the question leakage actually threatens.  The NVM machines pay for a
    large array that is powered continuously; the DRAM-fed machine pays for DRAM
    traffic instead.  Under compute exposure the array's static energy is small
    (microseconds), but under service exposure it is ``P * T`` with ``T`` of order
    a second, and then the array's *area* is the liability.

    Reported per (model, rate, baseline) as the density at which the two totals
    cross, plus a direct per-density ratio table so a reader can see the answer at
    0.01 W/mm^2 without solving anything.
    """
    out: list[dict] = []
    for model in MODELS:
        a = areas_mm2(model)
        n_conv = converters_per_model(model)
        for base in ("dram-fed-digital", "nvm-resident-digital"):
            for subject in ("norn-hybrid", "nvm-resident-digital"):
                if subject == base:
                    continue
                prior_s = prior_roofline_dynamic_and_latency(a1_rows, model, subject)
                prior_b = prior_roofline_dynamic_and_latency(a1_rows, model, base)
                if prior_s is None or prior_b is None:
                    continue
                dyn_s, lat_s = prior_s
                dyn_b, lat_b = prior_b
                entry = {"model": model, "subject": subject, "baseline": base,
                         "subject_area_mm2": a[subject],
                         "baseline_area_mm2": a[base], "per_rate": {}}
                for rate in SERVICE_RATES:
                    # Two gating policies, both computed:
                    #  no_gating   -- die powered for the whole inter-arrival
                    #                 interval (clock gating does NOT help; only
                    #                 power gating removes leakage)
                    #  ideal_gating-- die powered only for its own decode latency
                    t_ungated = max(1.0 / rate, max(lat_s, lat_b))
                    policies = {
                        "no_gating": t_ungated,
                        "ideal_gating": lat_s,
                    }
                    conv_s = (n_conv if subject == "norn-hybrid" else 0)
                    conv_b = (n_conv if base == "norn-hybrid" else 0)
                    per_policy = {}
                    for policy, t in policies.items():
                        rho_star = inversion_density(
                            dyn_a=dyn_s, area_a=a[subject], dur_a=t,
                            dyn_b=dyn_b, area_b=a[base],
                            dur_b=(t_ungated if policy == "no_gating" else lat_b),
                        )
                        per_density = {}
                        for rho in DENSITIES:
                            cfg = LeakageConfig(density_w_per_mm2=rho,
                                                converter_model="area")
                            tot_s = dyn_s + static_power_w(
                                a[subject], cfg, n_converters=conv_s).total_w * t
                            tot_b = dyn_b + static_power_w(
                                a[base], cfg, n_converters=conv_b).total_w * (
                                t_ungated if policy == "no_gating" else lat_b)
                            per_density[str(rho)] = {
                                "subject_total_j": tot_s,
                                "baseline_total_j": tot_b,
                                "ratio": tot_b / tot_s,
                                "subject_ahead": tot_s < tot_b,
                            }
                        per_policy[policy] = {
                            "exposure_subject_s": t,
                            "exposure_baseline_s": (t_ungated if policy == "no_gating"
                                                    else lat_b),
                            "inversion_density_w_per_mm2": rho_star,
                            "classification": _classify(rho_star),
                            "inverts_within_band": _classify(rho_star) == "inside_band",
                            "per_density": per_density,
                        }
                    entry["per_rate"][str(rate)] = {
                        "saturated": (1.0 / rate) < max(lat_s, lat_b),
                        "subject_static_w": static_power_w(
                            a[subject], LeakageConfig(density_w_per_mm2=0.05),
                            n_converters=conv_s).total_w,
                        "baseline_static_w": static_power_w(
                            a[base], LeakageConfig(density_w_per_mm2=0.05),
                            n_converters=conv_b).total_w,
                        "policies": per_policy,
                    }
                out.append(entry)
    return out


def asymptotic_ratios(a1_rows: list[dict]) -> list[dict]:
    """The ratio each comparison converges to as density -> infinity.

    When both designs are exposed for durations ``T_a`` and ``T_b`` over areas
    ``A_a`` and ``A_b``, the static term eventually dominates and

        E_a/E_b -> (A_a T_a) / (A_b T_b)

    independent of the density.  This is the **strongest possible statement about
    leakage robustness**: if that limit is still below 1, no leakage density
    whatsoever can make the first design lose.  If it is above 1, there is a
    density somewhere that flips it, and the only question is whether that density
    is physically plausible.

    Reported for each (model, subject, baseline) under each exposure convention.
    """
    out: list[dict] = []
    for model in MODELS:
        a = areas_mm2(model)
        for base in ("dram-fed-digital", "nvm-resident-digital"):
            for subject in ("norn-hybrid", "nvm-resident-digital"):
                if subject == base:
                    continue
                prior_s = prior_roofline_dynamic_and_latency(a1_rows, model, subject)
                prior_b = prior_roofline_dynamic_and_latency(a1_rows, model, base)
                if prior_s is None or prior_b is None:
                    continue
                _, lat_s = prior_s
                _, lat_b = prior_b
                entry = {
                    "model": model, "subject": subject, "baseline": base,
                    "subject_area_mm2": a[subject],
                    "baseline_area_mm2": a[base],
                    "compute_exposure": {
                        "subject_static_j_asymptote_per_unit_density":
                            a[subject] * lat_s,
                        "baseline_static_j_asymptote_per_unit_density":
                            a[base] * lat_b,
                        "asymptotic_ratio_baseline_over_subject":
                            (a[base] * lat_b) / (a[subject] * lat_s),
                        "subject_wins_at_every_density":
                            (a[subject] * lat_s) < (a[base] * lat_b),
                    },
                    "service_exposure": {},
                }
                for rate in SERVICE_RATES:
                    t = max(1.0 / rate, max(lat_s, lat_b))
                    entry["service_exposure"][str(rate)] = {
                        "asymptotic_ratio_baseline_over_subject":
                            (a[base] * t) / (a[subject] * t)
                            if a[subject] else None,
                        "subject_wins_at_every_density": a[subject] < a[base],
                        "note": "under service exposure both durations are equal, "
                                "so the limit is the ratio of die areas alone",
                    }
                out.append(entry)
    return out


def latency_headroom(a1_rows: list[dict]) -> list[dict]:
    """How much can the hybrid's modelled latency be underestimated before leakage flips it?

    Under compute exposure the static energy is ``P * T``, so the verdict depends
    on the *latency model*, which is a roofline lower bound and is very optimistic
    for the analog side (one tile pass per layer).  If the real machine is slower
    by a factor ``k``, its static energy grows by ``k``.  Solving

        dyn_h + rho*A_h*T_h*k = dyn_b + rho*A_b*T_b

    for ``k`` gives the **latency headroom**: how far the modelled latency can be
    wrong before leakage at that density inverts the comparison.  A headroom below
    ~1 would mean the conclusion is already inverted; a headroom of 10 means a 10x
    latency underestimate is tolerated.
    """
    out: list[dict] = []
    for model in MODELS:
        a = areas_mm2(model)
        n_conv = converters_per_model(model)
        for base in ("dram-fed-digital", "nvm-resident-digital"):
            prior_h = prior_roofline_dynamic_and_latency(a1_rows, model, "norn-hybrid")
            prior_b = prior_roofline_dynamic_and_latency(a1_rows, model, base)
            if prior_h is None or prior_b is None:
                continue
            dyn_h, t_h = prior_h
            dyn_b, t_b = prior_b
            entry = {"model": model, "baseline": base,
                     "hybrid_latency_s": t_h, "baseline_latency_s": t_b,
                     "hybrid_area_mm2": a["norn-hybrid"],
                     "baseline_area_mm2": a[base], "per_density": {}}
            for rho in DENSITIES:
                p_h_slope = a["norn-hybrid"]     # W per (W/mm^2)
                p_b_slope = a[base]
                denom = rho * p_h_slope * t_h
                if denom <= 0:
                    entry["per_density"][str(rho)] = {
                        "latency_headroom_factor": None}
                    continue
                k = (dyn_b + rho * p_b_slope * t_b - dyn_h) / denom
                entry["per_density"][str(rho)] = {
                    "latency_headroom_factor": k,
                    "hybrid_wins_if_latency_underestimated_by_less_than": k,
                    "already_inverted": k < 1.0,
                    "tolerates_10x_slower_analog": k >= 10.0,
                }
            out.append(entry)
    return out


def _classify_interval(
    *, dyn_s: float, dyn_b: float, area_s: float, area_b: float,
    pconv_s: float, pconv_b: float, t_s: float, t_b: float,
) -> dict:
    """Classify a comparison by evaluating it at the band edges, not by a root.

    A crossing-root classifier assumes "subject wins below rho*, loses above",
    which is false once either side has a density-independent floor (a converter
    bias that does not scale with process leakage). Then the subject can *start*
    losing and later win. The only robust classification is to evaluate the actual
    ratio at both ends of the declared band and report which, if any, is a
    transition.

    Static energy is affine in density:
        E_s(rho) = dyn_s + (area_s*rho + pconv_s)*t_s
        E_b(rho) = dyn_b + (area_b*rho + pconv_b)*t_b
    Returns the winner and ratio at each band edge, plus a verdict.
    """
    lo, hi = LEAKAGE_DENSITY_BAND_W_PER_MM2

    def at(rho: float) -> tuple[float, float]:
        e_s = dyn_s + (area_s * rho + pconv_s) * t_s
        e_b = dyn_b + (area_b * rho + pconv_b) * t_b
        return e_s, e_b

    e_s_lo, e_b_lo = at(lo)
    e_s_hi, e_b_hi = at(hi)
    win_lo = e_s_lo < e_b_lo
    win_hi = e_s_hi < e_b_hi
    if win_lo and win_hi:
        verdict = "subject_wins_across_band"
    elif not win_lo and not win_hi:
        verdict = "subject_loses_across_band"
    else:
        verdict = "verdict_flips_inside_band"
    return {
        "ratio_at_band_low": e_b_lo / e_s_lo if e_s_lo else None,
        "ratio_at_band_high": e_b_hi / e_s_hi if e_s_hi else None,
        "subject_wins_at_band_low": win_lo,
        "subject_wins_at_band_high": win_hi,
        "verdict": verdict,
    }


def residency_inversion_converter_models(a1_rows: list[dict]) -> list[dict]:
    """The residency inversion under both converter parameterisations.

    The two models differ in whether converter bias scales with the process
    leakage density (``area``) or is a fixed per-block current (``per_block``).
    That difference matters because, under service exposure, it decides whether the
    static power has a *fixed* floor: with a fixed floor the area-only argument
    that drives the inversion weakens, and the crossing can move out of the
    plausible band or vanish.

    With a fixed converter floor the static power is affine in ``ρ`` with a
    positive intercept, so

        rho* = [ (dyn_b - dyn_s) + (Pconv_b - Pconv_s)·T ]
               / [ (A_logic_s - A_logic_b)·T ]

    rather than the pure area ratio.  Computed, not asserted.
    """
    out: list[dict] = []
    chip = DEFAULT_SYSTEM.chips[0]
    for model in MODELS:
        preset = MODEL_PRESETS[model]
        n_chips = M.chips_needed(M.decompose(preset).stored_bytes)
        conv_area = n_chips * chip.adc_area_mm2
        total_area = n_chips * chip.total_area_mm2
        n_conv = n_chips * chip.n_adcs
        pconv_hybrid = converter_static_power_w(n_conv, LeakageConfig(adc_bits=6))
        entry = {"model": model, "chips": n_chips,
                 "hybrid_area_mm2": total_area,
                 "hybrid_logic_area_mm2": total_area - conv_area,
                 "hybrid_converter_static_w": pconv_hybrid,
                 "dram_fed_area_mm2": DRAM_FED_AREA_MM2, "per_rate": {}}
        prior_h = prior_roofline_dynamic_and_latency(a1_rows, model, "norn-hybrid")
        prior_d = prior_roofline_dynamic_and_latency(a1_rows, model, "dram-fed-digital")
        if prior_h is None or prior_d is None:
            continue
        dyn_h, t_h = prior_h
        dyn_d, t_d = prior_d
        for rate in SERVICE_RATES:
            t = max(1.0 / rate, max(t_h, t_d))
            # area model: both static slopes are the full die area
            rho_area = inversion_density(
                dyn_a=dyn_h, area_a=total_area, dur_a=t,
                dyn_b=dyn_d, area_b=DRAM_FED_AREA_MM2, dur_b=t)
            # per-block model: hybrid slope is logic area only, plus a fixed floor
            denom = (total_area - conv_area - DRAM_FED_AREA_MM2) * t
            numer = (dyn_d - dyn_h) + (0.0 - pconv_hybrid) * t
            raw = (numer / denom) if denom != 0 else None
            if raw is None:
                rho_block, block_class = None, "undefined"
            elif raw <= 0:
                rho_block, block_class = None, "already_loses_at_zero_density"
            else:
                rho_block, block_class = raw, _classify(raw)
            # The robust test: evaluate the real ratio at both band edges under
            # each parameterisation, since a floor breaks the "wins below rho*"
            # monotonicity that a root-based classifier assumes.
            verdicts = {
                "area_model": _classify_interval(
                    dyn_s=dyn_h, dyn_b=dyn_d, area_s=total_area,
                    area_b=DRAM_FED_AREA_MM2, pconv_s=pconv_hybrid, pconv_b=0.0,
                    t_s=t, t_b=t),
                "per_block_model": _classify_interval(
                    dyn_s=dyn_h, dyn_b=dyn_d,
                    area_s=total_area - conv_area, area_b=DRAM_FED_AREA_MM2,
                    pconv_s=pconv_hybrid, pconv_b=0.0, t_s=t, t_b=t),
            }
            entry["per_rate"][str(rate)] = {
                "exposure_s": t,
                "rho_star_area_model": rho_area,
                "rho_star_per_block_model": rho_block,
                "classification_area": _classify(rho_area),
                "classification_per_block": block_class,
                "band_edge_verdicts": verdicts,
                "models_disagree": (
                    verdicts["area_model"]["verdict"]
                    != verdicts["per_block_model"]["verdict"]),
            }
        out.append(entry)
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    os.makedirs(RAW, exist_ok=True)
    a1 = json.load(open(A1_JSON))
    a1_rows = a1["rows"]

    prior = re_evaluate_prior_rows(a1_rows)
    ratios = ratios_vs_baseline(prior)
    service = service_exposure(a1_rows)
    sratios = service_ratios(service)
    gating = powered_fraction_for_parity(a1_rows)
    dram = dram_area_sensitivity(a1_rows)
    conv = converter_parameterisation_check(a1_rows)
    notation = notation_check(a1_rows)
    resid = residency_inversion(a1_rows)
    asym = asymptotic_ratios(a1_rows)
    headroom = latency_headroom(a1_rows)
    conv_models = residency_inversion_converter_models(a1_rows)

    # -- fair-baseline variant: same analysis on the corrected model --------- #
    fair: list[dict] = []
    for model in MODELS:
        a = areas_mm2(model)
        n_conv = converters_per_model(model)
        for arch in ("dram-fed-digital", "nvm-resident-digital", "norn-hybrid"):
            dyn, lat = dynamic_and_latency(model, arch)
            per_density = {}
            for rho in DENSITIES:
                w = interval_energy(dyn, a[arch], rho, lat,
                                    n_converters=n_conv if arch == "norn-hybrid" else 0)
                per_density[str(rho)] = {
                    "dynamic_j_per_step": w.dynamic_j,
                    "static_j_per_step": w.static_j,
                    "leakage_w": w.leakage_w,
                    "total_j_per_step": w.total_j,
                    "static_fraction": w.static_fraction,
                    "breakdown": w.breakdown(),
                }
            fair.append({"model": model, "arch": arch,
                         "duration_s_per_step": lat, "area_mm2": a[arch],
                         "n_converters": n_conv if arch == "norn-hybrid" else 0,
                         "per_density": per_density})

    fair_ratios: list[dict] = []
    for model in MODELS:
        by = {r["arch"]: r for r in fair if r["model"] == model}
        for base in ("dram-fed-digital", "nvm-resident-digital"):
            entry = {"model": model, "baseline": base, "per_density": {}}
            for rho in DENSITIES:
                n = by["norn-hybrid"]["per_density"][str(rho)]["total_j_per_step"]
                b = by[base]["per_density"][str(rho)]["total_j_per_step"]
                entry["per_density"][str(rho)] = {
                    "norn_total_j": n, "baseline_total_j": b,
                    "ratio_with_static": b / n, "norn_ahead": n < b,
                }
            entry["ratio_dynamic_only"] = (
                by[base]["per_density"][str(DENSITIES[1])]["dynamic_j_per_step"]
                / by["norn-hybrid"]["per_density"][str(DENSITIES[1])]["dynamic_j_per_step"])
            entry["inversion_density_w_per_mm2"] = inversion_density(
                dyn_a=by["norn-hybrid"]["per_density"][str(DENSITIES[1])]["dynamic_j_per_step"],
                area_a=by["norn-hybrid"]["area_mm2"],
                dur_a=by["norn-hybrid"]["duration_s_per_step"],
                dyn_b=by[base]["per_density"][str(DENSITIES[1])]["dynamic_j_per_step"],
                area_b=by[base]["area_mm2"],
                dur_b=by[base]["duration_s_per_step"],
            )
            fair_ratios.append(entry)

    payload = {
        "experiment": "phase2-d-leakage-impact",
        "provenance": M.provenance_block() | {
            "leakage_density_band_w_per_mm2": list(LEAKAGE_DENSITY_BAND_W_PER_MM2),
            "leakage_density_source": (
                "ASSUMPTION-L1: Horowitz-class 45 nm order-of-magnitude estimate; "
                "0.01 W/mm^2 is a power-gated multi-Vt design, 0.2 W/mm^2 an "
                "un-gated hot die. No power meter, no silicon."
            ),
            "converter_static_source": (
                "experiments/a1/adc_readout_analysis.py::ConverterTech: 50 uW per "
                "6-bit SAR (comparator bias + reference buffer), scaling as 2**bits"
            ),
        },
        "schema": {
            "durations": {
                "compute": "T = modelled roofline latency; die powered only while "
                           "decoding (back-to-back throughput reading)",
                "service": "T = 1/service_rate; die powered continuously between "
                           "token arrivals (batch-1 product reading)",
            },
            "energies": "every *_j field is joules; every *_w field is watts; "
                        "static_j == leakage_w * duration_s by construction",
            "areas": "ASSUMPTION-D-A; see module docstring",
            "prior_roofline_source": "experiments/a1/raw_data/roofline.json",
            "fair_source": "this audit's corrected model (model.py), per_step convention",
        },
        "notation_check": notation,
        "densities_swept_w_per_mm2": list(DENSITIES),
        "compute_exposure_prior_roofline": prior,
        "compute_exposure_ratios_prior": ratios,
        "service_exposure_prior_roofline": service,
        "service_exposure_ratios_prior": sratios,
        "residency_inversion": resid,
        "asymptotic_ratios": asym,
        "latency_headroom": headroom,
        "residency_inversion_converter_models": conv_models,
        "powered_fraction_for_parity": gating,
        "dram_area_sensitivity": dram,
        "converter_parameterisation_check": conv,
        "compute_exposure_fair_baseline": fair,
        "compute_exposure_ratios_fair": fair_ratios,
    }

    out = os.path.join(RAW, "leakage_impact.json")
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)

    # -- stdout -------------------------------------------------------------- #
    print("=" * 108)
    print("PHASE 2 / D  --  LEAKAGE IMPACT ON THE BATCH-1 CONCLUSION   (all energies ESTIMATED)")
    print("=" * 108)
    print()
    print(f"reference 16-chip system: {notation['reference_16chip_area_mm2']:.0f} mm^2 "
          f"-> leakage {notation['leakage_w_at_0.01']:.0f} / "
          f"{notation['leakage_w_at_0.05']:.0f} / {notation['leakage_w_at_0.2']:.0f} W "
          f"at 0.01 / 0.05 / 0.2 W/mm^2")
    print(f"ADC bank is {100*notation['adc_share_of_die_area']:.1f}% of die area; "
          f"{notation['n_converters_per_chip']} converters/chip = "
          f"{notation['converter_static_w_per_chip_at_50uW']:.1f} W of bias per chip")
    print()
    print("COMPUTE exposure (die powered only while decoding), prior A1 rows")
    print(f"{'model':<12}{'baseline':<26}{'ratio dyn':>10}"
          + "".join(f"{'@' + str(r):>10}" for r in DENSITIES))
    for r in ratios:
        print(f"{r['model']:<12}{r['baseline']:<26}{r['ratio_dynamic_only']:>10.1f}"
              + "".join(f"{r['per_density'][str(rho)]['ratio_with_static']:>10.1f}"
                        for rho in DENSITIES))
    print()
    print("Inversion density (compute exposure): rho* at which Norn stops winning")
    for r in ratios:
        rs = r["inversion_density_w_per_mm2"]
        print(f"    {r['model']:<12}{r['baseline']:<26}"
              f"{'none' if rs is None else f'{rs:.3f} W/mm^2':>20}"
              f"  in band: {r['inverts_within_band']}")
    print()
    print("SERVICE exposure (0.05 W/mm^2, exposure = max(1/rate, latency)): Norn/baseline ratio")
    print(f"{'model':<12}{'baseline':<26}"
          + "".join(f"{r:>9.0f}/s" for r in SERVICE_RATES))
    for model in MODELS:
        for base in ("dram-fed-digital", "nvm-resident-digital"):
            cells = []
            for sr in sratios:
                if sr["model"] == model and base in sr["per_baseline"]:
                    cells.append(f"{sr['per_baseline'][base]['ratio']:>11.3f}")
            print(f"{model:<12}{base:<26}" + "".join(cells))
    print()
    print("RESIDENCY inversion (service exposure): rho* at which the resident machine stops winning")
    print(f"    {'model':<12}{'subject':<22}{'vs':<22}{'rate':>8}{'gating':>14}"
          f"{'rho*':>12}{'':>4}{'classification'}")
    for r in resid:
        for rate in SERVICE_RATES:
            d = r["per_rate"][str(rate)]
            for policy, pd in d["policies"].items():
                rs = pd["inversion_density_w_per_mm2"]
                print(f"    {r['model']:<12}{r['subject']:<22}{r['baseline']:<22}"
                      f"{rate:>6.0f}/s{policy:>14}"
                      f"{'none' if rs is None else f'{rs:.4f}':>12}    "
                      f"{pd['classification']}"
                      f"{'  (saturated)' if d['saturated'] else ''}")
    print()
    print("CONVERTER PARAMETERISATION: does the service-exposure inversion survive a")
    print("fixed converter-bias floor?  (verdict = ratio evaluated at 0.01 and 0.2 W/mm2)")
    print(f"    {'model':<12}{'rate':>9}{'area-model verdict':>26}"
          f"{'per-block verdict':>26}")
    for r in conv_models:
        for rate in SERVICE_RATES:
            d = r["per_rate"][str(rate)]
            print(f"    {r['model']:<12}{rate:>7.0f}/s"
                  f"{d['band_edge_verdicts']['area_model']['verdict']:>26}"
                  f"{d['band_edge_verdicts']['per_block_model']['verdict']:>26}")
    print()
    print()
    print("LATENCY HEADROOM (compute exposure): how wrong can the modelled latency be?")
    print("    (a factor k means the analog latency may be k times slower before "
          "leakage inverts the row)")
    print(f"    {'model':<12}{'baseline':<24}"
          + "".join(f"{format(r, 'g') + ' W/mm2':>16}" for r in DENSITIES))
    for r in headroom:
        cells = []
        for d in r["per_density"].values():
            k = d["latency_headroom_factor"]
            cells.append(f"{('none' if k is None else format(k, '.2f') + 'x'):>16}")
        print(f"    {r['model']:<12}{r['baseline']:<24}" + "".join(cells))
    print()
    print("ASYMPTOTIC ratio as leakage density -> infinity (static term dominates)")
    print(f"    {'model':<12}{'subject':<22}{'vs':<22}{'compute':>10}{'service':>10}")
    for r in asym:
        ce = r["compute_exposure"]["asymptotic_ratio_baseline_over_subject"]
        se = list(r["service_exposure"].values())[0]["asymptotic_ratio_baseline_over_subject"]
        print(f"    {r['model']:<12}{r['subject']:<22}{r['baseline']:<22}"
              f"{ce:>10.3f}{se:>10.3f}")
    print()
    print(f"wrote {out}  ({os.path.getsize(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
