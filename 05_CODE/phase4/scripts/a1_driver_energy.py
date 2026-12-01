"""Explicit driver-energy model for Phase-4 activation encodings.

Owner: Agent 1.  Every energy, latency and digital-control figure published in
`reports/phase4/02_ACTIVATION_ENCODING_COMPARISON.md` comes from this module.
The module is pure arithmetic (no torch, no model), so it is cheap to test and
fully reproducible.

Model (from the Phase-4 brief, task 4)
--------------------------------------
    E_dac(b)    = FoM_dac · 2^b
    E_bitserial = b · E_switch + b · E_accum
    E_pwm(T)    = E_driver_per_cycle · T
    E_time      = E_edge + E_jitter_penalty

One deliberate addition to the brief's formulae: every row driver, whatever the
encoding, must *assert a physical voltage on a row line*, and that costs
`E_switch = C_row · V_DD^2` per assertion.  The brief charges it to bit-serial
(b · E_switch) and to PWM (T cycles) but not to the multi-bit DAC, which would
make the DAC look ~10x cheaper than physics allows.  So:

    E_dac(b)    = FoM_dac · 2^b  +  1 · E_switch
    E_bitserial = b · E_switch  +  b · E_accum
    E_pwm(T)    = T · DUTY_MEAN · E_switch  +  T · E_accum
    E_time      = (1/2) · E_switch · (1 + (sigma_ref/sigma_t)^2)

The brief-pure variant (no line term for the DAC) is reported alongside under
`include_line_energy=False` so the effect of this one decision is visible rather
than buried; see `sensitivity_table()`.  The ranking does not change.

Geometry
--------
A crossbar computing y = x @ W.T with W (out, in) drives x onto *rows*: one row
driver per input element, `in` of them.  A single driver cannot drive a row that
spans 4864 columns (the line capacitance would be ~10 pF), so rows are tiled:
one driver instantiation per (input, column tile).  Ratios between encodings
are independent of the tiling factor; absolute numbers are not, so the tiling is
declared rather than buried.

Provenance of every constant is in CONSTANTS below; the tags are the contract
§2 tags.  Nothing here is VERIFIED: this is an ESTIMATED model built from
published converter figures plus declared assumptions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

# --------------------------------------------------------------------------- #
# Declared constants.  Change one and every published number changes with it.
# --------------------------------------------------------------------------- #
CONSTANTS: dict[str, dict] = {
    "FOM_DAC_J_PER_STEP": {
        "value": 5e-15,
        "units": "J per conversion-step",
        "tag": "ASSUMED",
        "basis": (
            "Walden figure of merit, FoM = P / (2^ENOB · f_s), the standard "
            "converter metric (Walden 1999; Murmann ADC/DAC survey trend). "
            "NOTE ON UNITS: 5 fJ/conv-step = 5e-15 J/step, not 5e-18. "
            "5 fJ/conv-step is mid-range for a >=4-bit converter clocked at "
            "hundreds of MHz, which is the regime a crossbar row driver runs in "
            "(one conversion per ~2 ns matvec cycle). The Phase-2 audit "
            "(reports/architecture_reconciliation/06_ANALOG_CIM_AUDIT.md §4) "
            "already uses 'Walden FoM, 2^bits scaling' for the same purpose."
        ),
    },
    "FOM_DAC_LOW_SPEED_J_PER_STEP": {
        "value": 1e-15,
        "units": "J per conversion-step",
        "tag": "ASSUMED",
        "basis": "Low-speed sensitivity bound: 1 fJ/step, achieved by slow "
                 "successive-approximation converters. Used only to test whether "
                 "conclusions survive a 5x cheaper DAC.",
    },
    "V_DD": {
        "value": 0.8,
        "units": "V",
        "tag": "ASSUMED",
        "basis": ".param VDD=0.8 in the audited K-8 netlist "
                 "(06_ANALOG_CIM_AUDIT §1.1), i.e. the supply this project has "
                 "already committed to.",
    },
    "C_ROW": {
        "value": 20e-15,
        "units": "F",
        "tag": "ASSUMED",
        "basis": "Lumped capacitance of one row-driver output driving a "
                 "128-column row segment: ~0.15 fF per accessed cell + wire. "
                 "Consistent in order of magnitude with the 0.5 fF bitline in "
                 "the audited K-8 netlist, scaled for a row rather than a line.",
    },
    "TILE_COLS": {
        "value": 128,
        "units": "columns per row-driver segment",
        "tag": "ASSUMED",
        "basis": "Sub-array width. Crossbar tiles of 128 columns are the "
                 "conventional choice for IR-drop and settling; the audit notes "
                 "that a 128-row line is already at the edge of acceptable drop.",
    },
    "E_ADD": {
        "value": 1e-15,
        "units": "J per 1-bit accumulate",
        "tag": "ASSUMED",
        "basis": "Energy of one bit-add in a 28 nm column accumulator "
                 "(~0.1-1 fJ/bit-op in published adder macros); upper end taken "
                 "so the digital side is not under-charged.",
    },
    "E_MIRROR_PER_PLANE": {
        "value": 0.5e-15,
        "units": "J per plane per column",
        "tag": "ASSUMED",
        "basis": "binary_weighted keeps b weighted current-mirror legs alive "
                 "for the integration window instead of switching them; charged "
                 "as a static-current term, ~4% of one row-switch energy.",
    },
    "CLOCK_HZ": {
        "value": 500e6,
        "units": "Hz",
        "tag": "ASSUMED",
        "basis": "Row-driver clock. 2 ns period: long enough for a row line of "
                 "20 fF driven by a ~1 kOhm driver to settle (tau = 20 ps), "
                 "short enough that a 512-token matvec is not latency-bound.",
    },
    "SIGMA_T_REF": {
        "value": 0.10,
        "units": "fraction of pulse width",
        "tag": "ASSUMED",
        "basis": "Reference jitter at which the time-domain driver is charged "
                 "one edge energy. Lower jitter costs power ~ 1/sigma^2 (cleaner "
                 "supply, higher bias current, longer delay line); the crossover "
                 "is placed at the loosest jitter tested so that the penalty is "
                 "never negative.",
    },
    "TAU_SETTLE_CYCLES": {
        "value": 1.0,
        "units": "clock cycles",
        "tag": "ASSUMED",
        "basis": "One clock cycle per conversion is assumed to cover DAC "
                 "settling plus row RC. Does not affect energy, only latency.",
    },
}

V_DD = CONSTANTS["V_DD"]["value"]
C_ROW = CONSTANTS["C_ROW"]["value"]
TILE_COLS = CONSTANTS["TILE_COLS"]["value"]
E_ADD = CONSTANTS["E_ADD"]["value"]
CLOCK_HZ = CONSTANTS["CLOCK_HZ"]["value"]
CLOCK_NS = 1e9 / CLOCK_HZ

#: One full 0 -> V -> 0 toggle of a row line.
E_SWITCH = C_ROW * V_DD**2
#: One rising edge only (time-domain pulse is asserted once, not toggled).
E_EDGE = 0.5 * C_ROW * V_DD**2
#: Expected fraction of a full toggle per PWM cycle, averaged over a uniformly
#: distributed activation value.  A duty-d stream drives the line high with
#: probability d and low with 1-d, so the transition probability per boundary is
#: 2d(1-d), and 2d(1-d) integrates to 1/2 over d in [0,1] on each boundary, with
#: two boundaries (rise and fall) per cycle -> mean 1.0 toggle per cycle.
DUTY_MEAN_TOGGLES = 1.0


def n_row_drivers(rows: int, cols: int, tile_cols: int = TILE_COLS) -> int:
    """Driver instantiations per matvec: one per (input, column tile)."""
    return int(rows) * int(math.ceil(cols / tile_cols))


def n_col_accumulators(cols: int) -> int:
    """One column accumulator / ADC input per output column."""
    return int(cols)


def dac_energy(bits: int, rows: int, cols: int, fom: float = None,
               include_line_energy: bool = True) -> dict:
    """multi_bit_dac: one b-bit conversion per row driver per matvec.

    The conversion is charged FoM · 2^b (brief formula).  The converted value
    still has to be asserted on the row line, so one line toggle is charged too
    when `include_line_energy` (the default); pass False to reproduce the
    brief-literal formula.
    """
    fom = CONSTANTS["FOM_DAC_J_PER_STEP"]["value"] if fom is None else fom
    conv = n_row_drivers(rows, cols)
    e_conv = conv * fom * (2**bits)
    e_line = conv * E_SWITCH if include_line_energy else 0.0
    # The column side still needs a b-bit accumulator to fold in the result.
    e_col = n_col_accumulators(cols) * bits * E_ADD
    out = _pack(conv, 1, e_conv + e_line, e_col, 0.0, bits, cols, rows)
    out["e_conversion_J"] = float(e_conv)
    out["e_line_J"] = float(e_line)
    return out


def bitserial_energy(bits: int, rows: int, cols: int, weighted: bool = False) -> dict:
    """bit_serial / binary_weighted: b binary planes, digital accumulation.

    Each plane is asserted on the row line (E_switch) and its column result is
    accumulated (E_accum).  No multi-level converter exists anywhere in the path.
    """
    conv = n_row_drivers(rows, cols) * bits
    e_row = conv * E_SWITCH
    e_col = n_col_accumulators(cols) * bits * E_ADD
    e_extra = (
        n_col_accumulators(cols) * bits * CONSTANTS["E_MIRROR_PER_PLANE"]["value"]
        if weighted else 0.0
    )
    out = _pack(conv, bits, e_row, e_col, e_extra, bits, cols, rows)
    out["n_accumulate_ops"] = n_col_accumulators(cols) * bits
    out["e_line_J"] = float(e_row)
    out["e_conversion_J"] = 0.0
    return out


def pwm_energy(cycles: int, rows: int, cols: int) -> dict:
    """pwm: one toggle per cycle per row driver, T cycles per matvec.

    Full-swing toggling every cycle would charge more line energy than any
    alternative at equal precision, so the duty-cycle average is charged: a
    PWM stream asserting a value at duty d moves the line through
    mean(2d, 2(1-d)) toggles per cycle, which is 1.0 in expectation over a
    uniformly distributed activation.  The count of conversions is still T, and
    that is what the logic and the timing pay for.
    """
    conv = n_row_drivers(rows, cols) * cycles
    e_row = conv * E_SWITCH * DUTY_MEAN_TOGGLES
    e_col = n_col_accumulators(cols) * cycles * E_ADD
    out = _pack(conv, cycles, e_row, e_col, 0.0, None, cols, rows)
    out["acc_width_bits"] = int(math.ceil(math.log2(cycles))) + int(
        math.ceil(math.log2(max(rows, 2)))
    )
    out["n_accumulate_ops"] = n_col_accumulators(cols) * cycles
    out["e_line_J"] = float(e_row)
    out["e_conversion_J"] = 0.0
    return out


def timedomain_energy(sigma_t: float, rows: int, cols: int) -> dict:
    """time_domain: one edge per row driver, plus a jitter-reduction penalty.

    The pulse is asserted once (rising edge only), so the switching term is
    E_edge = 1/2 C V^2, not a full toggle.  Holding jitter at sigma_t costs
    power that grows as (sigma_ref / sigma_t)^2: a cleaner supply, a higher
    bias current and a longer delay line all buy timing precision, and the
    standard first-order scaling for timing uncertainty in a delay line is
    ~1/sqrt(P), i.e. P ~ 1/sigma^2.
    """
    conv = n_row_drivers(rows, cols)
    e_edge = conv * E_EDGE
    ratio = CONSTANTS["SIGMA_T_REF"]["value"] / float(sigma_t)
    e_jit = e_edge * ratio**2
    rows_bits = int(math.ceil(math.log2(max(rows, 2))))
    out = _pack(conv, 1, e_edge, 0.0, e_jit, None, cols, rows)
    out["e_jitter_penalty_J"] = e_jit
    out["acc_width_bits"] = rows_bits + 8  # TDC output width + margin
    out["n_accumulate_ops"] = n_col_accumulators(cols)
    # The pulse is as long as it needs to be to resolve the value to the jitter
    # floor, so conversion latency scales as 1/sigma_t.
    out["latency_cycles"] = 1.0 + 0.1 / float(sigma_t)
    out["latency_ns"] = out["latency_cycles"] * CLOCK_NS
    out["e_conversion_J"] = 0.0
    out["e_line_J"] = float(e_edge)
    return out



def _pack(conv, n_planes, e_row, e_col, e_extra, bits, cols, rows) -> dict:
    total = e_row + e_col + e_extra
    # Accumulator width: log2(rows) partial sums already summed in the analog
    # domain, plus the code width, plus 1 guard bit.
    acc_w = int(math.ceil(math.log2(max(rows, 2)))) + (bits or 0) + 1
    return {
        "conversions_per_matvec": int(conv),
        "planes_or_cycles": int(n_planes),
        "rows_per_pass": int(rows),
        "row_segments_per_pass": n_row_drivers(rows, cols),
        "e_row_drive_J": float(e_row),
        "e_column_accum_J": float(e_col),
        "e_extra_J": float(e_extra),
        "e_total_J": float(total),
        "latency_cycles": float(n_planes) * CONSTANTS["TAU_SETTLE_CYCLES"]["value"],
        "latency_ns": float(n_planes) * CONSTANTS["TAU_SETTLE_CYCLES"]["value"] * CLOCK_NS,
        "acc_width_bits": acc_w,
        "n_accumulate_ops": int(n_col_accumulators(cols)),
        "fom_J_per_step": CONSTANTS["FOM_DAC_J_PER_STEP"]["value"],
    }


# --------------------------------------------------------------------------- #
# The shapes that matter: the two FFN matvec geometries.
# --------------------------------------------------------------------------- #
SHAPES: dict[str, tuple[int, int]] = {
    "gate_proj": (896, 4864),   # (in, out) -> rows, cols
    "up_proj": (896, 4864),
    "down_proj": (4864, 896),
}

ENCODINGS = ("multi_bit_dac", "bit_serial", "binary_weighted", "pwm", "time_domain")


def energy_row(encoding: str, setting, shape: tuple[int, int], fom: float = None,
               include_line_energy: bool = True) -> dict:
    """Energy/latency/control cost for one encoding setting on one matvec shape."""
    rows, cols = shape
    if encoding == "multi_bit_dac":
        return dac_energy(int(setting), rows, cols, fom=fom,
                          include_line_energy=include_line_energy)
    if encoding == "bit_serial":
        return bitserial_energy(int(setting), rows, cols, weighted=False)
    if encoding == "binary_weighted":
        return bitserial_energy(int(setting), rows, cols, weighted=True)
    if encoding == "pwm":
        return pwm_energy(int(setting), rows, cols)
    if encoding == "time_domain":
        return timedomain_energy(float(setting), rows, cols)
    raise ValueError(f"unknown encoding {encoding!r}")


def ffn_layer_energy(encoding: str, setting, fom: float = None,
                     include_line_energy: bool = True) -> dict:
    """Gate + up + down, the three matvecs of one FFN layer."""
    parts = {k: energy_row(encoding, setting, v, fom=fom,
                           include_line_energy=include_line_energy)
             for k, v in SHAPES.items()}
    total = sum(p["e_total_J"] for p in parts.values())
    return {
        "per_matvec": parts,
        "e_layer_J": float(total),
        "conversions_per_layer": int(sum(p["conversions_per_matvec"] for p in parts.values())),
        "latency_layer_ns": float(sum(p["latency_ns"] for p in parts.values())),
        "acc_width_bits_max": int(max(p["acc_width_bits"] for p in parts.values())),
    }


def model_energy(encoding: str, setting, n_layers: int = 24, fom: float = None,
                 include_line_energy: bool = True) -> dict:
    """All 24 FFN layers of Qwen2.5-0.5B (contract §1)."""
    one = ffn_layer_energy(encoding, setting, fom=fom,
                           include_line_energy=include_line_energy)
    return {
        "e_model_J": one["e_layer_J"] * n_layers,
        "conversions_per_model": one["conversions_per_layer"] * n_layers,
        "latency_ns": one["latency_layer_ns"],  # layers are sequential
    }


def sensitivity_table() -> dict:
    """Does the ranking survive a 5x cheaper DAC, and does it depend on charging
    the DAC for driving the row line?

    Two axes, so the reader can see which conclusions are model artefacts:
      * FoM = 5 fJ/step (default) vs 1 fJ/step (5x cheaper converter)
      * DAC charged the line toggle (default) vs not (brief-literal formula)
    """
    out: dict = {}
    for fom_name, fom in (
        ("fom_5fJ", CONSTANTS["FOM_DAC_J_PER_STEP"]["value"]),
        ("fom_1fJ", CONSTANTS["FOM_DAC_LOW_SPEED_J_PER_STEP"]["value"]),
    ):
        for line_name, line in (("with_line", True), ("brief_literal", False)):
            row = {}
            for b in (4, 6, 8, 10, 12):
                d = ffn_layer_energy("multi_bit_dac", b, fom=fom,
                                     include_line_energy=line)["e_layer_J"]
                s = ffn_layer_energy("bit_serial", b)["e_layer_J"]
                row[f"b{b}"] = {
                    "dac_J": d,
                    "bitserial_J": s,
                    "ratio_dac_over_bitserial": d / s,
                }
            out[f"{fom_name}__{line_name}"] = row
    return out


def pareto_points(dpi: dict) -> list[dict]:
    """Points for the energy/accuracy Pareto front.

    `dpi` maps a setting key to (encoding, setting, sqnr_db).  Kept separate from
    the measured data so this module stays model-only.
    """
    pts = []
    for key, (enc, setting, sqnr) in dpi.items():
        if isinstance(sqnr, str):
            continue
        e = ffn_layer_energy(enc, setting)["e_layer_J"]
        conv = sum(p["conversions_per_matvec"]
                   for p in ffn_layer_energy(enc, setting)["per_matvec"].values())
        pts.append({"key": key, "encoding": enc, "setting": setting,
                    "sqnr_db": sqnr, "e_layer_J": e,
                    "conversions_per_layer": conv})
    pts.sort(key=lambda p: p["e_layer_J"])
    front: list[dict] = []
    best = -math.inf
    for p in pts:
        if p["sqnr_db"] > best:
            best = p["sqnr_db"]
            front.append(dict(p))
    return front


def crossover_c_row(bits: int, rows: int = 896, cols: int = 4864) -> dict:
    """The row capacitance below which bit-serial beats a b-bit DAC.

    Solve `E_dac(b) == E_bitserial(b)` for C_row.  Above this capacitance the
    multi-bit DAC wins, because bit-serial asserts the line b times and the DAC
    asserts it once.  Below it the DAC's 2^b conversion term dominates and
    bit-serial wins.  Reporting the crossover makes the conclusion falsifiable:
    if the real C_row were smaller than this number, the recommendation flips.
    """
    conv = n_row_drivers(rows, cols)
    ncol = n_col_accumulators(cols)
    fom = CONSTANTS["FOM_DAC_J_PER_STEP"]["value"]
    vdd2 = V_DD**2
    # dac:  conv*(fom*2^b + C*V^2)      + ncol*b*E_ADD
    # bs :  conv*b*C*V^2                + ncol*b*E_ADD
    # equal -> conv*fom*2^b = conv*(b-1)*C*V^2
    c = fom * (2**bits) / ((bits - 1) * vdd2)
    return {
        "bits": bits,
        "c_row_crossover_F": c,
        "c_row_crossover_fF": c * 1e15,
        "current_c_row_fF": C_ROW * 1e15,
        "dac_wins_at_current": C_ROW > c,
    }


def crossover_table() -> dict:
    return {b: crossover_c_row(b) for b in (4, 6, 8, 10, 12)}


def throughput(encoding: str, setting, n_layers: int = 24,
               matvecs_per_layer: int = 3, fom: float = None) -> dict:
    """Tokens/s at batch 1, and the energy per token.

    Whether the extra latency of bit-serial or PWM matters is not a matter of
    taste: at batch 1 a token costs `n_layers * matvecs_per_layer` sequential
    matvecs, so the encoding's per-matvec latency sets a hard ceiling on token
    rate.  If that ceiling is far above the target, latency is free and only
    energy counts.
    """
    lat = ffn_layer_energy(encoding, setting, fom=fom)["latency_layer_ns"]
    e = ffn_layer_energy(encoding, setting, fom=fom)["e_layer_J"]
    per_token_ns = lat * n_layers
    return {
        "latency_per_matvec_ns": lat / matvecs_per_layer,
        "latency_per_token_ns": per_token_ns,
        "max_tokens_per_s_batch1": 1e9 / per_token_ns if per_token_ns > 0 else float("inf"),
        "e_ffn_per_token_J": e * n_layers,
    }


def constants_block() -> dict:
    return {k: dict(v) for k, v in CONSTANTS.items()}


def derived_block() -> dict:
    return {
        "E_SWITCH_J": E_SWITCH,
        "E_EDGE_J": E_EDGE,
        "CLOCK_NS": CLOCK_NS,
        "E_dac_8b_per_conversion_J": CONSTANTS["FOM_DAC_J_PER_STEP"]["value"] * 256,
        "E_bitserial_8b_per_driver_J": 8 * (E_SWITCH + E_ADD),
        "crossover": crossover_table(),
    }


def self_check() -> None:
    """Guard the unit conventions this model depends on.

    A single wrong exponent here silently inverts the whole conclusion, which is
    exactly what happened once during development (5e-18 was written for
    '5 fJ/step').  These assertions are cheap and they encode the units, not a
    result.
    """
    fom = CONSTANTS["FOM_DAC_J_PER_STEP"]["value"]
    assert 1e-16 <= fom <= 1e-13, f"FoM {fom} is not a plausible fJ-range per-step energy"
    assert abs(C_ROW) > 0 and abs(V_DD) > 0
    assert abs(E_SWITCH - C_ROW * V_DD**2) < 1e-30
    # An 8-bit conversion must cost more than a 4-bit one, monotonically.
    e = [dac_energy(b, 896, 4864)["e_total_J"] for b in (4, 6, 8, 10, 12)]
    assert all(a < b for a, b in zip(e, e[1:])), "DAC energy not monotone in bits"
    # Which of DAC / bit-serial wins must be *derived* from C_row, not asserted:
    # bit-serial asserts the line b times, the DAC once, so the two cross over at
    # a definite row capacitance.  Checking the crossover is checked, rather than
    # checking a preferred answer, is what keeps this model honest.
    for b in (4, 6, 8, 10, 12):
        c = crossover_c_row(b)["c_row_crossover_F"]
        dac = dac_energy(b, 896, 4864)["e_total_J"]
        bs = bitserial_energy(b, 896, 4864)["e_total_J"]
        assert (dac < bs) == (C_ROW > c), f"crossover inconsistent at b={b}"


self_check()


if __name__ == "__main__":
    import json

    settings = {
        "multi_bit_dac": [4, 6, 8, 10, 12],
        "bit_serial": [4, 6, 8, 10, 12],
        "binary_weighted": [4, 6, 8, 10, 12],
        "pwm": [16, 32, 64, 128],
        "time_domain": [0.01, 0.03, 0.10],
    }
    print(json.dumps(
        {
            "constants": constants_block(),
            "derived": derived_block(),
            "per_setting": {
                enc: {str(s): ffn_layer_energy(enc, s) for s in settings[enc]}
                for enc in ENCODINGS
            },
            "sensitivity": sensitivity_table(),
        },
        indent=2,
    ))
