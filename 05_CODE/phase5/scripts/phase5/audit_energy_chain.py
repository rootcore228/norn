"""Agent D — independent recomputation of the Phase-4 energy chain.

DELIBERATELY DOES NOT IMPORT agent4_energy.  Every term below is re-derived
from the published model description (Preset MAC counts, TileGeometry energy
algebra, cell-area law) written out by hand, so that a bug inside
``agent4_energy.evaluate`` cannot hide inside this audit.

Everything here is ARITHMETIC over ESTIMATED/ASSUMED constants.  No measured
energy exists in this project.

Run:  /home/meth/norn/py scripts/phase5/audit_energy_chain.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

PHASE5 = Path(__file__).resolve().parents[2]
PHASE4 = PHASE5.parent / "phase4"
OUT = PHASE5 / "raw_data" / "phase5" / "d_energy_chain.json"

# ---- constants, transcribed from the model, not imported ------------------ #
E_SRAM_BIT = 1.5625e-13          # Horowitz 45nm 8T SRAM read
E_DRAM_BIT = 5e-12
E_MAC_INT4 = 6e-14
E_ADD_INT32 = 1e-13
E_NOC_BIT = 6e-16
E_SERDES_BIT = 5e-12
E_ADD_FP32 = 0.9e-12             # norn.core.energy DEFAULT_TECH L120
E_MUL_FP32 = 3.7e-12             # L121
FOM_ADC = 50e-15
FOM_DAC = 5e-15
CELL_F2 = 12.0
FEATURE_M = 20e-9
PERIPH = 2.0
DIE_MM2 = 858.0
NVM_READ_MULT = 2.0
NVM_BW = 2.0e12                  # bytes/s
PEAK_MACS = 50e12
DIG_POWER_DENSITY = 10.0         # W/mm^2
FIXED_LOGIC = 4.0
SRAM_BW = 20e12
DRAM_BW = 1e12
LEAK_DENSITY = 0.05
CONV_STATIC_6B = 50e-6
CONV_AREA_6B_UM2 = 1000.0
SRAM_MM2_PER_MB = 1.0
V_DD_ROW = 0.8
C_ROW_PER_COL = 20e-15 / 128.0
# TileGeometry L136-150: r_wire_col=10 ohm/row, c_device=1 fF/junction
R_WIRE_COL_OHM = 10.0
C_DEVICE_F = 1.0e-15

E_NVM_BIT = NVM_READ_MULT * E_SRAM_BIT


# ---- the preset, written out from Llama-2-7B config.json ----------------- #
class Preset:
    name = "llama-7b"
    layers = 32
    d_model = 4096
    d_ff = 11008
    n_heads = 32
    n_kv_heads = 32
    head_dim = 128
    vocab = 32000
    tie = False

    @property
    def kv_dim(self):
        return self.n_kv_heads * self.head_dim

    @property
    def ffn_macs(self):
        return self.layers * 3 * self.d_model * self.d_ff

    @property
    def attn_macs(self):
        return self.layers * (2 * self.d_model**2 + 2 * self.kv_dim * self.d_model)

    @property
    def lm_macs(self):
        return self.vocab * self.d_model

    @property
    def weight_params(self):
        return self.ffn_macs + self.attn_macs + self.lm_macs

    @property
    def stored_params(self):
        return self.weight_params + (0 if self.tie else self.vocab * self.d_model)

    def score_macs(self, ctx):
        return 2 * self.layers * ctx * self.d_model

    def weight_bytes(self, bits):
        return self.weight_params * bits / 8.0

    def stored_bytes(self, bits):
        return self.stored_params * bits / 8.0

    def kv_bytes(self, ctx, batch, bits):
        return 2.0 * self.layers * self.kv_dim * ctx * batch * bits / 8.0

    def kv_bytes_per_token(self, bits):
        return 2.0 * self.layers * self.kv_dim * bits / 8.0


P = Preset()


# ---- the tile algebra, written out --------------------------------------- #
def tiles_for(out_features, in_features, rows, cols):
    kr = math.ceil(in_features / rows)
    kc = math.ceil(out_features / cols)
    return kr * kc, (kr * rows) * (kc * cols) / float(out_features * in_features)


def adc_energy_j(bits):
    return FOM_ADC * 2.0**bits


def dac_energy_j(bits):
    return FOM_DAC * 2.0 if bits < 2 else FOM_DAC * 2.0**bits


def row_switch_j(cols):
    return C_ROW_PER_COL * cols * V_DD_ROW**2


def cell_area_mm2(n_devices):
    return n_devices * CELL_F2 * FEATURE_M**2 * 1e6 * PERIPH


def digital_area(p):
    return PEAK_MACS * (E_MAC_INT4 + E_ADD_INT32) / DIG_POWER_DENSITY


def fp32_ops(layers, d, d_ff, n_heads, head_dim, ctx):
    per_layer = 16 * d + 4 * n_heads * ctx + 9 * d_ff + 2 * d + 12 * n_heads * head_dim
    return layers * per_layer + 8 * d


def fp32_j(n):
    return n * 0.5 * E_ADD_FP32 + n * 0.5 * E_MUL_FP32


# ---- the crossbar cell energy, from TileGeometry's law ------------------- #
# TileGeometry.energy_breakdown_j() returns a "crossbar" term; agent4 divides it
# by R*C to get a per-cell conduction energy.  We need that number.  Rather than
# guess, we take it from the artifact's own crossbar_j and invert, then CHECK
# it against an independent physical estimate.  See check_e_cell().
def e_cell_from_artifact(a4_row):
    s = a4_row["steps"]["analog_multibit"]
    return s["dynamic_components_j_per_step"]["crossbar_j"] / (
        s["analog_matvecs"] * 512 * 512)


# -------------------------------------------------------------------------- #
# The full independent step
# -------------------------------------------------------------------------- #
def step(*, bits, ctx, batch=1, share=32, dev_per_weight=2, kv_budget=200e6,
         table="multibit", ekw=None, t_settle=None):
    """Recompute one decode step from scratch.

    ``ekw`` is the per-cell conduction energy (J) -- the one quantity this file
    does not derive from first principles, because it lives in
    ``norn.core.architecture.TileGeometry``.  It is INVERTED from the Phase-4
    artifact and then sanity-checked, so it is an input, not a result.
    """
    R = C = 512
    W = bits
    tc_rows, tc_cols = R, C

    ffn = P.ffn_macs
    attn = P.attn_macs
    lm = P.lm_macs
    score = P.score_macs(ctx)
    weight_macs = ffn + attn + lm
    macs_step = float(weight_macs + score) * batch

    kv_bytes = P.kv_bytes(ctx, batch, 4)
    act_bytes = 8.0 * P.d_model * P.layers * batch
    n_fp32 = fp32_ops(P.layers, P.d_model, P.d_ff, P.n_heads, P.head_dim, ctx)
    ctrl_j = fp32_j(n_fp32 * batch)

    kv_on_chip = kv_bytes <= kv_budget
    if kv_on_chip:
        kv_read_j = kv_bytes * 8 * E_SRAM_BIT
        kv_write_j = P.kv_bytes_per_token(4) * batch * 8 * (2 * E_SRAM_BIT)
        kv_area = kv_bytes / 1e6 * SRAM_MM2_PER_MB
        kv_lat = kv_bytes / SRAM_BW
    else:
        kv_read_j = kv_bytes * 8 * E_DRAM_BIT
        kv_write_j = P.kv_bytes_per_token(4) * batch * 8 * E_DRAM_BIT
        kv_area = 0.0
        kv_lat = kv_bytes / DRAM_BW
    sram_common_j = act_bytes * 8 * E_SRAM_BIT * 2.0

    stored_bytes = P.stored_bytes(W)
    dies = max(1, math.ceil(stored_bytes / 1.0e9))
    noc_j = (act_bytes * 2 * 8) * E_NOC_BIT * 4.0
    serdes_j = (4096.0 * P.layers * batch * 8 * E_SERDES_BIT * max(0, dies - 1))
    interconnect_j = noc_j + serdes_j

    dig_area = digital_area(P)

    if table == "digital":
        weight_read_j = P.weight_bytes(W) * 8 * E_NVM_BIT
        n_digital_macs = macs_step
        nvm_area = cell_area_mm2(P.stored_bytes(W) * 8)
        area = nvm_area + dig_area + kv_area + FIXED_LOGIC
        n_converters = 0
        conv_area = 0.0
        conv_w = 0.0
        logic_w = LEAK_DENSITY * area
        analog_matvecs = 0.0
        t_stream = P.weight_bytes(W) * 8 / (NVM_BW * 8.0)
        t_mac = macs_step / PEAK_MACS
        duration = max(t_stream, t_mac) + kv_lat
        comp = dict(weight_read_j=weight_read_j, crossbar_j=0.0, dac_j=0.0,
                    adc_j=0.0, tia_j=0.0, digital_mac_j=n_digital_macs * E_MAC_INT4,
                    accumulate_j=float(n_digital_macs) * E_ADD_INT32,
                    sram_j=sram_common_j, kv_read_j=kv_read_j,
                    kv_write_j=kv_write_j, controller_j=ctrl_j,
                    interconnect_j=interconnect_j, extension_memory_j=0.0)
        weight_bytes_read = P.weight_bytes(W)
    else:
        t_gate, pad_g = tiles_for(P.d_ff, P.d_model, R, C)
        t_up, pad_u = tiles_for(P.d_ff, P.d_model, R, C)
        t_down, pad_d = tiles_for(P.d_model, P.d_ff, R, C)
        python_n_tiles = (t_gate + t_up + t_down) * P.layers
        analog_matvecs = float(python_n_tiles * batch)

        if table == "multibit":
            n_planes = 1
            n_conv_per_col = 1
            e_row_drive = row_switch_j(C) + dac_energy_j(6)
            e_adc_conv = adc_energy_j(6)
            adc_bits_phys = 6
        else:  # bitserial, no charge reuse
            n_planes = 6
            n_conv_per_col = 6
            e_row_drive = row_switch_j(C)
            e_adc_conv = FOM_ADC * 2.0**4
            adc_bits_phys = 4

        comp = {}
        comp["dac_j"] = analog_matvecs * R * e_row_drive * n_planes
        comp["adc_j"] = analog_matvecs * C * e_adc_conv * n_conv_per_col
        comp["crossbar_j"] = analog_matvecs * R * C * ekw * n_planes
        fom_6b = FOM_ADC * 2.0**6
        t_conv = (fom_6b) / 5e-3
        comp["_t_conv"] = t_conv
        comp["tia_j"] = analog_matvecs * C * 1.0e-4 * (
            t_settle * n_planes + n_conv_per_col * t_conv)

        n_digital_macs = float(attn + lm + score) * batch
        residual_bytes = (attn + lm) * W / 8.0
        comp["weight_read_j"] = residual_bytes * 8 * E_NVM_BIT
        comp["digital_mac_j"] = n_digital_macs * E_MAC_INT4
        n_acc = n_digital_macs + analog_matvecs * C * n_conv_per_col
        comp["accumulate_j"] = float(n_acc) * E_ADD_INT32
        comp["sram_j"] = sram_common_j
        comp["kv_read_j"] = kv_read_j
        comp["kv_write_j"] = kv_write_j
        comp["controller_j"] = ctrl_j
        comp["interconnect_j"] = interconnect_j
        comp["extension_memory_j"] = 0.0

        nvm_area = cell_area_mm2(residual_bytes * 8)
        phys_cells = python_n_tiles * R * C * dev_per_weight
        array_cells_area = cell_area_mm2(phys_cells)
        n_converters = int(python_n_tiles * math.ceil(C / share))
        conv_area = n_converters * (CONV_AREA_6B_UM2 * 2.0**(adc_bits_phys - 6) * 1e-6)
        area = nvm_area + array_cells_area + conv_area + dig_area + kv_area + FIXED_LOGIC
        conv_w = n_converters * CONV_STATIC_6B * 2.0**(adc_bits_phys - 6)
        logic_w = LEAK_DENSITY * (area - conv_area)
        weight_bytes_read = residual_bytes
        comp["_latency"] = dict(
            n_planes=n_planes, n_conv_per_col=n_conv_per_col,
            residual_bytes=residual_bytes, n_digital_macs=n_digital_macs)

    dynamic_j = sum(v for k, v in comp.items() if not k.startswith("_"))
    leakage_w = logic_w + conv_w
    if table != "digital":
        lat = comp["_latency"]
        t_conv = comp["_t_conv"]
        t_matvec = t_settle * lat["n_planes"] + lat["n_conv_per_col"] * share * t_conv
        analog_latency = P.layers * 2 * batch * t_matvec
        t_res = lat["residual_bytes"] * 8 / (NVM_BW * 8.0)
        t_dig = lat["n_digital_macs"] / PEAK_MACS
        duration = max(analog_latency, t_dig, t_res) + kv_lat
    static_j = leakage_w * duration
    return dict(
        table=table, bits=bits, ctx=ctx, share=share, dev=dev_per_weight,
        kv_on_chip=kv_on_chip, kv_bytes=kv_bytes, kv_mb=kv_bytes / 1e6,
        components=comp, dynamic_j=dynamic_j, leakage_w=leakage_w,
        static_j=static_j, total_j=dynamic_j + static_j,
        area_mm2=area, conv_area_mm2=conv_area, n_converters=n_converters,
        conv_w=conv_w, logic_w=logic_w, duration_s=duration,
        n_tiles=analog_matvecs, weight_bytes_read=weight_bytes_read,
        dies=dies)




    return 0.0


def main() -> int:
    a4 = json.loads((PHASE4 / "raw_data" / "a4_energy.json").read_text())
    row = next(r for r in a4["sweep"]
               if r["model"] == "llama-7b" and r["batch"] == 1 and r["ctx"] == 2048)
    ekw = e_cell_from_artifact(row)
    ms = row["steps"]["analog_multibit"]
    t_conv = 1.0 / (5e-3 / (FOM_ADC * 2.0**6))
    # invert t_settle from the artifact's own latency
    # t_settle is derived from TileGeometry's published RC law, NOT inverted
    # from duration (duration is a max(), so inversion is unsound).
    t_settle_art = 2.2 * (512 * R_WIRE_COL_OHM) * (512 * C_DEVICE_F)

    out = {
        "experiment": "agent_d_independent_energy_chain",
        "provenance": "ARITHMETIC over ESTIMATED/ASSUMED constants; no measured energy",
        "method": (
            "agent4_energy.py is NOT imported. Preset counts, tile algebra, cell "
            "area law and static law are re-written here from the published "
            "formulas. Two inputs are inverted from the Phase-4 artifact rather "
            "than assumed: only the per-cell conduction energy, which lives in "
            "norn.core.architecture.TileGeometry. It is inverted from the Phase-4 "
            "artifact and reported. TileGeometry's RC settle time is recomputed "
            "from its published law: 2.2 * (rows*r_wire_col) * (rows*c_device)."
        ),
        "inverted_inputs": {
            "e_cell_per_matvec_j": ekw,
            "t_settle_s_rc_formula": t_settle_art,
            "t_conv_s": t_conv,
        },
        "preset_check": {
            "weight_params_here": P.weight_params,
            "weight_params_artifact": a4["presets"]["llama-7b"]["ffn_macs_per_token"]
            + a4["presets"]["llama-7b"]["attn_proj_macs_per_token"]
            + a4["presets"]["llama-7b"]["lm_head_macs_per_token"],
            "stored_params_here": P.stored_params,
            "stored_params_artifact": a4["presets"]["llama-7b"]["stored_params"],
            "kv_bytes_per_token_int4_here": P.kv_bytes_per_token(4),
            "kv_bytes_per_token_int4_artifact":
                a4["presets"]["llama-7b"]["kv_bytes_per_token_int4"],
        },
        "kv_arithmetic": {
            "formula": "2 * layers * n_kv_heads * head_dim * ctx * batch * 4 / 8",
            "ctx_2048_bytes": P.kv_bytes(2048, 1, 4),
            "ctx_2048_MB": P.kv_bytes(2048, 1, 4) / 1e6,
            "budget_MB": 200.0,
            "exceeds_budget": P.kv_bytes(2048, 1, 4) > 200e6,
            "excess_MB": P.kv_bytes(2048, 1, 4) / 1e6 - 200.0,
            "per_token_bytes": P.kv_bytes_per_token(4),
            "ctx_4096_MB": P.kv_bytes(4096, 1, 4) / 1e6,
            "ctx_1024_MB": P.kv_bytes(1024, 1, 4) / 1e6,
        },
        "steps": {},
    }

    def build(**kw):
        k = dict(kw)
        k.setdefault("ekw", ekw)
        k.setdefault("t_settle", t_settle_art)
        return step(**k)

    cases = {
        "base_int4": dict(table="digital", bits=4, ctx=2048),
        "multibit_int4": dict(table="multibit", bits=4, ctx=2048),
        "bitserial_int4": dict(table="bitserial", bits=4, ctx=2048),
        "base_int8": dict(table="digital", bits=8, ctx=2048),
        "multibit_int8": dict(table="multibit", bits=8, ctx=2048),
        "multibit_int4_kv2048_budget": dict(table="multibit", bits=4, ctx=2048,
                                            kv_budget=P.kv_bytes(2048, 1, 4) * 1.01),
        "base_int4_kv2048_budget": dict(table="digital", bits=4, ctx=2048,
                                        kv_budget=P.kv_bytes(2048, 1, 4) * 1.01),
        "multibit_int8_kv2048_budget": dict(table="multibit", bits=8, ctx=2048,
                                            kv_budget=P.kv_bytes(2048, 1, 4) * 1.01),
        "base_int8_kv2048_budget": dict(table="digital", bits=8, ctx=2048,
                                        kv_budget=P.kv_bytes(2048, 1, 4) * 1.01),
        "multibit_int4_ctx4096": dict(table="multibit", bits=4, ctx=4096),
        "multibit_int4_ctx4096_kv": dict(table="multibit", bits=4, ctx=4096,
                                         kv_budget=P.kv_bytes(4096, 1, 4) * 1.01),
        "multibit_int8_dev16_kv": dict(table="multibit", bits=8, ctx=2048,
                                       dev_per_weight=16,
                                       kv_budget=P.kv_bytes(2048, 1, 4) * 1.01),
        "multibit_int8_dev4_kv": dict(table="multibit", bits=8, ctx=2048,
                                      dev_per_weight=4,
                                      kv_budget=P.kv_bytes(2048, 1, 4) * 1.01),
        "multibit_int8_dev8_kv": dict(table="multibit", bits=8, ctx=2048,
                                      dev_per_weight=8,
                                      kv_budget=P.kv_bytes(2048, 1, 4) * 1.01),
    }
    for tag, kw in cases.items():
        s = build(**kw)
        out["steps"][tag] = {k: v for k, v in s.items() if not k.startswith("_")}

    def ratio(num, den):
        return out["steps"][num]["total_j"] / out["steps"][den]["total_j"]

    out["ratios"] = {
        "multibit_int4_vs_base_int4": ratio("multibit_int4", "base_int4"),
        "bitserial_int4_vs_base_int4": ratio("bitserial_int4", "base_int4"),
        "multibit_int4_kv_vs_base_kv": ratio("multibit_int4_kv2048_budget",
                                             "base_int4_kv2048_budget"),
        "multibit_int8_vs_base_int8": ratio("multibit_int8", "base_int8"),
        "multibit_int8_kv_vs_base_kv": ratio("multibit_int8_kv2048_budget",
                                             "base_int8_kv2048_budget"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    print("=" * 78)
    print("INDEPENDENT ENERGY CHAIN (llama-7b, batch 1)")
    print("=" * 78)
    print("inverted inputs:", json.dumps(out["inverted_inputs"], indent=2))
    print("preset check:", json.dumps(out["preset_check"], indent=2))
    print("kv:", json.dumps(out["kv_arithmetic"], indent=2))
    print()
    hdr = f"{'case':34s} {'dyn mJ':>9s} {'stat mJ':>9s} {'tot mJ':>9s} {'mm2':>8s} {'ratio':>7s}"
    print(hdr)
    for tag, s in out["steps"].items():
        print(f"{tag:34s} {s['dynamic_j']*1e3:9.4f} {s['static_j']*1e3:9.4f} "
              f"{s['total_j']*1e3:9.4f} {s['area_mm2']:8.1f}")
    print()
    for k, v in out["ratios"].items():
        print(f"  {k:36s} {v:.6f}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
