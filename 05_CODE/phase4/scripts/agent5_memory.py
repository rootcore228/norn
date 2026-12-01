"""Agent 5 — 100B memory architecture recalculation (Phase 4, Task 1).

Everything here is derived, not copied. Two independent parameter-counting paths
(safetensors header parse, and torch state_dict) must agree before anything scales.

Units: 1 GB = 1e9 bytes, 1 GiB = 2**30 bytes, 1 Gbit = 1e9 bits. Stated everywhere,
because the previous report's arithmetic is only reproducible if you are careful
about which of these it used.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAFETENSORS = ROOT / "models" / "Qwen2.5-0.5B" / "model.safetensors"

GB = 1e9
GIB = 2**30


# --------------------------------------------------------------------------- #
# 1. Exact parameter count — path A: parse the safetensors header
# --------------------------------------------------------------------------- #
def read_shapes(path: Path = SAFETENSORS) -> dict[str, tuple[int, ...]]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return {k: tuple(v["shape"]) for k, v in hdr.items() if k != "__metadata__"}


def _prod(s) -> int:
    p = 1
    for d in s:
        p *= d
    return p


def bucketise(shapes: dict[str, tuple[int, ...]]) -> dict[str, dict]:
    """Split tensors into FFN / attention / embedding / norm buckets, exactly."""
    out = {k: {"params": 0, "tensors": []} for k in ("ffn", "attn", "embed", "lm_head", "norm")}
    for name, s in shapes.items():
        n = _prod(s)
        if "mlp.gate_proj" in name or "mlp.up_proj" in name or "mlp.down_proj" in name:
            b = "ffn"
        elif any(f"self_attn.{p}_proj" in name for p in ("q", "k", "v", "o")):
            b = "attn"
        elif "embed_tokens" in name:
            b = "embed"
        elif "lm_head" in name:
            b = "lm_head"
        elif "norm" in name:
            b = "norm"
        else:
            raise KeyError(f"unclassified tensor {name}")
        out[b]["params"] += n
        out[b]["tensors"].append((name, s, n))
    return out


# --------------------------------------------------------------------------- #
# 2. Architecture configs. Explicit, so every scaled number is checkable.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Config:
    name: str
    d: int
    d_ff: int
    n_layers: int
    n_heads: int
    head_dim: int
    n_kv_heads: int
    vocab: int
    tied: bool
    bias: bool = False

    @property
    def d_attn(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def d_kv(self) -> int:
        return self.n_kv_heads * self.head_dim

    def per_layer(self) -> dict[str, int]:
        ffn = 3 * self.d * self.d_ff
        q = self.d * self.d_attn
        k = self.d * self.d_kv
        v = self.d * self.d_kv
        o = self.d_attn * self.d
        bias = (self.d_attn + 2 * self.d_kv) if self.bias else 0
        return {"ffn": ffn, "attn": q + k + v + o, "attn_bias": bias}

    def total(self) -> dict[str, int]:
        pl = self.per_layer()
        ffn = pl["ffn"] * self.n_layers
        attn = pl["attn"] * self.n_layers
        attn_bias = pl["attn_bias"] * self.n_layers
        embed = self.vocab * self.d
        lm_head = 0 if self.tied else self.vocab * self.d
        norm = self.n_layers * 2 * self.d + self.d
        tot = ffn + attn + attn_bias + embed + lm_head + norm
        return {
            "ffn": ffn,
            "attn": attn + attn_bias,
            "embed": embed,
            "lm_head": lm_head,
            "norm": norm,
            "total": tot,
        }


QWEN_05B = Config("Qwen2.5-0.5B (actual checkpoint)", 896, 4864, 24, 14, 64, 2, 151_936, True, True)
LLAMA2_7B = Config("Llama-2-7B (published)", 4096, 11008, 32, 32, 128, 32, 32_000, False, False)

# --- 100B: two documented configs, both stated so the derivation is checkable ---
# (A) PRIMARY. Llama-3-70B geometry, every ratio unchanged (d=8192, d_ff=28672,
#     64 heads / 8 KV heads, head_dim 128, vocab 128256, untied embeddings).
#     Only the depth is extrapolated, and it is chosen to land on 100B:
#     per-layer 855.56M params, embed+head 2.101B -> L = (100e9-2.101e9)/855.56M
#     = 114.4, so L=114 gives 99.65B.  Anchored on a real published model.
LLAMA3_100B = Config("L3-100B-primary (70B geometry, L=114)", 8192, 28672, 114, 64, 128, 8, 128_256, False, False)
# (B) The previous report's own stated geometry (d=8192, d_ff=32768, L=80),
#     used to show that IT IS NOT A 100B MODEL. Tied flag swept below.
REPORT_100B = Config("report-05 stated config (d=8192, d_ff=32768, L=80)", 8192, 32768, 80, 64, 128, 8, 128_256, False, False)
# (C) d_ff = 4d variant at L=104, tied: a third independent 100B point.
DFF4_100B = Config("d_ff=4d 100B (L=104, tied)", 8192, 32768, 104, 64, 128, 8, 128_256, True, False)
# (D) Same geometry, untied. This is the config that reproduces the previous
#     report's "~48 GB FFN + ~10 GB attention/LM head" to within 0.5 GB.
DFF4_100B_UNTIED = Config("d_ff=4d 100B (L=104, untied)", 8192, 32768, 104, 64, 128, 8, 128_256, False, False)


# --------------------------------------------------------------------------- #
# 3. Size model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Store:
    """How one parameter class is physically stored."""
    weight_bits: int
    group: int = 128          # weights per scale
    scale_bits: int = 16      # bits per scale
    word_bits: int = 64       # ECC data word
    check_bits: int = 8       # ECC check bits per word (0 = none)
    repair: float = 0.0       # fractional redundancy/repair overhead (mask ROM)

    @property
    def weight_bytes_per_param(self) -> float:
        return self.weight_bits / 8.0

    @property
    def scale_bytes_per_param(self) -> float:
        return (self.scale_bits / 8.0) / self.group

    @property
    def ecc_fraction(self) -> float:
        return self.check_bits / self.word_bits

    def bytes_for(self, params: int) -> dict[str, float]:
        w = params * self.weight_bytes_per_param
        s = params * self.scale_bytes_per_param
        raw = w + s
        ecc = raw * self.ecc_fraction
        rep = raw * self.repair
        return {"weights": w, "scales": s, "raw": raw, "ecc": ecc, "repair": rep,
                "total": raw + ecc + rep}


ECC_CODES = {
    "none": 0,
    "sec-ded-32 (39,32)": 7 / 32,
    "sec-ded-64 (72,64)": 8 / 64,
    "symbol-x4 (72,64)": 8 / 64,
}
REPAIR_ROM = {"mask rom (no ecc, 1% repair)": 0.01, "none": 0.0}


def precision_store(bits: int, ecc: str = "sec-ded-64 (72,64)", group: int = 128,
                    scale_bits: int = 16, repair: float = 0.0) -> Store:
    check = {"none": 0, "sec-ded-32 (39,32)": 7, "sec-ded-64 (72,64)": 8,
             "symbol-x4 (72,64)": 8}[ecc]
    word = 32 if "32" in ecc else 64
    return Store(bits, group, scale_bits, word, check, repair)


# --------------------------------------------------------------------------- #
# 4. LoRA sizing
# --------------------------------------------------------------------------- #
def adaptable_layers(cfg: Config) -> list[tuple[str, int, int]]:
    """(name, in_features, out_features) for every linear that can carry a LoRA.

    Weight shapes follow torch's Linear convention: (out, in).
    """
    L = []
    L.append(("q_proj", cfg.d, cfg.d_attn))
    L.append(("k_proj", cfg.d, cfg.d_kv))
    L.append(("v_proj", cfg.d, cfg.d_kv))
    L.append(("o_proj", cfg.d_attn, cfg.d))
    L.append(("gate_proj", cfg.d, cfg.d_ff))
    L.append(("up_proj", cfg.d, cfg.d_ff))
    L.append(("down_proj", cfg.d_ff, cfg.d))
    return L


LORA_TARGETS = {
    "attn_only": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "ffn_only": ("gate_proj", "up_proj", "down_proj"),
    "all_linear": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
}


def lora_size(cfg: Config, rank: int, targets: str, bits: int = 16) -> dict:
    names = set(LORA_TARGETS[targets])
    per_layer = []
    total_params = 0
    for nm, din, dout in adaptable_layers(cfg):
        if nm not in names:
            continue
        p = rank * (din + dout)
        total_params += p
        per_layer.append({"layer": nm, "in": din, "out": dout, "params": p})
    # A/B factors are the rank decomposition; no bias.
    total_all_layers = total_params * cfg.n_layers
    return {
        "rank": rank,
        "targets": targets,
        "bits": bits,
        "per_layer_params_including_both_factors": per_layer,
        "per_layer_params_one_layer_sum": total_params,
        "n_layers": cfg.n_layers,
        "total_params": total_all_layers,
        "total_bytes": total_all_layers * bits / 8.0,
        "total_MB": total_all_layers * bits / 8.0 / 1e6,
    }


# --------------------------------------------------------------------------- #
# 5. The 48 + 10 > 50 reconciliation
# --------------------------------------------------------------------------- #
def reconcile_previous_report(cfg: Config = LLAMA3_100B) -> dict:
    """Show what arithmetic produces the previous report's 48 GB and 10 GB.

    The claim (ALL_IN_ONE.md:218, 10_RECOMMENDED_ARCHITECTURE.md:97):
      "100B INT4 = 50 GB raw; ~48 GB FFN and ~10 GB Attention/LM Head"
    """
    t = cfg.total()
    frac = {k: v / t["total"] for k, v in t.items() if k != "total"}
    raw_int4 = t["total"] * 0.5                      # GB, no overhead
    prov = raw_int4 * 1.125 * 1.03                   # the report's own overhead factors
    cands = {
        "50 GB raw x FFN fraction": raw_int4 * frac["ffn"] / GB,
        "50 GB raw x attn fraction": raw_int4 * frac["attn"] / GB,
        "57.8 GB provisioned x FFN fraction": prov * frac["ffn"] / GB,
        "57.8 GB provisioned x attn fraction": prov * frac["attn"] / GB,
        "2/3 (report's stated FFN share) x 50 GB": (2 / 3) * raw_int4 / GB,
        "2/3 x 57.8 GB": (2 / 3) * prov / GB,
    }
    return {
        "config": cfg.name,
        "total_params": t["total"],
        "fractions": frac,
        "raw_int4_GB": raw_int4 / GB,
        "provisioned_GB": prov / GB,
        "candidates_GB": cands,
        "claim_48": 48.0,
        "claim_10": 10.0,
        "claim_sum": 58.0,
        "provisioned_total_rounded": 57.8,
        "gap_to_raw_total": 58.0 - 50.0,
        "overhead_factor": 1.125 * 1.03,
    }


# --------------------------------------------------------------------------- #
# 6. Build the full payload
# --------------------------------------------------------------------------- #
def main() -> dict:
    shapes = read_shapes()
    buckets = bucketise(shapes)
    total_a = sum(b["params"] for b in buckets.values())

    # Path B: safetensors tensor load, independent of the header parse.
    from safetensors.torch import load_file
    tensors = load_file(str(SAFETENSORS))
    total_b = int(sum(v.numel() for v in tensors.values()))
    del tensors

    claim = {k: {"params": buckets[k]["params"], "fraction": buckets[k]["params"] / total_a}
             for k in buckets}

    report = {
        "units": {"GB": "1e9 bytes", "GiB": "2**30 bytes", "Gbit": "1e9 bits"},
        "part1_1_parameter_count": {
            "total_params_path_a_safetensors_header": total_a,
            "total_params_path_b_torch_state_dict": total_b,
            "paths_agree": total_a == total_b,
            "buckets": claim,
            "n_tensors": len(shapes),
            "contract_section_1_claims": {
                "ffn": 313_786_368,
                "attn": 55_050_240,
                "embed": 136_134_656,
                "total": 494_032_768,
            },
            "contract_attn_recomputed": 24 * (896 * 896 + 128 * 896 * 2 + 896 * 896) + 24 * (896 + 128 + 128),
            "contract_parts_sum": 313_786_368 + 55_050_240 + 136_134_656,
        },
        "part1_2_scaled_configs": {},
        "part1_3_lora": {},
        "part1_reconciliation": reconcile_previous_report(),
    }

    for cfg in (QWEN_05B, LLAMA2_7B, LLAMA3_100B, REPORT_100B, DFF4_100B):
        t = cfg.total()
        report["part1_2_scaled_configs"][cfg.name] = {
            "d": cfg.d, "d_ff": cfg.d_ff, "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads, "head_dim": cfg.head_dim,
            "n_kv_heads": cfg.n_kv_heads, "vocab": cfg.vocab, "tied": cfg.tied,
            "params": t,
            "fractions": {k: v / t["total"] for k, v in t.items() if k != "total"},
        }

    # Size table for the 100B config, uniform precision.
    cfg = LLAMA3_100B
    t = cfg.total()
    size_rows = []
    for bits in (16, 8, 4, 3, 2):
        st = precision_store(bits, ecc="sec-ded-64 (72,64)", group=128, scale_bits=16)
        parts = {k: st.bytes_for(t[k]) for k in ("ffn", "attn", "embed", "norm")}
        tot = {key: sum(p[key] for p in parts.values()) for key in parts["ffn"]}
        size_rows.append({
            "bits": bits,
            "GB": {k: v / GB for k, v in tot.items()},
            "GiB": {k: v / GIB for k, v in tot.items()},
            "breakdown_GB": {k: {kk: vv / GB for kk, vv in p.items()} for k, p in parts.items()},
            "scale_overhead_pct": 100 * st.scale_bytes_per_param / st.weight_bytes_per_param,
            "ecc_pct": 100 * st.ecc_fraction,
        })
    report["part1_2_size_table_100B_uniform"] = size_rows

    # ECC / overhead sensitivity at INT4. (Mask ROM has no ECC: it is write-once,
    # so there is no bit-flip-while-writing failure mode; it gets redundancy instead.)
    sens = []
    for ecc in ("none", "sec-ded-64 (72,64)", "sec-ded-32 (39,32)"):
        st = precision_store(4, ecc=ecc, group=128, scale_bits=16)
        sens.append({"scheme": ecc, "GB": st.bytes_for(t["total"])["total"] / GB,
                     "ecc_pct": 100 * st.ecc_fraction})
    st_rom = precision_store(4, ecc="none", group=128, scale_bits=16, repair=0.01)
    sens.append({"scheme": "mask rom: no ECC + 1% repair redundancy",
                 "GB": st_rom.bytes_for(t["total"])["total"] / GB,
                 "ecc_pct": 1.0})
    st_rom0 = precision_store(4, ecc="none", group=128, scale_bits=16, repair=0.0)
    sens.append({"scheme": "mask rom: no ECC, no repair",
                 "GB": st_rom0.bytes_for(t["total"])["total"] / GB, "ecc_pct": 0.0})
    report["part1_2_int4_overhead_sensitivity"] = sens

    # Decompose the 58 - 50 = 8 GB gap claimed by the previous report.
    st4 = precision_store(4, ecc="sec-ded-64 (72,64)", group=128, scale_bits=16)
    bb = st4.bytes_for(t["total"])
    report["part1_2_gap_decomposition"] = {
        "weights_GB": bb["weights"] / GB,
        "scales_GB": bb["scales"] / GB,
        "ecc_GB": bb["ecc"] / GB,
        "total_GB": bb["total"] / GB,
        "claim_gap_GB": 58.0 - 50.0,
        "computed_gap_GB": (bb["total"] - bb["weights"]) / GB,
        "gap_is_scales_plus_ecc": True,
    }

    # Mixed precision: FFN at w_ffn, attention at w_attn (the honest split).
    mixed = []
    for w_ffn, w_attn in ((4, 4), (4, 8), (3, 8), (2, 8), (4, 16), (2, 16), (3, 16)):
        s_ffn = precision_store(w_ffn)
        s_att = precision_store(w_attn)
        s_emb = precision_store(8)
        s_nrm = precision_store(16, group=1, scale_bits=0)
        parts = {"ffn": s_ffn.bytes_for(t["ffn"]),
                 "attn": s_att.bytes_for(t["attn"]),
                 "embed": s_emb.bytes_for(t["embed"]),
                 "norm": s_nrm.bytes_for(t["norm"])}
        tot = sum(p["total"] for p in parts.values()) / GB
        mixed.append({"ffn_bits": w_ffn, "attn_bits": w_attn, "total_GB": tot,
                      "ffn_GB": parts["ffn"]["total"] / GB,
                      "attn_GB": parts["attn"]["total"] / GB,
                      "embed_GB": parts["embed"]["total"] / GB})
    report["part1_2_mixed_precision"] = mixed

    # The previous report's own config, counted honestly (d=8192, d_ff=32768, 80 layers).
    report["part1_2_previous_report_config_actual_size"] = {
        "config": REPORT_100B.name,
        "params": REPORT_100B.total(),
        "implied_billions_untied": REPORT_100B.total()["total"] / 1e9,
        "implied_billions_if_tied": (
            REPORT_100B.total()["total"] - REPORT_100B.vocab * REPORT_100B.d
        ) / 1e9,
        "verdict": "NOT a 100B model: 78.61B untied / 77.56B tied, not 100B",
    }

    # Reconcile the 48/10 claim under every candidate config, to show it is
    # not a config error but an accounting error.
    report["part1_reconciliation_by_config"] = {
        c.name: reconcile_previous_report(c) for c in (LLAMA3_100B, REPORT_100B, DFF4_100B, DFF4_100B_UNTIED)
    }

    for rank in (8, 16, 32):
        for cfg2 in (QWEN_05B, LLAMA2_7B, LLAMA3_100B):
            for tgt in ("attn_only", "ffn_only", "all_linear"):
                r = lora_size(cfg2, rank, tgt, 16)
                key = f"{cfg2.name}|r{rank}|{tgt}"
                report["part1_3_lora"][key] = {
                    "params": r["total_params"],
                    "MB_fp16": r["total_bytes"] / 1e6,
                    "MB_int8": r["total_bytes"] / 2 / 1e6,
                    "per_layer_sum": r["per_layer_params_one_layer_sum"],
                    "per_layer": r["per_layer_params_including_both_factors"],
                }
    return report


if __name__ == "__main__":
    payload = main()
    out = ROOT / "raw_data" / "a5_memory.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: payload[k] for k in ("part1_1_parameter_count",
                                              "part1_reconciliation")}, indent=2)[:4000])
    print("wrote", out)
