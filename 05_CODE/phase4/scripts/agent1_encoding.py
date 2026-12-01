"""Agent 1 — activation encoding: accuracy and driver cost on Qwen2.5-0.5B FFN.

The question
------------
The Phase-4 contract keeps activations *digital*: the value x is computed at high
precision.  It does not remove the converter, because a crossbar still needs a
physical electrical input at every row.  This script measures, for five ways of
turning a high-precision x into that physical input:

  * SQNR / NRMSE / cosine of the FFN Linear output, against an fp32 reference
  * the driver energy, latency and digital control cost per matvec
    (all from `a1_driver_energy.py`)

What is perturbed and what is not
---------------------------------
Contract §5: `y_dev = x @ W_dev.T`, `y_ana = y_dev + perturbation`.  This agent
owns only the *activation* path, so W is left at its fp32 value and the
perturbation is the encoding's effect on the effective activation:

    x_eff = encode(x)                 # the value the row driver actually applies
    y_hat = x_eff @ W.T               # what the array produces

Weight quantisation, conductance variation and IR drop are Agents 2/3/4's
components and are deliberately absent here.  Every SQNR in this file is
therefore an *upper bound* on what the combined system will show, and is
labelled as such.

Reference and precision
-----------------------
The reference `y = x @ W.T` is computed in float64 from the fp32 weights and the
fp32 activations, so the reference's own error is ~1e-7 relative (-140 dB) and is
negligible against the smallest tested distortion (-20 dB).

Scaling convention (important, and the main physical finding)
-------------------------------------------------------------
`full_scale` is the calibration constant of the driver.  Three conventions are
measured, because they differ by 20 dB and only one of them is free:

  per_tensor  FS = max|x| over a calibration sample, one constant per
              (layer, projection).  The cheapest and the worst: Qwen's FFN
              activations are heavy-tailed (kurtosis 82-278), so a single
              outlier dimension sets the step for all 896 or 4864 inputs.
  per_channel FS[j] = max|x[:, j]| over the calibration sample, one constant per
              *input dimension*.  This is exactly one reference voltage per row
              driver, i.e. what the hardware already has, trimmed once at
              calibration.  No per-token update, no digital max reduction.
  per_token   FS = max|x| per activation vector.  Needs a digital max reduction
              and a fast reference update every token, and is *worse* than
              per_channel because the outliers sit in fixed channels.

Encoding definitions (each is a real function, no placeholders)
---------------------------------------------------------------
multi_bit_dac   x -> RNE to b bits over +-FS.
bit_serial      x -> b binary planes of its two's-complement code; plane k<msb
                has weight 2^k, the msb plane has weight -2^(b-1) (so the msb
                must be driven differentially).  Reconstruction is *identical*
                to multi_bit_dac at the same b; only the driver differs.
binary_weighted same planes, each plane's analog weight gains an independent
                multiplicative mismatch g_k ~ N(1, sigma_plane=1%).
pwm             x_eff = x + n, n ~ N(0, (FS/(T*sqrt(12)))^2): a T-cycle
                duty-cycle average whose quantisation error is 1/sqrt(T).
time_domain     x_eff = x * (1 + sigma_t * z): pulse-width modulation, where
                jitter is a fraction of the pulse *itself*, so the error is
                multiplicative and proportional to sigma_t, not to FS.

Usage
-----
    /home/meth/norn/py scripts/agent1_encoding.py --stage sqnr
    /home/meth/norn/py scripts/agent1_encoding.py --stage ppl
    /home/meth/norn/py scripts/agent1_encoding.py --stage baseline
    /home/meth/norn/py scripts/agent1_encoding.py --stage all
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import a1_driver_energy as DE  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "raw_data" / "a1_encoding.json"

#: Layers whose captured activations are measured.  Spread across the stack so a
#: single unrepresentative layer cannot drive the conclusion.
CAPTURE_LAYERS = (0, 6, 12, 18, 23)
#: Tokens per (layer, projection) used for the SQNR measurement.  Chosen so each
#: stratum still contains >=1e5 output samples (128 x 4864 or 128 x 896).
CAPTURE_TOKENS = 128

#: sigma_plane for binary_weighted (brief, task 1).
SIGMA_PLANE = 0.01

#: Settings per encoding.
SETTINGS: dict[str, list] = {
    "multi_bit_dac": [4, 6, 8, 10, 12],
    "bit_serial": [4, 6, 8, 10, 12],
    "binary_weighted": [4, 6, 8, 10, 12],
    "pwm": [16, 32, 64, 128],
    "time_domain": [0.01, 0.03, 0.10],
}

#: Nothing is declared bit-width for pwm / time_domain: the brief parameterises
#: them by cycles T and jitter fraction sigma_t, and their precision is an
#: *outcome*.  So no theoretical bit-equivalence is claimed here; the tables
#: report the measured SQNR and, alongside it,
#:     sqnr_equivalent_bits = SQNR_dB / 6.0206
#: which is the number of uniform-quantiser bits that would give the same SQNR
#: at the same crest factor.  That conversion is exact for a uniform quantiser
#: (SQNR = 6.02b + const for fixed signal-to-full-scale ratio) and is labelled
#: ESTIMATED wherever it is used to place pwm/time_domain on a bit axis.

PROVENANCE = {
    "protocol": "CONTRACT.md §4: Qwen2.5-0.5B, wikitext2_test, ctx 512, "
                "non-overlapping windows, all positions but 0 scored",
    "model": "models/Qwen2.5-0.5B (fp32, 494,032,768 params)",
    "corpus": "data/wikitext2_test.txt",
    "weights": "fp32, NOT quantised. Weight error belongs to Agent 2 "
               "(CONTRACT §5). Every SQNR here is an upper bound on the "
               "combined system.",
    "reference": "y = x @ W.T in float64 from fp32 x and fp32 W; the "
                 "reference's own rounding is ~-140 dB relative, negligible "
                 "against the -20 dB floor of the tested distortions.",
    "injection": "common.PerturbFFN (unmodified) for the PPL runs; direct "
                 "float64 matmul on captured activations for the SQNR runs.",
    "sqnr_definition": "CONTRACT §3, common.sqnr_db; pooled over strata by "
                       "summing signal and noise power across strata.",
    "metrics_tags": {
        "sqnr_db/nrmse/cosine": "SIMULATED",
        "ppl": "SIMULATED",
        "energy/latency/control": "ESTIMATED (a1_driver_energy.py, constants "
                                  "declared ASSUMED)",
        "conversions": "ESTIMATED (architecture arithmetic)",
    },
}


# --------------------------------------------------------------------------- #
# Encoders.  Each takes the exact activation and returns the effective one.
# --------------------------------------------------------------------------- #
def _as_fs(full_scale):
    """Accept a scalar (per_tensor), a (d,) vector (per_channel) or a (n,1) array."""
    return np.asarray(full_scale, dtype=np.float64)


def _grid_step(full_scale, bits: int):
    """Step of the symmetric b-bit grid for a scalar or broadcastable full scale."""
    if bits < 2:
        raise ValueError("bits must be >= 2 for a symmetric grid")
    lim = 2 ** (bits - 1)
    fs = _as_fs(full_scale)
    if np.any(fs <= 0.0):
        raise ValueError("full_scale must be > 0")
    return fs / float(lim - 1), lim


def quantise_symmetric(x: np.ndarray, bits: int, full_scale) -> np.ndarray:
    """multi_bit_dac: RNE quantisation of x to `bits` over +-full_scale.

    `full_scale` broadcasts against x: a scalar gives a per-tensor reference, a
    (d,) vector gives a static per-input-channel reference (one per row driver),
    a (n,1) array gives a per-token reference.
    """
    x = np.asarray(x, dtype=np.float64)
    step, lim = _grid_step(full_scale, bits)
    step = np.where(np.asarray(step) == 0.0, 1.0, step)
    return np.clip(np.rint(x / step), -(lim - 1), lim - 1) * step


def split_planes(x: np.ndarray, bits: int, full_scale) -> tuple[list[np.ndarray], np.ndarray]:
    """bit_serial: decompose x into `bits` binary planes + the step.

    Plane k (k < bits-1) has analog weight 2^k, the msb plane has weight
    -2^(bits-1): two's complement, so the msb must be driven on a complementary
    row line.  Returns (planes, step) where step broadcasts like full_scale.
    """
    x = np.asarray(x, dtype=np.float64)
    step, lim = _grid_step(full_scale, bits)
    step = np.where(np.asarray(step) == 0.0, 1.0, step)
    ints = np.clip(np.rint(x / step), -(lim - 1), lim - 1).astype(np.int64)
    planes = [((ints >> k) & 1).astype(np.float64) for k in range(bits)]
    return planes, step


def combine_planes(planes: list[np.ndarray], bits: int, lsb,
                   gains: list[float] | None = None) -> np.ndarray:
    """Sum the planes with their analog weights (+ optional per-plane gain error)."""
    out = np.zeros_like(planes[0], dtype=np.float64)
    for k in range(bits):
        w = -float(2 ** (bits - 1)) if k == bits - 1 else float(2**k)
        if gains is not None:
            w *= gains[k]
        out = out + w * planes[k]
    return out * lsb


def encode_bit_serial(x: np.ndarray, bits: int, full_scale) -> np.ndarray:
    """bit_serial: binary planes, ideal plane weights, digital accumulation."""
    planes, step = split_planes(x, bits, full_scale)
    return combine_planes(planes, bits, step)


def encode_binary_weighted(x: np.ndarray, bits: int, full_scale,
                           rng: np.random.Generator,
                           sigma_plane: float = SIGMA_PLANE) -> np.ndarray:
    """binary_weighted: binary planes with 1% independent per-plane gain mismatch."""
    planes, step = split_planes(x, bits, full_scale)
    gains = rng.normal(1.0, sigma_plane, size=bits)
    return combine_planes(planes, bits, step, gains=gains)


def encode_pwm(x: np.ndarray, cycles: int, full_scale,
               rng: np.random.Generator) -> np.ndarray:
    """pwm: T-cycle duty average; error ~ N(0, (FS/(T*sqrt(12)))^2).

    The noise is drawn per (token, channel) from that channel's own full scale,
    so a per_channel reference makes the PWM error scale elementwise, exactly as
    a real duty-cycle driver's does.
    """
    if cycles < 1:
        raise ValueError("cycles must be >= 1")
    sigma = _as_fs(full_scale) / (float(cycles) * math.sqrt(12.0))
    return np.asarray(x, dtype=np.float64) + rng.normal(0.0, 1.0, size=np.shape(x)) * sigma


def encode_time_domain(x: np.ndarray, sigma_t: float,
                       rng: np.random.Generator) -> np.ndarray:
    """time_domain: pulse-width with jitter sigma_t of the pulse itself.

    Multiplicative, because the jitter lives in the delay element that produces
    the pulse and therefore scales with the pulse width.
    """
    if not (0.0 < sigma_t < 1.0):
        raise ValueError("sigma_t must be in (0,1)")
    x = np.asarray(x, dtype=np.float64)
    return x * (1.0 + rng.normal(0.0, float(sigma_t), size=x.shape))


def apply_encoding(x: np.ndarray, encoding: str, setting, full_scale,
                   rng: np.random.Generator) -> np.ndarray:
    """The single entry point: exact activation in, effective activation out.

    `full_scale` broadcasts against x; see the module docstring for the three
    conventions.  A per-channel reference is passed as a (d,) vector.
    """
    if encoding == "multi_bit_dac":
        return quantise_symmetric(x, int(setting), full_scale)
    if encoding == "bit_serial":
        return encode_bit_serial(x, int(setting), full_scale)
    if encoding == "binary_weighted":
        return encode_binary_weighted(x, int(setting), full_scale, rng)
    if encoding == "pwm":
        return encode_pwm(x, int(setting), full_scale, rng)
    if encoding == "time_domain":
        return encode_time_domain(x, float(setting), rng)
    raise ValueError(f"unknown encoding {encoding!r}")


def measure_full_scale(x: np.ndarray, scaling: str) -> np.ndarray:
    """The reference(s) a driver would be trimmed to, from a calibration sample.

    per_tensor  -> scalar max|x|
    per_channel -> (d,) max over tokens, one per input dimension = one per row
    per_token   -> (n,1) max over channels, one per activation vector
    """
    x = np.asarray(x, dtype=np.float64)
    if scaling == "per_tensor":
        v = float(np.max(np.abs(x)))
    elif scaling == "per_channel":
        v = np.max(np.abs(x), axis=0)
    elif scaling == "per_token":
        v = np.max(np.abs(x), axis=1, keepdims=True)
    else:
        raise ValueError(f"unknown scaling {scaling!r}")
    # A channel that is identically zero in the calibration sample still needs a
    # legal reference; fall back to the per-tensor scale rather than dividing by 0.
    base = float(np.max(np.abs(x))) or 1.0
    return np.where(np.asarray(v) == 0.0, base, v)


SCALINGS = ("per_tensor", "per_channel", "per_token")


def all_configs() -> list[dict]:
    """Every (encoding, setting, scaling) actually measured.

    per_channel is measured for all settings: it is the physically free option
    (one reference per row driver) and turns out to be the best, so it must be
    covered fully rather than sampled.  per_tensor and per_token are the bounds
    that show how much of the answer is a scaling artefact.
    """
    cfgs = []
    for enc in DE.ENCODINGS:
        for s in SETTINGS[enc]:
            for scaling in SCALINGS:
                cfgs.append({"encoding": enc, "setting": s, "scaling": scaling})
    return cfgs


def config_key(c: dict) -> str:
    s = c["setting"]
    s = f"{s:.2f}" if isinstance(s, float) else str(s)
    return f"{c['encoding']}|{s}|{c['scaling']}"


def _fmt(v) -> str:
    return v if isinstance(v, str) else f"{v:.2f}"


# --------------------------------------------------------------------------- #
# Activation capture
# --------------------------------------------------------------------------- #
def _layer_index(name: str) -> int | None:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts):
            return int(parts[i + 1])
    return None


class Capture:
    """Forward pre-hooks that stash each FFN Linear's input activation.

    Tokens are accumulated across all windows and subsampled at the end, so the
    stratum spans the whole corpus sample rather than one window.
    """

    def __init__(self, model, layers=CAPTURE_LAYERS, tokens=CAPTURE_TOKENS):
        self.model = model
        self.layers = set(layers)
        self.tokens = tokens
        self._buf: dict[str, list[np.ndarray]] = {}
        self.store: dict[str, np.ndarray] = {}
        self.weights: dict[str, np.ndarray] = {}
        self._handles = []

    def __enter__(self):
        for name, mod in self.model.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            if name.rsplit(".", 1)[-1] not in common.PerturbFFN.FFN_NAMES:
                continue
            li = _layer_index(name)
            if li not in self.layers:
                continue
            self.weights[name] = mod.weight.detach().to(torch.float32).numpy()
            self._buf[name] = []
            self._handles.append(mod.register_forward_pre_hook(self._make(name)))
        return self

    def _make(self, name):
        def hook(module, args):
            x = args[0]
            if isinstance(x, torch.Tensor):
                arr = x.detach().to(torch.float32).numpy()
                if arr.ndim == 3:  # (batch, ctx, d) -> (tokens, d)
                    arr = arr.reshape(-1, arr.shape[-1])
                self._buf[name].append(np.ascontiguousarray(arr))
            return None
        return hook

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        # Evenly spaced subsample across everything captured.
        for name, parts in self._buf.items():
            allt = np.concatenate(parts, axis=0)
            n = allt.shape[0]
            if n > self.tokens:
                idx = np.linspace(0, n - 1, self.tokens).astype(np.int64)
                allt = allt[idx]
            self.store[name] = np.ascontiguousarray(allt)
        self._buf.clear()


# --------------------------------------------------------------------------- #
# Stage: SQNR on captured activations
# --------------------------------------------------------------------------- #
def run_sqnr(loaded, n_windows: int = 5) -> dict:
    chunks = common.windows(loaded.ids, n_windows)
    t0 = time.time()
    with Capture(loaded.model) as cap:
        with torch.no_grad():
            for w in chunks:
                loaded.model(torch.from_numpy(np.asarray(w, dtype=np.int64)).unsqueeze(0))
    capture_secs = time.time() - t0

    strata = sorted(cap.store.keys())
    if not strata:
        raise RuntimeError("no activations captured")
    # The reference each driver would be trimmed to, per scaling convention.
    full_scale = {sc: {s: measure_full_scale(cap.store[s], sc) for s in strata}
                  for sc in SCALINGS}

    refs = {}
    for s in strata:
        x64 = cap.store[s].astype(np.float64)
        refs[s] = x64 @ cap.weights[s].astype(np.float64).T

    # Crest factor per stratum: the reason the scaling convention matters at all.
    crest = {}
    for s in strata:
        x64 = cap.store[s].astype(np.float64)
        rms = float(np.sqrt(np.mean(x64**2))) or 1.0
        crest[s] = {
            "per_tensor": float(np.max(np.abs(x64))) / rms,
            "per_channel_median": float(np.median(
                np.max(np.abs(x64), axis=0) / (np.sqrt(np.mean(x64**2, axis=0)) + 1e-30))),
            "activation_rms": rms,
            "activation_kurtosis": float(
                ((x64 - x64.mean()) ** 4).mean() / (((x64 - x64.mean()) ** 2).mean() ** 2)),
        }

    rows = []
    for ci, cfg in enumerate(all_configs()):
        enc, setting, scaling = cfg["encoding"], cfg["setting"], cfg["scaling"]
        # One seed per config so the whole run is reproducible; the random
        # encodings get fresh noise per stratum, as a real per-token driver does.
        rng = np.random.default_rng(1000 + ci)
        ss_ref = 0.0
        ss_err = 0.0
        ss_ref_x = 0.0
        ss_err_x = 0.0
        vec_y: list[np.ndarray] = []
        vec_h: list[np.ndarray] = []
        per_stratum = {}
        for s in strata:
            x = cap.store[s]
            fs = full_scale[scaling][s]
            x_eff = apply_encoding(x, enc, setting, fs, rng)
            y_hat = x_eff @ cap.weights[s].astype(np.float64).T
            y = refs[s]
            sq = common.sqnr_db(y, y_hat)
            x64 = x.astype(np.float64)
            act_sq = common.sqnr_db(x64, x_eff)
            per_stratum[s] = {
                "sqnr_db": sq,
                "activation_sqnr_db": act_sq,
                "nrmse": common.nrmse(y, y_hat),
                "cosine": common.cosine(y, y_hat),
                "n_output_samples": int(y.size),
            }
            if not isinstance(sq, str):
                ss_ref += float(np.sum(y * y))
                ss_err += float(np.sum((y_hat - y) ** 2))
            ss_ref_x += float(np.sum(x64 * x64))
            ss_err_x += float(np.sum((x_eff - x64) ** 2))
            vec_y.append(y.ravel())
            vec_h.append(y_hat.ravel())
        pooled_sqnr = ("inf" if ss_err == 0.0 else
                       "-inf" if ss_ref == 0.0 else
                       10.0 * math.log10(ss_ref / ss_err))
        pooled_act = ("inf" if ss_err_x == 0.0 else
                      "-inf" if ss_ref_x == 0.0 else
                      10.0 * math.log10(ss_ref_x / ss_err_x))
        y_all = np.concatenate(vec_y)
        h_all = np.concatenate(vec_h)
        finite = [v["sqnr_db"] for v in per_stratum.values() if not isinstance(v["sqnr_db"], str)]
        finite_act = [v["activation_sqnr_db"] for v in per_stratum.values()
                      if not isinstance(v["activation_sqnr_db"], str)]

        # Driver cost, straight from the energy model.
        cost = {
            name: DE.energy_row(enc, setting, shape)
            for name, shape in DE.SHAPES.items()
        }
        layer_cost = DE.ffn_layer_energy(enc, setting)

        rows.append({
            "encoding": enc,
            "setting": setting,
            "setting_units": {"bit_serial": "bits", "multi_bit_dac": "bits",
                              "binary_weighted": "bits", "pwm": "cycles",
                              "time_domain": "sigma_t_fraction"}[enc],
            "scaling": scaling,
            "equivalent_bits": (float(setting) if enc in
                                ("multi_bit_dac", "bit_serial", "binary_weighted")
                                else None),
            "sqnr_db_pooled": pooled_sqnr,
            "activation_sqnr_db_pooled": pooled_act,
            "sqnr_db_per_stratum_mean": float(np.mean(finite)) if finite else None,
            "sqnr_db_per_stratum_std": float(np.std(finite)) if finite else None,
            "sqnr_db_per_stratum_min": float(np.min(finite)) if finite else None,
            "sqnr_db_per_stratum_max": float(np.max(finite)) if finite else None,
            "activation_sqnr_db_per_stratum_mean": (float(np.mean(finite_act))
                                                    if finite_act else None),
            "activation_sqnr_db_per_stratum_min": (float(np.min(finite_act))
                                                   if finite_act else None),
            "sqnr_equivalent_bits": (None if isinstance(pooled_sqnr, str)
                                     else float(pooled_sqnr) / 6.0206),
            "nrmse": common.nrmse(y_all, h_all),
            "cosine": common.cosine(y_all, h_all),
            "conversions_per_matvec": {k: v["conversions_per_matvec"] for k, v in cost.items()},
            "row_touches_per_matvec": {k: v["conversions_per_matvec"] for k, v in cost.items()},
            "energy_per_matvec_J": {k: v["e_total_J"] for k, v in cost.items()},
            "energy_per_ffn_layer_J": layer_cost["e_layer_J"],
            "latency_per_matvec_ns": {k: v["latency_ns"] for k, v in cost.items()},
            "latency_per_ffn_layer_ns": layer_cost["latency_layer_ns"],
            "digital_control": {
                "acc_width_bits": layer_cost["acc_width_bits_max"],
                "accumulate_ops_per_matvec": {k: v["n_accumulate_ops"] for k, v in cost.items()},
                "planes_or_cycles": layer_cost["per_matvec"]["gate_proj"]["planes_or_cycles"],
            },
            "per_stratum": per_stratum,
        })
        print(f"  [{ci+1}/{len(all_configs())}] {config_key(cfg):40s} "
              f"out={_fmt(pooled_sqnr)} act={_fmt(pooled_act)}", flush=True)

    return {
        "experiment": "a1_activation_encoding",
        "provenance": PROVENANCE,
        "config": {
            "stage": "sqnr",
            "n_windows": n_windows,
            "model": str(common.MODEL_DIR),
            "capture_layers": list(CAPTURE_LAYERS),
            "capture_tokens_per_stratum": CAPTURE_TOKENS,
            "n_strata": len(strata),
            "strata": strata,
            "crest_factor": crest,
            "sigma_plane": SIGMA_PLANE,
            "capture_seconds": capture_secs,
            "reference": "float64 x @ W.T from fp32 x, fp32 W",
        },
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# Stage: PPL through the real model, using common.PerturbFFN unmodified
# --------------------------------------------------------------------------- #
class StashX:
    """Stash each FFN Linear's input so a PerturbFFN callback can reach it.

    PerturbFFN hands the callback the *output* y only.  An activation encoding
    needs x, so this installs forward-pre-hooks on exactly the same modules.
    The stash is *taken* (popped) by the callback, so at most one activation
    tensor per layer is resident: 512 x 4864 x 4 B = 10 MB, not 24 layers of it.
    """

    def __init__(self, model):
        self.model = model
        self.store: dict[str, torch.Tensor] = {}
        self.weights: dict[str, torch.Tensor] = {}
        #: Running max|x| per layer, updated on every call.  A scalar max costs
        #: ~0.2 ms on a 512x4864 tensor, so it is always on rather than needing a
        #: separate calibration pass.
        self.abs_max: dict[str, float] = {}
        #: Running max|x| per input channel (the per-row-driver reference).
        self.abs_max_ch: dict[str, np.ndarray] = {}
        self._handles = []

    def take(self, name: str) -> torch.Tensor:
        return self.store.pop(name)

    def __enter__(self):
        for name, mod in self.model.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            if name.rsplit(".", 1)[-1] not in common.PerturbFFN.FFN_NAMES:
                continue
            self.weights[name] = mod.weight
            self._handles.append(mod.register_forward_pre_hook(self._make(name)))
        return self

    def _make(self, name):
        def hook(module, args):
            x = args[0]
            if isinstance(x, torch.Tensor):
                flat = x.reshape(-1, x.shape[-1])
                self.abs_max[name] = max(
                    self.abs_max.get(name, 0.0),
                    float(torch.max(torch.abs(flat)).item()))
                ch = torch.amax(torch.abs(flat), dim=0).numpy().astype(np.float64)
                self.abs_max_ch[name] = (np.maximum(self.abs_max_ch[name], ch)
                                         if name in self.abs_max_ch else ch)
                self.store[name] = x.detach()
            return None
        return hook

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.store.clear()


def make_ppl_perturb(stash: StashX, enc: str, setting, full_scale: dict,
                     rng: np.random.Generator, scaling: str = "per_channel"):
    """Build a PerturbFFN callback that applies the encoding to x, not to y.

    The cheap form of `x_eff @ W.T` is `y + (x_eff - x) @ W.T`: the delta is a
    small residual, so the correction is computed in float32 and the reference
    y is reused.  The float32 rounding this adds is ~-140 dB relative, seven
    orders below the smallest distortion tested.
    """
    def perturb(y: np.ndarray, layer_name: str) -> np.ndarray:
        xt = stash.take(layer_name)
        x = xt.to(torch.float32).numpy()
        flat = x.reshape(-1, x.shape[-1])
        if scaling == "per_token":
            fs = np.max(np.abs(flat), axis=1, keepdims=True)  # live per token
        elif scaling == "per_tensor":
            fs = full_scale[layer_name]
        else:  # per_channel
            fs = full_scale[layer_name]
        x_eff = apply_encoding(flat, enc, setting, fs, rng).astype(np.float32)
        delta = x_eff - flat
        dy = torch.from_numpy(delta) @ stash.weights[layer_name].T
        return y + dy.reshape(y.shape).numpy()
    return perturb


def calibrate_full_scale(model, chunks) -> dict:
    """Per-(layer, projection) driver trim: scalar, or one value per input row.

    Measured on the same windows (declared and mildly optimistic: a real
    deployment calibrates on data it ships with, and this is exactly the
    quantity a row driver's reference trim fixes once).
    """
    with StashX(model) as st:
        with torch.no_grad():
            for w in chunks:
                model(torch.from_numpy(np.asarray(w, dtype=np.int64)).unsqueeze(0))
        return {"per_tensor": dict(st.abs_max), "per_channel": st.abs_max_ch}


PPL_CONFIGS = [
    {"encoding": "multi_bit_dac", "setting": 4, "scaling": "per_channel"},
    {"encoding": "multi_bit_dac", "setting": 6, "scaling": "per_channel"},
    {"encoding": "multi_bit_dac", "setting": 8, "scaling": "per_channel"},
    {"encoding": "multi_bit_dac", "setting": 4, "scaling": "per_tensor"},
    {"encoding": "multi_bit_dac", "setting": 8, "scaling": "per_tensor"},
    {"encoding": "multi_bit_dac", "setting": 8, "scaling": "per_token"},
    {"encoding": "bit_serial", "setting": 8, "scaling": "per_channel"},
    {"encoding": "binary_weighted", "setting": 8, "scaling": "per_channel"},
    {"encoding": "pwm", "setting": 16, "scaling": "per_channel"},
    {"encoding": "pwm", "setting": 32, "scaling": "per_channel"},
    {"encoding": "pwm", "setting": 64, "scaling": "per_channel"},
    {"encoding": "time_domain", "setting": 0.03, "scaling": "per_channel"},
    {"encoding": "time_domain", "setting": 0.10, "scaling": "per_channel"},
]


def run_ppl(loaded, n_windows: int = 5, baseline: dict | None = None) -> dict:
    chunks = common.windows(loaded.ids, n_windows)
    t0 = time.time()
    fs = calibrate_full_scale(loaded.model, chunks)
    print(f"  calibration: {len(fs['per_tensor'])} layers, {time.time()-t0:.0f}s", flush=True)
    if baseline is None:
        t = time.time()
        base = common.perplexity(loaded.model, chunks)
        print(f"  baseline fp32 PPL={base['perplexity']:.4f} ({time.time()-t:.0f}s)", flush=True)
    else:
        base = baseline
    rows = []
    for i, cfg in enumerate(PPL_CONFIGS):
        enc, setting, scaling = cfg["encoding"], cfg["setting"], cfg["scaling"]
        rng = np.random.default_rng(7000 + i)
        t = time.time()
        with StashX(loaded.model) as st:
            perturb = make_ppl_perturb(st, enc, setting, fs.get(scaling), rng,
                                       scaling=scaling)
            with common.PerturbFFN(loaded.model, perturb):
                res = common.perplexity(loaded.model, chunks)
        ratio = res["perplexity"] / base["perplexity"]
        rows.append({
            "encoding": enc, "setting": setting, "scaling": scaling,
            "perplexity": res["perplexity"], "ppl_ratio": ratio,
            "mean_nll": res["mean_nll"], "n_tokens": res["n_tokens"],
            "per_window_mean_nll": res["per_window_mean_nll"],
            "seconds": time.time() - t,
        })
        print(f"  [{i+1}/{len(PPL_CONFIGS)}] {enc}|{setting}|{scaling} "
              f"PPL={res['perplexity']:.4f} ratio={ratio:.4f} "
              f"({time.time()-t:.0f}s)", flush=True)
    return {
        "experiment": "a1_activation_encoding",
        "provenance": PROVENANCE,
        "config": {
            "stage": "ppl",
            "n_windows": n_windows,
            "n_scored_tokens": base["n_tokens"],
            "full_scale_note": (
                "per_tensor: one scalar per (layer, projection). "
                "per_channel: one value per input dimension, i.e. per row "
                "driver, trimmed once. per_token: live max|x| per activation "
                "vector (needs a digital max reduction every token). All "
                "calibrated on the same windows, which is declared optimistic."),
            "full_scale_per_tensor": fs["per_tensor"],
            "injection": "common.PerturbFFN, unmodified",
        },
        "baseline": base,
        "rows": rows,
    }


def run_baseline(loaded, n_windows: int = 20) -> dict:
    chunks = common.windows(loaded.ids, n_windows)
    t = time.time()
    base = common.perplexity(loaded.model, chunks)
    return {
        "experiment": "a1_baseline_fp32",
        "provenance": PROVENANCE,
        "config": {"stage": "baseline", "n_windows": n_windows,
                   "n_scored_tokens": base["n_tokens"]},
        "baseline": base,
        "seconds": time.time() - t,
        "rows": [],
    }


# --------------------------------------------------------------------------- #
# Stage: the decision table and Pareto front
# --------------------------------------------------------------------------- #
def build_analysis(sqnr_payload: dict, energy_payload: dict) -> dict:
    """Cross the measured accuracy against the modelled driver cost."""
    rows = sqnr_payload["rows"]
    # Best driver energy per (encoding, setting) is scaling-independent: driver
    # hardware doesn't know how the reference was calibrated.
    seen_energy = {}
    for r in rows:
        key = (r["encoding"], str(r["setting"]))
        if key not in seen_energy:
            seen_energy[key] = {
                "e_layer_J": r["energy_per_ffn_layer_J"],
                "latency_layer_ns": r["latency_per_ffn_layer_ns"],
                "conversions_per_layer": sum(r["conversions_per_matvec"].values()),
                "acc_width_bits": r["digital_control"]["acc_width_bits"],
                "accumulate_ops_per_layer": sum(
                    r["digital_control"]["accumulate_ops_per_matvec"].values()),
            }

    # Accuracy table, one row per (encoding, setting, scaling).
    table = []
    for r in rows:
        e = seen_energy[(r["encoding"], str(r["setting"]))]
        table.append({
            "encoding": r["encoding"], "setting": r["setting"],
            "scaling": r["scaling"],
            "sqnr_db": r["sqnr_db_pooled"],
            "activation_sqnr_db": r["activation_sqnr_db_pooled"],
            "nrmse": r["nrmse"], "cosine": r["cosine"],
            "e_layer_J": e["e_layer_J"],
            "latency_layer_ns": e["latency_layer_ns"],
            "conversions_per_layer": e["conversions_per_layer"],
            "acc_width_bits": e["acc_width_bits"],
        })

    # Pareto front over (energy, accuracy) at the physically free scaling.
    front = DE.pareto_points({
        f"{r['encoding']}|{r['setting']}": (
            r["encoding"], r["setting"], r["sqnr_db_pooled"])
        for r in rows if r["scaling"] == "per_channel"
    })

    # The decisive comparison.
    ref = next(t for t in table if t["encoding"] == "multi_bit_dac"
               and t["setting"] == 8 and t["scaling"] == "per_channel")
    beats = []
    for t in table:
        if t["scaling"] != "per_channel":
            continue
        if isinstance(t["sqnr_db"], str):
            continue
        if t["sqnr_db"] >= 20.0 and t["e_layer_J"] < ref["e_layer_J"]:
            beats.append({
                "encoding": t["encoding"], "setting": t["setting"],
                "sqnr_db": t["sqnr_db"], "e_layer_J": t["e_layer_J"],
                "energy_vs_dac8": t["e_layer_J"] / ref["e_layer_J"],
                "latency_layer_ns": t["latency_layer_ns"],
            })
    beats.sort(key=lambda d: d["e_layer_J"])

    return {
        "table": table,
        "pareto_front_per_channel": front,
        "reference_dac8_per_channel": {
            "sqnr_db": ref["sqnr_db"], "e_layer_J": ref["e_layer_J"],
            "latency_layer_ns": ref["latency_layer_ns"],
            "conversions_per_layer": ref["conversions_per_layer"],
        },
        "rule": "reaches SQNR >= 20 dB with strictly lower driver energy than "
                "a conventional 8-bit DAC at per_channel scaling",
        "beats_dac8_at_20db": beats,
        "answer": ("yes" if beats else "no"),
        "energy_sensitivity": energy_payload["sensitivity"] if energy_payload else None,
        "bit_serial_vs_dac": {
            str(b): {
                "sqnr_delta_db": _delta(rows, "bit_serial", b, "multi_bit_dac", b),
                "energy_ratio_bitserial_over_dac": (
                    seen_energy[("bit_serial", str(b))]["e_layer_J"]
                    / seen_energy[("multi_bit_dac", str(b))]["e_layer_J"]),
                "latency_ratio_bitserial_over_dac": (
                    seen_energy[("bit_serial", str(b))]["latency_layer_ns"]
                    / seen_energy[("multi_bit_dac", str(b))]["latency_layer_ns"]),
                "conversions_ratio": (
                    seen_energy[("bit_serial", str(b))]["conversions_per_layer"]
                    / seen_energy[("multi_bit_dac", str(b))]["conversions_per_layer"]),
            }
            for b in (4, 6, 8, 10, 12)
        },
    }


def _delta(rows, enc_a, set_a, enc_b, set_b, scaling="per_channel") -> float | str:
    a = next((r["sqnr_db_pooled"] for r in rows
              if r["encoding"] == enc_a and r["setting"] == set_a
              and r["scaling"] == scaling), None)
    b = next((r["sqnr_db_pooled"] for r in rows
              if r["encoding"] == enc_b and r["setting"] == set_b
              and r["scaling"] == scaling), None)
    if isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return "n/a"
    return float(a - b)


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["sqnr", "ppl", "baseline", "cost", "analysis", "all"])
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument("--baseline-windows", type=int, default=20)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    payload = {
        "experiment": "a1_activation_encoding",
        "provenance": PROVENANCE,
        "config": {"interpreter": "/home/meth/norn/py",
                   "contract": "phase4/CONTRACT.md"},
        "rows": [],
    }

    if args.stage == "cost":
        payload["energy_model"] = {
            "constants": DE.constants_block(),
            "derived": DE.derived_block(),
            "per_setting": {
                enc: {str(s): DE.ffn_layer_energy(enc, s) for s in SETTINGS[enc]}
                for enc in DE.ENCODINGS
            },
            "sensitivity": DE.sensitivity_table(),
        }
        common.save(Path(args.out), payload)
        print(f"wrote {args.out}")
        return 0

    out_path = Path(args.out)
    if args.stage == "analysis":
        if not out_path.is_file():
            raise SystemExit(f"{out_path} missing; run --stage sqnr first")
        payload.update(json.loads(out_path.read_text()))
        if "sqnr" not in payload:
            raise SystemExit("run --stage sqnr first")
        payload["analysis"] = build_analysis(payload["sqnr"],
                                            payload.get("energy_model"))
        common.save(out_path, payload)
        print(f"wrote {out_path}")
        return 0

    loaded = common.load_model()
    # Merge into an existing results file so each stage can run as its own
    # process (memory discipline: never two model loads at once).
    if out_path.is_file():
        try:
            payload.update(json.loads(out_path.read_text()))
        except json.JSONDecodeError:
            pass
    if args.stage in ("sqnr", "all"):
        payload["sqnr"] = run_sqnr(loaded, args.windows)
    if args.stage == "baseline":
        payload["baseline"] = run_baseline(loaded, args.baseline_windows)
    if args.stage in ("ppl", "all"):
        payload["ppl"] = run_ppl(loaded, args.windows)
    if args.stage == "all":
        payload["analysis"] = build_analysis(payload["sqnr"], None)
    payload["energy_model"] = {
        "constants": DE.constants_block(),
        "derived": DE.derived_block(),
        "per_setting": {
            enc: {str(s): DE.ffn_layer_energy(enc, s) for s in SETTINGS[enc]}
            for enc in DE.ENCODINGS
        },
        "sensitivity": DE.sensitivity_table(),
    }
    common.save(out_path, payload)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
