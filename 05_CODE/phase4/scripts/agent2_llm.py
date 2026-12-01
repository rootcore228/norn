"""Agent 2 — Gate 1: does an analog FFN with digital activations keep a real LLM's quality?

Owner: Agent 2. Companion report: `reports/phase4/01_GATE1_REAL_LLM.md`.

What is measured, and on what
-----------------------------
Checkpoint   models/Qwen2.5-0.5B (real pretrained, 494,032,768 params), fp32
Corpus       data/wikitext2_test.txt, first N_WINDOWS x 512 tokens (contract §4)
Scored       every position except position 0 of each window (511 per window)
Metric       PPL = exp(mean NLL), ratio vs the fp32 run of the *same* windows

Only FFN `gate_proj` / `up_proj` / `down_proj` are ever modified. Attention, norms,
embeddings and LM head stay digital, per contract §5.

Where the error is injected, and why not only in the output domain
------------------------------------------------------------------
`common.PerturbFFN` is the shared harness and is installed (identity transform) on
every measurement, so the contract's injection path is exercised end to end. But a
*weight-level* error cannot be expressed through it: the hook receives the already
computed `y = x @ W.T` and never sees `x`, so it cannot form `x @ W_pert.T`. The
output-side substitute `y * (1 + sigma*N)` is a different error model (it scales the
output, not the weights). This script therefore injects weight error at the weight:

    y_ana = x @ W_pert.T          == contract §5 with the perturbation folded in

and reports the output-multiplicative reading of the same sigma as a labelled ablation
(`ablation_output_multiplicative_sigma0.01`) so the difference is visible, not hidden.

Two noise models (contract §5)
------------------------------
noise_additive    W_pert = W * (1 + sigma * N) redrawn for every forward pass.
noise_correlated  W_pert = W * (1 + sigma * N) drawn ONCE per layer per run and reused
                  for every token. A crossbar does not re-randomise between tokens.
                  This is the physically honest one.

SQNR
----
Measured on the first 64 tokens of window 0 across all 72 FFN modules (`sqnr_scope` in
every row). The pristine reference outputs are captured once, before any patching, and
reused, so every variant's SQNR is measured against literally the same reference. The
figure is computed from per-module power sums, algebraically identical to contract §3
on the concatenated tensor:

    10*log10( sum_all y^2 / sum_all (y_hat - y)^2 )

Usage
-----
    /home/meth/norn/py scripts/agent2_llm.py                # everything, resumable
    /home/meth/norn/py scripts/agent2_llm.py --only baseline digital
    /home/meth/norn/py scripts/agent2_llm.py --restart      # ignore partial results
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
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

torch.set_num_threads(4)

RAW: Path = common.RAW
CKPT: Path = common.MODEL_DIR / "model.safetensors"
PARTIAL: Path = RAW / "a2_partial.jsonl"

#: Frozen thresholds (contract §8). NOT adjustable after seeing results.
THRESH_STRICT = 1.05
THRESH_MODERATE = 1.10
THRESH_PASS = 1.15
THRESH_FAIL = 1.20

FFN_NAMES = ("gate_proj", "up_proj", "down_proj")
SIGMAS = (0.01, 0.02, 0.03, 0.05, 0.08, 0.10)
DAC_BITS = (4, 6, 8, 10)
INT4_GROUP = 128
SQNR_TOKENS = 64
N_BOOT = 2000
SEED = 1234

#: Window tiers. The machine is shared with three other agents and one fp32 window costs
#: 20-26 s under load, so the full 20-window protocol is applied to the measurements that
#: decide the gate, and to nothing else. Every tier is a *prefix* of the canonical window
#: list, and every ratio is divided by the baseline on the same prefix, so contracting the
#: window count never mixes two different evaluation sets.
TIER_FULL = 20    # gate-deciding rows: baseline, the candidate, the two digital comparators
TIER_SWEEP = 5    # the sigma and DAC curves
TIER_SEEDVAR = 5  # weight-draw replication

#: The 20-window protocol costs ~27 s/window on this host under its current load (three
#: other agents hold ~3 GB each), against ~7 s/window when the coordinator measured it.
#: The baseline plus a handful of full-protocol rows is therefore already ~45 min, and the
#: 22 sweep points at 20 windows would be another ~3 h. So: full protocol for everything
#: that decides the gate, 5 windows for the curves, and every sweep row reports its own
#: (wider) bootstrap CI and its own `n_windows` so the reduction is visible per number
#: rather than buried in a header.


# --------------------------------------------------------------------------- #
# Quantisation primitives — pure functions, no in-place, no global RNG
# --------------------------------------------------------------------------- #
def quant_weight_per_channel_int8(W: torch.Tensor) -> torch.Tensor:
    """Symmetric INT8, one scale per output channel (row of W), round-half-even.

    scale = max|W_row| / 127; values clamped to [-127, 127]; dequantised back to a
    float tensor of the same shape, i.e. what the array would actually deliver.
    Zeros map to zeros exactly (symmetric grid, no zero-point).
    """
    s = W.abs().amax(dim=1, keepdim=True).clamp_min(1e-30) / 127.0
    return (torch.round(W / s).clamp(-127.0, 127.0) * s).to(W.dtype)


def quant_weight_group_int4(W: torch.Tensor, group: int = INT4_GROUP) -> torch.Tensor:
    """Symmetric INT4, one scale per contiguous group of `group` input channels.

    K-8's scheme (group-128) reproduced so the digital baseline is like-for-like.
    """
    out_f, in_f = W.shape
    if in_f % group:
        raise ValueError(f"input dim {in_f} not divisible by group {group}")
    g = W.reshape(out_f, in_f // group, group)
    s = g.abs().amax(dim=2, keepdim=True).clamp_min(1e-30) / 7.0
    q = torch.round(g / s).clamp(-7.0, 7.0) * s
    return q.reshape(out_f, in_f).to(W.dtype)


def quant_act_per_row_int8(x: torch.Tensor) -> torch.Tensor:
    """Symmetric INT8 activations, one scale per row (token). Dynamic, per row."""
    s = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30) / 127.0
    return torch.round(x / s).clamp(-127.0, 127.0) * s


def quant_act_dac(x: torch.Tensor, full_scale: float, bits: int):
    """b-bit RNE activation quantiser over a FIXED +-full_scale (contract §6).

    Symmetric signed b-bit: levels -lv..+lv, lv = 2**(bits-1)-1, step = full_scale/lv.
    Values outside +-full_scale clip, and the clipped fraction is returned: a real
    converter with a fixed reference clips, it does not renormalise per token.

    Returns (x_quantised, clip_fraction).
    """
    lv = float(2 ** (bits - 1) - 1)
    step = float(full_scale) / lv
    if step == 0.0:
        return x.clone(), 0.0
    clip = float((x.abs() > full_scale).to(torch.float64).mean())
    q = torch.round(x / step).clamp(-lv, lv) * step
    return q, clip


# --------------------------------------------------------------------------- #
# Module bookkeeping
# --------------------------------------------------------------------------- #
def ffn_modules(model: nn.Module) -> dict[str, nn.Linear]:
    return {
        name: mod
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in FFN_NAMES
    }


def layer_of(name: str) -> int:
    return int(name.split("model.layers.")[1].split(".")[0])


def stable_hash(name: str) -> int:
    """Stable 32-bit module id (Python's hash() is salted per process).

    Must be collision-free across the 72 modules: a collision would silently give two
    different layers the *same* noise realisation, which is a different physical model
    (correlated error across layers) than the one being tested. `zlib.crc32` over the
    full name is used rather than a prefix slice, which collided 28 times in 72.
    """
    import zlib

    h = zlib.crc32(name.encode())
    if h in _HASH_SEEN_SEEN and _HASH_SEEN_SEEN[h] != name:
        raise RuntimeError(f"stable_hash collision: {name} vs {_HASH_SEEN_SEEN[h]}")
    _HASH_SEEN_SEEN[h] = name
    return h


_HASH_SEEN_SEEN: dict[int, str] = {}


class FFNPatch:
    """Install weight- and/or input-level error on the 72 FFN Linears; restore on exit.

    weight_mode   "exact" | "int8" | "int4"     static, programmed once on entry
    act_mode      None | "int8" | "dac:<bits>"  per call, before the matmul
    noise         None | "additive" | "correlated"
    sigma         magnitude for either noise mode
    seed          seed for the noise draws (deterministic given seed + call order)
    exact_layers  layer indices kept fully digital (selective-fallback experiment)

    Restoration copies the checkpoint tensor back into the live storage, so the exit
    state is bit-exactly the fp32 baseline rather than merely close.
    """

    def __init__(self, model: nn.Module, weight_mode: str = "exact", act_mode: str | None = None,
                 noise: str | None = None, sigma: float = 0.0, seed: int = SEED,
                 full_scale: dict[str, float] | None = None,
                 exact_layers: set[int] | None = None):
        self.model = model
        self.weight_mode = weight_mode
        self.act_mode = act_mode
        self.noise = noise
        self.sigma = float(sigma)
        self.seed = int(seed)
        self.full_scale = full_scale or {}
        self.exact_layers = exact_layers or set()
        self.mods: dict[str, nn.Linear] = {}
        self.names: list[str] = []
        self._pre: list = []
        self._post: list = []
        self._saved: dict[str, torch.Tensor] = {}
        self._calls: dict[str, int] = {}
        self._clip: dict[str, list[float]] = {}

    # -- helpers ------------------------------------------------------------- #
    def _is_exact_layer(self, name: str) -> bool:
        return layer_of(name) in self.exact_layers

    def _program(self, name: str, W: torch.Tensor, noise: torch.Tensor | None) -> torch.Tensor:
        if self._is_exact_layer(name):
            return W
        out = W
        if self.weight_mode == "int8":
            out = quant_weight_per_channel_int8(out)
        elif self.weight_mode == "int4":
            out = quant_weight_group_int4(out)
        if noise is not None:
            out = out * (1.0 + self.sigma * noise)
        return out

    def __enter__(self) -> "FFNPatch":
        self.mods = ffn_modules(self.model)
        self.names = sorted(self.mods)
        if self.noise == "correlated":
            # ONE draw per layer for the whole run.
            for name in self.names:
                m = self.mods[name]
                g = torch.Generator().manual_seed(self.seed * 1_000_003 + stable_hash(name))
                n = torch.randn(m.weight.shape, generator=g, dtype=torch.float32)
                m.weight.data.copy_(self._program(name, m.weight.data, n))
                del n
        elif self.weight_mode != "exact":
            for name in self.names:
                m = self.mods[name]
                m.weight.data.copy_(self._program(name, m.weight.data, None))

        for name in self.names:
            m = self.mods[name]
            if self.noise == "additive" and name not in self._additive_skip():
                self._pre.append(m.register_forward_pre_hook(self._additive_pre(name)))
                self._post.append(m.register_forward_hook(self._additive_post(name)))
            if self.act_mode is not None:
                self._pre.append(m.register_forward_pre_hook(self._act_pre(name)))
        return self

    def _additive_skip(self) -> set[str]:
        return {n for n in self.names if self._is_exact_layer(n)}

    def __exit__(self, *exc) -> None:
        for h in self._pre + self._post:
            h.remove()
        self._pre.clear()
        self._post.clear()
        from safetensors import safe_open

        with safe_open(str(CKPT), framework="pt") as f:
            for name, m in self.mods.items():
                m.weight.data.copy_(f.get_tensor(f"{name}.weight"))
        self._saved.clear()

    # -- per-call hooks ------------------------------------------------------ #
    def _additive_pre(self, name: str):
        def pre(module, args):
            self._saved[name] = module.weight.data
            c = self._calls.get(name, 0)
            self._calls[name] = c + 1
            g = torch.Generator().manual_seed(self.seed * 7_919 + stable_hash(name) * 31 + c)
            n = torch.randn(module.weight.shape, generator=g, dtype=torch.float32)
            module.weight.data = self._program(name, self._saved[name], n)
            del n
        return pre
    def _additive_post(self, name: str):
        def post(module, args, out):
            module.weight.data = self._saved.pop(name)
        return post

    def _act_pre(self, name: str):
        bits = None if self.act_mode == "int8" else int(self.act_mode.split(":")[1])

        def pre(module, args):
            x = args[0]
            if bits is None:
                return (quant_act_per_row_int8(x),) + tuple(args[1:])
            xq, clip = quant_act_dac(x, self.full_scale.get(name, 0.0), bits)
            self._clip.setdefault(name, []).append(clip)
            return (xq,) + tuple(args[1:])
        return pre


# --------------------------------------------------------------------------- #
# SQNR reference, captured once before any patching
# --------------------------------------------------------------------------- #
class SQNRRef:
    """Pristine FFN outputs on a short prefix, plus their power, kept for the run."""

    def __init__(self, model: nn.Module, prefix: np.ndarray):
        self.ids = np.asarray(prefix, dtype=np.int64)
        self.out: dict[str, torch.Tensor] = {}
        self.pow: dict[str, float] = {}
        # 72 modules x 64 x (4864 or 896) fp32 = 63 MB held for the whole run. fp32 is
        # kept deliberately: a bf16 reference would put a ~46 dB rounding floor under
        # every SQNR figure, which is uncomfortably close to what this experiment is
        # trying to resolve and would be a hidden source of flattery.

        def hk(name):
            def h(module, args, out):
                self.out[name] = out.detach().clone()
                self.pow[name] = float((out.to(torch.float64) ** 2).sum())
            return h

        hs = [m.register_forward_hook(hk(n)) for n, m in ffn_modules(model).items()]
        with torch.no_grad():
            model(torch.from_numpy(self.ids).unsqueeze(0))
        for h in hs:
            h.remove()
        self.total_pow = float(sum(self.pow.values()))

    def measure(self, model: nn.Module) -> dict:
        """Run the *patched* model on the reference prefix and compare."""
        err: dict[str, float] = {}

        def hk(name):
            def h(module, args, out):
                d = out.to(torch.float64) - self.out[name].to(torch.float64)
                err[name] = float((d * d).sum())
            return h

        hs = [m.register_forward_hook(hk(n)) for n, m in ffn_modules(model).items()]
        with torch.no_grad():
            model(torch.from_numpy(self.ids).unsqueeze(0))
        for h in hs:
            h.remove()
        per = {n: _db(self.pow[n], err.get(n, 0.0)) for n in self.pow}
        total_e = float(sum(err.values()))
        return {
            "sqnr_db": _db(self.total_pow, total_e),
            "nrmse": math.sqrt(total_e / self.total_pow) if self.total_pow > 0 else float("inf"),
            "per_module": per,
            # Kept so per-layer aggregation is done from powers, never by inverting dB
            # (inverting "inf" would be a silent lie).
            "pow": dict(self.pow),
            "err": {n: err.get(n, 0.0) for n in self.pow},
        }


def _db(p: float, e: float):
    """Contract §3 SQNR, degenerate cases named rather than clamped."""
    if p == 0.0 and e == 0.0:
        return "undefined_0_0"
    if e == 0.0:
        return "inf"
    if p == 0.0:
        return "-inf"
    return 10.0 * math.log10(p / e)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def nll_argmax_window(model: nn.Module, w: np.ndarray, head_chunk: int = 128):
    """Per-position NLL and argmax for one window.

    The LM head is applied in position chunks. The vocabulary is 151,936, so a full
    512-position logits tensor is 311 MB -- a third of this process's entire budget.
    Chunking is numerically identical (the same rows of the same matmul) and is tested
    against the unchunked path; it exists purely so the run survives a shared machine.
    """
    ids = torch.from_numpy(np.asarray(w, dtype=np.int64)).unsqueeze(0)
    body = model.model(ids, use_cache=False).last_hidden_state[0, :-1, :]
    targets = ids[0, 1:]
    nll = torch.empty(body.shape[0], dtype=torch.float64)
    am = torch.empty(body.shape[0], dtype=torch.int64)
    for i in range(0, body.shape[0], head_chunk):
        logits = model.lm_head(body[i:i + head_chunk]).float()
        lse = torch.logsumexp(logits, dim=-1)
        nll[i:i + head_chunk] = (lse - logits.gather(
            1, targets[i:i + head_chunk].unsqueeze(1)).squeeze(1)).to(torch.float64)
        am[i:i + head_chunk] = logits.argmax(dim=-1)
        del logits, lse
    del body
    return nll.numpy(), am.numpy()


def evaluate(model, chunks, sqnr_ref: SQNRRef, patch_factory=None,
             want_sqnr: bool = True) -> dict:
    """Score every window under `patch_factory()`, with the shared harness installed."""
    t0 = time.time()
    per_window: list[float] = []
    argmax_rows: list[np.ndarray] = []
    n_tok, total = 0, 0.0
    clip_frac = None

    ctx = patch_factory() if patch_factory is not None else None
    # common.PerturbFFN is installed as an identity transform on every run: it proves
    # the contract's injection path is live and must leave numbers untouched.
    harness = common.PerturbFFN(model, lambda y, name: y)
    if ctx is not None:
        ctx.__enter__()
    harness.__enter__()
    try:
        # SQNR is measured FIRST, on the same prefix every time, so a variant's SQNR
        # does not depend on how many windows were scored (which would matter for the
        # additive model, whose draw sequence advances per forward pass).
        sq = sqnr_ref.measure(model) if want_sqnr else None
        for w in chunks:
            nll, am = nll_argmax_window(model, w)
            total += float(nll.sum())
            per_window.append(float(nll.mean()))
            n_tok += int(nll.shape[0])
            argmax_rows.append(am)
        if ctx is not None and ctx._clip:
            vals = [v for vs in ctx._clip.values() for v in vs]
            clip_frac = float(np.mean(vals)) if vals else 0.0
    finally:
        harness.__exit__(None, None, None)
        if ctx is not None:
            ctx.__exit__(None, None, None)

    mean_nll = total / max(n_tok, 1)
    return {
        "nll": mean_nll,
        "ppl": float(math.exp(mean_nll)),
        "n_tokens": n_tok,
        "nll_per_window": per_window,
        "argmax": np.stack(argmax_rows),
        "sqnr_db": sq["sqnr_db"] if sq else None,
        "nrmse": sq["nrmse"] if sq else None,
        "sqnr_per_module": sq["per_module"] if sq else None,
        "sqnr_pow": sq["pow"] if sq else None,
        "sqnr_err": sq["err"] if sq else None,
        "clip_frac": clip_frac,
        "wall_s": time.time() - t0,
    }


def bootstrap_ratio(base: list[float], var: list[float], n_boot: int = N_BOOT,
                    seed: int = 777) -> dict:
    """Paired bootstrap over windows: exp(mean NLL_var - mean NLL_base) per resample."""
    b = np.asarray(base, dtype=np.float64)
    v = np.asarray(var, dtype=np.float64)
    if b.shape != v.shape or b.size == 0:
        return {"ci_lo": None, "ci_hi": None, "ci_median": None, "n_boot": 0}
    rng = np.random.default_rng(seed)
    n = b.size
    idx = rng.integers(0, n, size=(n_boot, n))
    ratios = np.exp(v[idx].mean(axis=1) - b[idx].mean(axis=1))
    return {
        "ci_lo": float(np.percentile(ratios, 2.5)),
        "ci_hi": float(np.percentile(ratios, 97.5)),
        "ci_median": float(np.percentile(ratios, 50)),
        "n_boot": n_boot,
    }


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def load_partial() -> dict[str, dict]:
    if not PARTIAL.is_file():
        return {}
    rows = {}
    for line in PARTIAL.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["key"]] = r
    return rows


def append_partial(row: dict) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with PARTIAL.open("a") as f:
        f.write(json.dumps(row, default=_json) + "\n")


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float):
        if math.isinf(o):
            return "inf" if o > 0 else "-inf"
        if math.isnan(o):
            return "nan"
        return o
    raise TypeError(f"not serialisable: {type(o)}")


# --------------------------------------------------------------------------- #
# DAC full scale, calibrated on a window disjoint from the eval set
# --------------------------------------------------------------------------- #
@torch.no_grad()
def calibrate_full_scale(model: nn.Module, calib_ids: np.ndarray) -> dict[str, float]:
    """Per-module max|x| over a calibration window that is NOT one of the eval windows."""
    ids = torch.from_numpy(np.asarray(calib_ids, dtype=np.int64)).unsqueeze(0)
    acc: dict[str, float] = {}

    def hk(name):
        def h(module, args):
            acc[name] = max(acc.get(name, 0.0), float(args[0].abs().max()))
        return h

    hs = [m.register_forward_pre_hook(hk(n)) for n, m in ffn_modules(model).items()]
    model(ids)
    for h in hs:
        h.remove()
    return acc


# --------------------------------------------------------------------------- #
# Generation — separate regime, never conflated with PPL
# --------------------------------------------------------------------------- #
@torch.no_grad()
def greedy_generate(model, prompt: np.ndarray, n_new: int = 40) -> list[int]:
    """Greedy decode with an explicit KV cache, one token at a time.

    Written out rather than calling `model.generate` so the decoding rule is visible and
    identical between variants: argmax over the fp32 logits of the last position, no
    sampling, no repetition penalty, no EOS stop (EOS = pad = 151643 in this checkpoint,
    and stopping early would silently change the compared length).
    """
    ids = torch.from_numpy(np.asarray(prompt, dtype=np.int64)).unsqueeze(0)
    out = model(ids, use_cache=True)
    past = out.past_key_values
    nxt = int(out.logits[0, -1, :].argmax())
    del out
    generated = [nxt]
    for _ in range(n_new - 1):
        if nxt == 151643:  # EOS: stop, recorded by length
            break
        step = torch.tensor([[nxt]], dtype=torch.int64)
        out = model(step, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = int(out.logits[0, -1, :].argmax())
        del out
        generated.append(nxt)
    del past
    return generated


def run_generation(model, tok, w0: np.ndarray, cfg: dict, prov: str) -> dict:
    prompt = np.asarray(w0[:128], dtype=np.int64)
    t0 = time.time()
    fp = greedy_generate(model, prompt)
    t_fp = time.time() - t0

    t1 = time.time()
    ctx = FFNPatch(model, weight_mode="int8", noise="correlated", sigma=0.01, seed=SEED)
    ctx.__enter__()
    try:
        rec = greedy_generate(model, prompt)
    finally:
        ctx.__exit__(None, None, None)
    t_rec = time.time() - t1
    # Confirm the patch really did restore before anything else touches the model.
    restored = greedy_generate(model, prompt)

    agree = [int(a == b) for a, b in zip(fp, rec)]
    first_div = next((i for i, a in enumerate(agree) if a == 0), None)
    # Once the sequences diverge, every later position compares different histories, so
    # the agreeing fraction must be read together with the first divergence index.
    tail = agree[first_div:] if first_div is not None else []
    return {
        "experiment": "GATE1_autoregressive_generation",
        "provenance": prov,
        "config": {**cfg, "mode": "GREEDY GENERATION (not teacher-forced PPL)",
                   "prompt": "first 128 tokens of eval window 0", "n_new_tokens": 40,
                   "decoding": "argmax on fp32 logits, KV cache, no sampling, no penalty, "
                               "stop on EOS 151643"},
        "rows": [
            {"variant": "fp32_generation", "provenance": prov, "seed": SEED, "sigma": None,
             "bits": None, "ppl": None, "ppl_ratio": None, "nll": None, "sqnr_db": None,
             "nll_per_window": None, "n_new_tokens": len(fp), "tokens": fp,
             "token_text": tok.decode(fp), "wall_s": t_fp,
             "note": "greedy decode; generation, not PPL"},
            {"variant": "reconciled_generation", "provenance": prov, "seed": SEED,
             "sigma": 0.01, "bits": None, "ppl": None, "ppl_ratio": None, "nll": None,
             "sqnr_db": None, "nll_per_window": None, "n_new_tokens": len(rec),
             "tokens": rec, "token_text": tok.decode(rec), "wall_s": t_rec,
             "note": "Architecture C: INT8 per-channel weights + correlated sigma=0.01"},
            {"variant": "fp32_generation_after_patch_exit", "provenance": prov,
             "seed": SEED, "sigma": None, "bits": None, "ppl": None, "ppl_ratio": None,
             "nll": None, "sqnr_db": None, "nll_per_window": None,
             "n_new_tokens": len(restored), "tokens": restored,
             "token_text": tok.decode(restored), "wall_s": None,
             "note": "control: must equal fp32_generation if restoration is exact"},
        ],
        "comparison": {
            "first_divergence_index": first_div,
            "agree_positions": int(sum(agree)),
            "agree_fraction": float(np.mean(agree)),
            "agree_fraction_after_divergence": float(np.mean(tail)) if tail else None,
            "n_positions_compared": len(agree),
            "n_positions_after_divergence": len(tail),
            "restoration_exact": restored == fp,
            "caveat": "after first divergence the two sequences have different prefixes, "
                      "so agreement there measures drift, not per-token fidelity",
        },
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["baseline", "digital", "analog", "layerwise", "generation"])
    ap.add_argument("--restart", action="store_true")
    ap.add_argument("--windows", type=int, default=common.DEFAULT_WINDOWS)
    args = ap.parse_args()

    if args.restart and PARTIAL.is_file():
        PARTIAL.unlink()
    done = load_partial()

    t_start = time.time()
    L = common.load_model()
    model, tok, ids = L.model, L.tokenizer, L.ids
    n_win = args.windows
    chunks = common.windows(ids, n_win)
    # Sweep tiers are prefixes of the canonical window list, clamped to n_win.
    n_sweep = min(TIER_SWEEP, n_win)
    n_seedvar = min(TIER_SEEDVAR, n_win)
    sweep_chunks = chunks[:n_sweep]
    common.seed_everything(SEED)

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    log(f"model loaded; {len(chunks)} windows (sweep tier {n_sweep}); "
        f"{len(ffn_modules(model))} FFN modules")

    prov = "SIMULATED"
    base_cfg = {
        "model": "Qwen2.5-0.5B",
        "checkpoint": "models/Qwen2.5-0.5B",
        "corpus": "data/wikitext2_test.txt",
        "context": common.CONTEXT,
        "n_windows": n_win,
        "n_scored_tokens": n_win * (common.CONTEXT - 1),
        "scoring": "all positions except position 0 of each window",
        "dtype": "float32",
        "window_tiers": {
            "gate_deciding": n_win,
            "parameter_sweeps": n_sweep,
            "weight_draw_replication": n_seedvar,
            "why": "shared 13 GiB CPU-only host; one fp32 window costs 20-26 s under load. "
                   "Sweeps use a prefix of the same window list and are divided by the "
                   "baseline on the same prefix, so tiers never mix evaluation sets.",
        },
        "sqnr_scope": f"first {SQNR_TOKENS} tokens of window 0, all 72 FFN modules",
        "sqnr_definition": "10*log10(sum y^2 / sum (y_hat-y)^2), contract §3",
        "bootstrap": {"n_boot": N_BOOT, "paired": True, "resample": "windows with replacement"},
        "thresholds": {"strict": THRESH_STRICT, "moderate": THRESH_MODERATE,
                       "pass": THRESH_PASS, "fail": THRESH_FAIL},
        "harness": "common.PerturbFFN installed as identity transform on every run; "
                   "weight error injected at W per contract §5",
    }

    sqnr_ref = SQNRRef(model, chunks[0][:SQNR_TOKENS])
    log("SQNR reference captured")

    want = set(args.only) if args.only else {"baseline", "digital", "analog", "layerwise", "generation"}

    # ---------------- 1. fp32 baseline ------------------------------------ #
    base_row = done.get("fp32")
    base_argmax_path = RAW / "a2_baseline_argmax.npy"
    if base_row is not None and base_row.get("n_windows") != n_win:
        # A baseline from a different window count cannot be divided into (contract §4).
        log(f"discarding baseline computed on {base_row.get('n_windows')} windows")
        base_row = None
    if "baseline" in want and base_row is None:
        log("fp32 baseline ...")
        r = evaluate(model, chunks, sqnr_ref, None)
        np.save(base_argmax_path, r["argmax"])
        base_row = {
            "key": "fp32", "variant": "fp32", "provenance": prov, "seed": SEED,
            "sigma": None, "bits": None, "weight_mode": "exact", "act_mode": None,
            "ppl": r["ppl"], "ppl_ratio": 1.0, "nll": r["nll"], "n_tokens": r["n_tokens"],
            "sqnr_db": r["sqnr_db"], "nrmse": r["nrmse"],
            "nll_per_window": r["nll_per_window"], "agreement": 1.0,
            "agreement_n": int(r["n_tokens"]), "n_windows": n_win,
            "wall_s": r["wall_s"], "ci_lo": None, "ci_hi": None,
            "note": "fp32 reference; SQNR must be the string 'inf'",
        }
        append_partial(base_row)
        done["fp32"] = base_row
        log(f"  fp32 PPL {r['ppl']:.4f} NLL {r['nll']:.6f} SQNR {r['sqnr_db']} {r['wall_s']:.0f}s")
    if base_row is None:
        log("baseline missing -- cannot form ratios")
        return 2

    base_nll = base_row["nll_per_window"]
    common.save(RAW / "a2_baseline.json", {
        "experiment": "GATE1_fp32_baseline_real_llm",
        "provenance": prov, "config": base_cfg, "rows": [base_row],
    })

    def make_row(key, variant, r, sigma=None, bits=None, weight_mode="exact",
                 act_mode=None, extra=None, k=None):
        """Build a result row; ratios and CIs use the baseline on the SAME windows.

        `k` is the number of prefix windows the variant was scored on (all window sets
        are prefixes of the canonical list, so the restricted baseline is exact).
        """
        k = k if k is not None else n_win
        b_sub = base_nll[:k]
        b_ppl = float(np.exp(np.mean(b_sub)))
        row = {
            "key": key, "variant": variant, "provenance": prov, "seed": SEED,
            "sigma": sigma, "bits": bits, "weight_mode": weight_mode, "act_mode": act_mode,
            "ppl": r["ppl"], "ppl_ratio": float(r["ppl"] / b_ppl),
            "baseline_ppl_same_windows": b_ppl,
            "nll": r["nll"], "n_tokens": r["n_tokens"],
            "sqnr_db": r["sqnr_db"], "nrmse": r["nrmse"],
            "sqnr_pow": r.get("sqnr_pow"), "sqnr_err": r.get("sqnr_err"),
            "nll_per_window": r["nll_per_window"], "n_windows": k,
            "wall_s": r["wall_s"], "clip_frac": r["clip_frac"],
        }
        row.update(bootstrap_ratio(b_sub, r["nll_per_window"]))
        if extra:
            row.update(extra)
        return row

    # argmax agreement needs the baseline argmax; recompute cheaply if not cached.
    if base_argmax_path.is_file():
        base_argmax = np.load(base_argmax_path)
    else:
        base_argmax = None
        log("WARNING: baseline argmax cache missing; agreement will be omitted")

    def finish_row(row, r):
        """Attach argmax agreement against the fp32 baseline on the same windows."""
        k = row.get("n_windows", n_win)
        if base_argmax is not None and base_argmax.shape[0] >= k:
            eq = r["argmax"] == base_argmax[:k]
            row["agreement"] = float(eq.mean())
            row["agreement_n"] = int(eq.size)
        else:
            row["agreement"] = None
            row["agreement_n"] = 0
        return row

    # ---------------- 2. digital baselines -------------------------------- #
    digital_rows = []
    # `k` is the window tier. INT8-only and INT4-only are the two digital references the
    # verdict argues against, so they get the full protocol; the combined weight+activation
    # rows are curves and get the sweep tier.
    digital_specs = [
        ("digital_int8w", "int8", None, n_win,
         "INT8 weights per-channel, activations exact"),
        ("digital_int4w", "int4", None, n_win,
         "INT4 weights group-128, activations exact"),
        ("digital_int8w_int8a", "int8", "int8", n_sweep,
         "INT8 weights per-channel + INT8 per-row activations"),
        ("digital_int4w_int8a", "int4", "int8", n_sweep,
         "INT4 weights group-128 + INT8 per-row activations"),
    ]
    if "digital" in want:
        for key, wm, am, k, note in digital_specs:
            if key in done and done[key].get("n_windows") == k:
                digital_rows.append(done[key])
                continue
            log(f"digital {key} ({k} windows) ...")
            fac = (lambda wm=wm, am=am: FFNPatch(model, weight_mode=wm, act_mode=am))
            r = evaluate(model, chunks[:k], sqnr_ref, fac)
            row = finish_row(make_row(key, key, r, weight_mode=wm, act_mode=am, k=k,
                                      extra={"note": note}), r)
            append_partial(row)
            done[key] = row
            digital_rows.append(row)
            log(f"  PPL {row['ppl']:.4f} ratio {row['ppl_ratio']:.4f} "
                f"CI [{row['ci_lo']:.4f},{row['ci_hi']:.4f}] SQNR {row['sqnr_db']} "
                f"agree {row['agreement']} {row['wall_s']:.0f}s")
        common.save(RAW / "a2_digital.json", {
            "experiment": "GATE1_digital_quantised_baselines",
            "provenance": prov, "config": base_cfg, "rows": digital_rows,
        })

    # ---------------- 3. analog variants ---------------------------------- #
    analog_rows = []
    if "analog" in want:
        for s in SIGMAS:
            key = f"noise_correlated_sigma{s:.2f}"
            if key in done and done[key].get("n_windows") == n_sweep:
                analog_rows.append(done[key])
                continue
            log(f"analog {key} ...")
            fac = (lambda s=s: FFNPatch(model, noise="correlated", sigma=s))
            r = evaluate(model, sweep_chunks, sqnr_ref, fac)
            row = finish_row(make_row(key, "noise_correlated", r, sigma=s, k=n_sweep,
                                      extra={"note": "one weight draw per layer, reused for every token"}), r)
            append_partial(row)
            done[key] = row
            analog_rows.append(row)
            log(f"  PPL {row['ppl']:.4f} ratio {row['ppl_ratio']:.4f} SQNR {row['sqnr_db']} "
                f"agree {row['agreement']} {row['wall_s']:.0f}s")

        for s in SIGMAS:
            key = f"noise_additive_sigma{s:.2f}"
            if key in done and done[key].get("n_windows") == n_sweep:
                analog_rows.append(done[key])
                continue
            log(f"analog {key} ...")
            fac = (lambda s=s: FFNPatch(model, noise="additive", sigma=s))
            r = evaluate(model, sweep_chunks, sqnr_ref, fac)
            row = finish_row(make_row(key, "noise_additive", r, sigma=s, k=n_sweep,
                                      extra={"note": "weight noise redrawn every forward pass"}), r)
            append_partial(row)
            done[key] = row
            analog_rows.append(row)
            log(f"  PPL {row['ppl']:.4f} ratio {row['ppl_ratio']:.4f} SQNR {row['sqnr_db']} "
                f"agree {row['agreement']} {row['wall_s']:.0f}s")

        calib = calibrate_full_scale(model, ids[-common.CONTEXT:])
        common.save(RAW / "a2_dac_fullscale.json", {
            "experiment": "GATE1_dac_full_scale_calibration", "provenance": prov,
            "config": {**base_cfg,
                       "calibration_window": "last 512 corpus tokens (disjoint from eval windows 0..N-1)"},
            "rows": [{"module": k, "full_scale": v} for k, v in sorted(calib.items())],
        })
        for b in DAC_BITS:
            key = f"dac_int4w_act{b}b"
            if key in done and done[key].get("n_windows") == n_sweep:
                analog_rows.append(done[key])
                continue
            log(f"analog {key} ...")
            fac = (lambda b=b: FFNPatch(model, weight_mode="int4", act_mode=f"dac:{b}",
                                        full_scale=calib))
            r = evaluate(model, sweep_chunks, sqnr_ref, fac)
            row = finish_row(make_row(key, "dac_quantised", r, bits=b, weight_mode="int4", k=n_sweep,
                                      act_mode=f"dac:{b}",
                                      extra={"note": "current Norn configuration: b-bit activation DAC (fixed full scale, calibrated on disjoint window), INT4 weights",
                                             "activation_full_scale": "per-module max|x| on calibration window"}), r)
            append_partial(row)
            done[key] = row
            analog_rows.append(row)
            log(f"  PPL {row['ppl']:.4f} ratio {row['ppl_ratio']:.4f} SQNR {row['sqnr_db']} "
                f"clip {row['clip_frac']} agree {row['agreement']} {row['wall_s']:.0f}s")

        key = "reconciled_int8w_corr0.01"
        if key not in done or done[key].get("n_windows") != n_win:
            log(f"analog {key} ...")
            fac = (lambda: FFNPatch(model, weight_mode="int8", noise="correlated", sigma=0.01))
            r = evaluate(model, chunks, sqnr_ref, fac)
            row = finish_row(make_row(key, "reconciled", r, sigma=0.01, weight_mode="int8",
                                      extra={"note": "Architecture C: exact activations, INT8 per-channel weights, correlated sigma=0.01"}), r)
            append_partial(row)
            done[key] = row
        analog_rows.append(done[key])
        log(f"  reconciled: PPL {done[key]['ppl']:.4f} ratio {done[key]['ppl_ratio']:.4f} "
            f"SQNR {done[key]['sqnr_db']} agree {done[key]['agreement']}")

        # Labeled ablation: the same sigma read as OUTPUT-multiplicative error through
        # common.PerturbFFN. Not a variant; it exists to show what the output-domain
        # shortcut would have claimed. Excluded from the Gate-1 verdict.
        key = "ablation_output_multiplicative_sigma0.01"
        if key not in done or done[key].get("n_windows") != n_win:
            log(f"ablation {key} ...")
            fac = (lambda: FFNPatch(model, weight_mode="int8"))
            r = evaluate_perturbffn_multiplicative(model, chunks, sqnr_ref, fac, 0.01)
            row = finish_row(make_row(key, "ablation_output_multiplicative", r, sigma=0.01,
                                      weight_mode="int8",
                                      extra={"note": "ABLATION, not a Gate-1 variant: y -> y*(1+sigma*N) per forward via common.PerturbFFN; an output-scaling model, not a weight error"}), r)
            append_partial(row)
            done[key] = row
        analog_rows.append(done[key])

        common.save(RAW / "a2_analog.json", {
            "experiment": "GATE1_analog_ffn_variants",
            "provenance": prov, "config": base_cfg, "rows": analog_rows,
        })

    # ---------------- 4. layer-wise sensitivity + selective fallback ------ #
    if "layerwise" in want:
        recon = done.get("reconciled_int8w_corr0.01")
        lw_rows: list[dict] = []
        aggregate: dict = {}
        if recon is not None:
            per = {m: d for m, d in recon["sqnr_per_module"].items()}
            for name, db in per.items():
                lw_rows.append({"layer": layer_of(name), "proj": name.rsplit(".", 1)[-1],
                                "module": name, "sqnr_db": db, "provenance": prov,
                                "sigma": 0.01, "bits": 8, "variant": "reconciled_int8w_corr0.01"})
            lw_rows.sort(key=lambda r: (r["layer"], r["proj"]))
            layers = sorted({r["layer"] for r in lw_rows})
            per_layer = {}
            for L0 in layers:
                mods = [r for r in lw_rows if r["layer"] == L0]
                ps = [recon["sqnr_pow"][r["module"]] for r in mods]
                es = [recon["sqnr_err"][r["module"]] for r in mods]
                per_layer[L0] = _db(float(sum(ps)), float(sum(es)))
            ordered = sorted(per_layer.items(), key=lambda kv: kv[1])
            aggregate = {
                "overall_sqnr_db": recon["sqnr_db"],
                "n_modules": len(lw_rows),
                "worst_module": min(lw_rows, key=lambda r: r["sqnr_db"] if isinstance(r["sqnr_db"], float) else 1e9),
                "best_module": max(lw_rows, key=lambda r: r["sqnr_db"] if isinstance(r["sqnr_db"], float) else -1e9),
                "per_layer_sqnr_db": {str(k): v for k, v in per_layer.items()},
                "layer_rank_worst_first": [k for k, _ in ordered],
                "layer_sqnr_range_db": (max(per_layer.values()) - min(per_layer.values())) if per_layer else None,
            }
            log("layerwise ranks: " + ", ".join(f"L{k}:{v:.2f}" for k, v in ordered[:6]))

        # Selective digital fallback: the K worst layers kept fully digital, rest analog.
        # Measured at the SWEEP tier, alongside a reconciled row on the same windows, so
        # the fallback gain is read off a matched pair rather than against a 20-window
        # figure (a fallback PPL and a 20-window reconciled PPL are not comparable).
        fallback_rows = []
        if recon is not None:
            key_ref = "reconciled_int8w_corr0.01_sweepTier"
            if key_ref not in done or done[key_ref].get("n_windows") != n_sweep:
                log(f"fallback reference {key_ref} ...")
                fac = (lambda: FFNPatch(model, weight_mode="int8", noise="correlated",
                                        sigma=0.01))
                r = evaluate(model, sweep_chunks, sqnr_ref, fac)
                row = finish_row(make_row(key_ref, "reconciled", r, sigma=0.01,
                                          weight_mode="int8", k=n_sweep,
                                          extra={"note": f"Architecture C on the {n_sweep}-window "
                                                         "sweep tier, reference for the "
                                                         "selective-fallback comparison"}), r)
                append_partial(row)
                done[key_ref] = row
            fallback_rows.append(done[key_ref])

            ordered = aggregate.get("layer_rank_worst_first") or []
            for K in (4, 8):
                key = f"reconciled_fallback_top{K}_digital"
                if key in done and done[key].get("n_windows") == n_sweep:
                    fallback_rows.append(done[key])
                    continue
                if len(ordered) < K:
                    continue
                exact = set(ordered[:K])
                log(f"fallback K={K} digital layers {sorted(exact)} ...")
                fac = (lambda exact=exact: FFNPatch(model, weight_mode="int8", noise="correlated",
                                                    sigma=0.01, exact_layers=exact))
                r = evaluate(model, sweep_chunks, sqnr_ref, fac)
                row = finish_row(make_row(key, "reconciled_fallback", r, sigma=0.01,
                                          weight_mode="int8", k=n_sweep,
                                          extra={"note": f"top-{K} worst-SQNR layers kept fully digital "
                                                         "(exact fp32 weights, no device error); "
                                                         f"remaining {24 - K} layers INT8 + correlated sigma=0.01",
                                                 "digital_layers": sorted(exact),
                                                 "comparison_reference": "reconciled_int8w_corr0.01_sweepTier"}), r)
                append_partial(row)
                done[key] = row
                fallback_rows.append(row)
                log(f"  K={K}: PPL {row['ppl']:.4f} ratio {row['ppl_ratio']:.4f} "
                    f"SQNR {row['sqnr_db']}")

        common.save(RAW / "a2_layerwise.json", {
            "experiment": "GATE1_layerwise_sqnr_and_selective_fallback",
            "provenance": prov,
            "config": {**base_cfg, "variant": "reconciled_int8w_corr0.01",
                       "sqnr_scope": f"first {SQNR_TOKENS} tokens of window 0"},
            "rows": lw_rows,
            "aggregate": aggregate,
            "fallback_rows": fallback_rows,
        })

    # ---------------- 5. autoregressive generation ------------------------ #
    if "generation" in want:
        gen_path = RAW / "a2_generation.json"
        if gen_path.is_file() and not args.restart:
            log("generation already saved")
        else:
            log("generation ...")
            common.save(gen_path, run_generation(model, tok, chunks[0], base_cfg, prov))

    # ---------------- 6. weight-draw variance (labelled, reduced windows) -- #
    # The window bootstrap in every row captures EVALUATION uncertainty only. The
    # correlated model has a second source: which weight draw the array happened to be
    # programmed with. With one draw, a single lucky or unlucky matrix could move the
    # ratio. This stage re-runs two sigmas with 4 independent draws on a reduced window
    # set, so the spread is measured rather than asserted. It is reported separately and
    # does not enter the Gate-1 verdict.
    if "analog" in want:
        sv_path = RAW / "a2_seedvar.json"
        if not (sv_path.is_file() and not args.restart):
            log("seed-variance stage ...")
            sv_win = n_seedvar
            sv_chunks = chunks[:sv_win]
            # Ratios and CIs come from make_row, which divides by the baseline on the
            # SAME prefix windows (contract §4: never compare against another run).
            for s in (0.03, 0.05):
                for seed in (11, 22, 33, 44):
                    key = f"seedvar_corr_sigma{s:.2f}_seed{seed}"
                    if key in done and done[key].get("n_windows") == sv_win:
                        sv_rows.append(done[key])
                        continue
                    fac = (lambda s=s, seed=seed: FFNPatch(model, noise="correlated",
                                                           sigma=s, seed=seed))
                    r = evaluate(model, sv_chunks, sqnr_ref, fac)
                    row = make_row(key, "noise_correlated_seedvar", r, sigma=s, k=sv_win,
                                   extra={"note": f"weight-draw replication, {sv_win} windows; "
                                                  "separate from the Gate-1 verdict",
                                          "draw_seed": seed})
                    row["seed"] = seed
                    append_partial(row)
                    done[key] = row
                    sv_rows.append(row)
                    log(f"  {key}: ratio {row['ppl_ratio']:.4f}")
            common.save(sv_path, {
                "experiment": "GATE1_weight_draw_variance",
                "provenance": prov,
                "config": {**base_cfg, "n_windows": sv_win,
                           "note": "reduced window count: measures weight-draw spread, "
                                   "not used for the Gate-1 verdict"},
                "rows": sv_rows,
            })

    log("done")
    return 0


# --------------------------------------------------------------------------- #
# Ablation: output-multiplicative noise through common.PerturbFFN
# --------------------------------------------------------------------------- #
def evaluate_perturbffn_multiplicative(model, chunks, sqnr_ref: SQNRRef, patch_factory, sigma: float) -> dict:
    """ABLATION. y -> y * (1 + sigma*N(0,1)), independent per forward, per module.

    This is what the output-side hook can express. It is NOT the contract's weight
    error model: it multiplies the post-matmul output instead of perturbing W, so its
    relative error is sigma on y rather than sigma on the weight contribution. Recorded
    only to quantify the difference between the two readings.
    """
    t0 = time.time()
    gen = np.random.default_rng(SEED)
    state = {"i": 0}

    def perturb(y: np.ndarray, name: str) -> np.ndarray:
        k = state["i"]
        state["i"] += 1
        g = np.random.default_rng(SEED * 1_000_003 + stable_hash(name) * 31 + k)
        return y * (1.0 + sigma * g.standard_normal(y.shape, dtype=np.float32))

    per_window, argmax_rows = [], []
    n_tok, total = 0, 0.0
    ctx = patch_factory()
    ctx.__enter__()
    try:
        with common.PerturbFFN(model, perturb):
            for w in chunks:
                nll, am = nll_argmax_window(model, w)
                total += float(nll.sum())
                per_window.append(float(nll.mean()))
                n_tok += int(nll.shape[0])
                argmax_rows.append(am)
            sq = sqnr_ref.measure(model)
    finally:
        ctx.__exit__(None, None, None)
    mean_nll = total / max(n_tok, 1)
    return {
        "nll": mean_nll, "ppl": float(math.exp(mean_nll)), "n_tokens": n_tok,
        "nll_per_window": per_window, "argmax": np.stack(argmax_rows),
        "sqnr_db": sq["sqnr_db"], "nrmse": sq["nrmse"],
        "sqnr_per_module": sq["per_module"], "clip_frac": None,
        "wall_s": time.time() - t0,
    }


if __name__ == "__main__":
    raise SystemExit(main())
