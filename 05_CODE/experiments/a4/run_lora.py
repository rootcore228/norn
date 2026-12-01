#!/usr/bin/env python
"""Train a LoRA adapter on the tiny model and measure the NAUU's central claim.

What this does
--------------
1. Loads the trained tiny model and builds an adapter set (``A``/``B`` for the
   attention projections) with **our own** backprop, not a library.
2. Trains the adapter *with the base weights frozen* on a target corpus slice,
   reporting loss and perplexity before/after.
3. Applies it through the `NAUU` and checks the numerics against the explicit
   ``(W + B@A*scale) @ x`` computation.
4. Measures the adapter's bytes, the cost of an atomic update, and compares it
   to reprogramming the base crossbar — including the parts that **do not**
   favour the adapter (cold swap energy).

The comparison is reported in full, not selectively:
* cold swap: adapter bytes cross DRAM (20 pJ/bit), which can cost *more* energy
  than a small reprogram;
* resident swap: one atomic pointer flip, ~20 ns, ~0 pJ — the real design point;
* per-token residual: the recurring cost of having an adapter active, and how
  many tokens it takes to amortise one reprogram.

Outputs ``experiments/a4/raw_data/lora.json`` and a figure.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from norn.adaptive_update.lora import LoRAAdapter, adapter_bytes  # noqa: E402
from norn.adaptive_update.nauu import (  # noqa: E402
    NAUU,
    NAUUConfig,
    make_adapter_set,
)
from norn.core.energy import dram_read_energy  # noqa: E402
from norn.core.rng import RngStream  # noqa: E402
from norn.memory.rom_cim import ROMCIMConfig, ROMWeightStore  # noqa: E402
from norn.runtime.model_config import TinyConfig  # noqa: E402
from norn.runtime.tokenizer import ByteBPETokenizer  # noqa: E402
from norn.runtime.transformer import Adam, TinyTransformer  # noqa: E402

RAW = ROOT / "experiments" / "a4" / "raw_data"
CORPUS = ROOT / "experiments" / "a4" / "corpus"

RANK = 8
ALPHA = 16.0
TARGET_ROLES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down")


# --------------------------------------------------------------------------- #
# Adapter training by hand
# --------------------------------------------------------------------------- #
def forward_with_lora(model, tokens, adapter_arrays, cfg_lora):
    """Full forward keeping the activations, with LoRA deltas applied.

    This is a second, independent implementation of the forward pass used only
    for training the adapter: it must not call the backend, because it needs
    the intermediate tensors.  It is written to mirror `TinyTransformer.forward`
    exactly so that a trained adapter behaves the same when applied through the
    runtime.
    """
    cfg = model.config
    B, T = tokens.shape
    nh, nkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    d = cfg.d_model
    from norn.runtime import ops

    def lin(name, x):
        w = model.params.lm_head_weight() if name == "lm_head" else model.params[name]
        y = x @ w.T
        ad = adapter_arrays.get(name)
        if ad is not None:
            A, Bm = ad
            y = y + (x @ A.T) @ Bm.T * cfg_lora
        return y

    x = model.params["embed"][tokens]
    cache = []
    pos = np.arange(T)
    for i in range(cfg.n_layers):
        p = f"h{i}."
        xin = x
        h = model._norm(x, model.params[p + "norm1"])
        q = lin(p + "q_proj", h)
        k = lin(p + "k_proj", h)
        v = lin(p + "v_proj", h)
        q = ops.rope(q.reshape(B, T, nh, hd), pos, cfg.rope_theta)
        k = ops.rope(k.reshape(B, T, nkv, hd), pos, cfg.rope_theta)
        v = v.reshape(B, T, nkv, hd)
        kk = np.repeat(k, cfg.n_rep, axis=2)
        vv = np.repeat(v, cfg.n_rep, axis=2)
        scores = np.einsum("bqhd,bkhd->bhqk", q, kk) / np.sqrt(hd)
        scores = scores + ops.causal_mask(T)[None, None, :, :]
        probs = ops.softmax(scores, axis=-1)
        attn = np.einsum("bhqk,bkhd->bqhd", probs, vv).reshape(B, T, d)
        o = lin(p + "o_proj", attn)
        x1 = xin + o
        h2 = model._norm(x1, model.params[p + "norm2"])
        pre = lin(p + "gate", h2)
        u = lin(p + "up", h2)
        a = model._act(pre)
        mid = a * u
        dn = lin(p + "down", mid)
        x2 = x1 + dn
        cache.append(dict(h=h, q=q, k=k, v=v, probs=probs, attn=attn, x1=x1, h2=h2,
                          pre=pre, a=a, u=u, mid=mid, dn=dn, x_in=xin, o=o))
        x = x2
    xf = model._norm(x, model.params["norm_f"])
    logits = lin("lm_head", xf)
    return logits, xf, x, cache


def _lora_grad(x_in: np.ndarray, dy: np.ndarray, A: np.ndarray, B: np.ndarray,
               scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Gradients of ``y = scale*(x@A.T)@B.T`` w.r.t. ``A`` and ``B``.

    ``x_in`` is ``(..., K)``, ``dy`` is ``(..., N)``.  With
    ``h = x @ A.T`` (the r-wide bottleneck)::

        dA = scale * (dy @ B).T @ x       # (r, K)
        dB = scale * dy.T @ h             # (N, r)

    Written once here rather than inlined, because the same algebra appears for
    seven different layers and a copy-paste slip in one of them is invisible.
    The shapes are asserted rather than assumed: ``down`` consumes a ``d_ff``-wide
    activation while every other targeted layer consumes a ``d_model``-wide one,
    and that asymmetry is exactly where a silent transpose bug hides.
    """
    if x_in.shape[-1] != A.shape[1]:
        raise ValueError(
            f"LoRA gradient shape mismatch: x has K={x_in.shape[-1]}, A has K={A.shape[1]}"
        )
    if dy.shape[-1] != B.shape[0]:
        raise ValueError(
            f"LoRA gradient shape mismatch: dy has N={dy.shape[-1]}, B has N={B.shape[0]}"
        )
    xf = x_in.reshape(-1, x_in.shape[-1])
    dyf = dy.reshape(-1, dy.shape[-1])
    h = xf @ A.T                      # (M, r)
    g = dyf @ B                       # (M, r)
    dA = scale * (g.T @ xf)           # (r, K)
    dB = scale * (dyf.T @ h)          # (N, r)
    return dA, dB


def adapter_loss_and_grad(model, tokens, targets, A_list, B_list, names, scale):
    """Cross-entropy + gradients w.r.t. every adapter matrix (base frozen)."""
    cfg = model.config
    B, T = tokens.shape
    nh, nkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    d = cfg.d_model
    from norn.runtime import ops

    arrays = {n: (A_list[n], B_list[n]) for n in names}

    logits, xf, x_last, cache = forward_with_lora(model, tokens, arrays, scale)

    lse = np.log(np.sum(np.exp(logits - logits.max(-1, keepdims=True)), -1, keepdims=True))
    lse = lse + logits.max(-1, keepdims=True)
    logp = logits - lse
    flat_t = targets.reshape(-1)
    flat = logp.reshape(-1, cfg.vocab_size)
    n = flat_t.size
    loss = float(-np.mean(flat[np.arange(n), flat_t]))
    dlogits = np.exp(flat)
    dlogits[np.arange(n), flat_t] -= 1.0
    dlogits = (dlogits / n).reshape(B, T, cfg.vocab_size)

    gA = {k: np.zeros_like(v) for k, v in A_list.items()}
    gB = {k: np.zeros_like(v) for k, v in B_list.items()}

    def w_eff(name: str) -> np.ndarray:
        """Effective weight ``W + scale*B@A`` for the *input* gradient.

        A LoRA layer is ``y = x@W.T + scale*(x@A.T)@B.T``, so
        ``dy/dx = W + scale*B@A``.  Omitting this term is the classic LoRA
        backprop bug: the adapter gradients look right for the *last* layer
        touched and wrong for everything upstream.
        """
        w = model.params.lm_head_weight() if name == "lm_head" else model.params[name]
        if name in names:
            A, Bm = arrays[name]
            return w + scale * (Bm @ A)
        return w

    dxf = dlogits @ w_eff("lm_head")
    dx, _ = model._norm_backward(x_last, model.params["norm_f"], dxf)

    pos = np.arange(T)
    for i in reversed(range(cfg.n_layers)):
        p = f"h{i}."
        c = cache[i]
        ddn = dx
        dmid = ddn @ w_eff(p + "down")
        if p + "down" in names:
            A, Bm = arrays[p + "down"]
            # `down` maps the d_ff-wide SwiGLU product `mid` to d_model, so the
            # incoming gradient is `ddn` (d_model wide) and the input is `mid`.
            gA[p + "down"], gB[p + "down"] = _lora_grad(c["mid"], ddn, A, Bm, scale)

        da = dmid * c["u"]
        du = dmid * c["a"]
        dpre = model._act_backward(c["pre"], da)
        if p + "gate" in names:
            A, Bm = arrays[p + "gate"]
            gA[p + "gate"], gB[p + "gate"] = _lora_grad(c["h2"], dpre, A, Bm, scale)
        if p + "up" in names:
            A, Bm = arrays[p + "up"]
            gA[p + "up"], gB[p + "up"] = _lora_grad(c["h2"], du, A, Bm, scale)

        dh2 = dpre @ w_eff(p + "gate") + du @ w_eff(p + "up")
        dx1_ffn, _ = model._norm_backward(c["x1"], model.params[p + "norm2"], dh2)
        dx1 = ddn + dx1_ffn
        dx = dx1
        do = dx1
        if p + "o_proj" in names:
            A, Bm = arrays[p + "o_proj"]
            gA[p + "o_proj"], gB[p + "o_proj"] = _lora_grad(c["attn"], do, A, Bm, scale)

        dattn = (do @ w_eff(p + "o_proj")).reshape(B, T, nh, hd)
        probs = c["probs"]
        vv = np.repeat(c["v"], cfg.n_rep, axis=2)
        kk = np.repeat(c["k"], cfg.n_rep, axis=2)
        dv = np.einsum("bhqk,bqhd->bkhd", probs, dattn)
        dprobs = np.einsum("bqhd,bkhd->bhqk", dattn, vv)
        ds = ops.softmax_backward(probs, dprobs, axis=-1) / np.sqrt(hd)
        dq = np.einsum("bhqk,bkhd->bqhd", ds, kk)
        dk = np.einsum("bhqk,bqhd->bkhd", ds, c["q"])
        if cfg.n_rep > 1:
            dk = dk.reshape(B, T, nkv, cfg.n_rep, hd).sum(3)
            dv = dv.reshape(B, T, nkv, cfg.n_rep, hd).sum(3)
        dq = ops.rope_backward(dq, pos, cfg.rope_theta)
        dk = ops.rope_backward(dk, pos, cfg.rope_theta)
        dq = dq.reshape(B, T, d)
        dk = dk.reshape(B, T, nkv * hd)
        dv = dv.reshape(B, T, nkv * hd)
        if p + "q_proj" in names:
            A, Bm = arrays[p + "q_proj"]
            gA[p + "q_proj"], gB[p + "q_proj"] = _lora_grad(c["h"], dq, A, Bm, scale)
        if p + "k_proj" in names:
            A, Bm = arrays[p + "k_proj"]
            gA[p + "k_proj"], gB[p + "k_proj"] = _lora_grad(c["h"], dk, A, Bm, scale)
        if p + "v_proj" in names:
            A, Bm = arrays[p + "v_proj"]
            gA[p + "v_proj"], gB[p + "v_proj"] = _lora_grad(c["h"], dv, A, Bm, scale)

        dh = (dq @ w_eff(p + "q_proj") + dk @ w_eff(p + "k_proj")
              + dv @ w_eff(p + "v_proj"))
        dxh, _ = model._norm_backward(c["x_in"], model.params[p + "norm1"], dh)
        dx = dx + dxh
    return loss, gA, gB


def cross_entropy_from_logits(logits, targets, vocab_size):
    lse = np.log(np.sum(np.exp(logits - logits.max(-1, keepdims=True)), -1, keepdims=True))
    lse = lse + logits.max(-1, keepdims=True)
    logp = logits - lse
    flat_t = targets.reshape(-1)
    flat = logp.reshape(-1, vocab_size)
    return float(-np.mean(flat[np.arange(flat_t.size), flat_t]))


def eval_loss(model, ids, seq_len=64, n_windows=10, seed=0, adapter=None):
    """Validation loss on held-out windows.

    Evaluated through ``model.forward`` — the *inference* path — so a loaded
    NAUU adapter is genuinely applied.  Using the training path
    (`loss_and_grad`) here would silently ignore the adapter and report an
    unchanged perplexity, which is exactly the kind of measurement bug this
    experiment exists to avoid.

    With ``adapter=(A, B, names, scale)`` the adapted forward pass is computed
    explicitly as a cross-check against the NAUU's runtime path.
    """
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(n_windows):
        i = int(rng.integers(0, len(ids) - seq_len - 2))
        toks = ids[i : i + seq_len][None, :]
        tgt = ids[i + 1 : i + seq_len + 1][None, :]
        if adapter is None:
            logits = model.forward(toks[0])
        else:
            A_list, B_list, names, scale = adapter
            logits, _, _, _ = forward_with_lora(
                model, toks, {n: (A_list[n], B_list[n]) for n in names}, scale
            )
            logits = logits[0]
        losses.append(cross_entropy_from_logits(logits, tgt, model.config.vocab_size))
    return float(np.mean(losses))


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    tok = ByteBPETokenizer.load(RAW / "tokenizer.json")
    cfg = TinyConfig(vocab_size=tok.vocab_size)
    model = TinyTransformer(cfg, seed=20261113)
    model.params.load_npz(np.load(RAW / "tiny_model.npz"))
    from simulator.mathematical.reference import ReferenceBackend

    model.attach_backend(ReferenceBackend())
    base_checksum = model.params.checksum()

    # Target corpus: one book, so "adapting" to it is a measurable specialisation.
    target_path = CORPUS / "shakespeare.txt"
    target_text = target_path.read_bytes().decode("utf-8", "surrogateescape")
    target_ids = np.asarray(tok.encode(target_text), dtype=np.int64)
    hold = 20000
    fit_ids, eval_ids = target_ids[:-hold], target_ids[-hold:]
    print(f"target corpus {target_path.name}: {len(target_ids):,} tokens")

    shapes = {s.name: (s.out_features, s.in_features) for s in cfg.linear_shapes()}
    names = [n for n in shapes if n.split(".")[-1] in TARGET_ROLES]
    scale = ALPHA / RANK
    rng = RngStream(20261113).child("lora")
    A_list = {
        n: rng.normal(0.0, 1.0 / math.sqrt(shapes[n][1]), (RANK, shapes[n][1]))
        for n in names
    }
    B_list = {n: np.zeros((shapes[n][0], RANK)) for n in names}

    # ---- baseline -------------------------------------------------------- #
    base_loss = eval_loss(model, eval_ids)
    base_ppl = float(np.exp(base_loss))
    print(f"base: loss {base_loss:.4f} ppl {base_ppl:.2f}")

    # ---- train the adapter ----------------------------------------------- #
    steps = 220
    batch, seq_len, lr = 4, 48, 3e-3
    t0 = time.perf_counter()
    curve = []
    params_flat = {**{f"A.{k}": v for k, v in A_list.items()},
                   **{f"B.{k}": v for k, v in B_list.items()}}
    opt = Adam(params_flat, lr=lr, weight_decay=0.0)
    gen = rng.generator
    for step in range(steps):
        idx = gen.integers(0, len(fit_ids) - seq_len - 1, size=batch)
        toks = np.stack([fit_ids[i : i + seq_len] for i in idx])
        tgt = np.stack([fit_ids[i + 1 : i + seq_len + 1] for i in idx])
        loss, gA, gB = adapter_loss_and_grad(model, toks, tgt, A_list, B_list, names, scale)
        grads = {f"A.{k}": v for k, v in gA.items()}
        grads.update({f"B.{k}": v for k, v in gB.items()})
        cur_lr = lr * (0.5 * (1 + math.cos(math.pi * step / steps)))
        opt.step(params_flat, grads, lr=cur_lr)
        for k in names:
            A_list[k] = params_flat[f"A.{k}"]
            B_list[k] = params_flat[f"B.{k}"]
        curve.append({"step": step, "loss": loss, "lr": cur_lr})
        if step % 45 == 0 or step == steps - 1:
            print(f"  step {step:4d} loss {loss:.4f}")
    train_seconds = time.perf_counter() - t0

    # ---- evaluate the adapter's effect ---------------------------------- #
    nauu = NAUU(cfg.fingerprint(), NAUUConfig(capacity_bytes=64 * 1024 * 1024),
                layer_shapes=shapes)
    adapters = {
        n: LoRAAdapter(n, A_list[n], B_list[n], ALPHA, cfg.fingerprint(), 2, "bf16")
        for n in names
    }
    aset = make_adapter_set("shakespeare", adapters, base_fingerprint=cfg.fingerprint())
    nauu.stage(aset)
    gen_before = nauu.generation()
    t_commit0 = time.perf_counter()
    gen_after = nauu.commit()
    commit_seconds = time.perf_counter() - t_commit0

    model.nauu = nauu
    # evaluate through the runtime path (the NAUU applies the residual), not by
    # re-deriving the adapted forward pass
    adapted_loss = eval_loss(model, eval_ids)
    adapted_ppl = float(np.exp(adapted_loss))
    # cross-check the same numbers via the explicit LoRA forward used in training
    adapted_loss_lora = eval_loss(
        model, eval_ids, adapter=(A_list, B_list, names, scale)
    )
    model.nauu = None
    print(f"adapted: loss {adapted_loss:.4f} ppl {adapted_ppl:.2f} "
          f"(delta ppl {adapted_ppl - base_ppl:+.2f}); "
          f"explicit-forward check {adapted_loss_lora:.4f}")

    # ---- verify the numerics against the explicit merge ------------------ #
    layer = names[0]
    x_check = np.random.default_rng(0).normal(size=(2, shapes[layer][1]))
    ad = adapters[layer]
    explicit = x_check @ (ad.scale * (ad.B @ ad.A)).T
    through = nauu.residual(layer, x_check)
    numeric_err = float(np.max(np.abs(explicit - through)))

    # ---- cost comparison ------------------------------------------------- #
    rom = ROMWeightStore(ROMCIMConfig(weight_bits=4))
    rom.add_model(cfg.linear_shapes())
    comparison = {
        f"reprogram_{int(f * 100)}pct": rom.reconfig_cost(f) for f in (1.0, 0.01, 0.001)
    }
    abytes = aset.n_bytes()
    cold_swap_j = dram_read_energy(abytes * 8) + abytes * 8 * nauu.config.e_write_bit_j
    cold_swap_s = (nauu.config.load_fixed_latency_s + abytes / nauu.config.load_bandwidth_bytes_s
                   + nauu.config.commit_latency_s)
    per_token_macs = sum(ad.residual_macs(1) for ad in adapters.values())
    from norn.core.energy import mac_energy

    per_token_j = per_token_macs * mac_energy(8)
    full_j = comparison["reprogram_100pct"]["energy_j"]
    one_j = comparison["reprogram_1pct"]["energy_j"]
    cost = {
        "adapter_bytes": abytes,
        "adapter_MB": abytes / 1e6,
        "adapter_n_parameters": aset.n_parameters(),
        "adapter_layers": len(names),
        "rank": RANK,
        "alpha": ALPHA,
        "scale": scale,
        "base_parameters": cfg.param_count(),
        "base_int4_bytes": int(np.ceil(cfg.param_count() * 4 / 8)),
        "adapter_fraction_of_base_int4": abytes / (cfg.param_count() * 4 / 8),
        "cold_swap_energy_j": cold_swap_j,
        "cold_swap_latency_s": cold_swap_s,
        "resident_swap_energy_j": 0.0,
        "resident_swap_latency_s": nauu.config.commit_latency_s,
        "commit_wall_seconds": commit_seconds,
        "reprogram_full_energy_j": full_j,
        "reprogram_full_latency_s": comparison["reprogram_100pct"]["time_s"],
        "reprogram_1pct_energy_j": one_j,
        "reprogram_1pct_latency_s": comparison["reprogram_1pct"]["time_s"],
        "reprogram_cells": comparison["reprogram_100pct"]["cells"],
        "residual_macs_per_token": per_token_macs,
        "residual_energy_per_token_j": per_token_j,
        "tokens_to_amortise_full_reprogram": full_j / per_token_j if per_token_j else None,
        "tokens_to_amortise_1pct_reprogram": one_j / per_token_j if per_token_j else None,
        "cold_swap_vs_full_reprogram_energy_ratio": cold_swap_j / full_j,
        "cold_swap_vs_full_reprogram_latency_ratio": cold_swap_s / comparison["reprogram_100pct"]["time_s"],
        "resident_vs_full_reprogram_latency_ratio": (
            nauu.config.commit_latency_s / comparison["reprogram_100pct"]["time_s"]),
        "endurance": rom.endurance_check(1),
        "numeric_check_max_abs_err": numeric_err,
        "generation_before": gen_before,
        "generation_after": gen_after,
    }

    results = {
        "experiment": "run_lora",
        "model": {
            "config": cfg.to_dict(),
            "fingerprint": cfg.fingerprint(),
            "base_weights_checksum": base_checksum,
        },
        "adapter_config": {
            "rank": RANK, "alpha": ALPHA, "scale": scale,
            "target_roles": list(TARGET_ROLES),
            "n_layers_targeted": len(names),
            "dtype": "bf16 (2 bytes)",
        },
        "target_corpus": {
            "file": target_path.name,
            "tokens": int(len(target_ids)),
            "fit_tokens": int(len(fit_ids)),
            "eval_tokens": int(len(eval_ids)),
        },
        "training": {
            "steps": steps, "batch_size": batch, "seq_len": seq_len, "lr": lr,
            "optimiser": "Adam (hand-written), base weights frozen",
            "host_seconds": train_seconds,
            "tokens_seen": steps * batch * seq_len,
            "curve": curve,
            "first_loss": curve[0]["loss"],
            "last_loss": curve[-1]["loss"],
        },
        "effect": {
            "base_loss": base_loss, "base_perplexity": base_ppl,
            "adapted_loss": adapted_loss, "adapted_perplexity": adapted_ppl,
            "adapted_loss_explicit_lora_forward": adapted_loss_lora,
            "runtime_vs_explicit_abs_diff": abs(adapted_loss - adapted_loss_lora),
            "relative_ppl_change": (adapted_ppl - base_ppl) / base_ppl,
            "loss_reduction": base_loss - adapted_loss,
            "eval_provenance": (
                "evaluated on a held-out tail of the target corpus, so a "
                "reduction here means the adapter did specialise; a *worse* "
                "number would mean it did not"
            ),
        },
        "nauu": {
            "stats": nauu.stats(),
            "update_costs": nauu.update_costs(),
        },
        "cost": cost,
        "verdict": {},
    }

    # ---- the honest verdict --------------------------------------------- #
    results["verdict"] = {
        "adapter_is_much_smaller": abytes < cost["base_int4_bytes"] * 0.05,
        "adapter_bytes_over_base_int4": abytes / cost["base_int4_bytes"],
        "swap_is_much_faster": cold_swap_s < comparison["reprogram_100pct"]["time_s"] * 0.1,
        "cold_swap_is_cheaper_in_energy_than_full_reprogram": cold_swap_j < full_j,
        "cold_swap_is_cheaper_in_energy_than_1pct_reprogram": cold_swap_j < one_j,
        "resident_swap_is_essentially_free": nauu.config.commit_latency_s < 1e-6,
        "statement": (
            f"The adapter is {cost['base_int4_bytes'] / abytes:.0f}x smaller than the "
            f"INT4 base weights and cuts perplexity on the target corpus by "
            f"{base_ppl - adapted_ppl:.2f} ({100 * (base_ppl - adapted_ppl) / base_ppl:.1f}%). "
            f"A resident hot-swap costs one {nauu.config.commit_latency_s * 1e9:.0f} ns "
            f"pointer flip, versus {comparison['reprogram_100pct']['time_s'] * 1e3:.1f} ms "
            f"and {full_j * 1e6:.1f} uJ to reprogram the whole crossbar. A *cold* "
            f"swap from DRAM costs {cold_swap_j * 1e6:.1f} uJ — "
            + ("cheaper" if cold_swap_j < full_j else "MORE expensive")
            + " than a full reprogram, and "
            + ("cheaper" if cold_swap_j < one_j else "more expensive")
            + " than reprogramming 1% of the array. The energy case therefore "
            "rests on adapter residency, not on the swap itself."
        ),
    }

    path = RAW / "lora.json"
    path.write_text(json.dumps(results, indent=1))
    print(f"\nresults -> {path}")
    print(f"  adapter: {abytes / 1e3:.1f} kB over {len(names)} layers, "
          f"{cost['base_int4_bytes'] / abytes:.0f}x smaller than INT4 base")
    print(f"  perplexity {base_ppl:.2f} -> {adapted_ppl:.2f}")
    print(f"  cold swap {cold_swap_j * 1e6:.1f} uJ / {cold_swap_s * 1e6:.1f} us")
    print(f"  reprogram 100%: {full_j * 1e6:.1f} uJ / "
          f"{comparison['reprogram_100pct']['time_s'] * 1e3:.1f} ms")
    print(f"  residual cost/token {per_token_j * 1e6:.2f} uJ "
          f"({per_token_macs:,} MACs)")

    # ---- figure ---------------------------------------------------------- #
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        ax[0].plot([c["step"] for c in curve], [c["loss"] for c in curve],
                   lw=0.8, color="#2255aa", label="adapter training loss")
        ax[0].axhline(base_loss, ls="--", color="grey",
                      label=f"base model on target ({base_loss:.2f})")
        ax[0].axhline(math.log(cfg.vocab_size), ls=":", color="crimson", lw=1,
                      label=f"uniform ({math.log(cfg.vocab_size):.2f})")
        ax[0].set_xlabel("step")
        ax[0].set_ylabel("cross-entropy (nats)")
        ax[0].set_title(f"LoRA rank {RANK} on {target_path.name}")
        ax[0].legend(fontsize=7)
        ax[0].grid(alpha=0.25)

        labels = ["cold swap\n(DRAM)", "resident\nswap", "reprogram\n1%", "reprogram\n100%"]
        vals = [cold_swap_j, 1e-15, one_j, full_j]
        colors = ["#aa5522", "#22aa55", "#2255aa", "#cc2200"]
        bars = ax[1].bar(labels, [max(v, 1e-15) for v in vals], color=colors)
        ax[1].set_yscale("log")
        ax[1].set_ylabel("energy (J, log)")
        ax[1].set_title("Adapter update vs crossbar reprogramming")
        for b, v in zip(bars, vals):
            ax[1].annotate(
                f"{v * 1e6:.2f} uJ" if v >= 1e-15 else "~0",
                (b.get_x() + b.get_width() / 2, max(v, 1e-15)),
                ha="center", va="bottom", fontsize=7,
            )
        ax[1].grid(alpha=0.25, axis="y")
        fig.tight_layout()
        fig.savefig(RAW / "lora.png", dpi=130)
        print(f"figure -> {RAW / 'lora.png'}")
    except Exception as exc:  # pragma: no cover
        print(f"figure skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
