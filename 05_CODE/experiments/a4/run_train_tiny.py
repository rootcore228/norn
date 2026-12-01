#!/usr/bin/env python
"""Train Norn's tiny transformer and save the artifacts.

Run::

    cd /home/meth/norn && ./py experiments/a4/run_train_tiny.py
    ./py experiments/a4/run_train_tiny.py --steps 200 --seq-len 48   # quick

Outputs (all under ``experiments/a4/raw_data/``)::

    tokenizer.json          the byte-BPE merge table (reproducible)
    tiny_model.npz          trained weights
    train_curve.json        per-step loss + config + environment
    train_curve.png         the loss curve figure

The corpus is five public-domain Gutenberg/Shakespeare texts concatenated
(~4.4 MB, 1.5 M BPE tokens).  This is a *demo-scale* model: ~1.05 M
parameters, 4 layers, d_model=128.  Overfitting is expected and acceptable —
the point is to prove the runtime path (tokenizer → transformer → backend →
sampling) end to end, not to produce a good LM.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from norn.runtime.model_config import TinyConfig  # noqa: E402
from norn.runtime.tokenizer import ByteBPETokenizer, corpus_bytes, train_bpe  # noqa: E402
from norn.runtime.transformer import TinyTransformer, train  # noqa: E402

A4 = ROOT / "experiments" / "a4"
RAW = A4 / "raw_data"
CORPUS = A4 / "corpus"


def get_tokenizer(vocab_size: int, retrain: bool) -> ByteBPETokenizer:
    path = RAW / "tokenizer.json"
    if path.exists() and not retrain:
        tok = ByteBPETokenizer.load(path)
        print(f"loaded tokenizer: vocab={tok.vocab_size} merges={tok.n_merges}")
        return tok
    print(f"training byte-BPE tokenizer (vocab={vocab_size}) ...")
    t0 = time.perf_counter()
    text = corpus_bytes(CORPUS).decode("utf-8", "surrogateescape")
    tok = train_bpe(text, vocab_size=vocab_size, special_tokens=["<|endoftext|>"])
    tok.save(path)
    print(f"  {tok.n_merges} merges in {time.perf_counter() - t0:.1f}s -> {path}")
    return tok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--n-kv-heads", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=384)
    ap.add_argument("--holdout-tokens", type=int, default=60000)
    ap.add_argument("--retrain-tokenizer", action="store_true")
    ap.add_argument("--tag", default="tiny")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    tok = get_tokenizer(args.vocab_size, args.retrain_tokenizer)

    # ---- corpus -> ids -------------------------------------------------- #
    raw = corpus_bytes(CORPUS)
    text = raw.decode("utf-8", "surrogateescape")
    t0 = time.perf_counter()
    ids = np.asarray(tok.encode(text), dtype=np.int64)
    print(f"tokenised {len(text):,} chars -> {len(ids):,} tokens "
          f"({len(text) / len(ids):.2f} bytes/token) in {time.perf_counter() - t0:.1f}s")

    # hold out a tail slice so train loss and val loss can both be reported
    n_hold = min(args.holdout_tokens, max(1, len(ids) // 20))
    train_ids = ids[:-n_hold]
    val_ids = ids[-n_hold:]
    print(f"train {len(train_ids):,} tokens, val {len(val_ids):,} tokens")

    # ---- model ---------------------------------------------------------- #
    cfg = TinyConfig(
        vocab_size=tok.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        max_seq_len=max(256, args.seq_len + 8),
    )
    model = TinyTransformer(cfg, seed=args.seed)
    n_params = model.n_parameters
    print(f"model: {n_params:,} parameters, {cfg.n_layers} layers, "
          f"d_model={cfg.d_model}, heads={cfg.n_heads}/{cfg.n_kv_heads} (GQA)")
    assert n_params < 5_000_000, "keep the demo small enough to train here"

    # ---- train ---------------------------------------------------------- #
    print(f"training {args.steps} steps, batch={args.batch_size}, seq={args.seq_len} ...")
    t_start = time.perf_counter()
    curve = train(
        model,
        train_ids,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        seed=args.seed,
        log_every=max(1, args.steps // 20),
        warmup=args.warmup,
        weight_decay=0.01,
    )
    train_seconds = time.perf_counter() - t_start

    # ---- validation ----------------------------------------------------- #
    rng = np.random.default_rng(args.seed)
    val_losses = []
    for _ in range(12):
        i = int(rng.integers(0, len(val_ids) - args.seq_len - 2))
        toks = val_ids[i : i + args.seq_len][None, :]
        tgt = val_ids[i + 1 : i + args.seq_len + 1][None, :]
        l, _ = model.loss_and_grad(toks, tgt)
        val_losses.append(l)
    val_loss = float(np.mean(val_losses))
    # baseline: uniform over the vocabulary
    baseline = float(np.log(cfg.vocab_size))
    print(f"final train loss {curve[-1]['loss']:.4f} | val loss {val_loss:.4f} "
          f"| uniform baseline {baseline:.4f}")

    # ---- save weights --------------------------------------------------- #
    wpath = RAW / f"{args.tag}_model.npz"
    np.savez_compressed(wpath, **model.params.to_npz())
    print(f"weights -> {wpath} ({wpath.stat().st_size / 1e6:.1f} MB)")

    # ---- results -------------------------------------------------------- #
    result = {
        "experiment": "run_train_tiny",
        "config": cfg.to_dict(),
        "n_parameters": n_params,
        "model_fingerprint": cfg.fingerprint(),
        "weights_checksum": model.params.checksum(),
        "tokenizer": tok.stats(),
        "corpus": {
            "files": sorted(p.name for p in CORPUS.glob("*.txt")),
            "bytes": len(raw),
            "tokens": int(len(ids)),
            "bytes_per_token": len(raw) / len(ids),
        },
        "train": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "lr": args.lr,
            "warmup": args.warmup,
            "seed": args.seed,
            "tokens_seen": args.steps * args.batch_size * args.seq_len,
            "host_seconds": train_seconds,
            "host_seconds_per_step": train_seconds / args.steps,
        },
        "loss": {
            "first": curve[0]["loss"],
            "last": curve[-1]["loss"],
            "min": float(min(c["loss"] for c in curve)),
            "mean_last_10pct": float(
                np.mean([c["loss"] for c in curve[-max(1, len(curve) // 10) :]])
            ),
            "val": val_loss,
            "uniform_baseline": baseline,
            "curve": curve,
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "nproc": __import__("os").cpu_count(),
        },
        "notes": [
            "Demo-scale model (~1M params) trained on 4.4 MB of public-domain text.",
            "Overfitting is expected; the goal is to prove the runtime path.",
            "Host wall-clock is reported as time, never as hardware latency.",
        ],
    }
    out = RAW / f"train_{args.tag}.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"results -> {out}")

    # ---- figure --------------------------------------------------------- #
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        steps = [c["step"] for c in curve]
        losses = [c["loss"] for c in curve]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        ax[0].plot(steps, losses, lw=0.8, color="#2255aa", label="train (per step)")
        w = max(1, len(losses) // 40)
        smooth = np.convolve(losses, np.ones(w) / w, mode="valid")
        ax[0].plot(steps[w - 1 :], smooth, lw=1.8, color="#cc3300", label=f"moving avg ({w})")
        ax[0].axhline(baseline, ls="--", lw=1, color="grey", label=f"uniform {baseline:.2f}")
        ax[0].axhline(val_loss, ls=":", lw=1.2, color="green", label=f"val {val_loss:.2f}")
        ax[0].set_xlabel("step")
        ax[0].set_ylabel("cross-entropy (nats)")
        ax[0].set_title(f"Tiny transformer training ({n_params / 1e6:.2f} M params)")
        ax[0].legend(fontsize=7)
        ax[0].grid(alpha=0.25)
        ax[1].plot(steps, [c["lr"] for c in curve], color="#663399", lw=1.2)
        ax[1].set_xlabel("step")
        ax[1].set_ylabel("learning rate")
        ax[1].set_title("Cosine schedule with warmup")
        ax[1].grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(RAW / f"train_curve_{args.tag}.png", dpi=130)
        print(f"figure -> {RAW / f'train_curve_{args.tag}.png'}")
    except Exception as exc:  # pragma: no cover - plotting is not essential
        print(f"figure skipped: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
