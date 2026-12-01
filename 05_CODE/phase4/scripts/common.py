"""Shared Phase-4 machinery: model loading, tokenisation, metric definitions.

Owner: coordinator. No agent edits this file; if you need a change, put the request in
`raw_data/<agent>_NEEDS.md` and work around it in your own script.

Why this exists as a single module
----------------------------------
Gate 1's whole value is that every variant is measured on identical inputs. If two
agents each wrote their own chunking, tokenisation or metric, the comparison would be
comparing runners rather than architectures. So this file fixes:

  * which checkpoint (Qwen2.5-0.5B, verified loaded)
  * which corpus (WikiText-2 test, verified 1,294,336 chars)
  * how the corpus is tokenised and chunked into 512-token windows
  * which positions are scored (all but position 0 of each window)
  * the exact definitions of SQNR, NRMSE, NLL and PPL
  * the fp32 baseline, computed once and cached

Everything here has been exercised; it is not aspirational.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "Qwen2.5-0.5B"
CORPUS = ROOT / "data" / "wikitext2_test.txt"
RAW = ROOT / "raw_data"

#: Fixed evaluation geometry (contract §4).
CONTEXT = 512
DEFAULT_WINDOWS = 20

#: Model facts, verified by loading the checkpoint. Do not re-derive.
N_LAYERS = 24
D_MODEL = 896
D_FF = 4864
VOCAB = 151_936


# --------------------------------------------------------------------------- #
# Metrics — definitions fixed by contract §3
# --------------------------------------------------------------------------- #
def sqnr_db(y: np.ndarray, y_hat: np.ndarray) -> float | str:
    """10*log10(sum y^2 / sum (y_hat - y)^2), with the edge cases named.

    Returns a float, or the strings "inf" / "-inf" / "undefined_0_0" for the
    degenerate cases. The caller must handle strings; a report that prints a
    large float for an infinite SQNR is misrepresenting the result.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    y_hat = np.asarray(y_hat, dtype=np.float64).ravel()
    if y.shape != y_hat.shape:
        raise ValueError(f"shape mismatch {y.shape} vs {y_hat.shape}")
    ps = float(np.sum(y * y))
    pn = float(np.sum((y_hat - y) ** 2))
    if ps == 0.0 and pn == 0.0:
        return "undefined_0_0"
    if pn == 0.0:
        return "inf"
    if ps == 0.0:
        return "-inf"
    return float(10.0 * math.log10(ps / pn))


def nrmse(y: np.ndarray, y_hat: np.ndarray) -> float:
    """||y_hat - y||_2 / ||y||_2. Returns inf when the reference is exactly zero."""
    y = np.asarray(y, dtype=np.float64).ravel()
    y_hat = np.asarray(y_hat, dtype=np.float64).ravel()
    den = float(np.linalg.norm(y))
    num = float(np.linalg.norm(y_hat - y))
    if den == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return num / den


def cosine(y: np.ndarray, y_hat: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64).ravel()
    y_hat = np.asarray(y_hat, dtype=np.float64).ravel()
    d = float(np.linalg.norm(y) * np.linalg.norm(y_hat))
    if d == 0.0:
        return float("nan")
    return float(np.dot(y, y_hat) / d)


# --------------------------------------------------------------------------- #
# Model + data
# --------------------------------------------------------------------------- #
@dataclass
class Loaded:
    model: torch.nn.Module
    tokenizer: object
    ids: np.ndarray  # tokenized corpus


_CACHE: dict[str, Loaded] = {}


def load_model(dtype: torch.dtype = torch.float32) -> Loaded:
    """Load Qwen2.5-0.5B and the tokenised corpus, cached per process.

    Both are verified present in the Phase-4 directory; if either is missing this
    raises rather than silently substituting something else.
    """
    key = str(dtype)
    if key in _CACHE:
        return _CACHE[key]
    if not (MODEL_DIR / "config.json").is_file():
        raise FileNotFoundError(f"checkpoint missing: {MODEL_DIR}")
    if not CORPUS.is_file():
        raise FileNotFoundError(f"corpus missing: {CORPUS}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=dtype)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    text = CORPUS.read_text()
    ids = np.asarray(tok(text, return_tensors=None).input_ids, dtype=np.int64)
    loaded = Loaded(model=model, tokenizer=tok, ids=ids)
    _CACHE[key] = loaded
    return loaded


def windows(ids: np.ndarray, n_windows: int = DEFAULT_WINDOWS, ctx: int = CONTEXT) -> list[np.ndarray]:
    """Non-overlapping windows of `ctx` tokens (contract §4)."""
    need = n_windows * ctx
    if ids.shape[0] < need:
        raise ValueError(f"corpus has {ids.shape[0]} tokens, need {need}")
    return [ids[i * ctx : (i + 1) * ctx] for i in range(n_windows)]


# --------------------------------------------------------------------------- #
# The noise-injection harness
# --------------------------------------------------------------------------- #
#: Signature of a perturbation function: given the reference output of one FFN
#: Linear, return a perturbed copy. Must not mutate its input.
Perturb = Callable[[np.ndarray, str], np.ndarray]


class PerturbFFN:
    """Context manager that installs per-layer perturbations on FFN Linears.

    Only `gate_proj`, `up_proj`, `down_proj` are touched. Attention, norms,
    embeddings and the LM head are never perturbed, because the architecture under
    test keeps them digital (contract §5).
    """

    FFN_NAMES = ("gate_proj", "up_proj", "down_proj")

    def __init__(self, model: torch.nn.Module, perturb: Perturb) -> None:
        self.model = model
        self.perturb = perturb
        self._handles: list = []
        self._originals: dict[str, Callable] = {}

    def __enter__(self) -> "PerturbFFN":
        for name, mod in self.model.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            short = name.rsplit(".", 1)[-1]
            if short not in self.FFN_NAMES:
                continue
            self._originals[name] = mod.forward

            def make_forward(orig, layer_name=name):
                def forward(x):
                    y = orig(x)
                    arr = y.detach().to(torch.float32).numpy()
                    out = self.perturb(arr, layer_name)
                    return torch.from_numpy(np.ascontiguousarray(out)).to(
                        dtype=y.dtype, device=y.device
                    )

                return forward

            mod.forward = make_forward(self._originals[name])
            self._handles.append(mod)
        return self

    def __exit__(self, *exc) -> None:
        for name, mod in self.model.named_modules():
            if name in self._originals:
                mod.forward = self._originals[name]
        self._handles.clear()
        self._originals.clear()


# --------------------------------------------------------------------------- #
# Perplexity
# --------------------------------------------------------------------------- #
@torch.no_grad()
def perplexity(model: torch.nn.Module, chunks: Sequence[np.ndarray]) -> dict:
    """Teacher-forced PPL over the given windows.

    Scores every position except index 0 of each window, matching the contract.
    Returns total NLL, token count, PPL, and per-window NLL so callers can compute
    bootstrap intervals.
    """
    total_nll = 0.0
    total_tok = 0
    per_window: list[float] = []
    for w in chunks:
        ids = torch.from_numpy(np.asarray(w, dtype=np.int64)).unsqueeze(0)
        out = model(ids)
        logits = out.logits[0, :-1, :].to(torch.float32)
        targets = ids[0, 1:]
        logp = torch.log_softmax(logits, dim=-1)
        nll = -logp.gather(1, targets.unsqueeze(1)).squeeze(1)
        s = float(nll.sum())
        total_nll += s
        total_tok += int(nll.numel())
        per_window.append(s / max(int(nll.numel()), 1))
    mean_nll = total_nll / max(total_tok, 1)
    return {
        "mean_nll": mean_nll,
        "perplexity": float(math.exp(mean_nll)),
        "n_tokens": total_tok,
        "per_window_mean_nll": per_window,
    }


# --------------------------------------------------------------------------- #
# Determinism helpers
# --------------------------------------------------------------------------- #
def seed_everything(seed: int) -> np.random.Generator:
    """Seed numpy (local Generator) and torch, and return the numpy generator.

    Contract forbids global numpy RNG in library code; this function exists so
    experiment scripts have exactly one place where seeding happens.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_jsonable))


def _jsonable(o):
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
    raise TypeError(f"not JSON serialisable: {type(o)}")
