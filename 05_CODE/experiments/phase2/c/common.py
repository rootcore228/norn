"""Shared harness for the phase-2 analog/hybrid LLM validation (agent C).

Everything the four experiment scripts need: the trained model, the frozen eval
corpus, the four backends, and the perplexity arithmetic.  Keeping it in one
place means the four JSON files are guaranteed to describe the *same* model, the
*same* token sequence and the *same* context length.

Frozen eval corpus
==================
``experiments/a4/corpus/shakespeare.txt``, the **held-out** tail of the training
corpus.  `experiments/a4/run_train_tiny.py` holds out the last 60 000 tokens of
the concatenated corpus, so token indices ``>= 1463765`` of the concatenation
were never trained on.  That boundary falls inside ``shakespeare.txt`` at byte
offset ``957983``.

The eval window is the first ``EVAL_TOKENS`` tokens of that holdout.  Byte
offsets are recomputed from the tokenizer at run time and written into every
JSON file, so the slice is reproducible without trusting this comment.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from norn.core.contracts import LayerShape, MatVecRequest  # noqa: E402
from norn.runtime.model_config import TinyConfig  # noqa: E402
from norn.runtime.tokenizer import ByteBPETokenizer, corpus_bytes  # noqa: E402
from norn.runtime.transformer import TinyTransformer  # noqa: E402

CORPUS_DIR = ROOT / "experiments" / "a4" / "corpus"
SHAKESPEARE = CORPUS_DIR / "shakespeare.txt"
WEIGHTS = ROOT / "experiments" / "a4" / "raw_data" / "tiny_model.npz"
TOKENIZER = ROOT / "experiments" / "a4" / "raw_data" / "tokenizer.json"
OUT = Path(__file__).resolve().parent / "raw_data"

#: The training script holds out the last 60 000 tokens of the concatenation.
TRAIN_HOLDOUT = 60000
#: Context length used by the perplexity sweep.  ``max_seq_len`` of the trained
#: model is 256, so this is the largest legal window; a longer one is refused by
#: `TinyTransformer.forward` rather than silently truncated.
EVAL_TOKENS = 256
#: The analog/hybrid perplexity is measured on this many tokens.  Cost, not
#: choice: measured 72 s/token (analog) and 47 s/token (hybrid), and both
#: backends run the same sequence, so 32 tokens is ~1 hour for the pair.
ANALOG_EVAL_TOKENS = 32
#: Positions 0..N-1 have little context (the model sees 1, 2, 3... tokens), so
#: the first few NLLs are large for *every* backend.  Reporting a steady-state
#: mean alongside the plain one separates cold start from arithmetic damage.
WARMUP_POSITIONS = 8
#: Tokens used for the layer-wise and stability passes.
LAYERWISE_TOKENS = 8
SEED = 20261113


# --------------------------------------------------------------------------- #
# Model + corpus
# --------------------------------------------------------------------------- #
def load_model(seed: int = SEED) -> TinyTransformer:
    cfg = TinyConfig(vocab_size=2048)
    cfg = cfg.validate()
    model = TinyTransformer(cfg, seed=seed)
    model.params.load_npz(np.load(WEIGHTS))
    return model


def load_tokenizer() -> ByteBPETokenizer:
    return ByteBPETokenizer.load(TOKENIZER)


@dataclass
class EvalCorpus:
    """A frozen token window plus the byte offsets that produce it."""

    ids: np.ndarray
    start_token_index: int
    corpus_byte_start: int
    corpus_byte_end: int
    shakespeare_byte_start: int
    shakespeare_byte_end: int
    sha256_utf8: str
    n_holdout_tokens: int

    def to_dict(self) -> dict:
        return {
            "file": "experiments/a4/corpus/shakespeare.txt",
            "note": (
                "held-out tail of the training corpus (last 60000 tokens of the "
                "concatenation were never trained on); window is the start of "
                "that holdout"
            ),
            "start_token_index_in_concatenation": self.start_token_index,
            "n_holdout_tokens_available": self.n_holdout_tokens,
            "corpus_byte_start": self.corpus_byte_start,
            "corpus_byte_end": self.corpus_byte_end,
            "shakespeare_byte_start": self.shakespeare_byte_start,
            "shakespeare_byte_end": self.shakespeare_byte_end,
            "n_tokens": int(self.ids.size),
            "sha256_of_utf8_slice": self.sha256_utf8,
            "first_tokens": [int(t) for t in self.ids[:8]],
            "decoded_prefix": None,  # filled by caller (needs the tokenizer)
        }


def eval_corpus(n_tokens: int = EVAL_TOKENS) -> EvalCorpus:
    """Slice ``n_tokens`` ids out of the held-out tail, with byte provenance."""
    tok = load_tokenizer()
    files = sorted(CORPUS_DIR.glob("*.txt"))
    raw = b"".join(p.read_bytes() + b"\n" for p in files)
    ids = np.asarray(tok.encode(raw.decode("utf-8", "surrogateescape")), dtype=np.int64)
    start = len(ids) - TRAIN_HOLDOUT
    chunk = ids[start : start + n_tokens]

    lens = np.asarray([len(tok.token_bytes(int(i))) for i in ids], dtype=np.int64)
    cum = np.concatenate([[0], np.cumsum(lens)])
    assert int(cum[-1]) == len(raw)

    c0, c1 = int(cum[start]), int(cum[start + n_tokens])
    prefix_bytes = sum(
        len(p.read_bytes()) + 1 for p in files if p.name != SHAKESPEARE.name
    )
    body = raw[c0:c1]
    return EvalCorpus(
        ids=chunk,
        start_token_index=int(start),
        corpus_byte_start=c0,
        corpus_byte_end=c1,
        shakespeare_byte_start=c0 - prefix_bytes,
        shakespeare_byte_end=c1 - prefix_bytes,
        sha256_utf8=hashlib.sha256(body).hexdigest(),
        n_holdout_tokens=TRAIN_HOLDOUT,
    )


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
def make_reference():
    from simulator.mathematical.reference import ReferenceBackend

    return ReferenceBackend()


def make_digital(name: str = "digital"):
    from simulator.digital.backend import DigitalBackend
    from simulator.digital.pipeline import DigitalConfig

    # INT8 weights, INT8 activations, int32 accumulator: the project default.
    cfg = DigitalConfig(weight_bits=8, act_bits=8, acc_bits=32, output_bits=8)
    return DigitalBackend(cfg, name=name)


def make_analog(config=None):
    from simulator.analog.backend import AnalogBackend, AnalogConfig

    return AnalogBackend(config or AnalogConfig.defaults())


def make_hybrid(analog, digital, shapes, policy: str = "accuracy", analog_dim: int = 256):
    from simulator.hybrid.backend import HybridBackend
    from simulator.hybrid.scheduler import make_plan

    plan = make_plan(shapes, policy, analog_dim=analog_dim)
    return HybridBackend(analog, digital, plan)


# --------------------------------------------------------------------------- #
# Perplexity
# --------------------------------------------------------------------------- #
def nll_of_logits(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-position negative log-likelihood, float64, numerically stabilised."""
    lg = np.asarray(logits, dtype=np.float64)
    t = np.asarray(targets, dtype=np.int64)
    if lg.shape[0] != t.shape[0]:
        raise ValueError(f"logits {lg.shape} and targets {t.shape} disagree")
    m = lg.max(axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(lg - m), axis=-1, keepdims=True)) + m
    logp = lg - lse
    return -logp[np.arange(t.shape[0]), t]


def perplexity(nll: np.ndarray) -> float:
    return float(np.exp(float(np.mean(nll))))


def forward_logits(model: TinyTransformer, tokens: np.ndarray, backend) -> np.ndarray:
    """Run one backend-attached forward and return ``(T, vocab)`` logits."""
    model.attach_backend(backend)
    return np.asarray(model.forward(tokens), dtype=np.float64)


def digest(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    return hashlib.sha256(a.tobytes()).hexdigest()[:32]


# --------------------------------------------------------------------------- #
# Housekeeping
# --------------------------------------------------------------------------- #
def env() -> dict:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "nproc": __import__("os").cpu_count(),
    }


def _sanitize(obj):
    """Replace NaN/Inf with None so the JSON is spec-valid.

    ``json.dumps`` emits bare ``NaN``/``Infinity`` by default, which is invalid
    JSON and breaks every other consumer (including other agents' tooling).
    A non-finite value means "not measurable here", and ``null`` says that
    honestly instead of shipping a token no parser must accept.
    """
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if np.isfinite(f) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    return obj


def write_json(name: str, payload: dict) -> Path:
    """Atomically write ``name`` and keep a namespaced copy.

    Two things happen here that matter:

    1. **The canonical file is written atomically** (temp + rename) so a reader
       never sees a half-written JSON.
    2. **A namespaced copy is kept** as ``c_<stem>.json``.  Another agent has
       been observed writing its own `perplexity.json` / `layerwise.json` into
       this directory; whoever writes last would otherwise silently destroy the
       other's evidence.  The namespaced copy means neither set of numbers can
       be lost, and `HANDOFF.md` says exactly which file is agent C's.

    A pre-existing file that this script did not produce is backed up rather
    than overwritten blindly.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    text = json.dumps(_sanitize(payload), indent=1, allow_nan=False)
    if p.exists():
        try:
            prior = json.loads(p.read_text())
        except Exception:  # noqa: BLE001 - unreadable prior file
            prior = None
        if isinstance(prior, dict) and not str(
            prior.get("experiment", "")
        ).startswith("phase2_"):
            import time as _t

            backup = OUT / f"{p.stem}_foreign_backup_{int(_t.time())}{p.suffix}"
            backup.write_text(p.read_text())
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(p)
    (OUT / f"c_{p.stem}.json").write_text(text)
    return p


def timed(fn, *a, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t0
