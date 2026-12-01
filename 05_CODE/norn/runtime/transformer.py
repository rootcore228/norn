"""A decoder-only transformer in numpy that runs its linear layers on a backend.

The split is the contract
-------------------------
Every **linear** operation — ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``,
``gate``, ``up``, ``down``, ``lm_head`` — goes through
`norn.core.contracts.ComputeBackend.linear`.  Those are the operations whose
weights live in a crossbar and whose energy Norn is trying to save.

Everything else — embedding lookup, RMSNorm, RoPE, causal masking, softmax,
residual adds, SwiGLU multiply, sampling — is plain digital numpy (see
`norn.runtime.ops`).  No Norn variant proposes doing them in analog, so routing
them through a backend would be dishonest accounting.

Architecture (LLaMA-style, pre-norm, weights-only, no biases)::

    x = embed(tokens)                                   (tied with lm_head)
    for each block:
        h  = norm1(x)
        q  = h @ Wq.T ; k = h @ Wk.T ; v = h @ Wv.T      # backend
        q,k = rope(q,k); k,v = kv_cache.append(k,v)
        a  = softmax(q k^T / sqrt(hd) + causal_mask) @ v  # digital
        x  = x + a @ Wo.T                                 # backend
        h  = norm2(x)
        x  = x + (silu(h @ Wgate.T) * (h @ Wup.T)) @ Wdown.T
    logits = norm_f(x) @ lm_head.T                        # backend

Training
--------
`TinyTransformer.backward` implements the analytic gradient by hand in numpy
for this exact graph, including through the backend's linear calls *assuming
the backend is an accurate linear operator* (the gradient of ``y = x W^T``).
That is legitimate for training a demo model on the oracle; it is not a
hardware-accurate training model and is not claimed to be.

Generation
----------
`generate` pre-fills the prompt in one batched forward pass and then decodes one
token at a time against a paged KV cache, which is what real serving does and
what makes the per-step cost interesting.  Latency and energy are taken from the
backend's `BackendStats` — never from host wall-clock.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from norn.core.contracts import (
    BackendStats,
    ComputeBackend,
    LayerShape,
    MatVecRequest,
    NAUUHandle,
)
from norn.core.rng import RngStream

from . import ops
from .kv_cache import PagedKVCache, SequenceKV
from .model_config import TransformerConfig

__all__ = ["TinyTransformer", "GenerationResult", "TrainingStep"]


# --------------------------------------------------------------------------- #
# Parameter container
# --------------------------------------------------------------------------- #
class _Params:
    """Flat dict of float64 arrays, plus the layer-name convention."""

    def __init__(self, cfg: TransformerConfig) -> None:
        self.cfg = cfg
        self.data: dict[str, np.ndarray] = {}
        self.shapes: dict[str, LayerShape] = {s.name: s for s in cfg.linear_shapes()}
        self.data["embed"] = np.zeros((cfg.vocab_size, cfg.d_model))
        for i in range(cfg.n_layers):
            self.data[f"h{i}.norm1"] = np.zeros(cfg.d_model)
            self.data[f"h{i}.norm2"] = np.zeros(cfg.d_model)
        self.data["norm_f"] = np.zeros(cfg.d_model)

    def __getitem__(self, k: str) -> np.ndarray:
        return self.data[k]

    def __setitem__(self, k: str, v: np.ndarray) -> None:
        self.data[k] = v

    def linear_names(self) -> list[str]:
        return [n for n in self.data if n in self.shapes]

    def init(self, rng: RngStream, *, std: float = 0.02) -> None:
        """GPT-style init: N(0, std) for embeddings, scaled by depth for out-proj."""
        cfg = self.cfg
        self.data["embed"] = rng.normal(0.0, std, (cfg.vocab_size, cfg.d_model))
        for i in range(cfg.n_layers):
            self.data[f"h{i}.norm1"] = np.ones(cfg.d_model)
            self.data[f"h{i}.norm2"] = np.ones(cfg.d_model)
        self.data["norm_f"] = np.ones(cfg.d_model)
        scale = 0.02 / np.sqrt(2 * cfg.n_layers)
        for name, sh in self.shapes.items():
            if name == "lm_head" and cfg.tie_embeddings:
                continue
            s = scale if name.endswith(("o_proj", "down")) else std
            self.data[name] = rng.normal(0.0, s, (sh.out_features, sh.in_features))
        if not cfg.tie_embeddings:
            self.data["lm_head"] = rng.normal(
                0.0, std, (cfg.vocab_size, cfg.d_model)
            )

    def lm_head_weight(self) -> np.ndarray:
        if self.cfg.tie_embeddings:
            return self.data["embed"]
        return self.data["lm_head"]

    def n_parameters(self) -> int:
        seen = set()
        total = 0
        for k, v in self.data.items():
            if k == "lm_head" and self.cfg.tie_embeddings:
                continue
            total += v.size
            seen.add(k)
        return int(total)

    def to_npz(self) -> dict[str, np.ndarray]:
        return {k: v for k, v in self.data.items() if not (k == "lm_head" and self.cfg.tie_embeddings)}

    def load_npz(self, arrays) -> None:
        for k in list(self.data):
            if k in arrays:
                v = np.asarray(arrays[k], dtype=np.float64)
                if v.shape != self.data[k].shape:
                    raise ValueError(f"param {k}: shape {v.shape} != {self.data[k].shape}")
                self.data[k] = v

    def checksum(self) -> str:
        """Order-independent digest of every linear weight (for NAUU fingerprints)."""
        import hashlib

        h = hashlib.sha256()
        for name in sorted(self.shapes):
            w = self.lm_head_weight() if name == "lm_head" else self.data[name]
            h.update(name.encode())
            h.update(np.ascontiguousarray(w, dtype=np.float64).tobytes())
        return h.hexdigest()[:32]


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #
@dataclass
class GenerationResult:
    tokens: list[int]
    prompt_tokens: list[int]
    per_step_logits: list[np.ndarray] = field(default_factory=list)
    per_step_top1: list[int] = field(default_factory=list)
    per_step_entropy: list[float] = field(default_factory=list)
    #: Modelled hardware latency, seconds (from BackendStats, not wall-clock).
    latency_modelled_s: float = 0.0
    #: Modelled hardware energy, joules (from the ledger / BackendStats).
    energy_j: float = 0.0
    #: Host wall-clock of the simulation.  Reported as *time*, never as energy.
    simulation_seconds: float = 0.0
    stats: BackendStats | None = None
    kv_stats: dict | None = None
    naur_generation: int = 0
    extra: dict = field(default_factory=dict)

    def text(self, tokenizer) -> str:
        return tokenizer.decode(self.tokens)

    def summary(self) -> dict:
        return {
            "n_prompt": len(self.prompt_tokens),
            "n_new": len(self.tokens),
            "latency_modelled_s": self.latency_modelled_s,
            "energy_j": self.energy_j,
            "simulation_seconds": self.simulation_seconds,
            "latency_per_token_s": (
                self.latency_modelled_s / len(self.tokens) if self.tokens else 0.0
            ),
            "energy_per_token_j": (self.energy_j / len(self.tokens) if self.tokens else 0.0),
            "naur_generation": self.naur_generation,
            "per_step_entropy": list(self.per_step_entropy),
        }


@dataclass
class TrainingStep:
    loss: float
    n_tokens: int


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #
class TinyTransformer:
    """Decoder-only transformer whose linears are executed by a backend."""

    def __init__(
        self,
        config: TransformerConfig,
        *,
        backend: ComputeBackend | None = None,
        nauu: NAUUHandle | None = None,
        seed: int = 20261113,
    ) -> None:
        self.config = config.validate()
        self.params = _Params(self.config)
        self.backend = backend
        self.nauu = nauu
        self.seed = seed
        self._prepared_signature: tuple | None = None
        self.rng = RngStream(seed).child("init")
        self.params.init(self.rng)

    # -- backend wiring ---------------------------------------------------- #
    def attach_backend(self, backend: ComputeBackend, *, force: bool = False) -> None:
        """Program every linear weight into ``backend`` (idempotent)."""
        sig = self._signature()
        if not force and self._prepared_signature == sig and self.backend is backend:
            self.backend = backend
            return
        self.backend = backend
        for name, sh in self.params.shapes.items():
            w = self.params.lm_head_weight() if (name == "lm_head" and self.config.tie_embeddings) else self.params[name]
            backend.prepare(sh, w)
        self._prepared_signature = sig

    def _signature(self) -> tuple:
        """Cheap identity of the current weights, to avoid pointless reprogramming."""
        return (self.config.fingerprint(), self.params.checksum())

    def refresh_backend_weights(self) -> None:
        """Re-program after a parameter update (training / LoRA commit)."""
        if self.backend is None:
            raise RuntimeError("no backend attached")
        self.attach_backend(self.backend, force=True)

    def _linear(self, name: str, x: np.ndarray) -> np.ndarray:
        if self.backend is None:
            raise RuntimeError("attach a ComputeBackend before running the model")
        y = self.backend.linear(MatVecRequest(name, x=x))
        if self.nauu is not None and self.nauu.active_lora_scale(name):
            # `residual` already includes the alpha/r scaling (NAUUHandle contract)
            y = y + self.nauu.residual(name, x)
        return y

    # -- normalisation dispatch -------------------------------------------- #
    def _norm(self, x: np.ndarray, g: np.ndarray) -> np.ndarray:
        if self.config.norm == "rmsnorm":
            return ops.rms_norm(x, g, self.config.norm_eps)
        return ops.layer_norm(x, g, None, self.config.norm_eps)

    def _norm_backward(self, x, g, dy):
        if self.config.norm == "rmsnorm":
            return ops.rms_norm_backward(x, g, dy, self.config.norm_eps)
        return ops.layer_norm_backward(x, g, dy, self.config.norm_eps)

    def _act(self, x: np.ndarray) -> np.ndarray:
        return ops.silu(x) if self.config.activation == "silu" else ops.gelu(x)

    def _act_backward(self, x, dy):
        return ops.silu_backward(x, dy) if self.config.activation == "silu" else ops.gelu_backward(x, dy)

    # -- forward ----------------------------------------------------------- #
    def forward(
        self,
        tokens: Sequence[int] | np.ndarray,
        *,
        kv_cache: SequenceKV | None = None,
        positions: np.ndarray | None = None,
        return_hidden: bool = False,
        record_cache: dict | None = None,
    ) -> np.ndarray:
        """Return next-token logits ``(T, vocab_size)`` for ``tokens``.

        With ``kv_cache`` the call appends this step's K/V and attends over the
        whole cached history: pass a single token for a decode step, or the
        whole prompt for prefill.
        """
        cfg = self.config
        ids = np.asarray(tokens, dtype=np.int64).reshape(-1)
        T = ids.shape[0]
        if T == 0:
            raise ValueError("forward needs at least one token")
        if T > cfg.max_seq_len:
            raise ValueError(f"sequence length {T} exceeds max_seq_len {cfg.max_seq_len}")

        # positions
        if positions is not None:
            pos = np.asarray(positions, dtype=np.int64).reshape(-1)
        elif kv_cache is not None:
            pos = np.arange(kv_cache.length, kv_cache.length + T)
        else:
            pos = np.arange(T)
        if pos.shape[0] != T:
            raise ValueError("positions length mismatch")
        past = int(pos[0])

        if kv_cache is not None:
            kv_cache.begin_step(T)

        x = self.params["embed"][ids]  # (T, d)
        hd = cfg.head_dim
        nh, nkv = cfg.n_heads, cfg.n_kv_heads

        # digital-domain counters, handed to callers that price the ledger
        act_elems = 0
        attn_elems = 0

        for i in range(cfg.n_layers):
            p = f"h{i}."
            h = self._norm(x, self.params[p + "norm1"])
            act_elems += h.size * 2

            q = self._linear(p + "q_proj", h).reshape(T, nh, hd)
            k = self._linear(p + "k_proj", h).reshape(T, nkv, hd)
            v = self._linear(p + "v_proj", h).reshape(T, nkv, hd)
            act_elems += (q.size + k.size + v.size)

            q = ops.rope(q, pos, cfg.rope_theta)
            k = ops.rope(k, pos, cfg.rope_theta)

            if kv_cache is not None:
                kv_cache.append(i, k.transpose(1, 0, 2), v.transpose(1, 0, 2))
                kk, vv = kv_cache.get(i)  # (nkv, Ttot, hd)
            else:
                kk = k.transpose(1, 0, 2)
                vv = v.transpose(1, 0, 2)
            Ttot = kk.shape[1]

            # GQA: expand KV heads to query heads by repetition.
            # kv arrays are head-first: (n_kv_heads, Ttot, head_dim).
            kk = np.repeat(kk, cfg.n_rep, axis=0)  # (nh, Ttot, hd)
            vv = np.repeat(vv, cfg.n_rep, axis=0)

            # attention scores (digital domain)
            scores = np.einsum("thd,hsd->hts", q, kk) / np.sqrt(hd)
            if kv_cache is None:
                mask = ops.causal_mask(T)
                scores = scores + mask[None, :, :]
            elif T > 1:
                # prefill into a cache: queries cover the last T positions
                mask = ops.causal_mask(T, offset=Ttot - T)
                scores = scores + mask[None, :, :]
            probs = ops.softmax(scores)
            attn_elems += scores.size  # scores + softmax + weighted sum
            out = np.einsum("hts,hsd->thd", probs, vv)  # (T, nh, hd)
            act_elems += out.size
            out = out.reshape(T, cfg.d_model)

            x = x + self._linear(p + "o_proj", out)

            h2 = self._norm(x, self.params[p + "norm2"])
            act_elems += h2.size
            g = self._linear(p + "gate", h2)
            u = self._linear(p + "up", h2)
            act_elems += 2 * g.size  # activation + elementwise multiply
            mid = self._act(g) * u
            x = x + self._linear(p + "down", mid)

            if record_cache is not None:
                record_cache.setdefault("layers", []).append(
                    {"layer": i, "T": Ttot, "q": q, "k": k, "probs": probs}
                )

        xf = self._norm(x, self.params["norm_f"])
        logits = self._linear("lm_head", xf)
        if kv_cache is not None:
            kv_cache.end_step()

        if record_cache is not None:
            record_cache["act_elems"] = act_elems
            record_cache["attn_elems"] = attn_elems
        if return_hidden:
            return logits, xf
        return logits

    # -- training (hand-written analytic gradient) ------------------------- #
    def forward_train(self, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        """Batched full-sequence forward keeping the activations for backward.

        Returns ``(logits, xf, x_last, layer_cache)``: the logits, the final
        normalised hidden state, the pre-norm hidden state, and per-layer
        activations.  This is a *self-contained* numpy evaluation that does not
        call the backend, because training needs the intermediate tensors it
        will differentiate.  It uses the same weights and the same math, so its
        logits agree with `forward` to float64 noise —
        `test_loss_matches_forward_logits` asserts that.
        """
        cfg = self.config
        B, T = tokens.shape
        nh, nkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        d = cfg.d_model

        x = self.params["embed"][tokens]  # (B,T,d)
        cache: list[dict] = []
        pos = np.arange(T)

        for i in range(cfg.n_layers):
            p = f"h{i}."
            g1 = self.params[p + "norm1"]
            xin = x
            h = self._norm(x, g1)
            q = h @ self._get_w(p + "q_proj").T
            k = h @ self._get_w(p + "k_proj").T
            v = h @ self._get_w(p + "v_proj").T
            q = ops.rope(q.reshape(B, T, nh, hd), pos, cfg.rope_theta)
            k = ops.rope(k.reshape(B, T, nkv, hd), pos, cfg.rope_theta)
            v = v.reshape(B, T, nkv, hd)
            kk = np.repeat(k, cfg.n_rep, axis=2)  # (B,T,nh,hd)
            vv = np.repeat(v, cfg.n_rep, axis=2)
            scores = np.einsum("bqhd,bkhd->bhqk", q, kk) / np.sqrt(hd)
            scores = scores + ops.causal_mask(T)[None, None, :, :]
            probs = ops.softmax(scores, axis=-1)
            attn = np.einsum("bhqk,bkhd->bqhd", probs, vv).reshape(B, T, d)
            o = attn @ self._get_w(p + "o_proj").T
            x1 = xin + o

            g2 = self.params[p + "norm2"]
            h2 = self._norm(x1, g2)
            pre = h2 @ self._get_w(p + "gate").T
            u = h2 @ self._get_w(p + "up").T
            a = self._act(pre)
            mid = a * u
            dn = mid @ self._get_w(p + "down").T
            x2 = x1 + dn
            cache.append(
                dict(h=h, q=q, k=k, v=v, probs=probs, attn=attn, o=o, x1=x1, h2=h2,
                     pre=pre, a=a, u=u, mid=mid, dn=dn, x_in=xin)
            )
            x = x2

        xf = self._norm(x, self.params["norm_f"])
        logits = xf @ self.params.lm_head_weight().T
        return logits, xf, x, cache

    def loss_and_grad(
        self,
        tokens: np.ndarray,
        targets: np.ndarray,
        *,
        return_logits: bool = False,
    ):
        """Cross-entropy loss and analytic gradients for one batch.

        ``tokens``/``targets`` are ``(B, T)`` int arrays.  Training uses
        full-sequence attention and therefore ignores the KV cache.
        """
        cfg = self.config
        B, T = tokens.shape
        nh, nkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        d = cfg.d_model

        logits, xf, x_last, cache = self.forward_train(tokens)
        pos = np.arange(T)

        # cross entropy
        lse = np.log(np.sum(np.exp(logits - logits.max(-1, keepdims=True)), -1, keepdims=True)) + logits.max(-1, keepdims=True)
        logp = logits - lse
        flat_t = targets.reshape(-1)
        flat_logp = logp.reshape(-1, cfg.vocab_size)
        n = flat_t.shape[0]
        loss = float(-np.mean(flat_logp[np.arange(n), flat_t]))
        dlogits = np.exp(flat_logp)
        dlogits[np.arange(n), flat_t] -= 1.0
        dlogits /= n
        dlogits = dlogits.reshape(B, T, cfg.vocab_size)

        grads: dict[str, np.ndarray] = {}
        # lm_head (tied with embedding)
        grads["lm_head"] = dlogits.reshape(-1, cfg.vocab_size).T @ xf.reshape(-1, d)
        dxf = dlogits @ self.params.lm_head_weight()
        dx, dgf = self._norm_backward(x_last, self.params["norm_f"], dxf)
        grads["norm_f"] = dgf

        for i in reversed(range(cfg.n_layers)):
            p = f"h{i}."
            c = cache[i]
            # x2 = x1 + dn
            ddn = dx
            dmid = ddn @ self._get_w(p + "down")
            grads[p + "down"] = ddn.reshape(-1, d).T @ c["mid"].reshape(-1, cfg.d_ff)
            # mid = a * u
            da = dmid * c["u"]
            du = dmid * c["a"]
            dpre = self._act_backward(c["pre"], da)
            grads[p + "gate"] = dpre.reshape(-1, cfg.d_ff).T @ c["h2"].reshape(-1, d)
            grads[p + "up"] = du.reshape(-1, cfg.d_ff).T @ c["h2"].reshape(-1, d)
            dh2 = dpre @ self._get_w(p + "gate") + du @ self._get_w(p + "up")
            dx1_ffn, dg2 = self._norm_backward(c["x1"], self.params[p + "norm2"], dh2)
            grads[p + "norm2"] = dg2
            # x1 = x + o  ->  two paths: the identity (ddn) and the attention branch
            dx1 = ddn + dx1_ffn
            dx = dx1
            do = dx1
            grads[p + "o_proj"] = do.reshape(-1, d).T @ c["attn"].reshape(-1, d)
            dattn = (do @ self._get_w(p + "o_proj")).reshape(B, T, nh, hd)
            # attention backward
            probs = c["probs"]
            vv = np.repeat(c["v"], cfg.n_rep, axis=2)
            kk = np.repeat(c["k"], cfg.n_rep, axis=2)
            dv = np.einsum("bhqk,bqhd->bkhd", probs, dattn)
            dprobs = np.einsum("bqhd,bkhd->bhqk", dattn, vv)
            dscores = ops.softmax_backward(probs, dprobs, axis=-1)
            dscores = dscores / np.sqrt(hd)
            q = c["q"]
            dq = np.einsum("bhqk,bkhd->bqhd", dscores, kk)
            dk = np.einsum("bhqk,bqhd->bkhd", dscores, q)
            # undo GQA repetition
            if cfg.n_rep > 1:
                dk = dk.reshape(B, T, nkv, cfg.n_rep, hd).sum(3)
                dv = dv.reshape(B, T, nkv, cfg.n_rep, hd).sum(3)
            dq = ops.rope_backward(dq, pos, cfg.rope_theta)
            dk = ops.rope_backward(dk, pos, cfg.rope_theta)
            dq = dq.reshape(B, T, d)
            dk = dk.reshape(B, T, nkv * hd)
            dv = dv.reshape(B, T, nkv * hd)
            grads[p + "q_proj"] = dq.reshape(-1, d).T @ c["h"].reshape(-1, d)
            grads[p + "k_proj"] = dk.reshape(-1, nkv * hd).T @ c["h"].reshape(-1, d)
            grads[p + "v_proj"] = dv.reshape(-1, nkv * hd).T @ c["h"].reshape(-1, d)
            dh = dq @ self._get_w(p + "q_proj") + dk @ self._get_w(p + "k_proj") + dv @ self._get_w(p + "v_proj")
            dxh, dg1 = self._norm_backward(c["x_in"], self.params[p + "norm1"], dh)
            grads[p + "norm1"] = dg1
            dx = dx + dxh

        # embedding
        demb = np.zeros_like(self.params["embed"])
        np.add.at(demb, tokens.reshape(-1), dx.reshape(-1, d))
        if cfg.tie_embeddings:
            demb += grads["lm_head"]
        grads["embed"] = demb
        if cfg.tie_embeddings:
            grads.pop("lm_head", None)
        if return_logits:
            return loss, grads, logits
        return loss, grads

    def _get_w(self, name: str) -> np.ndarray:
        if name == "lm_head":
            return self.params.lm_head_weight()
        return self.params[name]

    # -- API mirroring the contract ---------------------------------------- #
    def __call__(self, tokens) -> np.ndarray:
        return self.forward(tokens)

    @property
    def n_parameters(self) -> int:
        return self.params.n_parameters()


# --------------------------------------------------------------------------- #
# Optimiser and training loop
# --------------------------------------------------------------------------- #
class Adam:
    """Adam with decoupled weight decay, written out rather than imported."""

    def __init__(
        self,
        params: dict[str, np.ndarray],
        *,
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray], lr: float | None = None) -> None:
        lr = self.lr if lr is None else lr
        self.t += 1
        c1 = 1.0 - self.b1**self.t
        c2 = 1.0 - self.b2**self.t
        for k, g in grads.items():
            if k not in params:
                continue
            m = self.m[k]
            v = self.v[k]
            m *= self.b1
            m += (1.0 - self.b1) * g
            v *= self.b2
            v += (1.0 - self.b2) * (g * g)
            p = params[k]
            if self.wd:
                p -= lr * self.wd * p
            p -= lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


def train(
    model: "TinyTransformer",
    data: np.ndarray,
    *,
    steps: int = 300,
    batch_size: int = 8,
    seq_len: int = 64,
    lr: float = 3e-3,
    seed: int = 20261113,
    log_every: int = 25,
    warmup: int = 20,
    cosine: bool = True,
    weight_decay: float = 0.01,
    callback=None,
) -> list[dict]:
    """Train on a flat id array; returns the loss curve.

    Sampling of windows is done with an `RngStream` so a re-run reproduces the
    exact batch order and therefore the exact loss curve.
    """
    rng = RngStream(seed).child("train")
    gen = rng.generator
    params = model.params.data
    opt = Adam(params, lr=lr, weight_decay=weight_decay)
    curve: list[dict] = []
    if len(data) <= seq_len + 1:
        raise ValueError("dataset shorter than one sequence")
    for step in range(steps):
        idx = gen.integers(0, len(data) - seq_len - 1, size=batch_size)
        tokens = np.stack([data[i : i + seq_len] for i in idx])
        targets = np.stack([data[i + 1 : i + seq_len + 1] for i in idx])
        loss, grads = model.loss_and_grad(tokens, targets)
        # cosine schedule with linear warmup
        if step < warmup:
            cur_lr = lr * (step + 1) / warmup
        elif cosine:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = 0.1 * lr + 0.9 * lr * 0.5 * (1.0 + np.cos(np.pi * prog))
        else:
            cur_lr = lr
        opt.step(params, grads, lr=cur_lr)
        rec = {"step": step, "loss": loss, "lr": cur_lr}
        curve.append(rec)
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(f"  step {step:5d}  loss {loss:.4f}  lr {cur_lr:.2e}", flush=True)
        if callback is not None:
            callback(step, loss)
    return curve


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
@dataclass
class SamplingConfig:
    temperature: float = 0.8
    top_k: int | None = 50
    top_p: float | None = None
    greedy: bool = False
    seed: int = 20261113


def generate(
    model: TinyTransformer,
    prompt_tokens: Sequence[int],
    n_new: int,
    backend: ComputeBackend | None = None,
    *,
    sampling: SamplingConfig | None = None,
    kv_cache: PagedKVCache | None = None,
    rng: RngStream | None = None,
    stop_tokens: Sequence[int] = (),
    record_logits: bool = True,
) -> GenerationResult:
    """Prefill the prompt, then decode ``n_new`` tokens through ``backend``.

    Modelled latency/energy come from the backend's `BackendStats` deltas over
    the whole call; host wall-clock is recorded separately as
    ``simulation_seconds`` and is never converted to joules.
    """
    if backend is not None:
        model.attach_backend(backend)
    if model.backend is None:
        raise RuntimeError("generate needs a backend (pass one or attach one)")
    sampling = sampling or SamplingConfig()
    rng = rng or RngStream(sampling.seed).child("sample")
    prompt = [int(t) for t in prompt_tokens]
    if not prompt:
        raise ValueError("prompt must contain at least one token")
    if n_new < 0:
        raise ValueError("n_new must be >= 0")

    t0 = time.perf_counter()
    stats_before = model.backend.stats()
    lat0 = stats_before.modelled_latency_s
    e0 = stats_before.modelled_energy_j

    own_cache = kv_cache is None
    pool = kv_cache
    if pool is not None:
        # caller owns the pool; create a sequence on it
        seq = pool.new_sequence()
        cache = seq
    else:
        cache = None

    out = GenerationResult(tokens=[], prompt_tokens=list(prompt), naur_generation=(
        model.nauu.generation() if model.nauu is not None else 0
    ))

    # prefill
    logits = model.forward(prompt, kv_cache=cache)
    step_logits = logits[-1]

    generated: list[int] = []
    for step in range(n_new):
        if record_logits:
            out.per_step_logits.append(step_logits.copy())
        p = ops.softmax(step_logits / max(sampling.temperature, 1e-12))
        ent = float(-np.sum(p * np.log(p + 1e-300)))
        out.per_step_entropy.append(ent)
        out.per_step_top1.append(ops.argmax(step_logits))
        if sampling.greedy or sampling.temperature == 0.0:
            nxt = ops.argmax(step_logits)
        else:
            nxt = ops.sample(
                step_logits,
                rng,
                temperature=sampling.temperature,
                top_k=sampling.top_k,
                top_p=sampling.top_p,
            )
        generated.append(int(nxt))
        if int(nxt) in stop_tokens:
            break
        # decode one token
        step_logits = model.forward([int(nxt)], kv_cache=cache)[-1]

    out.tokens = generated
    if cache is not None:
        out.kv_stats = pool.stats().to_dict()
        pool.free(cache)
    stats_after = model.backend.stats()
    out.stats = stats_after
    out.latency_modelled_s = stats_after.modelled_latency_s - lat0
    out.energy_j = stats_after.modelled_energy_j - e0
    out.simulation_seconds = time.perf_counter() - t0
    return out
