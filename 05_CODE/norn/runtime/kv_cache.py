"""Paged KV cache with real block allocation and cost accounting.

The point of this module is not to be fast; it is to make the *memory cost of
autoregressive decoding* explicit and priceable.  Every token written and every
token read during attention is counted in bytes so that `norn.memory.hierarchy`
can charge SRAM or HBM energy for it (see `docs/memory_architecture.md`).

Model
-----
Storage is physically paged, exactly like vLLM/PagedAttention:

* the cache is a pool of ``n_blocks`` fixed-size blocks;
* a block holds ``block_size`` token slots *for every layer and every KV head*,
  i.e. one block is ``(n_layers, n_kv_heads, block_size, head_dim)`` values;
* a sequence owns a block table (a list of physical block ids) and appends into
  the tail slots of its last block;
* blocks are allocated on demand and returned to a free list on `free()`.

Because blocks are non-contiguous, a sequence never needs a contiguous run:
external fragmentation is impossible by construction.  What remains is
**internal fragmentation** — the unused tail slots of each sequence's last
block — and the block-table metadata itself.  Both are reported.

GQA
---
``n_kv_heads < n_heads`` shrinks the cache by ``n_heads/n_kv_heads``.  The cache
stores only KV heads; query heads are not cached.  This is the single largest
memory lever in the runtime and is measured in `experiments/a4/run_kv_cache.py`.

Eviction
--------
When the pool is exhausted the cache evicts whole sequences using LRU on
``last_access_step`` (a victim's blocks return to the free list and the
sequence is marked evicted; reading it afterwards raises).  Evicting a live
sequence mid-generation is a correctness hazard in a real serving system, so
the runtime's default policy is to raise instead; ``eviction_policy="lru"``
opts in and the experiment reports how often it fires.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model_config import TransformerConfig

__all__ = ["PagedKVCache", "SequenceKV", "KVAccess", "KVStats"]


@dataclass
class KVAccess:
    """One cache access, for the energy trace."""

    step: int
    sequence: int
    op: str  # "write" | "read" | "alloc" | "evict" | "free"
    tokens: int
    bytes: int
    n_blocks: int = 0


@dataclass
class KVStats:
    sequences: int
    blocks_total: int
    blocks_used: int
    block_size: int
    tokens_live: int
    bytes_reserved: int
    bytes_live: int
    bytes_written: int
    bytes_read: int
    internal_frag_bytes: int
    block_table_bytes: int
    evictions: int
    alloc_failures: int

    @property
    def utilisation(self) -> float:
        if self.bytes_reserved == 0:
            return 0.0
        return self.bytes_live / self.bytes_reserved

    def to_dict(self) -> dict[str, int | float]:
        return {
            "sequences": self.sequences,
            "blocks_total": self.blocks_total,
            "blocks_used": self.blocks_used,
            "block_size": self.block_size,
            "tokens_live": self.tokens_live,
            "bytes_reserved": self.bytes_reserved,
            "bytes_live": self.bytes_live,
            "bytes_written": self.bytes_written,
            "bytes_read": self.bytes_read,
            "internal_frag_bytes": self.internal_frag_bytes,
            "block_table_bytes": self.block_table_bytes,
            "evictions": self.evictions,
            "alloc_failures": self.alloc_failures,
            "utilisation": self.utilisation,
        }


class PagedKVCache:
    """A fixed-size pool of KV blocks shared by many sequences."""

    def __init__(
        self,
        config: TransformerConfig,
        *,
        n_blocks: int = 256,
        block_size: int = 16,
        dtype_bytes: int = 2,
        eviction_policy: str = "none",
    ) -> None:
        if n_blocks <= 0 or block_size <= 0:
            raise ValueError("n_blocks and block_size must be positive")
        if eviction_policy not in ("none", "lru"):
            raise ValueError(f"unknown eviction policy {eviction_policy!r}")
        self.config = config
        self.block_size = int(block_size)
        self.dtype_bytes = int(dtype_bytes)
        self.eviction_policy = eviction_policy
        self.n_blocks = int(n_blocks)
        # Physical storage.  float64 for exactness in simulation; the *cost* is
        # charged at dtype_bytes, which is what hardware would use.  K and V are
        # separate planes so a block is a pair of arrays, exactly like a real
        # paged cache's two tensors.
        shape = (n_blocks, config.n_layers, config.n_kv_heads, block_size, config.head_dim)
        self._store = np.zeros(shape, dtype=np.float64)
        self._vstore = np.zeros(shape, dtype=np.float64)
        self._free: list[int] = list(range(n_blocks - 1, -1, -1))
        self._sequences: dict[int, SequenceKV] = {}
        self._next_seq_id = 0
        self._step = 0
        self.trace: list[KVAccess] = []
        self.bytes_written = 0
        self.bytes_read = 0
        self.evictions = 0
        self.alloc_failures = 0

    # -- geometry ---------------------------------------------------------- #
    @property
    def bytes_per_block(self) -> int:
        """Costed bytes of one physical block (all layers, KV heads)."""
        c = self.config
        return c.n_layers * c.n_kv_heads * self.block_size * c.head_dim * 2 * self.dtype_bytes

    @property
    def bytes_per_token(self) -> int:
        c = self.config
        return 2 * c.n_layers * c.n_kv_heads * c.head_dim * self.dtype_bytes

    @property
    def blocks_used(self) -> int:
        return self.n_blocks - len(self._free)

    @property
    def bytes_reserved(self) -> int:
        return self.n_blocks * self.bytes_per_block

    @property
    def blocks_free(self) -> int:
        return len(self._free)

    # -- sequence lifecycle ------------------------------------------------ #
    def new_sequence(self, seq_id: int | None = None) -> "SequenceKV":
        if seq_id is None:
            seq_id = self._next_seq_id
            self._next_seq_id += 1
        if seq_id in self._sequences:
            raise ValueError(f"sequence {seq_id} already exists")
        seq = SequenceKV(self, seq_id)
        self._sequences[seq_id] = seq
        return seq

    def sequence(self, seq_id: int) -> "SequenceKV":
        return self._sequences[seq_id]

    def free(self, seq: "SequenceKV") -> None:
        for b in seq.blocks:
            self._free.append(b)
        freed = len(seq.blocks) * self.bytes_per_block
        seq.blocks = []
        seq._length = 0
        seq.freed = True
        self._sequences.pop(seq.seq_id, None)
        self.trace.append(KVAccess(self._step, seq.seq_id, "free", 0, freed, 0))

    def _alloc_block(self, seq: "SequenceKV") -> int:
        if not self._free:
            if self.eviction_policy == "lru":
                victim = min(
                    (s for s in self._sequences.values() if s is not seq and not s.freed),
                    key=lambda s: (s.last_access_step, s.seq_id),
                    default=None,
                )
                if victim is not None:
                    self.evictions += 1
                    self.trace.append(
                        KVAccess(self._step, victim.seq_id, "evict", victim.length, 0, 0)
                    )
                    self.free(victim)
            if not self._free:
                self.alloc_failures += 1
                raise MemoryError(
                    f"KV cache exhausted: {self.n_blocks} blocks of "
                    f"{self.block_size} tokens already allocated"
                )
        b = self._free.pop()
        seq.blocks.append(b)
        # zero the freshly owned slots so a recycled block cannot leak data
        self._store[b].fill(0.0)
        self.trace.append(KVAccess(self._step, seq.seq_id, "alloc", 0, self.bytes_per_block, 1))
        return b

    # -- access bookkeeping ------------------------------------------------ #
    def _charge_write(self, seq_id: int, tokens: int) -> None:
        nbytes = tokens * self.bytes_per_token
        self.bytes_written += nbytes
        self.trace.append(KVAccess(self._step, seq_id, "write", tokens, nbytes))

    def _charge_read(self, seq_id: int, tokens: int) -> None:
        nbytes = tokens * self.bytes_per_token
        self.bytes_read += nbytes
        self.trace.append(KVAccess(self._step, seq_id, "read", tokens, nbytes))

    # -- stats ------------------------------------------------------------- #
    def stats(self) -> KVStats:
        live_tokens = sum(s.length for s in self._sequences.values() if not s.freed)
        allocated_slots = self.blocks_used * self.block_size
        frag_slots = allocated_slots - live_tokens
        c = self.config
        return KVStats(
            sequences=len(self._sequences),
            blocks_total=self.n_blocks,
            blocks_used=self.blocks_used,
            block_size=self.block_size,
            tokens_live=live_tokens,
            bytes_reserved=self.bytes_reserved,
            bytes_live=live_tokens * self.bytes_per_token,
            bytes_written=self.bytes_written,
            bytes_read=self.bytes_read,
            internal_frag_bytes=frag_slots * self.bytes_per_token,
            block_table_bytes=self.blocks_used * 4 * 2,  # 2 int32 words per block entry
            evictions=self.evictions,
            alloc_failures=self.alloc_failures,
        )

    def reset_stats(self) -> None:
        self.bytes_written = 0
        self.bytes_read = 0
        self.evictions = 0
        self.alloc_failures = 0
        self.trace.clear()


class SequenceKV:
    """One sequence's view of the paged cache.

    The transformer calls `begin_step(n_new)` once per forward pass, then
    `append(layer, k, v)` for every block, then `end_step()`.
    """

    def __init__(self, pool: PagedKVCache, seq_id: int) -> None:
        self.pool = pool
        self.seq_id = seq_id
        self.blocks: list[int] = []
        self._length = 0
        self._pending = 0
        self.last_access_step = 0
        self.freed = False

    @property
    def length(self) -> int:
        """Committed length: tokens that are fully written and stable."""
        return self._length

    @property
    def live_length(self) -> int:
        """Length including tokens written by the step currently in flight.

        Attention inside a step must see its own freshly written K/V, so reads
        use this, while `length` (the committed count) is what positions and
        block accounting advance against.
        """
        return self._length + self._pending

    def __len__(self) -> int:
        return self._length

    def _check(self) -> None:
        if self.freed:
            raise RuntimeError(f"sequence {self.seq_id} has been freed/evicted")

    def begin_step(self, n_new: int) -> None:
        """Reserve blocks for ``n_new`` new tokens."""
        self._check()
        if n_new <= 0:
            raise ValueError("n_new must be positive")
        if self._pending:
            raise RuntimeError("begin_step called twice without end_step")
        need = self._length + n_new
        bs = self.pool.block_size
        blocks_needed = (need + bs - 1) // bs
        while len(self.blocks) < blocks_needed:
            self.pool._alloc_block(self)
        self._pending = n_new
        self.last_access_step = self.pool._step

    def append(self, layer: int, k: np.ndarray, v: np.ndarray) -> None:
        """Write this step's k/v for one layer.  Shapes ``(Hkv, n_new, hd)``."""
        self._check()
        if not self._pending:
            raise RuntimeError("append without begin_step")
        k = np.asarray(k, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        if k.shape != v.shape:
            raise ValueError(f"k/v shape mismatch {k.shape} vs {v.shape}")
        if k.shape[0] != self.pool.config.n_kv_heads or k.shape[2] != self.pool.config.head_dim:
            raise ValueError(f"k/v shape {k.shape} incompatible with cache geometry")
        n_new = self._pending
        if k.shape[1] != n_new:
            raise ValueError(f"k/v has {k.shape[1]} tokens, expected {n_new}")
        bs = self.pool.block_size
        start = self._length
        written = 0
        while written < n_new:
            pos = start + written
            blk_idx = pos // bs
            off = pos % bs
            take = min(bs - off, n_new - written)
            b = self.blocks[blk_idx]
            self.pool._store[b, layer, :, off : off + take, :] = k[:, written : written + take, :]
            # V shares the same block table slot; store it in the same block.
            # (One block holds K and V interleaved in time: K rows 0..bs-1 and
            #  V rows reuse the same slot index in a parallel plane.)
            self.pool._vstore[b, layer, :, off : off + take, :] = v[
                :, written : written + take, :
            ]
            written += take
        self.pool._charge_write(self.seq_id, n_new)

    def end_step(self) -> None:
        if not self._pending:
            raise RuntimeError("end_step without begin_step")
        self._length += self._pending
        self._pending = 0
        self.pool._step += 1

    # -- reads ------------------------------------------------------------- #
    def get(self, layer: int) -> tuple[np.ndarray, np.ndarray]:
        """Return cached ``(k, v)`` for one layer, shape ``(Hkv, T, hd)``.

        Includes tokens written by the step currently in flight, so a prefill
        block can attend to itself.  Reading is charged for the *committed*
        context plus the step's own tokens, which is the real traffic.
        """
        self._check()
        total = self._length + self._pending
        if not self.blocks or total == 0:
            c = self.pool.config
            empty = np.zeros((c.n_kv_heads, 0, c.head_dim), dtype=np.float64)
            return empty, empty
        bs = self.pool.block_size
        out_k = self.pool._store[
            np.asarray(self.blocks), layer, :, :, :
        ]  # (nblk, Hkv, bs, hd)
        out_v = self.pool._vstore[np.asarray(self.blocks), layer, :, :, :]
        k = out_k.transpose(1, 0, 2, 3).reshape(self.pool.config.n_kv_heads, -1, self.pool.config.head_dim)
        v = out_v.transpose(1, 0, 2, 3).reshape(self.pool.config.n_kv_heads, -1, self.pool.config.head_dim)
        k = k[:, :total, :].copy()
        v = v[:, : total, :].copy()
        self.pool._charge_read(self.seq_id, total)
        self.last_access_step = self.pool._step
        return k, v
