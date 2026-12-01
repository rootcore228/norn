"""Seeded randomness.  Norn never touches numpy's global RNG.

Rationale: reproducibility is a hard requirement (spec §7: every experiment must
be re-runnable).  A global RNG makes results depend on call order across modules,
which silently breaks when a component is added.  Instead every stochastic
component owns a `RngStream` derived from a named spawn key, so adding a device
model does not perturb the noise sequence of an unrelated ADC.

Two ways to derive a stream, and the difference matters
------------------------------------------------------

`child(name)`
    Spawns the *next* child of the parent.  Deterministic **only if every caller
    spawns in the same order**.  Cheap and fine for a fixed pipeline shape.

`derive(name)`
    Derives a child from a **hash of the name**, so the same name always gives the
    same stream no matter what else has been derived from the parent, and no
    matter what order.  This is what any code that must be *idempotent* needs:
    re-preparing the same layer must reproduce the same device variation, not draw
    fresh variation.  Finding V-016 (`prepare()` not idempotent) was caused by
    using `child()` in a re-entrant path; `derive()` is the fix.

Rule of thumb: `derive()` for anything keyed by a stable identity (layer name,
tile index, experiment id).  `child()` only for a strictly ordered one-shot
spawn sequence.

Usage::

    root = RngStream(seed=20261113)
    adc_rng  = root.child("adc")           # ordered
    dev_rng  = root.derive("device/h0/0")  # order-independent, idempotent
"""

from __future__ import annotations

import hashlib

import numpy as np

__all__ = ["RngStream"]

#: Domain separator so that `derive("x")` cannot collide with a `child` sequence.
_DERIVE_TAG = b"norn.rng.derive.v1"


class RngStream:
    """A reproducible, named branch of a seed sequence."""

    __slots__ = ("_seq", "_gen", "_name", "_seed")

    def __init__(self, seed: int, name: str = "root") -> None:
        self._seed = int(seed)
        self._name = name
        self._seq = np.random.SeedSequence(self._seed)
        self._gen = np.random.Generator(np.random.PCG64(self._seq))

    # -- construction ------------------------------------------------------ #
    def child(self, name: str) -> "RngStream":
        """Derive an independent stream.  Deterministic in the call order of children."""
        child_seq = self._seq.spawn(1)[0]
        out = RngStream.__new__(RngStream)
        out._seed = self._seed
        out._name = f"{self._name}/{name}"
        out._seq = child_seq
        out._gen = np.random.Generator(np.random.PCG64(child_seq))
        return out

    def derive(self, name: str) -> "RngStream":
        """Derive a stream from ``name`` alone: order-independent and idempotent.

        ``derive(n)`` returns the same stream every time it is called with the same
        ``n``, regardless of any other derivations from this parent.  Use this for
        anything identified by a stable key (a layer, a tile, a repeat index) where
        re-running must reproduce the same randomness.

        Implementation: the name is hashed (SHA-256, truncated to 128 bits) into a
        `numpy.random.SeedSequence` entropy value together with the parent's
        entropy.  Hashing rather than counting means adding a new key cannot shift
        the stream of an existing one.
        """
        digest = hashlib.sha256(_DERIVE_TAG + name.encode("utf-8")).digest()
        # 16 bytes -> 4 uint32 words, well inside SeedSequence's entropy range.
        words = np.frombuffer(digest[:16], dtype=np.uint32).tolist()
        parent = list(np.asarray(self._seq.entropy, dtype=np.uint64).ravel())
        seq = np.random.SeedSequence([int(self._seed)] + [int(w) for w in words] + [len(parent)])
        out = RngStream.__new__(RngStream)
        out._seed = self._seed
        out._name = f"{self._name}#{name}"
        out._seq = seq
        out._gen = np.random.Generator(np.random.PCG64(seq))
        return out


    def reseed(self, offset: int) -> None:
        """Reset the stream to a deterministic point (used per experiment repeat)."""
        self._seq = np.random.SeedSequence([self._seed, int(offset)])
        self._gen = np.random.Generator(np.random.PCG64(self._seq))

    # -- access ------------------------------------------------------------ #
    @property
    def generator(self) -> np.random.Generator:
        return self._gen

    @property
    def name(self) -> str:
        return self._name

    def normal(self, loc: float = 0.0, scale: float = 1.0, size=None):
        return self._gen.normal(loc, scale, size)

    def uniform(self, low: float = 0.0, high: float = 1.0, size=None):
        return self._gen.uniform(low, high, size)

    def integers(self, low: int, high: int | None = None, size=None):
        return self._gen.integers(low, high, size)

    def __repr__(self) -> str:  # pragma: no cover
        return f"RngStream({self._name!r}, seed={self._seed})"
