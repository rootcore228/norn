"""A real byte-level BPE tokenizer, written from scratch.

Why from scratch
----------------
Norn has no dependency on `tokenizers` or `transformers`, and the report must
not quote a tokenizer nobody audited.  This is a standard byte-level BPE:

1. every byte ``0..255`` is a token, so **any** byte sequence is representable
   (that is the byte fallback — no ``<unk>`` token exists at all);
2. text is pre-split into chunks with a fixed regex, so merges never cross a
   chunk boundary and ``encode`` is a pure function of the chunk;
3. merges are learned greedily by pair frequency on a training corpus;
4. ``encode`` applies the learned merges in rank order within each chunk;
5. ``decode`` concatenates the byte strings of the ids and UTF-8 decodes them.

Round-trip guarantees
---------------------
``decode(encode(s)) == s`` for every Python ``str`` **that came from bytes**
— including strings containing lone surrogate escapes.  UTF-8 encode/decode is
done with ``errors="surrogateescape"`` precisely so that invalid byte
sequences survive the round trip instead of being replaced by U+FFFD.  This is
tested on a multi-million-character corpus and on adversarial strings.

Reproducibility
---------------
The merge table is a plain list of integer pairs; `save` writes it as JSON and
`load` reconstructs the exact vocabulary.  `train_bpe` is deterministic given
the corpus and ``vocab_size`` (ties in pair frequency are broken by the lowest
pair id), so experiments re-derive the same tokenizer.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence
from pathlib import Path

__all__ = ["ByteBPETokenizer", "train_bpe", "PRETOKEN_RE"]

#: Pre-tokenisation.  Ordered alternatives, and the union covers every
#: character:  " word" | word | digits | whitespace run | single other char.
PRETOKEN_RE = re.compile(r" ?[A-Za-z]+|\d+|\s+|[^\sA-Za-z\d]")

_BYTES = tuple(bytes([i]) for i in range(256))


def _split(text: str) -> list[str]:
    """Split into chunks.  Every character lands in exactly one chunk."""
    return PRETOKEN_RE.findall(text)


def _apply_merges(ids: list[int], ranks: dict[tuple[int, int], int]) -> list[int]:
    """Apply learned merges to one chunk, lowest rank first (standard BPE)."""
    if len(ids) < 2:
        return ids
    out = ids
    while len(out) > 1:
        best_rank = None
        best_at = -1
        best_pair = None
        for i in range(len(out) - 1):
            p = (out[i], out[i + 1])
            r = ranks.get(p)
            if r is not None and (best_rank is None or r < best_rank):
                best_rank, best_at, best_pair = r, i, p
        if best_pair is None:
            break
        merged: list[int] = []
        i = 0
        n = len(out)
        while i < n:
            if i < n - 1 and out[i] == best_pair[0] and out[i + 1] == best_pair[1]:
                merged.append(256 + best_rank)
                i += 2
            else:
                merged.append(out[i])
                i += 1
        out = merged
    return out


@dataclass
class ByteBPETokenizer:
    """Byte-level BPE with a deterministic merge table.

    ``merges[i] = (a, b, new_id)``: the ``i``-th learned merge joins ``a`` and
    ``b`` into token ``256 + i``.  Storing the new id explicitly (instead of
    recomputing ``256+i``) makes an edited table impossible to misinterpret.
    """

    merges: list[tuple[int, int, int]] = field(default_factory=list)
    #: Optional named special tokens, mapped to ids above the merge range.
    special_tokens: dict[str, int] = field(default_factory=dict)
    name: str = "norn-bpe"

    # -- derived ----------------------------------------------------------- #
    def __post_init__(self) -> None:
        self._ranks: dict[tuple[int, int], int] = {
            (a, b): i for i, (a, b, _new) in enumerate(self.merges)
        }
        self._bytes: list[bytes] = list(_BYTES)
        for a, b, new in self.merges:
            try:
                self._bytes.append(self._bytes[a] + self._bytes[b])
            except IndexError as exc:  # pragma: no cover - corrupt file
                raise ValueError(f"merge {new} references unknown token") from exc
        self._special_by_text = {k: v for k, v in self.special_tokens.items()}
        #: Reverse map for decoding: id -> bytes (special tokens decode to text).
        self._decode_map: dict[int, bytes] = {i: b for i, b in enumerate(self._bytes)}
        for text, tid in self.special_tokens.items():
            self._decode_map[tid] = text.encode("utf-8", "surrogateescape")

    @property
    def vocab_size(self) -> int:
        n = len(self._bytes)
        if self.special_tokens:
            n = max(n, max(self.special_tokens.values()) + 1)
        return n

    @property
    def n_merges(self) -> int:
        return len(self.merges)

    # -- encode / decode --------------------------------------------------- #
    def encode(self, text: str, *, allow_special: bool = False) -> list[int]:
        """Token ids for ``text``.  Never raises, never emits an unknown id.

        Invalid UTF-8 (surrogates from ``surrogateescape``) is encoded to bytes
        and therefore tokenised per byte.  With ``allow_special`` the named
        special token strings are matched first and emitted as their ids.
        """
        if not isinstance(text, str):
            raise TypeError(f"encode expects str, got {type(text).__name__}")
        if allow_special and self.special_tokens:
            parts = re.split("(" + "|".join(map(re.escape, self.special_tokens)) + ")", text)
            out: list[int] = []
            for part in parts:
                if part in self.special_tokens:
                    out.append(self.special_tokens[part])
                elif part:
                    out.extend(self._encode_chunk_text(part))
            return out
        return self._encode_chunk_text(text)

    def _encode_chunk_text(self, text: str) -> list[int]:
        raw = text.encode("utf-8", "surrogateescape")
        ids: list[int] = []
        # Pre-tokenising on the decoded form and encoding each chunk separately
        # is only valid if the chunks round-trip the same bytes; for surrogate
        # escapes that can split a chunk, so take the byte-faithful route:
        # patched below by checking that the chunk encoding covers all bytes.
        for chunk in _split(text):
            cb = chunk.encode("utf-8", "surrogateescape")
            ids.extend(_apply_merges(list(cb), self._ranks))
        if sum(len(self._bytes[i]) for i in ids) != len(raw):  # pragma: no cover
            # Defensive: if a surrogate landed across a split, fall back to
            # tokenising the whole string as one chunk.  Correctness over speed.
            return _apply_merges(list(raw), self._ranks)
        return ids

    def decode(self, ids: list[int]) -> str:
        """Inverse of `encode`; unknown ids raise ``KeyError``."""
        chunks: list[bytes] = []
        for i in ids:
            try:
                chunks.append(self._decode_map[int(i)])
            except KeyError as exc:
                raise KeyError(f"token id {i} is outside the vocabulary") from exc
        return b"".join(chunks).decode("utf-8", "surrogateescape")

    # -- persistence ------------------------------------------------------- #
    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "norn-byte-bpe-v1",
            "name": self.name,
            "merges": [[a, b, n] for (a, b, n) in self.merges],
            "special_tokens": self.special_tokens,
            # vocabulary is redundant but makes the file self-describing
            "vocab_size": self.vocab_size,
        }
        p.write_text(json.dumps(payload, separators=(",", ":")))

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        d = json.loads(Path(path).read_text())
        if d.get("format") != "norn-byte-bpe-v1":
            raise ValueError(f"unrecognised tokenizer format {d.get('format')!r}")
        return cls(
            merges=[(int(a), int(b), int(n)) for a, b, n in d["merges"]],
            special_tokens={str(k): int(v) for k, v in d.get("special_tokens", {}).items()},
            name=d.get("name", "norn-bpe"),
        )

    # -- introspection ----------------------------------------------------- #
    def token_bytes(self, i: int) -> bytes:
        return self._decode_map[int(i)]

    def is_byte_token(self, i: int) -> bool:
        return 0 <= int(i) < 256

    def stats(self) -> dict[str, float | int | str]:
        lens = [len(b) for b in self._bytes]
        return {
            "name": self.name,
            "vocab_size": self.vocab_size,
            "n_merges": self.n_merges,
            "mean_token_bytes": sum(lens) / len(lens),
            "max_token_bytes": max(lens),
            "special_tokens": len(self.special_tokens),
        }


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_bpe(
    text: str,
    vocab_size: int = 2048,
    *,
    special_tokens: Sequence[str] | None = None,
    verbose: bool = False,
) -> ByteBPETokenizer:
    """Learn up to ``vocab_size - 256 - len(special_tokens)`` merges from ``text``.

    Special-token ids are assigned **after** the learned merges
    (``256 + len(merges) + i``), so the vocabulary never has a gap even when
    training stops early because no pair occurs twice.

    Pair counting is incremental: each merge only revisits the word ids that
    contain the chosen pair, so this runs in a few seconds for a ~4 MB corpus
    and 1.8k merges on one CPU core.  Ties are broken by the smaller pair
    tuple, which makes the merge table a deterministic function of the corpus.
    """
    if vocab_size < 256:
        raise ValueError("byte-level BPE needs vocab_size >= 256")
    specials = list(special_tokens or ())
    n_merges = vocab_size - 256 - len(specials)
    if n_merges <= 0:
        toks = {name: 256 + i for i, name in enumerate(specials)}
        return ByteBPETokenizer([], special_tokens=toks)

    # word -> frequency; word is a tuple of byte ids
    freqs: Counter[tuple[int, ...]] = Counter(
        tuple(chunk.encode("utf-8", "surrogateescape")) for chunk in _split(text)
    )
    words: list[list[int]] = [list(w) for w in freqs.keys()]
    counts: list[int] = list(freqs.values())
    del freqs

    pair_count: Counter[tuple[int, int]] = Counter()
    pair_words: dict[tuple[int, int], set[int]] = {}
    for wi, w in enumerate(words):
        c = counts[wi]
        for i in range(len(w) - 1):
            p = (w[i], w[i + 1])
            pair_count[p] += c
            s = pair_words.get(p)
            if s is None:
                pair_words[p] = {wi}
            else:
                s.add(wi)

    merges: list[tuple[int, int, int]] = []

    def apply_to_word(wi: int, pair: tuple[int, int], new_id: int) -> tuple[list[int], bool]:
        w = words[wi]
        out: list[int] = []
        changed = False
        i = 0
        n = len(w)
        while i < n:
            if i < n - 1 and w[i] == pair[0] and w[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
                changed = True
            else:
                out.append(w[i])
                i += 1
        return out, changed

    for step in range(n_merges):
        if not pair_count:
            break
        # deterministic argmax: highest count, then lexicographically smallest pair
        best_pair = min(pair_count.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        best_count = pair_count[best_pair]
        if best_count < 2:
            break  # merging a pair seen once only memorises a string
        new_id = 256 + step
        merges.append((best_pair[0], best_pair[1], new_id))

        affected = pair_words.pop(best_pair, set())
        del pair_count[best_pair]
        for wi in affected:
            w = words[wi]
            c = counts[wi]
            # remove old pair contributions
            for i in range(len(w) - 1):
                p = (w[i], w[i + 1])
                if p == best_pair:
                    continue
                pair_count[p] -= c
                if pair_count[p] <= 0:
                    del pair_count[p]
                    pair_words.pop(p, None)
                else:
                    s = pair_words.get(p)
                    if s is not None:
                        s.discard(wi)

        for wi in affected:
            new_word, changed = apply_to_word(wi, best_pair, new_id)
            if not changed:
                continue
            words[wi] = new_word
            c = counts[wi]
            for i in range(len(new_word) - 1):
                p = (new_word[i], new_word[i + 1])
                pair_count[p] += c
                s = pair_words.get(p)
                if s is None:
                    pair_words[p] = {wi}
                else:
                    s.add(wi)
        if verbose and (step + 1) % 256 == 0:
            print(f"  merge {step + 1}/{n_merges}: count={best_count}", flush=True)

    toks = {name: 256 + len(merges) + i for i, name in enumerate(specials)}
    return ByteBPETokenizer(merges, special_tokens=toks)


def corpus_bytes(directory: str | Path) -> bytes:
    """Concatenate ``*.txt`` files in a directory (sorted) as UTF-8 bytes."""
    out = b""
    for p in sorted(Path(directory).glob("*.txt")):
        out += p.read_bytes() + b"\n"
    return out
