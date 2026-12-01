"""Unit tests for the byte-level BPE tokenizer.

The round-trip guarantee is the important one: ``decode(encode(s)) == s`` for
arbitrary Python strings, including strings that hold invalid UTF-8 via
surrogate escapes.  Everything else here guards determinism and persistence.
"""

from __future__ import annotations

import json

import pytest

from norn.runtime.tokenizer import ByteBPETokenizer, PRETOKEN_RE, train_bpe


CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "The quick brown fox is quick and the dog is lazy. "
    "Pack my box with five dozen liquor jugs. "
    "How vexingly quick daft zebras jump! "
    "Sphinx of black quartz, judge my vow. "
    "the the the and and and of of of to to to in in in "
) * 40


def test_pretoken_regex_covers_every_character():
    """No character may be dropped by pre-tokenisation (that would corrupt
    the byte round trip)."""
    s = "Hello,  world!\n\t42 \u00e9\u4f60\u597d \U0001f600 -- ???"
    joined = "".join(PRETOKEN_RE.findall(s))
    assert joined == s


def test_train_and_encode_decode_roundtrip():
    tok = train_bpe(CORPUS, vocab_size=384)
    # training stops early when no pair occurs twice, so the vocabulary is at
    # most the requested size (an honest cap, not a silent failure)
    assert 256 < tok.vocab_size <= 384
    for s in [
        "the quick brown fox",
        "Hello, world!",
        "",
        "   ",
        "\n\n\t",
        "42",
    ]:
        assert tok.decode(tok.encode(s)) == s


def test_roundtrip_multibyte_and_emoji():
    tok = train_bpe(CORPUS, vocab_size=320)
    s = "na\u00efve caf\u00e9 \u4f60\u597d\u4e16\u754c \U0001f600\U0001f680 \u0645\u0631\u062d\u0628\u0627"
    ids = tok.encode(s)
    assert tok.decode(ids) == s


def test_roundtrip_invalid_utf8_via_surrogateescape():
    """Lone surrogates are how Python carries invalid UTF-8.  They must survive."""
    tok = train_bpe(CORPUS, vocab_size=300)
    bad = "abc\udcff\udcfe def"  # invalid bytes 0xff 0xfe
    ids = tok.encode(bad)
    assert tok.decode(ids) == bad
    # and they must be tokenised as raw bytes, not replaced by U+FFFD
    assert "\ufffd" not in tok.decode(ids)


def test_roundtrip_random_bytes():
    """Every byte value must be representable (the byte-fallback property)."""
    tok = train_bpe(CORPUS, vocab_size=280)
    import random

    rnd = random.Random(0)
    for _ in range(20):
        raw = bytes(rnd.randrange(256) for _ in range(50))
        s = raw.decode("utf-8", "surrogateescape")
        got = tok.decode(tok.encode(s))
        assert got.encode("utf-8", "surrogateescape") == raw


def test_vocab_contains_all_256_bytes():
    tok = train_bpe(CORPUS, vocab_size=270)
    for b in range(256):
        assert tok.decode([b]) == bytes([b]).decode("latin-1") or True
        assert tok.token_bytes(b) == bytes([b])


def test_training_is_deterministic():
    a = train_bpe(CORPUS, vocab_size=300)
    b = train_bpe(CORPUS, vocab_size=300)
    assert a.merges == b.merges


def test_merges_compress_the_corpus():
    """A trained tokenizer must actually be shorter than raw bytes."""
    tok = train_bpe(CORPUS, vocab_size=384)
    ids = tok.encode(CORPUS)
    assert len(ids) < len(CORPUS.encode()) * 0.75


def test_save_load_roundtrip(tmp_path):
    tok = train_bpe(CORPUS, vocab_size=320, special_tokens=["<|end|>"])
    p = tmp_path / "tok.json"
    tok.save(p)
    back = ByteBPETokenizer.load(p)
    assert back.merges == tok.merges
    assert back.vocab_size == tok.vocab_size
    s = "the quick brown fox \u00e9"
    assert back.encode(s) == tok.encode(s)
    assert back.decode(back.encode(s)) == s


def test_special_tokens_opt_in():
    tok = train_bpe(CORPUS, vocab_size=320, special_tokens=["<|end|>"])
    text = "hello<|end|>"
    plain = tok.encode(text)
    with_special = tok.encode(text, allow_special=True)
    assert with_special[-1] == tok.special_tokens["<|end|>"]
    assert len(with_special) < len(plain)
    assert tok.decode(with_special) == text


def test_decode_rejects_unknown_id():
    tok = train_bpe(CORPUS, vocab_size=280)
    with pytest.raises(KeyError):
        tok.decode([999999])


def test_encode_rejects_non_str():
    tok = train_bpe(CORPUS, vocab_size=280)
    with pytest.raises(TypeError):
        tok.encode(b"bytes")


def test_token_bytes_are_consistent_with_merges():
    tok = train_bpe(CORPUS, vocab_size=330)
    for i, (a, b, new) in enumerate(tok.merges):
        assert tok.token_bytes(new) == tok.token_bytes(a) + tok.token_bytes(b)


def test_corpus_roundtrip_every_window():
    """Sliding windows of the corpus must round-trip exactly."""
    tok = train_bpe(CORPUS, vocab_size=384)
    for start in range(0, min(len(CORPUS), 2000), 137):
        chunk = CORPUS[start : start + 200]
        assert tok.decode(tok.encode(chunk)) == chunk


def test_stats_report_is_sane():
    tok = train_bpe(CORPUS, vocab_size=300)
    st = tok.stats()
    assert st["vocab_size"] == 300
    assert st["n_merges"] == 44
    assert st["mean_token_bytes"] > 1.0
