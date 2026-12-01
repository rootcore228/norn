# `software/` — host side (not started)

**Nothing here is implemented.** This file states what belongs here so the
directory is not mistaken for work in progress.

## What belongs here

| component | what it does | specified in |
|---|---|---|
| `libnorn` | userspace API: load model, generate, stream tokens | `../TECHNICAL_SPEC.md` §4.3 |
| `norn-server` | local HTTP server, OpenAI-compatible `/v1/chat/completions` | `../ARCHITECTURE.md` §8 |
| `norn-quant` | model → 5-bit codebook + per-group scales | `../../03_REPORTS/10_QUANTIZATION.md` |
| `norn-compile` | model → tile schedule (instruction stream) | `../TECHNICAL_SPEC.md` §6.4 |
| `norn-cli` | install a model, report telemetry | — |

## The honest ordering

1. **`norn-quant` first.** It is pure Python, needs no hardware, and it is what
   `OPEN_QUESTIONS.md` Q2 and Q7 depend on. It is also the component that decides
   whether the 5-bit format holds at 3B.
2. `libnorn` + `norn-server` once the card emits tokens at all.
3. `norn-compile` last — it is the largest piece and it is useless until the
   hardware executes a hand-written schedule.

## What is deliberately not here

No framework, no plugin system, no abstraction over inference backends. The card
runs one model; the software loads that model and streams tokens. Anything more is
speculative.

## Reusable from the existing project

`../../05_CODE/norn/` contains tested, working components that should be **ported,
not rewritten**:

- `digital/quant.py` (490 lines) — 18 quantisation formats, SQNR, error report
- `digital/mac.py` (410 lines) — accumulator-width analysis, exact overflow
  detection, bit-serial modelling
- `digital/errors.py` (522 lines) — the sticky error-code contract, 47 tests
- `digital/requant.py` (490 lines) — requantisation with saturation policy
- `digital/protocol.py` (575 lines) — the `valid/ready` contract, 32 tests
- `digital/reset.py` (585 lines) — reset contract, 51 tests

Those six modules are the most valuable asset the old project produced and they
are language-level, not analog-level, so they survive the architecture change.
