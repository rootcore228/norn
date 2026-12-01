# Agent C — HANDOFF

## What works

1. **A real transformer runs end to end through the analog backend.**
   `TinyTransformer.attach_backend(AnalogBackend())` is the whole connection; no
   adapter, no shadow model. 1.05M parameters, 29 linear layers, real layer
   shapes, 16×16 tiles, one nodal solve per (tile, token).
2. **The invocation is proven, not asserted.** `solve_nodal` is patched in both
   of its bindings by `experiments/phase2/c/backend_probe.py`; the observed call
   count equals `batch × Σ ceil(K/r)·ceil(N/c)` exactly (4096 for one token,
   8192 for two). The negative control kills the analog and hybrid paths and
   leaves the reference and digital paths untouched.
3. **Perplexity is measured on identical token sequences for all four
   backends**, with a bootstrap CI, a warmup-corrected variant, and the scope
   reduction written into the JSON rather than hidden.
4. **Layer-wise error is captured from the model's own calls**, not replayed:
   `layer_capture.LayerRecorder` wraps the backend, so `(x, y)` are the arrays the
   transformer actually used.
5. **Decode with a real paged KV cache**, greedy, deterministic, with the first
   divergence index recorded.
6. `make_tables.py` renders every report table from the JSON, so no number in
   `reports/phase2/llm_validation.md` was typed by hand.

## What is slow, and the numbers you need before you plan a run

| backend | cost |
|---|---|
| reference (float64) | ~0.05 s/token |
| digital (INT8×INT8) | ~0.06 s/token |
| hybrid (`accuracy`: FFN analog) | **45–48 s/token** |
| analog (all 29 linears) | **72–80 s/token** |
| analog `prepare` (full model) | **~11–12 min** (24 576 solves: program-and-verify + characterisation) |

So: **one hour of solver time buys ~50 analog tokens.** Plan the eval set first.
`runtime.memoize_prepare` exists because the transformer re-prepares on every
backend switch; without it a four-backend sweep pays the analog prepare once per
switch.

## Traps that cost time (read these before debugging)

1. **`max_seq_len` is 256, not 512.** `TinyConfig` defaults to 256 and
   `forward` *raises* past it. The eval window is 256 for that reason.
2. **`AnalogBackend.stats()["extra"]["layer_sqnr_db"]` describes only the most
   recent `linear` call.** A forward pass is 29 calls, so it gets overwritten 28
   times. Use `layer_capture.SqnrTap`, which snapshots after each call.
3. **`backend.py` does `from .solver import solve_nodal`.** Patching
   `simulator.analog.solver.solve_nodal` alone does **not** intercept the
   backend's call site. Both bindings must be patched. Same for
   `simulator.analog.backend.solve_nodal`.
4. **`json.dumps` emits bare `NaN`/`Infinity` by default**, which is invalid
   JSON and breaks other agents' parsers. `common.write_json` sanitises to
   `null` and passes `allow_nan=False`.
5. **The analog backend re-runs `prepare` for every `attach_backend`**, even for
   identical weights. `runtime.memoize_prepare` fixes it experiment-side.
6. **Hybrid `prepare` must be called for every layer in the plan.** A
   `PlacementPlan` built from a different config raises `KeyError`; build the
   plan from `model.config.linear_shapes()`.
7. Do **not** shrink `tile_rows`/`tile_cols` to "speed up" the analog backend.
   Smaller tiles mean *more* solves (8×8 is 256 solves for a 128×128 layer vs 64
   at 16×16), so the default is close to the optimum. Larger tiles (64×64) do cut
   solves 16× but each solve takes 390 ms, so wall-clock barely moves — and
   64×64 also changes the SQNR (13.6 dB vs 11.1 dB for a 128×128 layer), which
   would make the result incomparable with the final report's 12.4 dB figure.

## Design decisions a reviewer should challenge

* **The eval window is 32 tokens for analog/hybrid.** That is 31 scored
  predictions and the bootstrap CI is wide. The reference/digital rows run 256
  tokens, and the same-token rows exist so the comparison is at equal input.
  A 256-token analog run would take ~5 h; if you have the budget, that is the
  single most valuable follow-up.
* **`enable_noise=False`.** The default `AnalogConfig` has device/TIA thermal
  noise off. That matches the 12.4 dB configuration in the final report, so the
  comparison is like-for-like. Turning noise on is a separate experiment.
* **The analog backend's ADC rail fraction is measured, not assumed.** It is in
  every JSON row; if it ever exceeds 1 % the accuracy story changes and the
  stability checks fail loudly.

## What was not done, and what it would take

| gap | why | what it would take |
|---|---|---|
| 256-token analog perplexity | ~5 h of solver time on a shared 4-core box | one overnight run |
| Analog decode of 40 coherent tokens | 72 s/token ⇒ ~50 min after a 12 min prepare, and the model is 1M params so the text is weak anyway | budget it, or parallelise tiles across processes (each tile is independent) |
| Attention matmuls on the crossbar (`q·kᵀ`, `p·v`) | `ComputeBackend` deliberately covers only `linear`; no contract exists for them | a contract change plus an attention-shaped backend |
| Analog RMSNorm / softmax / RoPE | nobody proposes it; they are precision-critical and cheap | not planned |
| A scientifically larger model | no trained checkpoint exists above 1.05M | training run of hours |
| Analog PPL at a *useful* SQNR (e.g. 8-bit activations) | that is a different configuration; the brief said do not tune | re-run with `AnalogConfig(act_bits=8)` — the same harness, ~1 h |

## If you need a fix outside `experiments/phase2/c/`

None were required. `simulator/analog/*`, `simulator/digital/*`,
`norn/runtime/*` and `norn/core/*` are untouched by this work (verify with
`git diff --stat` on those paths).

One **observation** worth passing upstream, not a bug: `AnalogBackend.prepare`
is contractually idempotent but not *cheaply* idempotent — it re-runs
program-and-verify and the characterisation sweep unconditionally. Memoising it
inside the class (keyed by a weight digest, as `runtime.memoize_prepare` does
experiment-side) would save ~12 min per sweep for anyone running multi-backend
experiments. It was left alone because it is A3's file and the ownership rule is
explicit.

## Where to look first

```bash
cd /home/meth/norn
cat experiments/phase2/c/raw_data/backend_proof.json    # is the analog path real?
cat experiments/phase2/c/raw_data/perplexity.json       # what did it cost?
cat experiments/phase2/c/raw_data/layerwise.json        # where does the error come from?
cat experiments/phase2/c/raw_data/decode.json           # does it still generate text?
cat experiments/phase2/c/raw_data/stability.json        # is it reproducible?
./py experiments/phase2/c/make_tables.py                # regenerate the report tables
./py -m pytest tests/phase2/test_backend_routing.py -q  # the routing claims
```
