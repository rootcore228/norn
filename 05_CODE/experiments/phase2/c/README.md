# Phase 2 — Agent C: LLM runtime & full analog decode validation

Status: see `STATUS.md`.  Numbers: see `raw_data/*.json` and
`reports/phase2/llm_validation.md`.  Nothing in this directory is hand-written;
every figure is copied out of a JSON file that a script here produced.

## The question

The final report (§6) measures the analog backend's **layer-level** SQNR at
~12.4 dB for K=64 and flags the missing measurement in `docs/limitations.md`
L4: *the transformer had never been run end to end through the analog backend,
so nobody knew what 12.4 dB per layer does to perplexity.*  A transformer is
known to absorb surprising amounts of weight noise, and layer SQNR does not
translate linearly into task loss.  This directory answers that.

## Scripts

| file | what it does | output |
|---|---|---|
| `backend_probe.py` | monkeypatches `solve_nodal` with a counting wrapper; withholds the solver for the negative control. Nothing in `simulator/` is edited. | — |
| `run_backend_proof.py` | proves which backend ran: solve counts, tile geometry, ADC/DAC counts, negative control, hybrid split | `raw_data/backend_proof.json` |
| `rerender_proof.py` | rewrites the derived verdict fields of that JSON without re-solving | same |
| `common.py` | model + frozen eval corpus + the four backends + PPL arithmetic | — |
| `runtime.py` | prepares all four backends **once** and memoises `prepare` (~8 min for analog) | — |
| `layer_capture.py` | wraps a backend to record every `(x, y)` per layer, and taps `last_sqnr_db()` | — |
| `run_perplexity.py` | PPL on reference / digital / analog / hybrid, equal inputs | `raw_data/perplexity.json` |
| `run_layerwise.py` | SQNR, RMSE, cosine, saturation, drift for all 29 linear ops; PNG | `raw_data/layerwise.json`, `layerwise_sqnr.png` |
| `run_decode.py` | greedy KV-cached decode, reference vs hybrid, first divergence | `raw_data/decode.json` |
| `run_stability.py` | finiteness, overflow, saturation, seed sensitivity, bit-identical re-runs | `raw_data/stability.json` |
| `run_all.py` | orchestration: one prepare, four experiments | `run_all.log` |

## Reproduce

```bash
cd /home/meth/norn
./py experiments/phase2/c/run_backend_proof.py   # ~11 min (needs the solver proof)
./py experiments/phase2/c/run_all.py             # ~50 min (all four experiments)
./py -m pytest tests/phase2/test_backend_routing.py -q
```

`run_all.py --only perplexity,layerwise` runs a subset.

## Non-negotiable points

1. **A backend name is not evidence.**  `AnalogBackend.name == "analog"` is a
   string.  Only a nonzero, correctly-sized `solve_nodal` count is evidence, and
   the count is checked against `batch x sum(ceil(K/r) * ceil(N/c))`.
2. **The negative control is two-sided.**  Replacing the solver with a raising
   stub must kill the analog and hybrid paths *and must not kill the reference
   or digital paths*.  A trap that fires on everything measures nothing.
3. **The analog backend is not tuned.**  It runs `AnalogConfig()` — the same
   default (4-bit weights, 4-bit activations, 6-bit ADC, 32 device levels, 16x16
   tiles) that produced the 12.4 dB layer number in the final report.  A better
   number obtained by changing the config would be a different experiment.
4. **The eval set is reduced, the model is not.**  Every layer keeps its real
   shape (128x128, 384x128, 128x384, 2048x128); the backend tiles them.  Only
   the number of scored tokens is reduced, because one nodal solve per
   *(tile, token)* costs 72 s/token.  `perplexity.json` records the reduction
   and the measured per-token cost that forced it.
5. **RMSNorm, RoPE, softmax, the residual adds, SwiGLU, the KV cache and the
   sampling are float64 numpy.**  They are not analog and the report says so.
