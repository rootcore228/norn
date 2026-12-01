# Agent C — STATUS

| item | status | evidence |
|---|---|---|
| Backend routing proof (analog path actually invoked) | **COMPLETE** | `raw_data/backend_proof.json`, `tests/phase2/test_backend_routing.py` (13 tests) |
| Negative control (solver removed ⇒ analog dies, oracle survives) | **COMPLETE** | `backend_proof.json` → `runs.negative_control`; asserted in the tests |
| Hybrid routing proof (both domains fire) | **COMPLETE** | `backend_proof.json` → `runs.hybrid` |
| Perplexity, 4 backends, equal input | **COMPLETE (reduced token count)** | `raw_data/perplexity.json` |
| Perplexity at full 256-token context through analog | **NOT RUN — cost** | 72 s/token measured; see §what was not measured |
| Layer-wise SQNR/error for all 29 linear ops | **COMPLETE** | `raw_data/layerwise.json`, `layerwise_sqnr.png` |
| Autoregressive decode with KV cache, ref vs hybrid | **COMPLETE (10 tokens)** | `raw_data/decode.json` |
| Stability / NaN / saturation / reproducibility | **COMPLETE** | `raw_data/stability.json` |
| Full analog decode of a coherent 40-token passage | **BLOCKED by cost** | 72 s/token ⇒ 48 min for 40 tokens *after* a 12 min prepare; the prompt prefill adds more |
| Attention matmuls (`q·kᵀ`, `p·v`) on the crossbar | **NOT IMPLEMENTED** (contract excludes them) | `norn/core/contracts.py` `ComputeBackend` docstring |
| Analog RMSNorm / softmax / RoPE | **NOT IMPLEMENTED** (nobody proposes it) | same |

**Overall: COMPLETE** for the measurement that closes `docs/limitations.md` L4,
with an explicitly reduced eval set. The reductions are in
`raw_data/perplexity.json` → `scope_reduction` and in `EXPERIMENT_CONFIG.md`.
