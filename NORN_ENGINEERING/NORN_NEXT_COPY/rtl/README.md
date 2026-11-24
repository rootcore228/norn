# `rtl/` — synthesizable SystemVerilog

Everything here is plain SystemVerilog with no vendor primitives, so it moves
between Verilator, Yosys, Vivado and an ASIC flow without edits.

| file | state | what it is |
|---|---|---|
| `msa_pkg.sv` | working | widths, shape defaults, the accumulator bound |
| `msa_tile.sv` | working | Multiply-Select-Add tile, one scale per matrix |
| `msa_tile_grouped.sv` | working | same, one scale per reduction group |

Verification: `../scripts/run_verif.sh`. Status detail:
`../IMPLEMENTATION_STATUS.md`.

## Not yet here, and needed

| module | specified in |
|---|---|
| `norn_vector_unit.sv` — RMSNorm, RoPE, SiLU, residual | `../TECHNICAL_SPEC.md` §6.1 |
| `norn_softmax.sv` | §6.1 (the numerically risky block; see §6.3) |
| `norn_attention.sv` — QKᵀ and AV over int8 KV | §6.2 |
| `norn_requant.sv` | §6.3 |
| `norn_kv_cache.sv` | §6.2 |
| `norn_scheduler.sv` | §6.4 |
| `norn_pcie_ep.sv` | §4.2 |
| `norn_top.sv` | `../ARCHITECTURE.md` §2 |

These are listed rather than stubbed. A 40-line placeholder that elaborates but
does nothing is worse than a missing file, because it makes a project look
further along than it is.
