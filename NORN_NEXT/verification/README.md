# `verification/` — model, testbenches, formal

The pipeline is: an **independent Python model** produces expected values; a
Verilator testbench applies them to the RTL and fails on any mismatch; a mutation
step proves the testbench can fail at all.

| path | state | purpose |
|---|---|---|
| `model/msa_ref.py` | working | independent reference for both tiles; 6 property groups |
| `tb/gen_vectors.py` | working | 62 adversarial vectors, `msa_tile` |
| `tb/gen_vectors_grouped.py` | working | 47 vectors, unequal per-group scales |
| `tb/tb_msa_tile.cpp` | working | bit-exact Verilator bench |
| `tb/tb_msa_tile_grouped.cpp` | working | same, grouped tile |
| `tb/vectors/` | generated | do not hand-edit; regenerate with `run_verif.sh` |
| `formal/msa_props.sv` | working | P1–P4 |
| `formal/msa_props.sby` | working | bounded depth 14 |

## Why the model is separate from the RTL

`msa_ref.py` was written from `../TECHNICAL_SPEC.md`, not transcribed from the
Verilog. Two independent implementations agreeing bit-for-bit on 6,976 channel
comparisons is evidence; one implementation checked against itself is not.

## The mutation gate is not optional

`../scripts/run_verif.sh mutation` injects three plausible bugs and requires the
suite to reject each. It exists because during development the **formal proof was
found to be vacuous** — it passed with the rounding constants set to zero, because
the harness had loaded an all-zero codebook and every product was zero. Only
mutation testing revealed it. See `../IMPLEMENTATION_STATUS.md` §4, bugs 5–6.

## Run it

```bash
cd ..                 # NORN_NEXT/
bash scripts/run_verif.sh sim
bash scripts/run_verif.sh formal
bash scripts/run_verif.sh mutation
```

A missing tool prints `SKIPPED` and exits non-zero. It never prints `PASS`.
