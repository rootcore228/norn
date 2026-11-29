# INT6 Validation — reproduce everything

**Branch:** `int6-validation`. **Date:** 2026-11-29.

Question this phase answers: **does INT6 g64 work on a 1.5B model, and is the
INT6 MAC RTL correct?**

---

## What was found

| item | result |
|---|---|
| **INT5 on 1.5B passes** | 1.0224, CI [1.0005, 1.0448] (screening, 2 windows) |
| **INT6 on 1.5B passes** | 1.0273, CI [1.0183, 1.0364] (screening, 2 windows) |
| INT8 on 1.5B | 1.0222, CI [1.0192, 1.0252] |
| RTL vs golden model | **322,304 comparisons, 0 errors** |
| Formal properties | 4 proven, and the harness is proven able to fail |
| Saturation path | verified at `ACC_W=18` where it is reachable |
| Synthesis | 288 multipliers; **identical structure for 4/5/6/8-bit weights** |

The 1.5B screening result reverses the 0.5B conclusion: **INT5 passes at 1.5B
and INT6 passes too**, so the 6.25 b/w requirement was a 0.5B artefact.

## Tools

| tool | version | note |
|---|---|---|
| Verilator | 5.048 | via `nix-shell -p verilator` |
| Yosys | 0.62 | via `nix-shell -p yosys` |
| SymbiYosys | 0.61 | via `nix-shell -p sby yosys yices` |
| Python | 3.13.15 | use `/home/meth/NORN/05_CODE/py` |
| numpy / torch | 2.5.4 / 2.15.0 | inside that venv |
| transformers | as installed | bf16 loading |

No FPGA, no ASIC, no GPU. **Nothing here is above L3.**

---

## Reproduce

### 1. Golden model self-test (seconds)

```bash
cd RTL/python_golden
/home/meth/NORN/05_CODE/py int6_mac_golden.py
```
Expect `PASS (0 failures)` across 11 checks.

### 2. RTL vs golden, 10,072 vectors (~1 min)

```bash
cd NORN_ENGINEERING/INT6_VALIDATION
/home/meth/NORN/05_CODE/py RTL/TESTBENCH/gen_int6_vectors.py --random 10000
nix-shell -p verilator --run "verilator --cc --exe --build -O2 -j 4 -Wno-lint \
  --top-module int6_mac_tile RTL/int6_mac_tile.sv \
  RTL/TESTBENCH/tb_int6_mac.cpp --Mdir build/main -o tb"
./build/main/tb +vec=RTL/TESTBENCH/vectors/int6_vectors.txt
```
Expect `322304` comparisons and `RESULT: PASS`, exit 0.

### 3. Saturation at ACC_W=18

```bash
nix-shell -p verilator --run "verilator --cc --exe --build -O2 -j 4 -Wno-lint \
  --top-module int6_mac_tile -GACC_W=18 RTL/int6_mac_tile.sv \
  RTL/TESTBENCH/tb_int6_mac.cpp --Mdir build/sat -o tb"
./build/sat/tb +vec=RTL/TESTBENCH/vectors/int6_sat_vectors.txt
```
Expect `RESULT: PASS` with 2 of 4 vectors overflowing.

### 4. Formal (about 15 s)

```bash
cd FORMAL/work
nix-shell -p sby yosys yices --run "sby -f int6_mac.sby"
```
Expect `DONE (PASS, rc=0)`.

To confirm the harness is not vacuous, temporarily replace the product with a
bitwise OR and re-run; it must FAIL at P4.

### 5. Synthesis (~1 min per width)

```bash
bash SYNTHESIS/syn_compare.sh
cat RESULTS/synthesis_compare.tsv
```
Expect 288 `$mul` for every weight width.

### 6. Model evaluation

Screening (2 windows, ~10 min):
```bash
cd MODEL_EVALUATION
/home/meth/NORN/05_CODE/py int6_gate.py \
  --model /home/meth/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323 \
  --stage screen --formats INT8,INT6,INT5 --out ../RESULTS/e2_screen_1.5b.json
```

Full (20 windows, segment A, ~40 min):
```bash
/home/meth/NORN/05_CODE/py int6_gate.py --model <same> \
  --stage full1 --formats INT8,INT6,INT5 --out ../RESULTS/e2_full1_1.5b.json
```

Baseline validity check (`bf16` vs `fp32` on 0.5B, ~3 min):
```bash
/home/meth/NORN/05_CODE/py baseline_check.py
```

---

## Layout

```
AUDIT/                previous-results audit, INT6 format spec
MODEL_EVALUATION/     gate script, baseline check
RTL/                  int6_mac_tile.sv, python_golden/, TESTBENCH/
FORMAL/               4 properties + sby recipe
SYNTHESIS/            synthesis scripts
RESULTS/              all JSON/TSV/reports
LOGS/                 raw logs, including failures
DECISIONS/            adversarial review, final gate
```

## What this phase does NOT claim

- Anything about 3B or larger.
- Any FPGA or ASIC area, timing or energy.
- int8 KV cache (KV is fp32 in every run here).
- That the evaluation timing method is different in *accuracy* from the
  previous window-by-window method — it is mathematically identical but the
  equivalence was argued, not separately re-derived per window.
