# Norn Component Contract — v1 (FROZEN)

**Status: FROZEN.** Every agent codes against this document. Changing anything here
requires the coordinator to update `norn/core/contracts.py`, this file, and to tell
every agent.

Read `norn/core/contracts.py` — it is the executable version of this document.
This file is the prose version, plus the assignment map.

---

## 0. What Norn is, in one paragraph

Norn is a research simulator for a *hybrid analog/digital compute-in-memory*
accelerator for LLM inference. Weights live in a ReRAM crossbar and are read by
passing voltages along rows and integrating currents down columns (Kirchhoff's
current law) — that is the analog MATVEC. Everything precision-sensitive
(softmax, LayerNorm, RoPE, KV-cache addressing, sampling, residual adds, and all
of attention's control flow) is digital. A small adapter memory (NAUU) holds LoRA
deltas so the base crossbar never gets rewritten. The research question is
whether the energy saved by not moving weights from DRAM is larger than the energy
paid by DACs, ADCs, wire IR drop, and the accuracy tax.

---

## 1. Hard rules

1. **Never write `result = W @ x` and call it an analog simulation.** The analog
   path must go through an electrical network solve. `norn/analog/solver.py` owns
   that. A dense matmul is only allowed in `simulator/mathematical/` (the oracle)
   and in the digital backend's integer arithmetic.
2. **No global RNG.** `np.random.seed` / `np.random.rand` are forbidden. Use
   `norn.core.rng.RngStream`.
3. **SI units internally.** Convert only in reports (`norn.core.units`).
4. **Energy only via `EnergyLedger`.** Never return a bare "energy" float as a
   headline number. Provenance is mandatory: `measured` | `simulated` | `estimated`.
   There is **no power meter** in this environment, so `measured` energy is
   blocked at runtime. Do not fake it.
5. **float64 everywhere** except where an *integer code* is the modelled hardware
   value (`QuantTensor.codes` is int32, range-checked by `QuantSpec`).
6. **No fabricated results.** Every number in a report must come from a file in
   `experiments/raw_data/` or `benchmarks/results/` produced by a runnable script
   whose config is saved next to it.
7. **Tests are required for every module.** If you cannot test it, it is not done.
8. **Do not import across subsystem boundaries.** Allowed dependency direction:

```
core  <-  every subsystem
device_models <- analog
analog, digital <- hybrid
memory, adaptive_update, controller, interconnect <- runtime/system
```

`simulator/mathematical` must import nothing from `analog`/`digital` — it is the
independent oracle and must stay independent or the comparison is meaningless.

---

## 2. Orientation conventions (this is where bugs come from)

PyTorch orientation is used **everywhere**:

```
nn.Linear(in_features=K, out_features=N)
W : (N, K)        # W[n, k]
y = x @ W.T + b   # x : (B, K)  ->  y : (B, N)
```

A crossbar tile physically stores:

```
G : (K, N)        # G[k, n] = W[n, k]   (transposed)
row k  <- input voltage x[k]
col n  -> output current  sum_k x[k] * G[k, n]  =  y[n]
```

When you program a tile from a `W` of shape `(N, K)`, **transpose first**. There
is exactly one helper for this: `norn.digital.tiling.prepare_tiles(W, ...)`.
Do not hand-roll the transpose in three places.

Signed weights: `G = G_plus - G_minus`, both non-negative. Never store a negative
conductance.

---

## 3. Quantisation contract

- Symmetric affine only: `w ≈ scale * code`, `code ∈ [-2^(b-1)+1, 2^(b-1)-1]`.
  `qmin = -2^(b-1)` is reachable in two's complement but we clamp symmetric
  quantisers to `-(2^(b-1)-1)`; see `QuantSpec` (it exposes both, the quantiser
  uses `qmax` symmetric). **Rationale:** symmetric ranges keep the differential
  crossbar balanced; using the extra negative level biases zero-point current.
- Per-output-channel (`axis=0`) is the default for weights, per-tensor for
  activations.
- Accumulation is int32 and **exact**. Requantisation happens once, at the ADC or
  at the digital requant unit. Never round mid-accumulation.
- `QuantSpec(bits=4)` and `QuantSpec(bits=8)` are the two supported hardware
  formats. float16/bf16 paths exist only in the reference model.

---

## 4. Analog electrical model contract

Device: ReRAM / memristor in the low-field linear regime.

```
I = G * V                     (Ohm's law, G >= 0, S)
G = G_min + (G_max - G_min) * u,   u ∈ [0,1]  (programmed state)
```

Programmed conductance with variation:

```
G_dev = G_ideal * (1 + eps_rel) + eps_abs          eps_rel ~ N(0, sigma_rel)
```

`G_ideal` may also be warped by a static nonlinearity map before quantisation to
the device's programmable levels — that lives in `simulator/device_models/`.

Wire model: each wire segment has resistance `R_seg` (ohm). The crossbar is a
resistor mesh. We solve nodal analysis:

```
A v = b        A : admittance matrix (SPD, symmetric), v : node voltages, b : injections
```

`A` is the reduced nodal admittance matrix after grounding the sense nodes
(TIA virtual ground). The solver must:
- assemble `A` in sparse form (`scipy.sparse`),
- solve with a sparse direct solver (SuperLU via `spsolve`) for small tiles and
  an iterative CG with Jacobi preconditioning above a size threshold,
- **verify the residual** `||A v - b||_inf / ||b||_inf < 1e-10` and raise if not,
- report per-device `V` and `I` so energy can be computed from the *actual* field,
  not from an ideal formula.

ADC: uniform mid-tread quantiser over `[-V_fs, +V_fs]` with `bits` resolution,
optional INL/DNL, optional aperture jitter, optional thermal noise. Output is a
code; convert to current/weight units via the declared transimpedance.

Every nonideality is a **named, defaulted-off-or-on knob** in a dataclass, so that
an experiment can state exactly which physics was active. This is what makes the
ablation table in the final report meaningful.

---

## 5. Energy contract

`EnergyLedger` is the sole accumulator. Components call:

```python
ledger.add("dac", "sample_8b", dac_energy(8), "estimated", note="Walden FoM 5fJ/step")
ledger.add_crossbar(power_w * time_s, note="nodal solution, 8x8 tile")
```

Naming: `component` ∈ {`dac`, `adc`, `crossbar`, `tia`, `digital_mac`,
`digital_sram`, `dram`, `noc`, `serdes`, `controller`, `lora_memory`}.

Reported energy is always `total_j` and it is always **system-level**: DAC + ADC +
crossbar + periphery + digital + memory + interconnect for the *same* workload.

The comparison rules (spec §9) live in `benchmarks/energy/`: same model, same
inputs, same batch, same accuracy target. Never compare one Norn MAC against a
whole GPU; compare whole-system-to-whole-system and label estimates as estimates.

---

## 6. Directory ownership

| Path | Owner | Contents |
|---|---|---|
| `norn/core/` | **coordinator** | contracts, units, energy, rng, fixedpoint. Nobody else edits. |
| `simulator/mathematical/` | coordinator + A5 audit | float64 reference backend, oracle |
| `docs/`, `research/` | A1 leads, all contribute | architecture, decisions, literature |
| `simulator/digital/`, `norn/digital/` | **A2** | quantise, int MAC, tiled matvec, digital backend |
| `tests/unit/test_digital_*`, `tests/numerical/*` | A2 | |
| `simulator/analog/`, `simulator/device_models/`, `norn/analog/` | **A3** | nodal solver, device models, ADC/DAC, analog backend |
| `tests/physical/*` | A3 | |
| `norn/runtime/`, `norn/memory/`, `norn/adaptive_update/` | **A4** | transformer, tokenizer, KV cache, NAUU, ROM-CIM memory |
| `simulator/hybrid/`, `norn/controller/`, `norn/interconnect/`, `simulator/system/` | **A4** (+A1 review) | scheduler, hybrid backend, multi-chip |
| `tests/integration/*` | A4 + A5 | |
| `tests/stress/`, `tests/regression/*`, `benchmarks/*` | **A5** | independent verification, benchmarks |
| `experiments/` | all, one subdir per agent | configs + raw data + logs |
| `reports/` | coordinator | final assembly |

**File collisions are unacceptable.** If you need to change a file outside your
column, message the coordinator via a file in `experiments/<your>/HANDOFF.md`.

---

## 7. Statuses

Use exactly these words in status tables:
`COMPLETE`, `PARTIAL`, `EXPERIMENTAL`, `NOT IMPLEMENTED`, `BLOCKED`.

`COMPLETE` means: implementation + unit tests + at least one integration run,
results saved in `experiments/`. Anything less is `PARTIAL`.

---

## 8. Public API each agent must expose

### A2 — Digital

```python
# norn/digital/quant.py
quantize(x, spec: QuantSpec) -> QuantTensor
dequantize(qt: QuantTensor) -> NDArray
QuantCalibration.from_tensor(w, bits, axis) -> QuantSpec + scale

# norn/digital/mac.py
mac_array(x_codes: int32 array, w_codes: int32 array, acc_bits: int = 32) -> int32 array
# exact int32 accumulation, documented overflow behaviour

# norn/digital/tiling.py
TileConfig(rows, cols, acc_bits, weight_bits, act_bits)
prepare_tiles(W, cfg) -> list[Tile]
tile_matvec(tile, x) -> NDArray

# simulator/digital/backend.py
class DigitalBackend: implements ComputeBackend
```

### A3 — Analog

```python
# simulator/device_models/reram.py
ReRAMDevice(...)  # g_min, g_max, sigma_rel, sigma_abs, nonlinearity, drift
program(w_norm) -> G
# simulator/analog/crossbar.py
Crossbar(config: CrossbarConfig)          # geometry + devices + wires
program(G: (K,N) float)                    # absolute conductances
# simulator/analog/solver.py
solve_nodal(crossbar, v_rows) -> NodalSolution(v_nodes, i_cells, i_cols, residual)
# simulator/analog/adc.py, dac.py
# simulator/analog/backend.py
class AnalogBackend: implements ComputeBackend
```

### A4 — Runtime / memory / NAUU

```python
# norn/runtime/transformer.py
TinyTransformer(config)          # numpy float64 reference semantics
forward(tokens) -> logits
generate(prompt_tokens, n_new, backend) -> tokens
# norn/runtime/tokenizer.py   byte-level BPE-free tokenizer (own implementation)
# norn/runtime/kv_cache.py
# norn/memory/rom_cim.py       ROM-CIM weight store, read/write/program energy
# norn/adaptive_update/nauu.py NAUU with atomic swap + rollback
# simulator/hybrid/scheduler.py  op placement policy -> per-layer backend choice
# simulator/hybrid/backend.py    class HybridBackend: implements ComputeBackend
# norn/controller/controller.py  request-level controller + modelled latency
# norn/interconnect/noc.py       multi-chip link model
```

### A5 — Verification

- `tests/stress/`, differential tests against `simulator/mathematical`.
- `benchmarks/*/run_*.py` each writing `benchmarks/results/<name>.json` with
  config, seed, environment fingerprint, and results.
- `reports/verification_report.md` with severity-classified findings.

---

## 9. Environment facts (do not re-derive, do not assume otherwise)

```
OS        Linux 7.3 NixOS, x86_64
CPU       AMD Ryzen 7 PRO 3700U, 4 cores / 8 threads, Zen+
RAM       13 GiB total (shared machine — other processes may hold several GiB)
Disk      405 GiB free
GPU       none
Python    3.13.15 in /home/meth/norn/.venv  (numpy 2.5.4, scipy 1.18.1, pytest 9.2.0, matplotlib)
C compiler gcc 15.3.0 available; no rust
Network   available
```

Run everything as `/home/meth/norn/.venv/bin/python`. Do not create a second venv.
Do not `pip install` anything heavy (no torch). Everything must be numpy/scipy.

**Resource discipline:** this machine has 13 GiB RAM of which other processes may
use 10+. Keep single-process memory under ~1.5 GiB. Prefer float64 arrays under
~20M elements. Do not fork 8 heavy workers at once — other agents share the box.

---

## 10. Deliverable checklist per agent

Every agent must, before finishing:

1. Implementation in its owned directories.
2. Tests in its owned test dirs, all passing via
   `.venv/bin/python -m pytest <dir> -q`.
3. At least one experiment script that writes JSON to
   `experiments/<agent>/raw_data/` and a short markdown note in
   `experiments/<agent>/README.md`.
4. A markdown section for the final report in `experiments/<agent>/report_section.md`
   with real numbers pasted from the JSON, plus a `STATUS.md` table using the
   §7 statuses.
5. `experiments/<agent>/HANDOFF.md`: what works, what doesn't, what the next
   person must know.

Never write to another agent's directory. Never claim something works without a
test that shows it.
