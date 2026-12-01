# experiments/a1 — HANDOFF

For the next agent touching the architecture model or the roofline study.

## What works

- `norn/core/architecture.py` is the single source of truth for tile/chip/system
  geometry and the four model presets. It has no dependency outside stdlib, numpy,
  `norn.core.energy`, `norn.core.units`. **Import it; do not re-derive tile costs.**
- `tests/unit/test_architecture.py` — 28 tests, all passing, including the tile-size
  tradeoff with an analytically computed crossing point (526.3 rows).
- `experiments/a1/run_roofline.py` — deterministic, ~0.1 s, writes 96 rows and 2 figures.
  No RNG, so no seed needed; the JSON has an environment fingerprint instead.

## Decisions already made (do not silently change)

| decision | where | why it matters |
|---|---|---|
| Tile 512×512 for the reference system, 128×128 for `SMALL_SYSTEM` | ADR-007 | the energy optimum; the crossing point is computed in a test, so changing a wire constant will fail the test and tell you |
| ADC 6 bits | ADR-008 | weakly held — the sweep says 3→8 bits costs only 6.6%, so take 8 if accuracy wants it |
| FFN analog, attention digital | ADR-006 | **the energy model contradicts this**; it survives only on accuracy grounds, which are untested |
| Differential encoding, 2x devices | ADR-002, contract §2 | frozen; changing it halves area and breaks the symmetry argument |
| 16-chip 4×4 mesh, 400 tiles/chip | `DEFAULT_SYSTEM` | sized so a 1.3B model fits with 23% headroom; 7B needs 70 chips |
| `nvm-resident-digital` is the control comparison | `run_roofline.py` | **do not delete this row.** Without it a win over DRAM is misattributed to the crossbar |

## Uncertainties, in the order they could hurt you

1. **`adc_area_um2 = 1000` and `adc_power_w = 5e-3`.** These two produce 204.8 mm² and
   1.02 kW of ADC per chip. If converter sharing is viable, both fall by the sharing
   factor and the whole architecture story changes. Nobody has checked.
2. **`c_device_f = 1e-15`.** A MIM calculation suggests 14 fF is more physical. At
   14 fF, RC settling at 512 rows becomes ~81 ns instead of 5.77 ns, and the energy
   optimum tile moves back below 128 rows. **This is the most likely single way the
   tile decision is wrong.** See A2.
3. **`NVM_READ_J_PER_BIT = 2 × SRAM bit`.** Has no published basis. It is the constant
   that decides whether "NVM-resident digital" beats the hybrid. Swept 0.25x-4x; the
   batch-1 verdict is robust (crossbar gain never below 2.5x), the batch-8+ verdict for
   125M is also robust in the other direction.
4. **`DRAM_J_PER_BIT`.** 20 pJ/bit (Horowitz) vs 5 pJ/bit (HBM3) changes the headline
   from 996.7x to 250.8x at 7B/batch-1. Both rows exist; report both or neither.
5. **Batch scaling.** The model charges `batch` sequential MATVEC passes per tile
   (A12). If real designs time-interleave ADCs across a batch, the large-batch losses
   are overstated. This is the assumption most worth attacking with a better model.

## What NOT to change

- **Do not modify** `norn/core/{contracts,energy,units,fixedpoint,rng}.py`. They are
  coordinator-owned. `architecture.py` is A1-owned but is now imported by tests and
  experiments; if you change a default constant, re-run
  `./py -m pytest tests/unit/test_architecture.py -q` and expect
  `test_tile_size_tradeoff` to fail loudly if the physics moved.
- **Do not report host wall-clock as latency.** `run_roofline.py` prints
  "simulation time, NOT hardware latency" for a reason. The JSON stores it under
  `environment.host_wall_clock_s` and every latency row is separately marked
  `latency_is_lower_bound: true`.
- **Do not label any energy `measured`.** `EnergyLedger.add` raises `PermissionError`.
  That is correct behaviour, not a bug to work around.
- **Do not delete the losing rows.** `norn-hybrid` loses at 125M/batch ≥8 (0.56x). That
  is a real result and it belongs in the report.
- **Do not quote the 7B latency bound (14.4 µs/token) as a performance claim.** It is
  `1 / (sum of minimum times)` with perfect overlap.

## If you are extending this

Run order that keeps you honest:

1. `./py -m pytest tests/unit/test_architecture.py -q` — must be 28 passed.
2. `./py experiments/a1/run_roofline.py` — read the printed summary, not just the JSON.
3. Check the "CONTROL" block: if `crossbar gain` is < 1.0 at batch 1, something is
   wrong with the model, not with the world.
4. Check the "SENSITIVITY" block: ADC bits should move the total by <10%.

The cheapest high-value extension is **phase 2** in `docs/roadmap.md`: sweep
`r_wire_col_ohm`, `c_device_f` and `g_max` over their plausible ranges and re-derive
the optimal tile. It is pure arithmetic on the existing model, takes minutes, and it
either confirms or overturns the most consequential design decision in the project.

The `seq_len` sweep is already in (`roofline.json` → `seq_sweep`, 256 to 16384). The
headline from it: crossbar gain falls from 10.67x to 2.19x (1.3B) across that range,
because the KV read is linear in context. Do not quote a single seq=2048 number without
the context.

## What this study concludes, in one paragraph

Weight **residency** — not the crossbar — is where the large factor lives. The analog
path is 2.6% of the hybrid's energy at 1.3B/seq2048; the crossbar's own contribution is
0.0026 fJ/MAC of conduction against 160 fJ/MAC for a digital INT4 MAC, but that is a
rounding error on a total dominated by digital NVM readout and attention MACs. The
crossbar's advantage is a **batch-1** advantage and it inverts for small models at
batch ≥ 8. The architecture's fatal flaw is the **ADC bank**: 97.1% of die area and
1.02 kW per chip. Until a converter-sharing architecture is shown to work, no absolute
energy claim in this project is defensible. The cleanest next step is to try to break
that bank, and to accept a NO-GO if it cannot be broken.
