# A2 — Digital CIM experiments

Three runnable experiments. All output goes to `raw_data/`, all configs go to
`configs/`, and every number in `../../docs/digital_cim.md` and
`report_section.md` is pasted from these files.

```bash
cd /home/meth/norn
./py experiments/a2/run_digital_sweep.py      # ~46 s, 60 cells + 4 figures
./py experiments/a2/run_streaming_compare.py  # ~6 s, 25 cells + 3 figures
./py experiments/a2/run_quant_study.py        # ~8 s, 4 studies + 3 figures
```

Total wall-clock under a minute. (That is *host* time for the numpy work — it is
not, and is never reported as, hardware latency.)

## `run_digital_sweep.py`

Sweeps `{INT4, INT8} × {per-tensor, per-channel} × {32², 64², 128²} ×
K ∈ {256, 768, 1000, 1024, 4096}` on a 768-output synthetic transformer layer,
batch 8. K=1000 is included because it is not tile-divisible, so the padding cost
is measured rather than assumed.

Writes:
- `raw_data/digital_sweep.json` — every row plus metadata, config, environment and
  an `accumulator_widths` table
- `raw_data/digital_sweep.csv` — the same rows, flat
- `raw_data/accumulator_widths.csv`
- `raw_data/fig_sqnr_vs_k.png` — accuracy vs accumulation length
- `raw_data/fig_energy_per_mac.png` — energy per useful MAC vs tile geometry
- `raw_data/fig_accuracy_vs_latency.png` — the actual design trade, all 60 cells
- `raw_data/fig_accumulator_bits.png` — required width, closed form vs exact
- `configs/digital_sweep.json`

The script asserts that **no swept configuration overflows its accumulator**. If
that assertion ever fires, the design point is unsafe and the run has failed
rather than produced numbers.

## `run_streaming_compare.py`

Runs identical layers, tiles, MACs, requantiser and clock in two residency modes:
weights resident in SRAM, and weights streamed from DRAM. This isolates the
weight-movement term, which is Norn's entire motivation. Also builds the tiling
efficiency table for real transformer shapes **from dimensions alone**
(`map_shape`), so LLaMA-sized layers do not need to be allocated.

Headline: **38.1× (INT4) / 39.2× (INT8)** energy ratio for the 7-layer block.

Writes `raw_data/streaming_compare.{json,csv}`, `raw_data/tiling_efficiency.csv`,
`configs/streaming_compare.json`, and three figures including
`fig_sram_vs_dram.png` and `fig_energy_breakdown.png`.

## `run_quant_study.py`

Four studies, each measured end-to-end where possible:

1. **weight scale schemes** — max-abs per-tensor / per-channel, MSE search, and
   group sizes 256/128/64/32, on four weight distributions (Gaussian,
   Student-t(3), K-varying magnitude, 1 % outliers).
2. **end-to-end grouped** — layer SQNR with per-channel vs group-128/32 INT4
   weight scales, against the float64 oracle.
3. **activation scale mode** — per-token vs per-tensor, with outlier tokens at
   ×1/×5/×20/×50, reporting SQNR on the *other* tokens.
4. **integer vs float requantisation** — 40 configurations, reporting the fraction
   of codes that differ and by how many LSBs.

Writes `raw_data/quant_study.json`, four CSVs, `configs/quant_study.json`, and
three figures.

## Reproducibility

Every random draw goes through `norn.core.rng.RngStream`, seeded from the config
(seed 20261113). No module touches numpy's global RNG. Reruns reproduce every
digit. JSON payloads carry the Python/numpy/platform fingerprint and an explicit
`provenance` block stating that accuracy is against the float64 oracle, latency is
a cycle model, and energy is an estimated technology-table figure.
