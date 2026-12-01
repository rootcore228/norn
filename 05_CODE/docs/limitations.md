# Norn — Limitations of the Model

> Ordered by whether a limitation could **reverse a conclusion**. The first four
> could. If you are reading only one section, read §1.

---

## 1. Conclusion-reversing limitations

### L1 — There is no leakage model

The energy study sums *dynamic* energy only. At a plausible 0.05 W/mm², the
reference 16-chip system (3373 mm²) leaks ≈169 W, which **exceeds every dynamic
energy in the entire study**.

The audit script makes this concrete: for the 7B/batch-1 hybrid at 69,431 tok/s,
a static power of 41.2 W would consume half the energy budget, and the DRAM-fed
baseline's breakeven is 160 W. Static power around these values is entirely
plausible for a large die.

**Consequence:** every energy advantage reported here is an *upper bound*. At low
utilisation — which is exactly the batch-1 regime where the crossbar wins — leakage
is proportionally worse, so the batch-1 advantage is the most exposed to this
error. Adding a leakage model could invert the batch-1 conclusion.

**To fix:** pick a leakage power density from a real process, add `P_static × t` to
every measured interval, and re-run. This is a day of work and should be done
before any decision is made on the numbers.

### L2 — NVM read energy per bit is assumed, not measured

The single number carrying the residency advantage is
`NVM_READ_J_PER_BIT = 2 × SRAM bit energy`. It is an assumption (A10 in
`research/assumptions.md`). No public datasheet covers a production-scale
analog-grade NVM array with a usable read-energy figure.

Sensitivity: at 10× SRAM rather than 2×, the residency advantage falls from
57–60× to roughly 6× — **below the 10× bar H4 set for itself**. The conclusion
"ROM-CIM removes the weight-movement cost" survives only inside the assumed band.

**To fix:** measure on a real array, or bound it from a published macro. This is
the highest-value single measurement in the project.

### L3 — The analog accuracy target is not met

The project's own bar (H1) was ≥40 dB SQNR. Measured: 19.7 dB best at K=16, 12.4 dB
at K=64 with the default format. Reaching 35.8 dB requires 8-bit weights, 8-bit
activations, 10-bit ADCs and 256 device levels *simultaneously*
(`experiments/a3/raw_data/accuracy_budget.json`).

So the analog energy advantage exists at a precision no transformer can use. Any
statement of the form "Norn is 17× more energy-efficient" is comparing a machine
at 12 dB against a machine at 35 dB, and the comparison is not at equal accuracy —
which spec §9 explicitly forbids.

**To fix:** either find a format that reaches usable accuracy (8-bit activations is
the most promising single change, worth +2.46 dB), or demonstrate end-to-end that
low-precision *weights* with digital activations preserves perplexity. The second
experiment is cheap and was not run.

### L4 — No full-transformer run through the analog backend

The transformer was exercised on the float64 oracle and on the system memory model.
It was **not** run end-to-end with analog FFN layers and its perplexity measured
against float64.

This is the largest gap in the project. Layer-level SQNR (12.4 dB) does *not*
translate directly into perplexity degradation — transformers are known to tolerate
surprising weight noise — but we do not know, because we did not measure it.

**To fix:** run the 4-layer tiny model with `AnalogBackend` on the FFN layers,
generate 200 tokens, compare perplexity to the float64 baseline. Straightforward
now that the backend works.

---

## 2. Material limitations

### L5 — Device parameters are literature-typical, not measured

`ReRAMDevice` and `PCMDevice` use σ_rel = 0.03, 16–256 programmable levels, a
drift exponent, and a documented nonlinearity form. These are representative
values from published device work, not measurements of a specific cell. A real
device could be 3× better or 3× worse on every axis.

The ablation in §6.2 of the final report does bound the *sensitivity*: at these
tile sizes, removing all device variation entirely changes SQNR by 0.04 dB. So
device variation is not the deciding term — which makes this limitation less
severe than it looks. But that conclusion is itself conditional on the assumed
magnitude.

### L6 — Converter energy has a factor-of-100 uncertainty

ADC energy uses the Walden FoM at 50 fJ/conv-step. Published converters span
roughly 1–100 fJ/conv-step. Since analog energy is **93–95% converter**, the
analog energy estimate inherits that spread directly.

This is why `reports/energy_crosscheck.py` recomputes the converter floor
independently and why the report states the floor as a range rather than a point.

### L7 — No thermal model

Neither Joule heating nor temperature-dependent device behaviour is modelled. At
169 W of estimated leakage in 3373 mm², cooling is a first-order design problem,
not a detail. A real system would throttle, and the energy/throughput numbers would
move.

### L8 — No process variation corners, no yield model

Nominal device parameters only. A 3373 mm² die has a yield problem that no energy
model can see, and a multi-chip system multiplies it.

### L9 — Interconnect contention is analytical

The NoC uses an analytical contention model, not a simulated network. For the
tensor-parallel all-reduce this is probably adequate (the result is dominated by
bytes and link bandwidth), but it will not capture congestion.

### L10 — The trained model is tiny and overfits

1.05M parameters on Shakespeare: train loss 4.20, val 4.56. The 0.36 gap is
overfitting and it is stated. Perplexity numbers from this model are **not**
comparable to any real LLM and should not be quoted as such. Its purpose is to
prove the runtime path works end to end, which it does.

### L11 — No measured energy anywhere, and no GPU baseline

There is no power meter and no GPU on this machine. Every energy figure is
`simulated` or `estimated`. `EnergyLedger` refuses to label anything `measured`.
Comparisons against GPUs use *published per-op energies*, never a measurement of a
real accelerator.

**Attempted and blocked, not skipped.** `07_WSL_4060_BENCH/` is a complete
measurement harness (trapezoid integration over `perf_counter` windows closed by
`torch.cuda.synchronize()`, five runs, t-interval, model SHA-256, driver and CUDA
versions in the artefact). On an RTX 4060 under WSL2 with driver 610.88 it runs
and then refuses: `power.draw` reads `[N/A]` through both `nvmlDeviceGetPowerUsage`
(`NotSupported`) and `nvidia-smi --query-gpu=... -lms 20`. `./run_bench.sh
probe` returns 1 on that machine. No energy artefact exists for it, and none
will be written until a power sensor answers — the harness will not substitute
TDP, a constant reading, or an estimate labelled `measured`.

What would unblock it: native Linux (NVML usually answers there), an external
wattmeter or smart plug with a log, or capturing `nvidia-smi` on the Windows side
and feeding the CSV in.

### L12 — Comparison is at equal precision, not equal accuracy

Spec §9 requires equal accuracy for a fair comparison. Norn cannot honour that yet
(see L3): the analog path is compared at 6-bit *format* against an 8-bit digital
path, and their achieved SQNR differs by ~23 dB. The comparison is therefore
**indicative, not decisive**.

---

## 3. Minor limitations

- `tests/premise` and `tests/physical` overlap on the "not a matmul" property;
  the premise suite is authoritative and the physical one is redundant in that
  specific test.
- Two HIGH/MEDIUM audit findings remain open
  (`reports/verification_report.md`).
- The tokenizer is trained on a small corpus, so its vocabulary is not comparable
  to a production tokenizer's.
- Grouped quantisation (`group_size`) is implemented and tested but not used in
  the main sweeps.
- Multi-chip partitioning was swept over three strategies at one model size; the
  crossover at 4 chips is measured for that model and should not be generalised
  without re-running.

---

## 4. What is *not* a limitation, and why it is worth saying

Three things that look like limitations but are not, because they are verified:

1. **The analog simulation is not an approximation of a matmul.** It solves the
   electrical network. This is proven three independent ways; see final report
   §6.4.
2. **The oracle is independent.** `simulator/mathematical/` imports no hardware
   model, enforced by an AST test. So every accuracy number is a comparison
   against something that could not share a bug with the thing it judges.
3. **Energy has provenance.** Every joule is labelled, every ledger note is
   machine-checkable, and `measured` is blocked at runtime. So a reader knows
   exactly how much to trust each figure — which is the most a simulation project
   can offer.
