# Project Vision

## 1. The problem, stated concretely

An LLM decoder step is almost entirely memory-bound. For a 7B-parameter model in
INT4, one token of generation requires reading about 3.5 GB of weights. On a
modern accelerator with 1 TB/s of HBM bandwidth that is ≥3.5 ms of pure weight
traffic, during which the arithmetic units are doing 2 × 7e9 = 14 GFLOP worth of
work — an arithmetic intensity of about 4 FLOP/byte, roughly two orders of
magnitude below the roofline knee of any GPU. The machine is idle waiting for
memory. That is the memory wall, and for batch-1 decode it is not a soft limit;
it is the binding constraint.

The energy version of the same statement is worse. In the standard 45 nm tables
(Horowitz, ISSCC 2014) a 32-bit DRAM read costs about 640 pJ while a 32-bit
integer add costs 0.1 pJ — a ratio of 6400:1. Even at INT4 with perfect packing,
fetching one weight from DRAM costs ~80 pJ against ~0.16 pJ for the MAC that
consumes it. **99.8% of the energy of batch-1 decode is data movement.**

## 2. What Norn proposes

Put the weights where the arithmetic is. A ReRAM crossbar stores a weight as a
conductance `G`. Apply an input voltage `V` to a row; by Ohm's law each device
sources `I = G·V`; by Kirchhoff's current law the column wire sums those
currents. The column current *is* the dot product. No weight ever moves.

If that works, the energy per MAC becomes the cost of driving the row (DAC), the
cost of the wire and device, and the cost of digitising the column (ADC). The
bet is that this is cheaper than moving the weight, and that the precision you
lose is affordable because transformers are robust to weight noise.

The bet may be wrong. It is wrong if:

- the ADC costs more than the memory traffic it replaces (this is the single most
  common reason analog CIM fails to beat digital);
- IR drop along the wires corrupts the sum before you digitise it;
- the model needs more precision than the device can hold;
- the non-recurring engineering and the area make it uneconomic even when the
  energy works.

Norn exists to put numbers on each of those.

## 3. What Norn is not

- Not an ASIC, an FPGA bitstream, or a tape-out.
- Not a claim that analog CIM works. The architecture may be refuted. A clean
  refutation with numbers is a successful outcome of this project.
- Not a wrapper around an existing CIM simulator. The electrical solver, the
  device models, the quantiser, the transformer, the tokenizer and the scheduler
  are written here.
- Not a benchmark of this laptop presented as a benchmark of a chip. Host
  wall-clock is reported as host wall-clock. Hardware latency comes from an
  explicit cycle model at an explicit clock frequency.

## 4. The four questions that decide the project

**Q1. Is the analog MATVEC physically accurate enough?**
Decided by: the IR-drop and variation sweeps in `experiments/a3/`, against the
float64 oracle, measured in SQNR at the ADC output. Threshold: an 8-bit-equivalent
SQNR (≈50 dB) at the tile size we actually need.

**Q2. Is it cheaper, system-wide?**
Decided by: `benchmarks/energy/` comparing whole-system joules for the same
model, same tokens, same accuracy target, against DRAM-fed digital and
SRAM-resident digital. Threshold: a factor we would actually pay NRE for — we
take 2× as the bar, because below that the risk premium of an unproven process
is not worth it.

**Q3. Does the accuracy loss break the model?**
Decided by: the runtime path in `norn/runtime/` running a real (small) trained
transformer with analog FFN layers, measuring perplexity change and generation
quality against the float64 baseline. Threshold: perplexity degradation under 5%
at the system energy optimum, not just at a precision where the win has
evaporated.

**Q4. Can the weights be updated without reprogramming the array?**
Decided by: `norn/adaptive_update/` — a LoRA adapter in a separate memory,
applied as a residual, with the base array untouched. Threshold: adapter bytes
small enough to fit the budget, and adapter application cheaper than
reprogramming, including the energy and endurance cost of reprogramming.

If Q1 fails, the analog path is dead and Norn becomes a digital accelerator study.
If Q2 fails, the whole premise is dead. If Q3 fails at the precision where Q2
succeeds, the operating point does not exist. If Q4 fails, Norn can only serve
frozen models, which is a much smaller market.

## 5. Method commitments

1. **The oracle is isolated.** `simulator/mathematical/` imports nothing from any
   hardware model. Enforced by an AST test, because a shared bug between the
   judge and the judged makes every differential result meaningless.
2. **Physics is solved, not approximated by the thing it is supposed to check.**
   The analog path runs nodal analysis. The test that proves it is not a matmul
   works by disabling matmul.
3. **Energy has provenance.** Every joule is `measured`, `simulated` or
   `estimated`. There is no power meter here, so `measured` energy is blocked at
   runtime by `EnergyLedger.add`. Host time is reported as time.
4. **Every number in a report traces to a JSON from a runnable script**, with an
   environment fingerprint and a seed. `benchmarks/harness.py --reproduce`
   re-runs a saved config and diffs the result.
5. **Failed experiments are results.** They go in the report with the same
   prominence as successes.
6. **Nothing is called COMPLETE without a passing test and a saved run.**

## 6. What success looks like

Success is a defensible answer to Q1–Q4, a simulator someone else can re-run, and
a GO / CONDITIONAL GO / NO-GO recommendation for FPGA that names exactly which
questions an FPGA could settle and which still require silicon. Success is
**not** a positive answer.
