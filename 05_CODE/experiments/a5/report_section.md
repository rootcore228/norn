## Independent verification (A5)

The verification programme was built from `docs/COMPONENT_CONTRACT.md` and the
float64 oracle, deliberately *not* from the implementation under test, so a shared
bug between an implementation and its judge cannot hide. It produced one strong
positive result, one severe defect (since fixed), and a research answer that is
negative for the project's premise at the modelled operating point.

### The solver is real

An independent hand-built nodal model — a dense reduced admittance matrix stamped
branch by branch from Kirchhoff's laws, with union-find coalescing of
zero-resistance wires — agrees with `simulator/analog/solver.py` to **2.9 × 10⁻¹⁶
relative** across 2×2 and 3×3 tiles, wire resistances from 0 to 500 Ω, and TIA
input conductances from 1e-4 to 1e6 S. The solver satisfies KCL to machine
precision, Tellegen power balance to 1e-10, superposition exactly, and the ideal
matvec limit. `tests/regression/test_independent_physics.py`.

### The analog path is not a matmul

The check that decides whether the project's premise holds. Monkeypatching
`numpy.ndarray.__matmul__` is impossible (a C type, immutable), and `numpy.asarray`
strips ndarray subclasses, so the proof is **causal** instead: replacing the
`solve_nodal` binding the backend calls with a stub that returns zero currents
collapses its output to the ADC quantisation floor (~1 LSB), not to the correct
answer. A backend that computed `W @ x` itself would ignore the stub. Nine
independent checks in `tests/integration/test_audit_analog_premise.py`, all
passing.

### Accuracy against the oracle

16×16 tiles, 4-bit weights, 8-bit activations, multi-seed with 95 % confidence
intervals:

| family | digital | analog (8×8) |
|---|---|---|
| uniform | 31.4 dB | 16.0 dB |
| gaussian | 37.1 dB | 12.8 dB |
| heavy_tail | 33.7 dB | 11.7 dB |
| sparse | 35.7 dB | **−1.4 dB** |
| adversarial | 42.6 dB | 18.5 dB |
| structured | 36.1 dB | 11.7 dB |

The digital backend sits a few dB above the quantisation-only floor (4-bit
weights + 8-bit activations ≈ 40 dB), which is what a correct integer datapath
should do. The analog backend is 15–25 dB worse across the board.

**Q1 fails at this operating point.** The project's own threshold is 50 dB; the
best measured configuration is 16.4 dB, 35 dB short. The degradation with tile
size is mild (14.9 → 11.2 dB from 4×4 to 32×32), so IR drop is not the limiting
error — the ADC and 4-bit weights are.

### Energy: the ADC is the whole story

Measured from the analog backend's own ledger, after auditing every event against
its documented formula:

| tile | pJ/MAC | ADC | TIA | DAC | crossbar |
|---|---|---|---|---|---|
| 8×8 | 0.420 | **95.2 %** | 2.4 % | 2.4 % | 0.01 % |
| 32×32 | 0.108 | **93.0 %** | 4.7 % | 2.3 % | 0.05 % |

**The ADC is 93–95 % of analog energy; the crossbar is a rounding error.** For one
batch-1 decoder token over 45.7 M parameters the converter-only analog floor is
4.6 × 10⁻⁸ J against 3.6 × 10⁻⁵ J for SRAM-resident digital and 3.7 × 10⁻³ J for
DRAM-fed digital — but that analog figure excludes crossbar and TIA dissipation,
and the ratio rests on an ADC figure of merit known only to within 100×. At
1 pJ/conv-step the advantage over SRAM-resident digital falls from 773× to about
8×. Reaching the 50 dB accuracy bar needs ~8 ADC bits, which costs 4× the energy
and leaves about 1.8×. **Whether an operating point clears both the accuracy and
energy bars simultaneously is the open research question, and it has not been
measured.**

### Findings

19 raised, 5 resolved during the audit window, 8 open (1 HIGH, 6 MEDIUM, 1 LOW)
plus 5 verified-positive INFO entries. Full table with reproduction commands in
`reports/verification_report.md`. The two that matter:

* **V-018 (HIGH, open).** Near-degenerate weight matrices collapse the ADC full
  scale toward its floor; on sparse weights (2 nonzero of 64) dead columns read
  ±0.185 instead of zero. This alone costs ~37 dB of SQNR.
* **V-001 (was CRITICAL, fixed).** The per-column read calibration collapsed to its
  ridge floor (~1e-6) on near-degenerate columns and the backend divided by it,
  amplifying those columns by 1e6 and driving SQNR to −111 dB. Removed; the same
  layer now reads +13.5 dB.

### What could not be verified

`HybridBackend` has no default constructor, so the hybrid placement policy is
**unaudited** (V-008). The NAUU, controller and NoC modules were absent
(`NOT IMPLEMENTED`). The tokenizer, KV cache, ROM-CIM store and system simulator
exist but were not exercised (`UNAUDITED`). No `measured` energy exists anywhere:
there is no power meter, and both the ledger and the audit refuse the label. No
GPU baseline exists on this machine; digital comparisons use the published
45 nm Horowitz table. Cross-process reproducibility was not tested.

**Q3 — does the accuracy loss break the model — is entirely unmeasured.** Nothing
in this audit runs a real model end to end through the analog backend and measures
perplexity. That is the largest gap between what has been verified and what the
project actually needs to decide.
