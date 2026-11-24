# FPGA Architecture — minimal Norn prototype

**Status: NOT BUILT ON HARDWARE.** No FPGA board exists on this machine.

Verified by inspection: no `vivado`, no `quartus`, no `yosys`/`verilator` on
PATH (all come from `nix-shell`), and no FPGA programmer on USB. Therefore
**nothing in this document is a measured FPGA result**. Everything is
synthesis output or a first-order model, labelled as such.

---

## 1. The minimal prototype

```
        host (USB-UART)                ARTIX-7 / any 7-series
   ┌────────────────────┐        ┌─────────────────────────────────┐
   │  PC: send vector   │───────>│  uart_rx -> vector RAM (BRAM)   │
   │  PC: read result   │<───────│                                 │
   └────────────────────┘        │  ┌───────────────────────────┐  │
                                 │  │  weight index BRAM        │  │
                                 │  │  M x K x B bits           │  │
                                 │  └──────────┬────────────────┘  │
                                 │             v                   │
                                 │  ┌───────────────────────────┐  │
                                 │  │   MSA TILE (verified)     │  │
                                 │  │  candidate bank 2^B x K   │  │
                                 │  │  select network M x K     │  │
                                 │  │  adder tree, K deep       │  │
                                 │  └──────────┬────────────────┘  │
                                 │             v                   │
                                 │  ┌───────────────────────────┐  │
                                 │  │  result RAM -> uart_tx    │  │
                                 │  └───────────────────────────┘  │
                                 │  controller: FSM loads vector,  │
                                 │  asserts valid, captures result │
                                 └─────────────────────────────────┘
```

Blocks to build, in order:

| # | block | state |
|---|---|---|
| 1 | `msa_tile.sv` | **done and verified** (bit-exact, formal, mutation, saturation) |
| 2 | index BRAM wrapper | not written |
| 3 | controller FSM (load / compute / capture) | not written |
| 4 | UART or PCIe host interface | not written |
| 5 | golden-vector playback harness | not written |
| 6 | multi-tile top + adder relay | not written |

**Only block 1 exists.** That is the honest state.

## 2. Resource synthesis — real numbers, honest boundary

`Yosys 0.62`, generic synthesis (`proc; opt -fast; memory; opt -fast; stat`).
This counts cells, not LUTs. Logs in `logs/14_fpga_resources.log`.

| shape | `$mul` | formula `2^B·K+M` | match | `$add` | latches | total cells |
|---|---|---|---|---|---|---|
| B=5 K=8 M=32 | **288** | 288 | **yes** | 512 | **0** | 59,718 |
| B=5 K=16 M=64 | **576** | 576 | **yes** | 2048 | **0** | 497,702 |

**The multiplier formula is confirmed twice more**, independent of the
shipped test at B=4/K=8/M=16. Zero latches in both.

### Why the large shape was not synthesised

B=5 K=32 M=128 exceeded the harness timeout. Root cause found and it is
*not* the datapath: the codebook load logic expands to **58,143 `$eq` cells**
for a 32-entry codebook, because each of the 32 level registers compares
`lvl_addr_i == gi` over 8 bits. Yosys spends 181 s in `opt_reduce` on the
smallest shape alone.

`[HYPOTHESIS]` On real FPGA tools this is harmless (it maps to a small
decoder), but it makes generic-synthesis resource estimates unreliable at
larger K. Recorded as a tool limitation, not a design defect.

## 3. Device fit — ESTIMATED

XC7A200T reference (from `NORN_NEXT/FPGA_ROADMAP.md`, fact): 740 DSP48E1,
215,360 LUT, 269,200 FF, 365 BRAM36.

| shape | DSP | % of 740 | index BRAM36 |
|---|---|---|---|
| B=5 K=8 M=32 | 288 | **39%** | 1 |
| B=5 K=16 M=64 | 576 | **78%** | 1 |

**This is the decisive resource finding:** a 64-channel × 16-lane tile already
consumes 78% of a mid-range Artix-7's DSP slices. You fit **one** such tile,
not a model. A transformer layer needs thousands of tiles.

`[ESTIMATED]` Arithmetic for the real target: an 8B model's FFN gate
projection at K=2560, M=6912 needs
`2^5·2560 + 6912 = 88,832` multipliers for a *single* projection if done in
one shot. Against 740 DSP per device that is **120 devices per projection**.
Tiling amortises this only if K is large per tile — which is exactly why the
`M/2^B` win needs `M >> 32` and why the datapath is bandwidth-bound, not
DSP-bound, in the real system.

## 4. What an FPGA prototype can and cannot prove

| property | provable on FPGA? | why |
|---|---|---|
| row selection / address decoding | **yes** | pure logic |
| bitline-readout *timing* | **no** | needs real bitline capacitance |
| ternary accumulation | **yes** | it is digital add/sub/skip |
| controller and pipelining | **yes** | pure logic |
| memory interface bandwidth | **yes** | BRAM/DDR models are faithful |
| energy per token | **no** | FPGA fabric energy is 10-100× ASIC |
| mask-ROM density | **no** | fundamentally different structure |
| index bandwidth `M·K·B/cycle` | **yes, and this is the key test** | it is the real architectural risk |

The one experiment worth buying a board for is the **index bandwidth** test: at
B=5, K=16, M=64 a tile needs `64·16·5 = 5120` bits per vector per cycle. At
100 MHz that is **64 GB/s into one tile**, and `TECHNICAL_SPEC.md` §4.1 warns
this is the constraint that could kill the architecture.

## 5. Minimum viable experiment (the only one recommended)

**One tile, B=5, K=8, M=32, index data in BRAM, UART host interface.**

- Cost: an Artix-7 board (~$389, XC7A200T) + USB-JTAG (~$25).
- What it proves: the tile runs at speed on real fabric, the golden vectors
  match, and BRAM can feed 1,280 bits/vector/cycle (32 GB/s at 200 MHz).
- What it does NOT prove: anything about DRAM bandwidth, energy, or a model.

Success criterion: **the same 62 golden vectors that Verilator passes must
pass on hardware, bit-exactly.** Nothing softer counts.

## 6. Honest statement of the blocker

There is no board. Building the wrapper RTL before having one is wasted work:
the interface choice (UART vs PCIe) depends on the board. The recommendation in
`ENGINEERING_DECISION.md` is to buy the board before writing RTL 2–6.
