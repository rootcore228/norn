# `firmware/` — on-card control software (not started)

**Nothing here is implemented.**

## What belongs here

| component | runs on | what it does |
|---|---|---|
| PCIe endpoint logic | FPGA fabric | `rtl/norn_pcie_ep.sv` (RTL, not firmware) |
| microblaze / soft-core control | FPGA fabric | descriptor fetch, tile sequencing |
| bring-up image | FPGA | stage 4 of `../FPGA_ROADMAP.md` |
| bitstream build scripts | host | Vivado tcl |

## Why this directory is empty

The FPGA prototype (`../FPGA_ROADMAP.md` stage 4) has not been built, so there is
no target yet. Writing MicroBlaze C for a board that has not been purchased would
be fiction.

## First commit that belongs here

A Vivado project that:
1. puts a PCIe Gen2 x4 endpoint on the AX7A200B,
2. exposes BAR0 with four read/write registers,
3. drives one LED from a register bit.

That is stage 4, and it is the first firmware commit.

## Design note carried forward

The host interface should be a **character driver with IOMMU-mapped DMA**, not a
user-space VFIO mapping, because that is what the Taalas job postings describe for
a comparable device (`../../NORN_RESEARCH/AGENT_1_TAALAS_COMPANY.md` §8.2) and
because a consumer card must work without the user configuring VFIO. That is
evidence of what works in practice, not evidence that Taalas shipped it.
