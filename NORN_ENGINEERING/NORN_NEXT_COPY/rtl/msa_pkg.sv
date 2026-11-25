// SPDX-License-Identifier: Apache-2.0
//
// msa_pkg.sv -- widths, shape defaults and the overflow bound shared by the
// Norn MSA datapath modules (msa_tile.sv, msa_tile_grouped.sv).
//
// Why this datapath exists
// ========================
// At batch 1 the token rate is set by bytes of weight read per token, not by
// arithmetic.  A multiplier per weight is therefore the wrong shape: it makes
// you move the weight to the multiplier.  The Taalas patents (see
// ../../NORN_RESEARCH/AGENT_2_TAALAS_PATENTS.md, families F1/F2) invert the
// problem: pre-multiply the *input* by every representable weight value
// (2**B products, independent of how many output channels exist), then select
// the right product per weight with a mux.  The multiply count drops from
// M*K to 2**B*K per tile -- a factor M/2**B -- while the weight store shrinks
// from a value to a B-bit index.
//
// The name: Taalas never calls this "MSA".  No patent contains the string.
// "Multiply-Select-Add" is the community's descriptive label for families
// F1/F2 and is used here as such, never as a quoted Taalas term.

`ifndef MSA_PKG_SV
`define MSA_PKG_SV

package msa_pkg;

  // ---- arithmetic widths -------------------------------------------------
  // Activation and codebook level are signed 8-bit for the FPGA prototype.
  // An 8x8 signed product is 16-bit (max |prod| = 128*128 = 16384).
  localparam int ACT_W  = 8;
  localparam int LVL_W  = 8;
  // PROD_W is no longer needed here: each module derives its own widths.
  localparam int ACC_W  = 32;

  // ---- first-prototype shape --------------------------------------------
  // K = reduction length per tile, M = output channels.
  // The multiplier win is M / 2**B, so M must be much larger than 2**B for the
  // datapath to pay.  That inequality is the architecture: it is why this
  // technique only makes sense for transformer FFN/attention projections,
  // which have M in the thousands, and not for small matrices.
  localparam int DEF_B = 5;                   // 32 codebook levels
  localparam int DEF_K = 32;
  localparam int DEF_M = 64;

  // ---- accumulator bound -----------------------------------------------
  // The bound is NOT defined here. It depends on the instance's ACC_W, ACT_W
  // and LVL_W, so each module computes it locally:
  //
  //     localparam int MAX_SAFE_K =
  //         ((1 << (ACC_W - 1)) - 1) >> ((ACT_W + LVL_W) - 2);
  //
  // BUG C3 (2026-11-26): a shared msa_pkg::MAX_SAFE_K was computed from the
  // package's ACC_W=32, so a tile instantiated with ACC_W=20 accepted an
  // illegal K and would have overflowed silently. Deriving it per instance
  // fixed that. msa_param_check.sv holds the elaboration-time check, kept in
  // a loop-free module so a front end can actually reach the $error (inside
  // the tile, generate-loop unrolling happens first and hides it).
  //
  // For the default widths (8/8/32) the bound is 131071.

endpackage : msa_pkg

`endif
