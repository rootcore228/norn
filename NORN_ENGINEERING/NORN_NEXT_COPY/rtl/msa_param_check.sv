// SPDX-License-Identifier: Apache-2.0
//
// msa_param_check.sv -- elaboration-time parameter validation, separated from
// the datapath.
//
// Why this file exists
// ====================
// BUG C3 (found 2026-11-26): msa_tile.sv and msa_tile_grouped.sv used
// `msa_pkg::MAX_SAFE_K`, which is computed from the PACKAGE's ACC_W=32. A tile
// instantiated with a narrower accumulator (e.g. -GACC_W=20, real limit K=31)
// therefore accepted K=40000 and would overflow silently.
//
// The localparam is now computed from the instance's own parameters, but the
// $error inside the tile cannot be observed by Verilator: it unrolls the
// generate loops (which depend on K) BEFORE evaluating the generate-if, so a
// large illegal K fails with "unrolling took too long" instead of reporting
// the real problem.
//
// This module holds only the check, with no generate loops that depend on K,
// so a tool reaches the $error. Instantiate it next to the tile:
//
//   msa_param_check #(.B(B), .K(K), .M(M), .ACC_W(ACC_W),
//                     .ACT_W(ACT_W), .LVL_W(LVL_W)) u_check ();
//
// and a tool that elaborates will reject an illegal shape with a clear message.

`default_nettype none

module msa_param_check #(
    parameter int B     = 5,
    parameter int K     = 32,
    parameter int M     = 64,
    parameter int ACT_W = 8,
    parameter int LVL_W = 8,
    parameter int ACC_W = 32
) ();

  localparam int NL = 1 << B;
  // exact bound from THIS instance's widths
  localparam int MAX_SAFE_K = ((1 << (ACC_W - 1)) - 1) >> ((ACT_W + LVL_W) - 2);

  // A generate-if with no loop makes the $error reachable by any front end.
  if (K > MAX_SAFE_K) begin : g_k_too_large
    $error("msa_param_check: K=%0d exceeds accumulator bound %0d for ACC_W=%0d ACT_W=%0d LVL_W=%0d -- overflow would be silent",
           K, MAX_SAFE_K, ACC_W, ACT_W, LVL_W);
  end

  if (K < 1) begin : g_k_zero
    $error("msa_param_check: K must be >= 1, got %0d", K);
  end

  if (M < NL) begin : g_m_too_small
    $error("msa_param_check: M=%0d < 2**B=%0d -- MSA cannot pay at this shape",
           M, NL);
  end

  if ((ACT_W < 2) || (LVL_W < 2) || (ACC_W < 2)) begin : g_widths
    $error("msa_param_check: widths must be >= 2 (ACT_W=%0d LVL_W=%0d ACC_W=%0d)",
           ACT_W, LVL_W, ACC_W);
  end

endmodule : msa_param_check

`default_nettype wire
