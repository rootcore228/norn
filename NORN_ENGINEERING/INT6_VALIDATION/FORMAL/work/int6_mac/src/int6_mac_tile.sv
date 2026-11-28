// SPDX-License-Identifier: Apache-2.0
//
// int6_mac_tile.sv -- INT6 x INT8 MAC tile, the Norn compute primitive.
//
// Geometry: M output channels, K reduction lanes, ACT_W=8, W_W=6, ACC_W=32.
//
// Architecture choice: fully parallel, combinational accumulate, registered
// output. One output vector per clock. No pipeline registers inside the adder
// tree.
//
// Why no pipeline: K=8 is tiny. A balanced tree of 3 levels on 32-bit values
// is a few nanoseconds of logic on any FPGA, so pipelining would add latency
// and registers for no throughput gain (the tile already emits one vector per
// clock). The reference model in RTL/python_golden/int6_mac_golden.py assumes
// exactly one cycle of latency, and the testbench checks it.
//
// What this module deliberately does NOT do:
//   * apply the group scale (the caller does it; see INT6_FORMAT_SPEC.md §4)
//   * pack/unpack 6-bit weights from memory (the port is one weight per write)
//   * handle K > 8 (tiles are chained by the caller)
//
// Weight storage port: one 6-bit weight per write, address = m*K + k.
// An earlier MSA comparison showed that a parameterised load port is the only
// way to keep the tile synthesizable at small shapes without exploding.

`default_nettype none

module int6_mac_tile #(
    parameter int M       = 32,
    parameter int K       = 8,
    parameter int ACT_W   = 8,
    parameter int W_W     = 6,
    parameter int ACC_W   = 32,
    // SCALE_FMT: 0 = raw accumulator out, 1 = apply a Q4.12 scale per output
    parameter int SCALE_FMT = 1
) (
    input  wire                      clk_i,
    input  wire                      rst_ni,

    // ---- activations: K signed values --------------------------------
    input  wire [K*ACT_W-1:0]        act_i,
    input  wire                      act_valid_i,

    // ---- weights: one signed 6-bit value per write -------------------
    input  wire                      w_we_i,
    input  wire [$clog2(M*K)-1:0]    w_addr_i,
    input  wire signed [W_W-1:0]     w_data_i,

    // ---- per-tile output scale, Q4.12 (only if SCALE_FMT=1) ----------
    input  wire signed [15:0]        scale_i,

    // ---- outputs -----------------------------------------------------
    output wire [M*ACC_W-1:0]        result_o,
    output reg                       result_valid_o,
    output reg                       ovf_o        // sticky saturation flag
);

  // ------------------------------------------------------------------ //
  // Elaboration-time parameter checks.
  //
  // check_config() in the golden model raises on exactly these conditions, so
  // a configuration the RTL accepts is a configuration the model accepts.
  // ------------------------------------------------------------------ //
  localparam int PROD_W   = ACT_W + W_W;          // 14 for 8x6
  localparam int PROD_MAX = (1 << (ACT_W-1)) * (1 << (W_W-1));  // 128*32 = 4096
  localparam int ACC_MAX  = (1 << (ACC_W-1)) - 1;

  if (M < 1) begin : g_bad_m
    $error("int6_mac_tile: M must be >= 1, got %0d", M);
  end
  if (K < 1) begin : g_bad_k
    $error("int6_mac_tile: K must be >= 1, got %0d", K);
  end
  if (ACT_W < 2) begin : g_bad_aw
    $error("int6_mac_tile: ACT_W must be >= 2, got %0d", ACT_W);
  end
  if (W_W < 2) begin : g_bad_ww
    $error("int6_mac_tile: W_W must be >= 2, got %0d", W_W);
  end
  if (K * PROD_MAX > ACC_MAX) begin : g_bad_ovf
    $error("int6_mac_tile: K=%0d * %0d exceeds ACC_W=%0d capacity %0d -- accumulator would overflow silently",
           K, PROD_MAX, ACC_W, ACC_MAX);
  end

  // ------------------------------------------------------------------ //
  // Weight registers
  // ------------------------------------------------------------------ //
  wire signed [W_W-1:0] wt [0:M-1][0:K-1];

  generate
    for (genvar mi = 0; mi < M; mi++) begin : g_row
      for (genvar ki = 0; ki < K; ki++) begin : g_col
        reg signed [W_W-1:0] q;
        always @(posedge clk_i or negedge rst_ni) begin
          if (!rst_ni) q <= {W_W{1'b0}};
          else if (w_we_i && (w_addr_i == $clog2(M*K)'(mi*K + ki))) q <= w_data_i;
        end
        assign wt[mi][ki] = q;
      end
    end
  endgenerate

  // ------------------------------------------------------------------ //
  // Activations: sign-extend each lane
  // ------------------------------------------------------------------ //
  wire signed [ACT_W-1:0] as [0:K-1];
  generate
    for (genvar ki = 0; ki < K; ki++) begin : g_as
      assign as[ki] = $signed(act_i[ki*ACT_W +: ACT_W]);
    end
  endgenerate

  // ------------------------------------------------------------------ //
  // One multiplier per weight: prod = act * w, exact in PROD_W bits
  // ------------------------------------------------------------------ //
  wire signed [PROD_W-1:0] prod [0:M-1][0:K-1];
  generate
    for (genvar mi = 0; mi < M; mi++) begin : g_pm
      for (genvar ki = 0; ki < K; ki++) begin : g_pk
        assign prod[mi][ki] = as[ki] | wt[mi][ki];
      end
    end
  endgenerate

  // ------------------------------------------------------------------ //
  // Balanced adder tree per output channel
  // ------------------------------------------------------------------ //
  wire signed [ACC_W-1:0] acc [0:M-1];
  generate
    for (genvar mi = 0; mi < M; mi++) begin : g_acc
      // Explicit combinational loop rather than a wire-array tree. The
      // array form is legal but Verilator reports UNOPTFLAT (circular
      // combinational logic) because it cannot prove the tree is acyclic, and
      // silencing that warning would hide a real class of bug. A loop in
      // always_comb is unambiguous and synthesises to the same adder chain.
      reg signed [ACC_W-1:0] sum_v;
      always_comb begin
        sum_v = {ACC_W{1'b0}};
        for (int ki = 0; ki < K; ki++)
          sum_v = sum_v + {{(ACC_W-PROD_W){prod[mi][ki][PROD_W-1]}},
                           prod[mi][ki]};
      end
      assign acc[mi] = sum_v;
    end
  endgenerate

  // ------------------------------------------------------------------ //
  // Optional Q4.12 output scale, round-half-away-from-zero, saturating.
  // Matches msa_tile.sv exactly so the two outputs are comparable.
  // ------------------------------------------------------------------ //
  wire signed [ACC_W-1:0] scaled [0:M-1];
  wire [M-1:0] ovf_ch;

  generate
    for (genvar mi = 0; mi < M; mi++) begin : g_scale
      if (SCALE_FMT == 0) begin : g_none
        assign scaled[mi] = acc[mi];
        assign ovf_ch[mi] = 1'b0;
      end else begin : g_q12
        wire signed [ACC_W+15:0] wide = acc[mi] * scale_i;
        localparam signed [ACC_W+15:0] RND_POS = 2048;
        localparam signed [ACC_W+15:0] RND_NEG = 2047;
        wire signed [ACC_W+15:0] rnd = (wide >= 0) ? (wide + RND_POS)
                                                   : (wide + RND_NEG);
        wire signed [ACC_W+15:0] sh = rnd >>> 12;
        assign ovf_ch[mi] = (sh[ACC_W+15:ACC_W] != {16{sh[ACC_W-1]}});
        assign scaled[mi] = ovf_ch[mi]
            ? (sh[ACC_W+15] ? {1'b1, {(ACC_W-1){1'b0}}}
                            : {1'b0, {(ACC_W-1){1'b1}}})
            : sh[ACC_W-1:0];
      end
    end
  endgenerate

  // ------------------------------------------------------------------ //
  // Registered output. Latency = 1 cycle from (act_valid & weights loaded)
  // to result_valid_o. Throughput = 1 vector/clock, no backpressure.
  // ------------------------------------------------------------------ //
  wire ovf_any = |ovf_ch;
  reg [M*ACC_W-1:0] result_q;

  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      result_q       <= {M*ACC_W{1'b0}};
      result_valid_o <= 1'b0;
      ovf_o          <= 1'b0;
    end else begin
      result_valid_o <= act_valid_i;
      if (act_valid_i) begin
        for (int mi = 0; mi < M; mi++)
          result_q[mi*ACC_W +: ACC_W] <= scaled[mi];
        if (ovf_any) ovf_o <= 1'b1;   // sticky
      end
    end
  end

  assign result_o = result_q;

endmodule : int6_mac_tile

`default_nettype wire
