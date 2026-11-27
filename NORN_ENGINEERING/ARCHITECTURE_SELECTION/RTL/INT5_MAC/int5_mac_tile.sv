// SPDX-License-Identifier: Apache-2.0
//
// int5_mac_tile.sv -- conventional INT5 MAC, the fair baseline for MSA.
//
// THE FAIRNESS POINT THAT MATTERS
// ===============================
// The previous comparison gave the MAC 8-bit weight VALUES and MSA 5-bit
// indices, then claimed MSA "halves the weight bytes". That was wrong: if the
// MAC also stores 5-bit weights, the storage is IDENTICAL (5 bits per weight
// either way). This module stores 5-bit signed weights, packed, so the
// comparison is apples to apples.
//
// Weight encoding: signed INT5, range [-16, +15]. Packed two-per-byte would
// save memory but require unpacking hardware; that cost is modelled in the
// report (see INT5_MAC_REPORT.md). Here the storage port is unpacked for RTL
// clarity and the *packed* memory cost is charged analytically.
//
// Arithmetic (identical contract to msa_tile.sv):
//   act : int8, signed
//   w   : int5, signed  -> sign-extended to ACT_W inside the multiplier
//   prod: int13 exact
//   acc : int32 exact sum over K
//   scale: Q4.12 round-half-away, saturate to ACC_W
//
// The ONLY difference from MSA is how the product is obtained:
//   MAC : M*K multipliers, one per weight
//   MSA : 2^B*K multipliers + M*K 2^B:1 muxes

`default_nettype none

module int5_mac_tile #(
    parameter int K       = 16,
    parameter int M       = 64,
    parameter int ACT_W   = 8,
    parameter int W_W     = 5,          // INT5 weight VALUE (not an index)
    parameter int ACC_W   = 32,
    parameter int SCALE_FMT = 1
) (
    input  wire                     clk_i,
    input  wire                     rst_ni,

    input  wire [K*ACT_W-1:0]       act_i,
    input  wire                     act_valid_i,

    // weight load: one 5-bit weight at a time
    input  wire                     w_we_i,
    input  wire [$clog2(M*K)-1:0]   w_addr_i,
    input  wire signed [W_W-1:0]    w_data_i,
    input  wire                     w_valid_i,

    input  wire signed [15:0]       scale_i,

    output wire [M*ACC_W-1:0]       result_o,
    output reg                      result_valid_o,
    output reg                      ovf_o
);

  localparam int PROD_W = ACT_W + W_W;      // 13 for 8x5

  if (K < 1) begin : g_bad_k
    $error("int5_mac_tile: K must be >= 1");
  end

  // ---- weights, sign-extended on read --------------------------------
  // Storage is W_W=5 bits. The multiplier needs the value in PROD_W; the
  // sign extension is a wire, not a gate, so it costs nothing.
  wire signed [W_W-1:0] wt [0:M-1][0:K-1];
  generate
    for (genvar mi = 0; mi < M; mi++) begin : g_row
      for (genvar ki = 0; ki < K; ki++) begin : g_col
        reg signed [W_W-1:0] q;
        always @(posedge clk_i or negedge rst_ni) begin
          if (!rst_ni) q <= {W_W{1'b0}};
          else if (w_we_i && (w_addr_i == (mi*K + ki))) q <= w_data_i;
        end
        assign wt[mi][ki] = q;
      end
    end
  endgenerate

  // ---- activations ---------------------------------------------------
  wire signed [ACT_W-1:0] as [0:K-1];
  generate
    for (genvar ki = 0; ki < K; ki++)
      assign as[ki] = $signed(act_i[ki*ACT_W +: ACT_W]);
  endgenerate

  // ---- ONE multiplier per weight -------------------------------------
  wire signed [PROD_W-1:0] prod [0:M-1][0:K-1];
  generate
    for (genvar mi = 0; mi < M; mi++) begin : g_pm
      for (genvar ki = 0; ki < K; ki++) begin : g_pk
        assign prod[mi][ki] = as[ki] * wt[mi][ki];
      end
    end
  endgenerate

  // ---- accumulate + scale (identical to msa_tile.sv) -----------------
  wire signed [ACC_W-1:0] scaled [0:M-1];
  wire [M-1:0] ovf_ch;

  generate
    for (genvar mi = 0; mi < M; mi++) begin : g_acc
      localparam int LEAVES = (K <= 1) ? 1 : (1 << $clog2(K));
      wire signed [ACC_W-1:0] tree [0:2*LEAVES-1];
      for (genvar ki = 0; ki < LEAVES; ki++) begin : g_leaf
        if (ki < K) begin : g_real
          assign tree[LEAVES+ki] = {{(ACC_W-PROD_W){prod[mi][ki][PROD_W-1]}},
                                    prod[mi][ki]};
        end else begin : g_pad
          assign tree[LEAVES+ki] = {ACC_W{1'b0}};
        end
      end
      for (genvar ni = LEAVES-1; ni >= 1; ni--) begin : g_node
        assign tree[ni] = tree[2*ni] + tree[2*ni+1];
      end
      wire signed [ACC_W-1:0] acc = tree[1];

      if (SCALE_FMT == 0) begin : g_no
        assign scaled[mi] = acc;
        assign ovf_ch[mi] = 1'b0;
      end else begin : g_q12
        wire signed [ACC_W+15:0] wide = acc * scale_i;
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

  wire ovf_any = |ovf_ch;
  reg [M*ACC_W-1:0] result_q;

  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      result_q <= {M*ACC_W{1'b0}};
      result_valid_o <= 1'b0;
      ovf_o <= 1'b0;
    end else begin
      result_valid_o <= act_valid_i & w_valid_i;
      if (act_valid_i & w_valid_i) begin
        for (int mi = 0; mi < M; mi++)
          result_q[mi*ACC_W +: ACC_W] <= scaled[mi];
        if (ovf_any) ovf_o <= 1'b1;
      end
    end
  end

  assign result_o = result_q;

endmodule : int5_mac_tile

`default_nettype wire
