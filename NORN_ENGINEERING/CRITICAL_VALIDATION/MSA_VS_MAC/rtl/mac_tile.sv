// SPDX-License-Identifier: Apache-2.0
//
// mac_tile.sv -- conventional multiply-accumulate baseline for the MSA
// comparison. Same ports, same widths, same accumulation, same scale stage.
//
// This exists ONLY to measure MSA against a fair alternative. It is not part of
// NORN_NEXT and must never be substituted for msa_tile.
//
// Fairness contract (identical to msa_tile.sv):
//   * same activation width ACT_W=8, weight width LVL_W=8 (the MAC stores an
//     8-bit weight value where MSA stores a 5-bit index -- the MAC is given the
//     EASIER job, because 8-bit weights carry more information than 5-bit)
//   * same K, M
//   * same ACC_W, same Q4.12 scale stage with round-half-away-from-zero
//   * same registered output and sticky overflow
// The only difference is HOW the product is produced:
//     MSA : 2^B candidate products + gather by index
//     MAC : one multiplier per weight
//
// Because the MAC is given 8-bit weights against MSA's 5-bit indices, any area
// or multiplier advantage MSA shows is a LOWER BOUND on its real advantage.

`default_nettype none

module mac_tile #(
    parameter int K       = 32,
    parameter int M       = 64,
    parameter int ACT_W   = 8,
    parameter int W_W     = 8,          // weight VALUE width (not index)
    parameter int ACC_W   = 32,
    parameter int SCALE_FMT = 1
) (
    input  wire                     clk_i,
    input  wire                     rst_ni,

    input  wire [K*ACT_W-1:0]       act_i,
    input  wire                     act_valid_i,

    // weights: M x K, W_W bits each, loaded like the MSA codebook
    input  wire                     w_we_i,
    input  wire [$clog2(M*K)-1:0]   w_addr_i,
    input  wire signed [W_W-1:0]    w_data_i,
    input  wire                     w_valid_i,

    input  wire signed [15:0]       scale_i,

    output wire [M*ACC_W-1:0]       result_o,
    output reg                      result_valid_o,
    output reg                      ovf_o
);

  localparam int PROD_W = ACT_W + W_W;

  // ---- weight storage -------------------------------------------------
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

  // ---- activation -----------------------------------------------------
  wire signed [ACT_W-1:0] as [0:K-1];
  generate
    for (genvar ki = 0; ki < K; ki++)
      assign as[ki] = $signed(act_i[ki*ACT_W +: ACT_W]);
  endgenerate

  // ---- one multiplier per weight, exact product -----------------------
  wire signed [PROD_W-1:0] prod [0:M-1][0:K-1];
  generate
    for (genvar mi = 0; mi < M; mi++) begin : g_pm
      for (genvar ki = 0; ki < K; ki++) begin : g_pk
        assign prod[mi][ki] = as[ki] * wt[mi][ki];
      end
    end
  endgenerate

  // ---- accumulate + scale (identical structure to msa_tile) -----------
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

endmodule : mac_tile

`default_nettype wire
