// SPDX-License-Identifier: Apache-2.0
//
// msa_tile_grouped.sv -- MSA tile with a scale per reduction group.
//
// The problem this solves
// ======================
// Taalas' published scheme uses ONE scale per weight matrix.  The
// `msa-simulator` docstring explains why: a per-channel scale "would break
// candidate sharing and force M x 2**B x N multiplications".  That is correct
// for a scale indexed by the OUTPUT channel: every channel would then need its
// own candidate bank and the M/2**B win disappears.
//
// A scale indexed by the REDUCTION group does not break sharing:
//
//     y[m] = sum_g  s[g] * ( sum_{k in g} x[k] * level[idx[m,k]] )
//
// The candidate product x[k]*level[i] is still shared by all M channels.  The
// only structural change is that the accumulator is split per group, and the
// scale is applied M x NG times at the group boundary instead of M times at the
// end.  Multiplier count:
//
//     classical            : M * K
//     MSA, one scale        : 2**B * K                    (independent of M)
//     MSA, per-K-group      : 2**B * K  +  M * NG          <- this design
//     MSA, per-output-chan  : 2**B * K * M                <- breaks sharing
//
// For M=64, K=32, NG=4 that is 1024 + 256 against 2048 classical, so the extra
// term costs 12.5% of the win and leaves 1.6x.  NG should stay small (2-8).
//
// Why this matters for Norn
// =========================
// Norn's phase-5 measurements established that level count drives accuracy.
// A 5-bit format with per-group scales is what reaches 25.5 dB SQNR in
// scripts/exp_codebook_sqnr.py, against 19.5 dB for the best 4-bit format.
// A grouped MSA tile lets Norn use that 5-bit codebook while keeping the
// multiplier count at 2**B*K instead of M*K.  That is the claim this file makes
// testable; it is [HYPOTHESIS] until the FPGA stage-5 measurement confirms the
// resource and timing numbers (see FPGA_ROADMAP.md).
//
// Output width and saturation
// ===========================
// Each group's scaled result fits ACC_W.  Their sum over NG groups needs
// ACC_W + ceil(log2(NG)) bits, so the final sum is computed in a wider domain
// and saturated back to ACC_W with a sticky flag.  This is not paranoia: with
// NG=4 and four near-maximal groups the unwidened sum overflows, and a design
// that silently wraps there would produce garbage only on adversarial input --
// the worst kind of bug.

`default_nettype none

module msa_tile_grouped #(
    parameter int B         = msa_pkg::DEF_B,
    parameter int K         = msa_pkg::DEF_K,
    parameter int M         = msa_pkg::DEF_M,
    parameter int NG        = 4,                 // number of reduction groups
    parameter int ACT_W     = msa_pkg::ACT_W,
    parameter int LVL_W     = msa_pkg::LVL_W,
    parameter int ACC_W     = msa_pkg::ACC_W,
    parameter int SCALE_FMT = 1
) (
    input  wire                     clk_i,
    input  wire                     rst_ni,

    input  wire [K*ACT_W-1:0]       act_i,
    input  wire                     act_valid_i,

    input  wire                     lvl_we_i,
    input  wire [B-1:0]             lvl_addr_i,
    input  wire signed [LVL_W-1:0]  lvl_data_i,

    input  wire [M*K*B-1:0]         idx_i,
    input  wire                     idx_valid_i,

    // NG scales, Q4.12, packed: scale_i[g*16 +: 16]
    input  wire [NG*16-1:0]         scale_i,

    output wire [M*ACC_W-1:0]       result_o,
    output reg                      result_valid_o,
    output reg                      ovf_o
);

  localparam int NL = 1 << B;
  // BUG FIX (2026-11-26): was msa_pkg::MAX_SAFE_K (computed from the package's
  // ACC_W=32), so a narrower-accumulator instance accepted illegal K. Now
  // derived from this instance's own parameters.
  localparam int MAX_SAFE_K = ((1 << (ACC_W - 1)) - 1) >> ((ACT_W + LVL_W) - 2);
  localparam int KG = (K + NG - 1) / NG;            // ceil, groups padded
  localparam int SUM_W = ACC_W + $clog2(NG) + 1;    // room for NG adds
  localparam int PROD_S = ACT_W + LVL_W;            // selected-product width

  if (K > MAX_SAFE_K) begin : g_bad_k
    $error("msa_tile_grouped: K=%0d exceeds accumulator bound %0d", K, MAX_SAFE_K);
  end
  if (M < NL) begin : g_bad_m
    $error("msa_tile_grouped: M=%0d < 2**B=%0d -- MSA cannot pay", M, NL);
  end
  if (NG < 1) begin : g_bad_ng
    $error("msa_tile_grouped: NG must be >= 1");
  end

  // ---- codebook (identical to msa_tile.sv) ---------------------------
  wire signed [LVL_W-1:0] level [0:NL-1];
  genvar gi;
  generate
    for (gi = 0; gi < NL; gi++) begin : g_levels
      reg signed [LVL_W-1:0] lvl_q;
      always @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) lvl_q <= {LVL_W{1'b0}};
        else if (lvl_we_i && (lvl_addr_i == gi[B-1:0])) lvl_q <= lvl_data_i;
      end
      assign level[gi] = lvl_q;
    end
  endgenerate

  // ---- candidate bank: one per lane, shared across all M channels -----
  wire signed [ACT_W-1:0]       act_s [0:K-1];
  wire signed [PROD_S-1:0]      cand  [0:K-1][0:NL-1];
  generate
    for (gi = 0; gi < K; gi++) begin : g_lane
      assign act_s[gi] = $signed(act_i[gi*ACT_W +: ACT_W]);
      for (genvar li = 0; li < NL; li++) begin : g_cand
        assign cand[gi][li] = act_s[gi] * level[li];
      end
    end
  endgenerate

  // ---- per-group accumulate + scale ----------------------------------
  // BUG FIX (2026-11-26): per-group saturation must reach ovf_o. Previously
  // the group `ovf` only saturated the value; ovf_sum checked the final sum
  // alone, so a group that saturated while the sum fit produced a wrong value
  // with ovf_o=0. Proven by tests/tb_grouped_overflow.cpp vector v1.
  wire signed [ACC_W-1:0] gscaled_all [0:M-1][0:NG-1];
  wire                    govf_all    [0:M-1][0:NG-1];
  wire [M-1:0]            ovf_sum;
  wire signed [SUM_W-1:0] sum_all     [0:M-1];
  generate
    for (gi = 0; gi < M; gi++) begin : g_chan
      for (genvar gg = 0; gg < NG; gg++) begin : g_group
        // ---- select KG products (padded past K) ----
        wire signed [PROD_S-1:0] sel [0:KG-1];
        for (genvar kk = 0; kk < KG; kk++) begin : g_sel
          localparam int KIDX = gg*KG + kk;
          if (KIDX < K) begin : g_real
            wire [B-1:0] idx_w;
            // gi*K + KIDX is always inside M*K because KIDX < K
            assign idx_w = idx_i[(gi*K + KIDX)*B +: B];
            assign sel[kk] = cand[KIDX][idx_w];
          end else begin : g_pad
            assign sel[kk] = {PROD_S{1'b0}};
          end
        end

        // ---- balanced adder tree over this group ----
        localparam int LEAVES = (KG <= 1) ? 1 : (1 << $clog2(KG));
        wire signed [ACC_W-1:0] tree [0:2*LEAVES-1];
        for (genvar kk = 0; kk < LEAVES; kk++) begin : g_leaf
          if (kk < KG) begin : g_real
            assign tree[LEAVES+kk] = {{(ACC_W-PROD_S){sel[kk][PROD_S-1]}}, sel[kk]};
          end else begin : g_pad
            assign tree[LEAVES+kk] = {ACC_W{1'b0}};
          end
        end
        for (genvar ni = LEAVES-1; ni >= 1; ni--) begin : g_node
          assign tree[ni] = tree[2*ni] + tree[2*ni+1];
        end
        wire signed [ACC_W-1:0] gacc = tree[1];

        // ---- scale this group ----
        if (SCALE_FMT == 0) begin : g_noscale
          assign govf_all[gi][gg]    = 1'b0;
          assign gscaled_all[gi][gg] = gacc;
        end else begin : g_q12
          wire signed [15:0]        s     = scale_i[gg*16 +: 16];
          wire signed [ACC_W+15:0]  wide  = gacc * s;
          localparam signed [ACC_W+15:0] RND_POS = 2048;
          localparam signed [ACC_W+15:0] RND_NEG = 2047;
          wire signed [ACC_W+15:0]  rnd   = (wide >= 0) ? (wide + RND_POS)
                                                        : (wide + RND_NEG);
          wire signed [ACC_W+15:0]  shift = rnd >>> 12;
          wire ovf = (shift[ACC_W+15:ACC_W] != {16{shift[ACC_W-1]}});
          assign govf_all[gi][gg] = ovf;
          assign gscaled_all[gi][gg] = ovf
                 ? (shift[ACC_W+15] ? {1'b1, {(ACC_W-1){1'b0}}}
                                    : {1'b0, {(ACC_W-1){1'b1}}})
                 : shift[ACC_W-1:0];
        end
      end

      // ---- sum the NG scaled groups in the wide domain ----
      // Written as an explicit combinational loop rather than a wire array
      // indexed by a genvar.  The wire-array form is legal but reads as
      // self-referential to Verilator's scheduler (UNOPTFLAT), and silencing
      // that warning would hide exactly the kind of combinational-cycle bug it
      // exists to catch.  A loop in always_comb is unambiguous and synthesizes
      // to the same adder chain.
      reg signed [SUM_W-1:0] gsum_v;
      always_comb begin
        gsum_v = {SUM_W{1'b0}};
        for (int gg = 0; gg < NG; gg++) begin
          gsum_v += {{(SUM_W-ACC_W){gscaled_all[gi][gg][ACC_W-1]}},
                     gscaled_all[gi][gg]};
        end
      end
      assign sum_all[gi] = gsum_v;
    end
  endgenerate

  // ---- saturate the wide sum back to ACC_W ---------------------------
  wire signed [ACC_W-1:0] out_c [0:M-1];
  generate
    for (gi = 0; gi < M; gi++) begin : g_sat
      wire signed [SUM_W-1:0] s = sum_all[gi];
      wire ovf = (s[SUM_W-1:ACC_W] != {(SUM_W-ACC_W){s[ACC_W-1]}});
      assign ovf_sum[gi] = ovf;
      assign out_c[gi] = ovf
             ? (s[SUM_W-1] ? {1'b1, {(ACC_W-1){1'b0}}}
                           : {1'b0, {(ACC_W-1){1'b1}}})
             : s[ACC_W-1:0];
    end
  endgenerate

  // ---- register outputs ----------------------------------------------
  reg [M*ACC_W-1:0] result_q;
  // any channel saturated, either inside a group or on the final sum
  wire [M-1:0] ovf_grp_ch;
  generate
    for (gi = 0; gi < M; gi++) begin : g_grpor
      wire [NG-1:0] t;
      for (genvar gg = 0; gg < NG; gg++) begin : g_t
        assign t[gg] = govf_all[gi][gg];
      end
      assign ovf_grp_ch[gi] = |t;
    end
  endgenerate

  wire ovf_any = |ovf_sum | |ovf_grp_ch;

  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      result_q       <= {M*ACC_W{1'b0}};
      result_valid_o <= 1'b0;
      ovf_o          <= 1'b0;
    end else begin
      result_valid_o <= act_valid_i & idx_valid_i;
      if (act_valid_i & idx_valid_i) begin
        for (int m = 0; m < M; m++) result_q[m*ACC_W +: ACC_W] <= out_c[m];
        if (ovf_any) ovf_o <= 1'b1;   // sticky
      end
    end
  end

  assign result_o = result_q;

endmodule : msa_tile_grouped

`default_nettype wire
