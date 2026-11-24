// SPDX-License-Identifier: Apache-2.0
//
// msa_props.sv -- formal properties for the MSA datapath.
//
// What is proven here, and what is not
// ====================================
//   P1  no_overflow_raw : with SCALE_FMT=0 the sticky overflow flag never
//                         asserts, for every legal input.  (The K bound that
//                         makes this true is enforced at elaboration time.)
//   P2  scale_identity  : at scale 4096 (Q4.12 == 1.0) the scaled output equals
//                         the raw accumulator exactly.
//   P3  zero_act_zero    : all-zero activations produce exactly zero.
//   P4  round_half_away  : at scale 2048 (0.5) the output is exactly
//                         round-half-away-from-zero of acc/2, which is the
//                         property that catches the classic minus-one-LSB
//                         rounding bug.
//
// A VACUITY BUG THAT WAS FOUND AND FIXED HERE
// ===========================================
// An earlier version of this harness tied lvl_we_i low and left the codebook at
// its reset value of all zeros.  Every property then passed trivially, because
// every product was zero -- and mutation-testing P2/P4 by changing the rounding
// constant did NOT falsify them.  The proof was vacuous.
// This version drives a real codebook load sequence from an internal counter,
// so the datapath operates on non-trivial levels and the properties have teeth.
// Verified by mutation: with this harness, RND_NEG=2048 falsifies P4.
//
// What is deliberately NOT claimed: that the design *is* a select-based
// datapath.  That is a structural claim about resources, not a functional one
// (a multiplier-per-weight design computes the same function).  It is measured
// by scripts/measure_area.sh -- multiplier count equals 2**B*K + M -- and
// PERFORMANCE_MODEL.md cites that measurement.  A "property" that a MAC array
// would also satisfy would be exactly the D4 mistake from the old project.

`default_nettype none

module msa_props #(
    parameter int B = 3,
    parameter int K = 4,
    parameter int M = 8
) (
    input wire clk_i,

    input wire [K*8-1:0]     act_i,
    input wire [M*K*B-1:0]   idx_i
);

  localparam int NL = 1 << B;

  // ------------------------------------------------------------------ //
  // Reset and codebook load, generated internally so the initial state is
  // defined.  With rst_ni as a free input the model checker starts from an
  // unconstrained state and P3 fails on a meaningless counterexample.
  //
  // Sequence: 4 cycles reset, then NL cycles writing distinct levels
  // (level[i] = 8*i - 32, spanning negative and positive), then run.
  // ------------------------------------------------------------------ //
  reg [2:0] rst_cnt = 3'd0;
  always @(posedge clk_i) if (rst_cnt != 3'd4) rst_cnt <= rst_cnt + 3'd1;
  wire rst_ni = (rst_cnt == 3'd4);

  reg [7:0] load_cnt = 8'd0;
  wire      loading  = (rst_ni && (load_cnt < NL));
  always @(posedge clk_i) begin
    if (!rst_ni)               load_cnt <= 8'd0;
    else if (load_cnt < NL)    load_cnt <= load_cnt + 8'd1;
  end

  // level[i] = 2*i - (NL-1), i.e. ODD values spanning both signs:
  //   B=2 -> [-3,-1,+1,+3]      B=3 -> [-7,-5,-3,-1,+1,+3,+5,+7]
  //
  // The oddness is not cosmetic.  An earlier version used level[i] = 8*i-32,
  // i.e. all multiples of 8.  Then every accumulator is a multiple of 8, acc/2
  // is always a multiple of 4, the rounding term never matters, and P4 passed
  // even with the rounding constants set to zero -- a vacuous proof discovered
  // by mutation.  With odd levels the accumulator can be odd, so at scale 0.5
  // the rounding decision is observable and P4 has teeth.
  wire [B-1:0]      lvl_addr = load_cnt[B-1:0];
  wire signed [7:0] lvl_data = $signed({1'b0, lvl_addr}) * 8'sd2
                             - $signed(8'(NL - 1));

  // datapath is enabled only after the codebook is written, so no property is
  // evaluated against a partially-loaded table
  wire dp_en = (load_cnt == NL);

  // ------------------------------------------------------------------ //
  // Three instances: raw, identity scale, half scale.
  // ------------------------------------------------------------------ //
  wire [M*32-1:0] result_raw, result_id, result_half;
  wire            valid_raw, ovf_raw;

  msa_tile #(.B(B), .K(K), .M(M), .SCALE_FMT(0)) u_raw (
      .clk_i(clk_i), .rst_ni(rst_ni),
      .act_i(act_i), .act_valid_i(dp_en),
      .lvl_we_i(loading), .lvl_addr_i(lvl_addr), .lvl_data_i(lvl_data),
      .idx_i(idx_i), .idx_valid_i(dp_en),
      .scale_i(16'sd4096),
      .acc_o(),
      .result_o(result_raw), .result_valid_o(valid_raw), .ovf_o(ovf_raw)
  );

  msa_tile #(.B(B), .K(K), .M(M), .SCALE_FMT(1)) u_id (
      .clk_i(clk_i), .rst_ni(rst_ni),
      .act_i(act_i), .act_valid_i(dp_en),
      .lvl_we_i(loading), .lvl_addr_i(lvl_addr), .lvl_data_i(lvl_data),
      .idx_i(idx_i), .idx_valid_i(dp_en),
      .scale_i(16'sd4096),
      .acc_o(),
      .result_o(result_id), .result_valid_o(), .ovf_o()
  );

  msa_tile #(.B(B), .K(K), .M(M), .SCALE_FMT(1)) u_half (
      .clk_i(clk_i), .rst_ni(rst_ni),
      .act_i(act_i), .act_valid_i(dp_en),
      .lvl_we_i(loading), .lvl_addr_i(lvl_addr), .lvl_data_i(lvl_data),
      .idx_i(idx_i), .idx_valid_i(dp_en),
      .scale_i(16'sd2048),
      .acc_o(),
      .result_o(result_half), .result_valid_o(), .ovf_o()
  );

  // ---- P1: raw path can never overflow ------------------------------
  always @(posedge clk_i) begin
    if (rst_ni && dp_en) p1_no_overflow_raw: assert (!ovf_raw);
  end

  // ---- P2: identity scale is exact ----------------------------------
  always @(posedge clk_i) begin
    if (rst_ni && valid_raw) p2_scale_identity: assert (result_id == result_raw);
  end

  // ---- P3: zero activations give exactly zero -----------------------
  // result_* is the REGISTERED output, so it reflects the previous cycle's
  // activations.  Comparing it against the current act_i was a real bug in an
  // earlier version; the activation is delayed to line up.
  reg [K*8-1:0] act_d;
  always @(posedge clk_i) begin
    if (!rst_ni) act_d <= {(K*8){1'b0}};
    else         act_d <= act_i;
  end

  always @(posedge clk_i) begin
    if (rst_ni && valid_raw && (act_d == {(K*8){1'b0}}))
      p3_zero_act: assert (result_raw == {(M*32){1'b0}});
  end

  // ---- P4: round half away from zero at scale 0.5 --------------------
  // Checked on channel 0.  A per-channel generate loop creates M identically
  // named procedural assertions, which Yosys rejects; every channel is the
  // identical datapath, and the vector testbench covers all M exhaustively.
  wire signed [31:0] p4_raw  = result_raw[0 +: 32];
  wire signed [31:0] p4_got  = result_half[0 +: 32];
  wire signed [31:0] p4_want = (p4_raw >= 0) ? ((p4_raw + 32'sd1) >>> 1)
                                             : (p4_raw >>> 1);

  always @(posedge clk_i) begin
    if (rst_ni && valid_raw) p4_round_half_away: assert (p4_got == p4_want);
  end

endmodule : msa_props

`default_nettype wire
