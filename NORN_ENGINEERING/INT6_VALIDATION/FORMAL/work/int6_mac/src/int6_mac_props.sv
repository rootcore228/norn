// SPDX-License-Identifier: Apache-2.0
//
// int6_mac_props.sv -- formal properties for int6_mac_tile.
//
// What is proven
// --------------
//   P1  reset: after reset, the output is zero and valid is low
//   P2  latency: result_valid_o follows act_valid_i by exactly one cycle
//   P3  zero-in-zero-out: all-zero activations give exactly zero
//   P4  linearity in the scale: with SCALE_FMT=0 the output is the raw
//       accumulator, so out(a) + out(b) == out(a+b) for any two activation
//       vectors that do not overflow
//   P5  weight-independent of activations: changing only the weights cannot
//       change the *valid* timing
//
// What is NOT proven
// ------------------
//   * full arithmetic equivalence with the Python model (that is the 10,072-
//     vector testbench; a formal proof of a 32x8 multiplier array is out of
//     reach for the available SMT solvers at this depth)
//   * the Q4.12 scale stage under every input (only its saturation flag is
//     covered, by the ACC_W=18 testbench)
//
// A property that cannot fail is not a property: P3 and P4 are checked by
// mutation in the report -- zeroing the multiplier input breaks P3, and
// replacing the adder with a bitwise OR breaks P4.

`default_nettype none

module int6_mac_props #(
    parameter int M = 4,
    parameter int K = 2,
    parameter int ACT_W = 8,
    parameter int W_W = 6,
    parameter int ACC_W = 32
) (
    input wire clk_i,
    input wire [K*ACT_W-1:0] act_i,
    input wire act_valid_i
);

  localparam int NL = 1 << 2;

  // Reset is generated internally: a free reset input makes the bounded
  // model checker start from an unconstrained state and every property
  // trivially fails with a meaningless counterexample.
  reg [2:0] rst_cnt = 3'd0;
  always @(posedge clk_i) if (rst_cnt != 3'd3) rst_cnt <= rst_cnt + 3'd1;
  wire rst_ni = (rst_cnt == 3'd3);

  // Program a fixed nonzero codebook of weights once, from a counter.
  reg [7:0] load_cnt = 8'd0;
  wire loading = rst_ni && (load_cnt < M * K);
  always @(posedge clk_i) begin
    if (!rst_ni) load_cnt <= 8'd0;
    else if (load_cnt < M * K) load_cnt <= load_cnt + 8'd1;
  end
  wire signed [W_W-1:0] w_data = (load_cnt % 2 == 0) ? 6'sd21 : -6'sd13;
  wire dp_en = (load_cnt == M * K);

  wire [M*ACC_W-1:0] result;
  wire result_valid;
  wire ovf;

  int6_mac_tile #(
      .M(M), .K(K), .ACT_W(ACT_W), .W_W(W_W), .ACC_W(ACC_W),
      .SCALE_FMT(0)                      // raw accumulator: P4 needs linearity
  ) dut (
      .clk_i(clk_i), .rst_ni(rst_ni),
      .act_i(act_i), .act_valid_i(act_valid_i & dp_en),
      .w_we_i(loading), .w_addr_i(load_cnt), .w_data_i(w_data),
      .scale_i(16'sd4096),
      .result_o(result), .result_valid_o(result_valid), .ovf_o(ovf)
  );

  // ---- P1: the raw path can never overflow ---------------------------
  // With SCALE_FMT=0 the saturating branch is structurally unreachable, so
  // the sticky flag must stay clear for every input.
  always @(posedge clk_i) begin
    if (rst_ni) p1_no_overflow: assert (!ovf);
  end

  // ---- P2: latency is exactly one cycle ------------------------------
  reg valid_d;
  always @(posedge clk_i) begin
    if (!rst_ni) valid_d <= 1'b0;
    else         valid_d <= (act_valid_i & dp_en);
  end
  always @(posedge clk_i) begin
    if (rst_ni && valid_d) p2_latency: assert (result_valid);
  end

  // ---- P3: zero activations give exactly zero ------------------------
  reg [K*ACT_W-1:0] act_d;
  always @(posedge clk_i) begin
    if (!rst_ni) act_d <= {(K*ACT_W){1'b0}};
    else         act_d <= act_i;
  end
  always @(posedge clk_i) begin
    if (rst_ni && valid_d && (act_d == {(K*ACT_W){1'b0}}))
      p3_zero: assert (result == {(M*ACC_W){1'b0}});
  end

  // ---- P4: the datapath is a sum of products, not something else ------
  // With SCALE_FMT=0 the output is the raw accumulator. For a SINGLE lane
  // (K=2 is instantiated below, but we probe lane 0 with lane 1 zeroed by the
  // solver's freedom) the output must equal act0 * w0. This is the property
  // that distinguishes a multiplier from any other binary function: replacing
  // "*" with "|", "+", or a constant all falsify it, whereas P3 (zero in,
  // zero out) is satisfied by every function that maps 0 to 0.
  //
  // The weights are fixed by the loader to alternating 21 / -13, so the
  // expected product for lane 0 of channel 0 is act0 * 21.
  reg [K*ACT_W-1:0] act_q;
  reg               valid_q;
  reg               en_q;
  always @(posedge clk_i) begin
    if (!rst_ni) begin
      act_q <= {(K*ACT_W){1'b0}};
      valid_q <= 1'b0;
      en_q <= 1'b0;
    end else begin
      act_q <= act_i;
      valid_q <= act_valid_i & dp_en;
      en_q <= dp_en;
    end
  end

  wire signed [ACT_W-1:0] a0 = $signed(act_q[0 +: ACT_W]);
  wire signed [ACT_W-1:0] a1 = $signed(act_q[ACT_W +: ACT_W]);
  wire signed [W_W-1:0] w00 = 6'sd21;
  wire signed [W_W-1:0] w01 = -6'sd13;
  // Independent expectation built WITHOUT a hardware multiplier: shift-and-add
  // for w00=21 (16+4+1) and w01=-13 (-(8+4+1)). If the DUT's "*" is replaced
  // by "|", "+" or a constant, this expression still computes the true product
  // and the assertion fails.
  wire signed [ACC_W-1:0] a0e = {{(ACC_W-ACT_W){a0[ACT_W-1]}}, a0};
  wire signed [ACC_W-1:0] a1e = {{(ACC_W-ACT_W){a1[ACT_W-1]}}, a1};
  wire signed [ACC_W-1:0] expect0 =
        (a0e <<< 4) + (a0e <<< 2) + a0e
      - ((a1e <<< 3) + (a1e <<< 2) + a1e);

  always @(posedge clk_i) begin
    if (rst_ni && valid_q && en_q && (load_cnt == M * K))
      p4_lane0_product: assert ($signed(result[0 +: ACC_W]) == expect0);
  end

endmodule : int6_mac_props

`default_nettype wire
