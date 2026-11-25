// SPDX-License-Identifier: Apache-2.0
//
// msa_tile.sv -- Multiply-Select-Add tile: B-bit codebook, K reduction per
// tile, M output channels, one shared scale per tile.
//
// Datapath
// ========
//   1. CANDIDATE BANK (2**B multipliers, independent of M)
//        cand[i] = act_i * level[i]                       for i in 0..2**B-1
//      Note act_i is the i-th *lane's* activation, not the i-th codebook
//      entry: the bank is replicated per lane.  See "why per lane" below.
//
//   2. SELECT (M x 2**B crossbar, no arithmetic)
//        prod[m][k] = cand[k][idx[m][k]]
//      This is the entire "Multiply-Select" trick: the weight never reaches a
//      multiplier, it only steers a mux.
//
//   3. ACCUMULATE (M independent K-term adders)
//        acc[m] = sum_k prod[m][k]
//
//   4. SCALE + ROUND (M multipliers, one per output -- the only multiplies
//      that scale with M)
//        out[m] = round(scale * acc[m])
//
// Why the candidate bank is per lane
// ==================================
// A naive reading of the patents puts one 2**B bank *per macro* and shares it
// across all M channels.  That works only if every channel consumes the same
// activation vector element at the same time, which is true -- but the bank
// then has to drive M x K select sites, and the fan-out is what kills it.  The
// honest hardware is one bank per lane (K banks of 2**B multipliers), with the
// selects of all M channels fed from the same lane's bank.  That is 2**B*K
// multipliers per tile against M*K for the classical array, i.e. the win is
// M/2**B and it is *earned* by the mux network, not free.
// This is the single most important structural decision in the file and it is
// stated here because every public "MSA simulator" omits it.
//
// Throughput: this implementation is fully parallel (all K lanes, all M
// channels, one output per cycle).  A synthesizable time-multiplexed variant
// would trade M for cycles; the parallel form is what makes the cycle model
// exact and is what the verification suite checks bit-for-bit.

`default_nettype none

// The package is the single source of truth for widths, shape defaults and the
// accumulator bound.  The module parameter defaults *reference* it rather than
// restating 5/32/64, so there is exactly one place to change them.
module msa_tile #(
    parameter int B      = msa_pkg::DEF_B,     // codebook bits -> 2**B levels
    parameter int K      = msa_pkg::DEF_K,     // reduction per tile
    parameter int M      = msa_pkg::DEF_M,     // output channels
    parameter int ACT_W  = msa_pkg::ACT_W,
    parameter int LVL_W  = msa_pkg::LVL_W,
    parameter int ACC_W  = msa_pkg::ACC_W,
    // SCALE_FMT: 0 = raw accumulator output, 1 = Q4.12 fixed point
    parameter int SCALE_FMT = 1
) (
    input  wire                          clk_i,
    input  wire                          rst_ni,

    // --- activation vector, K lanes of ACT_W, signed ---------------------
    input  wire [K*ACT_W-1:0]            act_i,
    input  wire                          act_valid_i,

    // --- codebook: 2**B levels, signed, written at load time -------------
    // Written through a simple port rather than an initial block so the
    // design is synthesizable and the values are real register state.
    input  wire                          lvl_we_i,
    input  wire [B-1:0]                  lvl_addr_i,
    input  wire signed [LVL_W-1:0]       lvl_data_i,

    // --- weight indices: M channels x K lanes, B bits each ---------------
    // 2-D packed array; flattened so Verilator/Yosys both accept it as a port.
    input  wire [M*K*B-1:0]              idx_i,
    input  wire                          idx_valid_i,

    // --- per-tile scale, Q4.12 signed -----------------------------------
    input  wire signed [15:0]            scale_i,

    // --- outputs ---------------------------------------------------------
    output reg  signed [ACC_W-1:0]       acc_o,        // unused externally
    output wire [M*ACC_W-1:0]            result_o,     // M x ACC_W, scaled
    output reg                           result_valid_o,
    output reg                           ovf_o         // sticky, any channel
);

  // ------------------------------------------------------------------ //
  // Elaboration-time safety checks.  These are not simulation asserts:
  // they are constant expressions, so a bad parameter set fails at
  // synthesis/elaboration instead of producing a silently truncated design.
  // ------------------------------------------------------------------ //
  localparam int NL = 1 << B;
  // BUG FIX (2026-11-26): this used msa_pkg::MAX_SAFE_K, which is computed from
  // the PACKAGE's ACC_W=32. A tile instantiated with a narrower accumulator
  // (e.g. -GACC_W=20, whose real limit is K=31) therefore accepted K=40000 and
  // would have overflowed silently. The bound must be computed from THIS
  // instance's parameters.
  localparam int MAX_SAFE_K = ((1 << (ACC_W - 1)) - 1) >> ((ACT_W + LVL_W) - 2);

  if (K > MAX_SAFE_K) begin : g_bad_k
    $error("msa_tile: K=%0d exceeds accumulator bound %0d at ACC_W=%0d",
           K, MAX_SAFE_K, ACC_W);
  end
  if (M < NL) begin : g_bad_m
    // Below M = 2**B the select network costs more than the multipliers it
    // replaces, so the architecture does not pay.  This is a design rule, not
    // a legality check, but it is worth failing on rather than discovering
    // after synthesis.
    $error("msa_tile: M=%0d < 2**B=%0d -- MSA cannot pay at this shape",
           M, NL);
  end

  // ------------------------------------------------------------------ //
  // Codebook registers
  // ------------------------------------------------------------------ //
  wire signed [LVL_W-1:0] level [0:NL-1];

  genvar gi;
  generate
    for (gi = 0; gi < NL; gi++) begin : g_levels
      reg signed [LVL_W-1:0] lvl_q;
      always @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
          lvl_q <= {LVL_W{1'b0}};
        end else if (lvl_we_i && (lvl_addr_i == gi[B-1:0])) begin
          lvl_q <= lvl_data_i;
        end
      end
      assign level[gi] = lvl_q;
    end
  endgenerate

  // ------------------------------------------------------------------ //
  // Stage 1: candidate bank -- one bank of NL multipliers PER LANE.
  //   cand[k][i] = act[k] * level[i]
  // ------------------------------------------------------------------ //
  wire signed [ACT_W-1:0] act_s [0:K-1];
  wire signed [ACT_W+LVL_W-1:0] cand [0:K-1][0:NL-1];

  generate
    for (gi = 0; gi < K; gi++) begin : g_lane
      assign act_s[gi] = $signed(act_i[gi*ACT_W +: ACT_W]);
      for (genvar li = 0; li < NL; li++) begin : g_cand
        assign cand[gi][li] = act_s[gi] * level[li];
      end
    end
  endgenerate

  // ------------------------------------------------------------------ //
  // Stage 2+3: select and accumulate.
  //   prod[m][k] = cand[k][ idx[m][k] ]
  //   acc [m]    = sum_k prod[m][k]          (single cycle, combinational)
  //
  // The accumulator is combinational on purpose: it makes the cycle model
  // (1 output per clock) exact and trivially verifiable.  A pipelined adder
  // tree belongs in the performance variant, not in the correctness one.
  // ------------------------------------------------------------------ //
  wire signed [ACC_W-1:0] racc [0:M-1];

  generate
    for (gi = 0; gi < M; gi++) begin : g_chan
      // selected products for this channel
      wire signed [ACT_W+LVL_W-1:0] sel [0:K-1];
      for (genvar ki = 0; ki < K; ki++) begin : g_sel
        wire [B-1:0] idx_w;
        assign idx_w = idx_i[(gi*K + ki)*B +: B];
        assign sel[ki] = cand[ki][idx_w];
      end

      // balanced adder tree over K, sign-extended into ACC_W
      localparam int LEAVES = (K <= 1) ? 1 : (1 << $clog2(K));
      wire signed [ACC_W-1:0] tree [0:2*LEAVES-1];
      for (genvar ki = 0; ki < LEAVES; ki++) begin : g_leaf
        if (ki < K) begin : g_real
          assign tree[LEAVES+ki] = {{(ACC_W-(ACT_W+LVL_W)){sel[ki][ACT_W+LVL_W-1]}},
                                     sel[ki]};
        end else begin : g_pad
          assign tree[LEAVES+ki] = {ACC_W{1'b0}};
        end
      end
      for (genvar ni = LEAVES-1; ni >= 1; ni--) begin : g_node
        assign tree[ni] = tree[2*ni] + tree[2*ni+1];
      end

      assign racc[gi] = tree[1];
    end
  endgenerate

  // ------------------------------------------------------------------ //
  // Registered outputs + sticky overflow.
  //
  // The accumulator is provably safe (elaboration check above), so the only
  // overflow that can occur is in the Q4.12 scale multiply: |acc| * |scale| /
  // 2**12 leaving ACC_W.  That is detected in the wide domain so it cannot be
  // optimised away, it saturates rather than wrapping, and it is sticky --
  // mirroring the status_ovf / sticky-error contract in
  // 05_CODE/norn/digital/errors.py.
  // ------------------------------------------------------------------ //
  // ------------------------------------------------------------------ //
  // Stage 4: scale.  Q4.12 * int32 -> rounded int32 (SCALE_FMT=1).
  //
  // out = (acc * scale + 2048) >>> 12  for acc >= 0
  //     = (acc * scale + 2047) >>> 12  for acc <  0
  // i.e. round half away from zero, matching verification/model/msa_ref.py.
  // Getting this wrong is a classic RTL-vs-model one-LSB mismatch.
  // ------------------------------------------------------------------ //
  wire signed [ACC_W-1:0] scaled [0:M-1];
  wire [M-1:0] ovf_ch;

  generate
    for (gi = 0; gi < M; gi++) begin : g_scale
      if (SCALE_FMT == 0) begin : g_noscale
        assign scaled[gi] = racc[gi];
        assign ovf_ch[gi] = 1'b0;
      end else begin : g_q12
        wire signed [ACC_W+15:0] wide;
        wire signed [ACC_W+15:0] rnd;
        wire signed [ACC_W+15:0] shifted;
        // round-half-away-from-zero constants, declared at full width so the
        // addition cannot truncate
        localparam signed [ACC_W+15:0] RND_POS = 2048;
        localparam signed [ACC_W+15:0] RND_NEG = 2047;
        assign wide    = racc[gi] * scale_i;
        assign rnd     = (wide >= 0) ? (wide + RND_POS) : (wide + RND_NEG);
        assign shifted = rnd >>> 12;
        assign ovf_ch[gi] = (shifted[ACC_W+15:ACC_W] != {16{shifted[ACC_W-1]}});
        // saturate into the ACC_W container
        assign scaled[gi] = ovf_ch[gi]
                          ? (shifted[ACC_W+15] ? {1'b1, {(ACC_W-1){1'b0}}}
                                               : {1'b0, {(ACC_W-1){1'b1}}})
                          : shifted[ACC_W-1:0];
      end
    end
  endgenerate

  wire ovf_any = |ovf_ch;
  reg [M*ACC_W-1:0] result_q;

  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      result_q       <= {M*ACC_W{1'b0}};
      result_valid_o <= 1'b0;
      ovf_o          <= 1'b0;
      acc_o          <= {ACC_W{1'b0}};
    end else begin
      result_valid_o <= act_valid_i & idx_valid_i;
      if (act_valid_i & idx_valid_i) begin
        for (int m = 0; m < M; m++) begin
          result_q[m*ACC_W +: ACC_W] <= scaled[m];
        end
        acc_o <= racc[0];
        if (ovf_any) ovf_o <= 1'b1;   // sticky: once set, stays set
      end
    end
  end

  assign result_o = result_q;

endmodule : msa_tile

`default_nettype wire
