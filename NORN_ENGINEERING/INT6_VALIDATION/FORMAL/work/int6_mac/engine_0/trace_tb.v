`ifndef VERILATOR
module testbench;
  reg [4095:0] vcdfile;
  reg clock;
`else
module testbench(input clock, output reg genclock);
  initial genclock = 1;
`endif
  reg genclock = 1;
  reg [31:0] cycle = 0;
  reg [0:0] PI_clk_i;
  reg [0:0] PI_act_valid_i;
  reg [15:0] PI_act_i;
  int6_mac_props UUT (
    .clk_i(PI_clk_i),
    .act_valid_i(PI_act_valid_i),
    .act_i(PI_act_i)
  );
`ifndef VERILATOR
  initial begin
    if ($value$plusargs("vcd=%s", vcdfile)) begin
      $dumpfile(vcdfile);
      $dumpvars(0, testbench);
    end
    #5 clock = 0;
    while (genclock) begin
      #5 clock = 0;
      #5 clock = 1;
    end
  end
`endif
  initial begin
`ifndef VERILATOR
    #1;
`endif
    // UUT.$auto$async2sync.\cc:107:execute$358  = 1'b0;
    // UUT.$auto$async2sync.\cc:107:execute$364  = 1'b0;
    // UUT.$auto$async2sync.\cc:107:execute$370  = 1'b0;
    // UUT.$auto$async2sync.\cc:107:execute$376  = 1'b0;
    // UUT.$auto$async2sync.\cc:116:execute$362  = 1'b1;
    // UUT.$auto$async2sync.\cc:116:execute$368  = 1'b1;
    // UUT.$auto$async2sync.\cc:116:execute$374  = 1'b1;
    // UUT.$auto$async2sync.\cc:116:execute$380  = 1'b1;
    // UUT.$auto$async2sync.\cc:234:execute$336  = 6'b000000;
    // UUT.$auto$async2sync.\cc:234:execute$338  = 6'b000000;
    // UUT.$auto$async2sync.\cc:234:execute$340  = 6'b000000;
    // UUT.$auto$async2sync.\cc:234:execute$342  = 6'b000000;
    // UUT.$auto$async2sync.\cc:234:execute$344  = 6'b000000;
    // UUT.$auto$async2sync.\cc:234:execute$346  = 6'b000000;
    // UUT.$auto$async2sync.\cc:234:execute$348  = 6'b000000;
    // UUT.$auto$async2sync.\cc:234:execute$350  = 6'b000000;
    // UUT.$auto$async2sync.\cc:234:execute$352  = 1'b0;
    // UUT.$auto$async2sync.\cc:234:execute$354  = 1'b0;
    // UUT.$auto$async2sync.\cc:234:execute$356  = 128'b00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000;
    UUT.act_d = 16'b0000000000000000;
    UUT.act_q = 16'b0000000000000000;
    UUT.en_q = 1'b0;
    UUT.load_cnt = 8'b00000000;
    UUT.rst_cnt = 3'b000;
    UUT.valid_d = 1'b0;
    UUT.valid_q = 1'b0;

    // state 0
    PI_clk_i = 1'b0;
    PI_act_valid_i = 1'b0;
    PI_act_i = 16'b0000000000000000;
  end
  always @(posedge clock) begin
    // state 1
    if (cycle == 0) begin
      PI_clk_i <= 1'b0;
      PI_act_valid_i <= 1'b0;
      PI_act_i <= 16'b0000000000000000;
    end

    // state 2
    if (cycle == 1) begin
      PI_clk_i <= 1'b0;
      PI_act_valid_i <= 1'b0;
      PI_act_i <= 16'b0000000000000000;
    end

    // state 3
    if (cycle == 2) begin
      PI_clk_i <= 1'b0;
      PI_act_valid_i <= 1'b0;
      PI_act_i <= 16'b0000000000000000;
    end

    // state 4
    if (cycle == 3) begin
      PI_clk_i <= 1'b0;
      PI_act_valid_i <= 1'b0;
      PI_act_i <= 16'b0000000000000000;
    end

    // state 5
    if (cycle == 4) begin
      PI_clk_i <= 1'b0;
      PI_act_valid_i <= 1'b0;
      PI_act_i <= 16'b0000000000000000;
    end

    // state 6
    if (cycle == 5) begin
      PI_clk_i <= 1'b0;
      PI_act_valid_i <= 1'b0;
      PI_act_i <= 16'b0000000000000000;
    end

    // state 7
    if (cycle == 6) begin
      PI_clk_i <= 1'b0;
      PI_act_valid_i <= 1'b0;
      PI_act_i <= 16'b0000000000000000;
    end

    // state 8
    if (cycle == 7) begin
      PI_clk_i <= 1'b0;
      PI_act_valid_i <= 1'b0;
      PI_act_i <= 16'b0000000000000000;
    end

    // state 9
    if (cycle == 8) begin
      PI_clk_i <= 1'b0;
      PI_act_valid_i <= 1'b0;
      PI_act_i <= 16'b0000000000000000;
    end

    // state 10
    if (cycle == 9) begin
      PI_clk_i <= 1'b0;
      PI_act_valid_i <= 1'b0;
      PI_act_i <= 16'b0000000000000000;
    end

    // state 11
    if (cycle == 10) begin
      PI_clk_i <= 1'b0;
      PI_act_valid_i <= 1'b1;
      PI_act_i <= 16'b1000000000000000;
    end

    // state 12
    if (cycle == 11) begin
      PI_clk_i <= 1'b0;
      PI_act_valid_i <= 1'b0;
      PI_act_i <= 16'b0000000000000000;
    end

    // state 13
    if (cycle == 12) begin
      PI_clk_i <= 1'b0;
      PI_act_valid_i <= 1'b0;
      PI_act_i <= 16'b0000000000000000;
    end

    genclock <= cycle < 13;
    cycle <= cycle + 1;
  end
endmodule
