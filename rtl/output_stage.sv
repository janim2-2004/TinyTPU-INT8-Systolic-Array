// Output Stage - Add Bias, requantize, rounding, ReLU, and saturate
// Build the argmax block separately to avoid timing issues with the output stage

module output_stage #(
  parameter int S = 8, // Systolic array width (number of columns)
  parameter int B = 64, // Batch size (memory depth per column)
  parameter int ADDR_W = $clog2(B),
  parameter int PSUM_W = 19, // Partial sum width leaving the systolic array
  parameter int ACC_W = 32, // Accumulator width
  parameter int OUT_W = 8, // Output width after requantization
  parameter int SHIFT = 10 // Requantization right shift n1 (>= 1): take it from the MNIST run (golden/params.json)
)(
  input logic clk,
  input logic rst_n,

  // Array-side write / accumulate interface (aligned to Column 0)
  input logic wr_valid, // Partial sum valid for col 0
  input logic first_k_tile, // 1 = load bias instead of reading RAM
  input logic last_k_tile, // 1 = last K-tile for this image
  input logic [ADDR_W-1:0] wr_addr, // Image index m (0 .. B-1) for col 0
  input logic signed [S-1:0][PSUM_W-1:0] psum_in, // Skewed partial sums from array bottom
  input logic signed [S-1:0][ACC_W-1:0] bias_in, // Biases for the current N-tile

  // Output-stage drain read interface (combinational LUTRAM read)
  input logic [ADDR_W-1:0] out_rd_addr,
  output logic signed [S-1:0][OUT_W-1:0] out_rd_data,
  output logic signed [S-1:0][ACC_W-1:0] raw_rd_data
);

    // Accumulators (with bias already folded in) for the whole batch, one value per column
    logic signed [S-1:0][ACC_W-1:0] psum_with_bias;
    logic signed [S-1:0][OUT_W-1:0] out_data;
    assign out_rd_data = out_data;
    assign raw_rd_data = psum_with_bias;

    accum_bank #(
        .S(S),
        .B(B),
        .ADDR_W(ADDR_W),
        .PSUM_W(PSUM_W),
        .ACC_W(ACC_W)
    ) accum_inst (
        .clk(clk),
        .rst_n(rst_n),
        .wr_valid(wr_valid),
        .first_k_tile(first_k_tile),
        .last_k_tile(last_k_tile),
        .wr_addr(wr_addr),
        .psum_in(psum_in),
        .bias_in(bias_in),
        .out_rd_addr(out_rd_addr),
        .out_rd_data(psum_with_bias)
    );

    // Round-to-nearest constant 2^(SHIFT-1) and the largest legal activation (127 for 8 bits)
    localparam logic signed [ACC_W:0] ROUND_C = {{ACC_W{1'b0}}, 1'b1} << (SHIFT-1);
    localparam int ACT_MAX = (1 << (OUT_W-1)) - 1;
    localparam logic [OUT_W-1:0] ACT_MAX_V = ACT_MAX;

    genvar j;
    generate
        for (j = 0; j < S; j = j + 1) begin : gen_out_data
            logic signed [ACC_W-1:0] acc_j;    // signed copy of column j's accumulator
            logic signed [ACC_W:0]   acc_ext;  // one extra bit so the rounding add cannot overflow
            logic signed [ACC_W:0]   shifted;  // (acc + 2^(SHIFT-1)) >>> SHIFT
            logic signed [OUT_W-1:0] y;

            always_comb begin
                acc_j   = psum_with_bias[j];
                acc_ext = acc_j;                         // signed to signed: sign-extends
                shifted = (acc_ext + ROUND_C) >>> SHIFT; // arithmetic shift

                // ReLU, then saturate: clamp the WIDE value before narrowing to OUT_W bits
                if (shifted < 0)            y = '0;
                else if (shifted > ACT_MAX) y = ACT_MAX_V;
                else                        y = shifted[OUT_W-1:0];
            end

            assign out_data[j] = y;
        end
    endgenerate

endmodule