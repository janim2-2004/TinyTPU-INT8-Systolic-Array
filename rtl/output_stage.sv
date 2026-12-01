// Output Stage - Add Bias, requantize, rounding, ReLU, and saturate
// Build the argmax block spreately to avoid timing issues with the output stage

module output_stage #(
  parameter int S = 8, // Systolic array width (number of columns)
  parameter int B = 64, // Batch size (memory depth per column)
  parameter int ADDR_W = $clog2(B),
  parameter int PSUM_W = 19, // Partial sum width leaving the systolic array
  parameter int ACC_W = 32, // Accumulator width
  parameter int OUT_W = 8 // Output width after requantization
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
  output logic signed [S-1:0][OUT_W-1:0] out_rd_data
);

    // outputed in columns, the entire batch of images at once
    logic signed [S-1:0][ACC_W-1:0] psum_with_bias;
    
    
    logic signed [S-1:0][OUT_W-1:0] out_data;
    assign out_rd_data = out_data;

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


    generate
        for (j = 0; j < S; j = j + 1) begin : gen_out_data
            always_comb begin

                logic signed [ACC_W-1:0] rounded;
                rounded = psum_with_bias[j] + (1 << (ACC_W-OUT_W-1));

                //relu + requantization
                logic signed [OUT_W-1:0] requantized;
                logic signed [OUT_W-1:0] relu;
                requantized = rounded[ACC_W-1:ACC_W-OUT_W];
                relu = (requantized < 0) ? 0 : requantized;

                //saturate
                if (relu > ((2 ** (OUT_W-1)) - 1)) begin
                    out_data[j] = ((2 ** (OUT_W-1)) - 1);
                end else if (relu < -(2 ** (OUT_W-1))) begin
                    out_data[j] = -(2 ** (OUT_W-1));
                end else begin
                    out_data[j] = relu[OUT_W-1:0];
                end
            end
        end
    endgenerate


endmodule