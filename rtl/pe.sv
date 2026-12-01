// The processing element (PE) for a systolic array

module pe #(
  parameter int DATA_W = 8,
  parameter int PSUM_W = 19
)(
  input logic clk,
  input logic rst_n,
  input logic signed [DATA_W-1:0] a_in, // activation from left
  input logic signed [DATA_W-1:0] w_in, // weight from top
  input logic signed [PSUM_W-1:0] psum_in, // partial sum from top

  output logic signed [DATA_W-1:0] a_out, // activation to right
  output logic signed [PSUM_W-1:0] psum_out // partial sum to bottom
);

    localparam int MULT_W = DATA_W * 2;
    localparam int EXT_W = PSUM_W - MULT_W;

    reg signed [DATA_W-1:0] w;
    reg signed [DATA_W-1:0] a;
    reg signed [PSUM_W-1:0] psum;

    logic signed [MULT_W-1:0] mult_result;

    assign mult_result = a * w;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w <= '0;
            a <= '0;
            psum <= '0;
        end else begin
            w <= w_in;
            a <= a_in;
            psum <= psum_in + {{EXT_W{mult_result[MULT_W-1]}}, mult_result};
        end
    end

    assign a_out = a;
    assign psum_out = psum;

endmodule