// Systolic array of SxS processing elements (PEs)

module systolic_array #(
  parameter int S = 8,
  parameter int DATA_W = 8,
  parameter int PSUM_W = 19
)(
  input logic clk,
  input logic rst_n,
  input logic signed [DATA_W-1:0] a_in [S-1:0], // activations from left
  input logic signed [DATA_W-1:0] w_in [S-1:0], // weights from top
  input logic signed [PSUM_W-1:0] psum_in [S-1:0], // partial sums from top

  output logic signed [DATA_W-1:0] a_out [S-1:0][S-1:0], // activations to right
  output logic signed [PSUM_W-1:0] psum_out [S-1:0][S-1:0] // partial sums to bottom
);

    genvar i, j;
    generate
        for (genvar i = 0; i < S; i++) begin : pe_row
        for (genvar j = 0; j < S; j++) begin : pe_col
            logic signed [DATA_W-1:0] a_left, w_top;
            logic signed [PSUM_W-1:0] psum_top;

            if (j == 0) begin
            assign a_left = a_in[i];
            end else begin
            assign a_left = pe_row[i].pe_col[j-1].a_out;
            end

            if (i == 0) begin
            assign w_top = w_in[j];
            assign psum_top = psum_in[j];
            end else begin
            assign w_top = pe_row[i-1].pe_col[j].w_out;
            assign psum_top = pe_row[i-1].pe_col[j].psum_out;
            end

            pe #(
            .DATA_W(DATA_W),
            .PSUM_W(PSUM_W)
            ) pe_inst (
            .clk(clk),
            .rst_n(rst_n),
            .a_in(a_left),
            .w_in(w_top),
            .psum_in(psum_top),
            .a_out(a_out[i][j]),
            .psum_out(psum_out[i][j])
            );
        end
        end
    endgenerate

endmodule