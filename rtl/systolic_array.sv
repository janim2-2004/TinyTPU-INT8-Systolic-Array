// Systolic array of SxS processing elements (PEs)
// Pure wiring between PEs: activations move right and partial sums move down, one register per
// hop (the registers live inside the PE).
// TODO: weight load/hold control. The weight chain below still shifts every cycle.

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

    // One weight register per PE, shifting down each column
    logic signed [DATA_W-1:0] w_chain [S-1:0][S-1:0];

    genvar i, j;
    generate
        for (i = 0; i < S; i++) begin : pe_row
        for (j = 0; j < S; j++) begin : pe_col
            logic signed [DATA_W-1:0] a_left;
            logic signed [PSUM_W-1:0] psum_top;

            if (j == 0) begin : g_a_edge
                assign a_left = a_in[i];
            end else begin : g_a_mid
                assign a_left = a_out[i][j-1];
            end

            if (i == 0) begin : g_top_edge
                assign psum_top = psum_in[j];
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) w_chain[i][j] <= '0;
                    else        w_chain[i][j] <= w_in[j];
                end
            end else begin : g_top_mid
                assign psum_top = psum_out[i-1][j];
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) w_chain[i][j] <= '0;
                    else        w_chain[i][j] <= w_chain[i-1][j];
                end
            end

            pe #(
                .DATA_W(DATA_W),
                .PSUM_W(PSUM_W)
            ) pe_inst (
                .clk(clk),
                .rst_n(rst_n),
                .a_in(a_left),
                .w_in(w_chain[i][j]),
                .psum_in(psum_top),
                .a_out(a_out[i][j]),
                .psum_out(psum_out[i][j])
            );
        end
        end
    endgenerate

endmodule