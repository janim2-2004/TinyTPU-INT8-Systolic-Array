// Systolic array of SxS processing elements (PEs).
// Activations move right, weights move down, and partial sums move down.

module systolic_array #(
  parameter int S = 8,
  parameter int DATA_W = 8,
  parameter int PSUM_W = 19
)(
  input logic clk,
  input logic rst_n,
  input logic new_tile_in,
  input logic shift_en,
  input logic signed [DATA_W-1:0] a_in [S-1:0],
  input logic signed [DATA_W-1:0] w_in [S-1:0],
  input logic signed [PSUM_W-1:0] psum_in [S-1:0],

  output logic signed [PSUM_W-1:0] psum_out [S-1:0][S-1:0]
);

  logic signed [DATA_W-1:0] a_left [S-1:0][S-1:0];
  logic signed [DATA_W-1:0] a_out [S-1:0][S-1:0];
  logic signed [DATA_W-1:0] w_top [S-1:0][S-1:0];
  logic signed [DATA_W-1:0] w_bottom [S-1:0][S-1:0];
  logic signed [PSUM_W-1:0] psum_top [S-1:0][S-1:0];
  logic new_tile_pe [S-1:0][S-1:0];
  logic new_tile_pe_out [S-1:0][S-1:0];

  genvar i, j;
  generate
    for (i = 0; i < S; i++) begin : pe_row
      for (j = 0; j < S; j++) begin : pe_col
        if (j == 0) begin : gen_a_left
          assign a_left[i][j] = a_in[i];
        end else begin : gen_a_left
          assign a_left[i][j] = a_out[i][j-1];
        end

        if (i == 0) begin : gen_top_inputs
          assign psum_top[i][j] = psum_in[j];
          assign w_top[i][j] = w_in[j];
        end else begin : gen_array_inputs
          assign psum_top[i][j] = psum_out[i-1][j];
          assign w_top[i][j] = w_bottom[i-1][j];
        end

        if ((i == 0) && (j == 0)) begin : gen_first_tile_control
          assign new_tile_pe[i][j] = new_tile_in;
        end else if (j == 0) begin : gen_tile_control_from_above
          assign new_tile_pe[i][j] = new_tile_pe_out[i-1][j];
        end else begin : gen_tile_control_from_left
          assign new_tile_pe[i][j] = new_tile_pe_out[i][j-1];
        end

        pe #(
          .DATA_W(DATA_W),
          .PSUM_W(PSUM_W)
        ) pe_inst (
          .clk(clk),
          .rst_n(rst_n),
          .shift_en(shift_en),
          .new_tile_in(new_tile_pe[i][j]),
          .a_in(a_left[i][j]),
          .w_in(w_top[i][j]),
          .psum_in(psum_top[i][j]),
          .new_tile_out(new_tile_pe_out[i][j]),
          .a_out(a_out[i][j]),
          .w_out(w_bottom[i][j]),
          .psum_out(psum_out[i][j])
        );
      end
    end
  endgenerate

endmodule
