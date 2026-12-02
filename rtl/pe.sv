// The processing element (PE) for a systolic array

module pe #(
  parameter int DATA_W = 8,
  parameter int PSUM_W = 19
)(
  input logic clk,
  input logic rst_n,

  input logic shift_en, // 1 = enables loading of the shadow register from top PE

  input logic new_tile_in, // 1 = load new shadow weight for this PE
  input logic signed [DATA_W-1:0] a_in, // activation from left
  input logic signed [DATA_W-1:0] w_in, // weight
  input logic signed [PSUM_W-1:0] psum_in, // partial sum from top

  output logic new_tile_out, // 1 = load new shadow weight for next PE
  output logic signed [DATA_W-1:0] a_out, // activation to right
  output logic signed [DATA_W-1:0] w_out, // weight to bottom
  output logic signed [PSUM_W-1:0] psum_out  // partial sum to bottom
);

    localparam int MULT_W = DATA_W * 2;
    localparam int EXT_W = PSUM_W - MULT_W;

    reg signed [DATA_W-1:0] w;
    reg signed [DATA_W-1:0] w_s;
    reg signed [DATA_W-1:0] a;
    reg signed [PSUM_W-1:0] psum;

    logic new_tile;

    logic signed [MULT_W-1:0] mult_result;

    assign a_out = a;
    assign psum_out = psum;
    assign w_out = w_s;
    assign new_tile_out = new_tile;

    assign mult_result = a * w;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            new_tile <= 1'b0;
        end else begin
            new_tile <= new_tile_in;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a <= '0;
            psum <= '0;
        end else begin
            a <= a_in;
            psum <= psum_in + 19'(mult_result);
            //psum <= psum_in + {{EXT_W{mult_result[MULT_W-1]}}, mult_result};
        end
    end

    //update weight on new activation tile
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w <= '0;
        end else if (new_tile_in) begin
            w <= w_s;
        end
    end

    // update shadow after shift_en is asserted
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_s <= '0;
        end else if (shift_en) begin
            w_s <= w_in;
        end
    end

endmodule