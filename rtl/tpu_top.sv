//TOP

module tpu_top #(
    parameter DATA_WIDTH = 8,
    parameter PSUM_WIDTH = 19,
    parameter ACC_WIDTH = 32,
    parameter OUT_WIDTH = 8,
    parameter K_TILE_SIZE = 784,
    parameter N_TILE_SIZE = 64,
    parameter M_TILE_SIZE = 64,
    parameter int ADDR_WIDTH = $clog2(M_TILE_SIZE)
)( 
    input logic clk,
    input logic rst_n,
    input logic start,
    input logic [DATA_WIDTH-1:0] a_in, // activation input
    input logic [DATA_WIDTH-1:0] w_in, // weight input
    output logic [OUT_WIDTH-1:0] out_data, // output data
    output logic done // done signal
);

    // Instantiate the systolic array
    logic signed [DATA_WIDTH-1:0] a_array [0:N_TILE_SIZE-1];
    logic signed [DATA_WIDTH-1:0] w_array [0:N_TILE_SIZE-1];
    logic signed [PSUM_WIDTH-1:0] psum_array [0:N_TILE_SIZE-1];

    systolic_array #(
        .S(N_TILE_SIZE),
        .DATA_W(DATA_WIDTH),
        .PSUM_W(PSUM_WIDTH)
    ) systolic_array_inst (
        .clk(clk),
        .rst_n(rst_n),
        .a_in(a_array),
        .w_in(w_array),
        .psum_in(psum_array),
        .a_out(),
        .psum_out()
    );

    // Instantiate the output stage
    output_stage #(
        .S(N_TILE_SIZE),
        .B(M_TILE_SIZE),
        .ADDR_W(ADDR_WIDTH),
        .PSUM_W(PSUM_WIDTH),
        .ACC_W(ACC_WIDTH),
        .OUT_W(OUT_WIDTH)
    ) output_stage_inst (
        .clk(clk),
        .rst_n(rst_n),
        .wr_valid(),
        .first_k_tile(),
        .last_k_tile(),
        .wr_addr(),
        .psum_in(psum_array),
        .bias_in(),
        .out_rd_addr(),
        .out_rd_data(out_data)
    );

endmodule