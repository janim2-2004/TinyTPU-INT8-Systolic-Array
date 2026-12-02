//TOP

module tpu_top #(
    parameter DATA_WIDTH = 8,
    parameter PSUM_WIDTH = 19,
    parameter ACC_WIDTH = 32,
    parameter OUT_WIDTH = 8,
    parameter K_TILE_SIZE = 784,
    parameter N_TILE_SIZE = 64,
    parameter M_TILE_SIZE = 64,
    parameter S_ARRAY_SIZE = 8,
    parameter int REQUANT_SHIFT = 10, // n1 from the MNIST run (golden/params.json)
    parameter int ADDR_WIDTH = $clog2(M_TILE_SIZE)
)( 
    input logic clk,
    input logic rst_n,
    input logic start,
    input logic [DATA_WIDTH-1:0] a_in, // activation input
    input logic [DATA_WIDTH-1:0] w_in, // weight input
    output logic signed [S_ARRAY_SIZE-1:0][OUT_WIDTH-1:0] out_data, // one output per array column
    output logic done // done signal
);

    logic signed [DATA_WIDTH-1:0] a_array [S_ARRAY_SIZE-1:0];
    logic signed [DATA_WIDTH-1:0] w_array [S_ARRAY_SIZE-1:0];
    logic signed [PSUM_WIDTH-1:0] psum_array [S_ARRAY_SIZE-1:0];
    logic signed [PSUM_WIDTH-1:0] psum_bottom [S_ARRAY_SIZE-1:0][S_ARRAY_SIZE-1:0];
    logic signed [S_ARRAY_SIZE-1:0][PSUM_WIDTH-1:0] psum_bottom_row;

    genvar c;
    generate
        for (c = 0; c < S_ARRAY_SIZE; c++) begin : g_edge
            assign psum_array[c] = '0;                                   // partial sums enter the top as zero
            assign psum_bottom_row[c] = psum_bottom[S_ARRAY_SIZE-1][c];  // bottom row feeds the output stage
        end
    endgenerate

    logic [($clog2(N_TILE_SIZE/S_ARRAY_SIZE) - 1):0] n_tile_count; // counts N-tile iterations
    logic [($clog2(K_TILE_SIZE/S_ARRAY_SIZE) - 1):0] k_tile_count; // counts K-tile iterations
    
    logic first_k_tile, last_k_tile, first_tile_pulse;
    assign first_k_tile = (k_tile_count == 0);
    assign last_k_tile = (k_tile_count == (K_TILE_SIZE/S_ARRAY_SIZE - 1));


    // Tile counters for N and K tiles, loop k for each n
    always_ff @ (posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            n_tile_count <= '0;
            k_tile_count <= '0;
        end else if (start) begin
            if (k_tile_count == (K_TILE_SIZE/S_ARRAY_SIZE - 1)) begin
                k_tile_count <= '0;
                if (n_tile_count == (N_TILE_SIZE/S_ARRAY_SIZE - 1)) begin
                    n_tile_count <= '0;
                end else begin
                    n_tile_count <= n_tile_count + 1'b1;
                end
            end else begin
                k_tile_count <= k_tile_count + 1'b1;
            end
        end
    end

    

    // Instantiate the systolic array
    systolic_array #(
        .S(S_ARRAY_SIZE),
        .DATA_W(DATA_WIDTH),
        .PSUM_W(PSUM_WIDTH)
    ) systolic_array_inst (
        .clk(clk),
        .rst_n(rst_n),
        .new_tile_in(first_tile_pulse),
        .shift_en(), // TODO: determine logic for controll signals
        .a_in(a_array),
        .w_in(w_array),
        .psum_in(psum_array),
        .psum_out(psum_bottom)
    );

    // Instantiate the output stage
    output_stage #(
        .S(S_ARRAY_SIZE),
        .B(M_TILE_SIZE),
        .ADDR_W(ADDR_WIDTH),
        .PSUM_W(PSUM_WIDTH),
        .ACC_W(ACC_WIDTH),
        .OUT_W(OUT_WIDTH),
        .SHIFT(REQUANT_SHIFT)
    ) output_stage_inst (
        .clk(clk),
        .rst_n(rst_n),
        .wr_valid(), // TODO: determine logic for controll signals
        .first_k_tile(first_k_tile), 
        .last_k_tile(last_k_tile),
        .wr_addr(), // TODO: determine logic for controll signals
        .psum_in(psum_bottom_row),
        .bias_in(), // TODO: determine logic for controll signals
        .out_rd_addr(), // TODO: determine logic for controll signals
        .out_rd_data(out_data)
    );

endmodule