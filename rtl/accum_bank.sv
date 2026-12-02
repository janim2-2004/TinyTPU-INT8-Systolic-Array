// Accumulator bank to store the output of the TPU. 
// B×S 32-bit accumulators with clear, add, and read. 

module accum_bank #(
    parameter int S       = 8,   // Systolic array width (number of columns)
    parameter int B       = 64,  // Batch size (memory depth per column)
    parameter int ADDR_W  = $clog2(B),
    parameter int PSUM_W  = 19,
    parameter int ACC_W   = 32
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // Array-side write / accumulate interface (aligned to Column 0)
    input  logic                        wr_valid,      // Partial sum valid for col 0
    input  logic                        first_k_tile,  // 1 = load bias instead of reading RAM
    input  logic                        last_k_tile,   // 1 = last K-tile for this image
    input  logic [ADDR_W-1:0]           wr_addr,       // Image index m (0 .. B-1) for col 0
    input  logic signed [S-1:0][PSUM_W-1:0] psum_in,       // Skewed partial sums from array bottom
    input  logic signed [S-1:0][ACC_W-1:0]  bias_in,       // Biases for the current N-tile

    // Output-stage drain read interface (combinational LUTRAM read)
    input  logic [ADDR_W-1:0]           out_rd_addr,
    output logic signed [S-1:0][ACC_W-1:0] out_rd_data
);

    // Per-column accumulator storage: S banks, each B entries deep.
    // Asynchronous read + synchronous write infers LUTRAM on Artix-7
   
    (* ram_style = "distributed" *)
    logic signed [ACC_W-1:0] mem [0:S-1][0:B-1];

    logic              valid_pipe [0:S-1];
    logic              first_pipe [0:S-1];
    logic              last_pipe  [0:S-1];
    logic [ADDR_W-1:0] addr_pipe  [0:S-1];

    assign valid_pipe[0] = wr_valid;
    assign first_pipe[0] = first_k_tile;
    assign last_pipe[0]  = last_k_tile;
    assign addr_pipe[0]  = wr_addr;

    // De-skew shift registers for columns 1 .. S-1
    genvar c;
    generate
        for (c = 1; c < S; c++) begin : gen_deskew_pipe
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    valid_pipe[c] <= 1'b0;
                    first_pipe[c] <= 1'b0;
                    last_pipe[c]  <= 1'b0;
                    addr_pipe[c]  <= '0;
                end else begin
                    valid_pipe[c] <= valid_pipe[c-1];
                    first_pipe[c] <= first_pipe[c-1];
                    last_pipe[c]  <= last_pipe[c-1];
                    addr_pipe[c]  <= addr_pipe[c-1];
                end
            end
        end
    endgenerate

    // Per-column read-add-write datapath & output drain read
    genvar j;
    generate
        for (j = 0; j < S; j++) begin : gen_col_bank
            logic signed [ACC_W-1:0] base_val;
            logic signed [ACC_W-1:0] next_val;

            // Select starting value:
            // - On the first K-tile, fold in the bias (eliminates clear pass).
            // - Otherwise, read the existing partial sum from LUTRAM.
            always_comb begin
                if (first_pipe[j]) begin
                    base_val = bias_in[j];
                end else begin 
                    base_val = mem[j][addr_pipe[j]];
                end

                // Sign-extend psum_in[j] to ACC_W and add
                next_val = base_val + {{(ACC_W-PSUM_W){psum_in[j][PSUM_W-1]}}, psum_in[j]};
            end

            // Synchronous write back to column j's LUTRAM
            always_ff @(posedge clk) begin
                if (valid_pipe[j]) begin
                    mem[j][addr_pipe[j]] <= next_val;
                end
            end

            // Independent read port for the output stage
            assign out_rd_data[j] = mem[j][out_rd_addr];
        end
    endgenerate

endmodule