// ============================================================================
// tpu_core: the whole accelerator without any board I/O.
//   sequencer + weight ROM + bias ROM + input buffer + hidden buffer + activation skew + systolic array
//   + output stage (accumulator bank) + argmax + prediction memory.
//
// Use: write B images into the input buffer through the write port (word address = ktile*B + image,
// byte lane = pixel % S, value = pixel >> 1), pulse start, wait for done, read predictions.
//
// REQUIRES the output_stage patch: add the output  raw_rd_data  (the 32-bit accumulators, see
// docs in the chat message) so the logits can bypass requantization.
// ============================================================================

module tpu_core #(
    parameter int    S       = 8,
    parameter int    B       = 64,
    parameter int    K1      = 784,
    parameter int    N1      = 64,
    parameter int    N2      = 10,
    parameter int    MEM_LAT = 1,                 // read latency of every memory (1 or 2)
    parameter int    SHIFT   = 10,                // requantization shift n1 (from golden/params.json)
    parameter string W_INIT  = "w_S8.mem",        // packed weights (pack_mem.py)
    parameter string B_INIT  = "b_S8.mem",        // packed biases
    parameter string X_INIT  = "",                // optional packed input batch for simulation

    // ---- derived values (same formulas as the sequencer): do not override ----
    parameter int K1T         = (K1 + S - 1) / S,
    parameter int N1T         = (N1 + S - 1) / S,
    parameter int K2T         = N1T,
    parameter int N2T         = (N2 + S - 1) / S,
    parameter int TOTAL_TILES = N1T * K1T + N2T * K2T,
    parameter int MAXNT       = (N1T > N2T) ? N1T : N2T,
    parameter int NT_W        = (MAXNT > 1) ? $clog2(MAXNT) : 1,
    parameter int M_W         = (B > 1) ? $clog2(B) : 1,
    parameter int IN_ADDR_W   = $clog2(K1T * B),
    parameter int H_ADDR_W    = $clog2(N1T * B),
    parameter int W_ADDR_W    = $clog2(TOTAL_TILES * S),
    parameter int X_ADDR_W    = $clog2(K1T * B),
    parameter int B_ADDR_W    = $clog2(N1T + N2T),
    parameter int PSUM_W      = $clog2(S * 16384 + 1) + 1,
    parameter int PRED_W      = $clog2(N2T * S)
)(
    input  logic                  clk,
    input  logic                  rst_n,

    // input buffer write port (byte-lane enables, lane 0 = bits [7:0])
    input  logic [S-1:0]          in_we,
    input  logic [IN_ADDR_W-1:0]  in_waddr,
    input  logic [8*S-1:0]        in_wdata,

    // control
    input  logic                  start,          // pulse; ignored while busy
    output logic                  busy,
    output logic                  done,           // pulse when the last prediction has been written

    // predictions: two asynchronous read ports (bridge and display)
    input  logic [M_W-1:0]        pred_rd_addr_a,
    output logic [PRED_W-1:0]     pred_rd_data_a,
    input  logic [M_W-1:0]        pred_rd_addr_b,
    output logic [PRED_W-1:0]     pred_rd_data_b,

    // debug taps for testbenches (unused ports are removed in synthesis)
    output logic                           dbg_logit_valid,
    output logic [NT_W-1:0]                dbg_logit_nt,
    output logic [M_W-1:0]                 dbg_logit_m,
    output logic signed [S-1:0][31:0]      dbg_logit_data
);

    // ------------------------------------------------------------------ sequencer
    logic                  seq_start, seq_busy, seq_done;
    logic                  w_rd_en, shift_en, new_tile_in;
    logic [W_ADDR_W-1:0]   w_rd_addr;
    logic                  xin_rd_en, xh_rd_en, a_sel_hidden;
    logic [X_ADDR_W-1:0]   x_rd_addr;
    logic                  b_rd_en, b_load;
    logic [B_ADDR_W-1:0]   b_rd_addr;
    logic                  wr_valid, first_k_tile, last_k_tile;
    logic [M_W-1:0]        wr_addr, out_rd_addr;
    logic                  h_we;
    logic [H_ADDR_W-1:0]   h_waddr;
    logic                  logit_valid;
    logic [NT_W-1:0]       logit_nt;
    logic [M_W-1:0]        logit_m;

    logic core_busy, core_done;
    assign seq_start = start && !core_busy;

    sequencer #(
        .S(S), .B(B), .K1(K1), .N1(N1), .N2(N2), .MEM_LAT(MEM_LAT)
    ) seq (
        .clk(clk), .rst_n(rst_n), .start(seq_start), .busy(seq_busy), .done(seq_done),
        .w_rd_en(w_rd_en), .w_rd_addr(w_rd_addr), .shift_en(shift_en), .new_tile_in(new_tile_in),
        .xin_rd_en(xin_rd_en), .xh_rd_en(xh_rd_en), .x_rd_addr(x_rd_addr), .a_sel_hidden(a_sel_hidden),
        .b_rd_en(b_rd_en), .b_rd_addr(b_rd_addr), .b_load(b_load),
        .wr_valid(wr_valid), .first_k_tile(first_k_tile), .last_k_tile(last_k_tile), .wr_addr(wr_addr),
        .out_rd_addr(out_rd_addr), .h_we(h_we), .h_waddr(h_waddr),
        .logit_valid(logit_valid), .logit_nt(logit_nt), .logit_m(logit_m)
    );

    // ------------------------------------------------------------------ weights and biases
    logic [8*S-1:0]  w_word;
    logic [32*S-1:0] b_word, bias_hold;

    mem_rom #(
        .WIDTH(8*S), .DEPTH(TOTAL_TILES*S), .INIT_FILE(W_INIT), .READ_LATENCY(MEM_LAT), .USE_BRAM(1'b1)
    ) weight_rom (
        .clk(clk), .en(w_rd_en), .addr(w_rd_addr), .rdata(w_word)
    );

    mem_rom #(
        .WIDTH(32*S), .DEPTH(N1T+N2T), .INIT_FILE(B_INIT), .READ_LATENCY(MEM_LAT), .USE_BRAM(1'b0)
    ) bias_rom (
        .clk(clk), .en(b_rd_en), .addr(b_rd_addr), .rdata(b_word)
    );

    // the bias must stay stable for the whole first-K pass of an output tile
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)      bias_hold <= '0;
        else if (b_load) bias_hold <= b_word;
    end

    logic signed [S-1:0][31:0] bias_in;
    assign bias_in = bias_hold;

    // ------------------------------------------------------------------ activation memories
    logic [8*S-1:0] in_word, hid_word, a_word, hid_wdata;

    mem_sdp #(
        .WIDTH(8*S), .DEPTH(K1T*B), .INIT_FILE(X_INIT), .READ_LATENCY(MEM_LAT)
    ) in_buf (
        .clk(clk), .we(in_we), .waddr(in_waddr), .wdata(in_wdata),
        .re(xin_rd_en), .raddr(x_rd_addr), .rdata(in_word)
    );

    mem_sdp #(
        .WIDTH(8*S), .DEPTH(N1T*B), .INIT_FILE(""), .READ_LATENCY(MEM_LAT)
    ) hid_buf (
        .clk(clk), .we({S{h_we}}), .waddr(h_waddr), .wdata(hid_wdata),
        .re(xh_rd_en), .raddr(x_rd_addr[H_ADDR_W-1:0]), .rdata(hid_word)
    );

    assign a_word = a_sel_hidden ? hid_word : in_word;

    // ------------------------------------------------------------------ skew, array
    logic signed [7:0]        a_in_arr [S-1:0];
    logic signed [7:0]        w_in_arr [S-1:0];
    logic signed [PSUM_W-1:0] psum_top [S-1:0];
    logic signed [PSUM_W-1:0] psum_all [S-1:0][S-1:0];
    logic signed [S-1:0][PSUM_W-1:0] psum_bottom_row;

    act_skew #(.S(S), .DATA_W(8)) skew (
        .clk(clk), .rst_n(rst_n), .a_word(a_word), .a_skewed(a_in_arr)
    );

    genvar c;
    generate
        for (c = 0; c < S; c++) begin : g_lanes
            assign w_in_arr[c]         = w_word[8*c +: 8];
            assign psum_top[c]         = '0;                     // partial sums enter the top as zero
            assign psum_bottom_row[c]  = psum_all[S-1][c];       // bottom row feeds the accumulator bank
        end
    endgenerate

    systolic_array #(.S(S), .DATA_W(8), .PSUM_W(PSUM_W)) array (
        .clk(clk), .rst_n(rst_n), .new_tile_in(new_tile_in), .shift_en(shift_en),
        .a_in(a_in_arr), .w_in(w_in_arr), .psum_in(psum_top), .psum_out(psum_all)
    );

    // ------------------------------------------------------------------ output stage and argmax
    logic signed [S-1:0][7:0]  out_bytes;
    logic signed [S-1:0][31:0] raw_acc;

    output_stage #(
        .S(S), .B(B), .ADDR_W(M_W), .PSUM_W(PSUM_W), .ACC_W(32), .OUT_W(8), .SHIFT(SHIFT)
    ) ostage (
        .clk(clk), .rst_n(rst_n),
        .wr_valid(wr_valid), .first_k_tile(first_k_tile), .last_k_tile(last_k_tile), .wr_addr(wr_addr),
        .psum_in(psum_bottom_row), .bias_in(bias_in),
        .out_rd_addr(out_rd_addr), .out_rd_data(out_bytes), .raw_rd_data(raw_acc)
    );

    assign hid_wdata = out_bytes;

    logic                 pred_we;
    logic [M_W-1:0]       pred_addr;
    logic [PRED_W-1:0]    pred_val;

    argmax_unit #(
        .S(S), .B(B), .N2(N2), .ACC_W(32), .NT_W(NT_W)
    ) amax (
        .clk(clk), .rst_n(rst_n),
        .valid(logit_valid), .nt(logit_nt), .m(logit_m), .data(raw_acc),
        .pred_we(pred_we), .pred_addr(pred_addr), .pred_val(pred_val), .last(core_done)
    );

    // ------------------------------------------------------------------ prediction memory
    logic [PRED_W-1:0] pred_mem [0:B-1];
    initial begin
        for (int i = 0; i < B; i++) pred_mem[i] = '0;
    end
    always_ff @(posedge clk) begin
        if (pred_we) pred_mem[pred_addr] <= pred_val;
    end
    assign pred_rd_data_a = pred_mem[pred_rd_addr_a];
    assign pred_rd_data_b = pred_mem[pred_rd_addr_b];

    // ------------------------------------------------------------------ status
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)          core_busy <= 1'b0;
        else if (seq_start)  core_busy <= 1'b1;
        else if (core_done)  core_busy <= 1'b0;
    end
    assign busy = core_busy;
    assign done = core_done;

    // ------------------------------------------------------------------ debug taps
    assign dbg_logit_valid = logit_valid;
    assign dbg_logit_nt    = logit_nt;
    assign dbg_logit_m     = logit_m;
    assign dbg_logit_data  = raw_acc;

endmodule
