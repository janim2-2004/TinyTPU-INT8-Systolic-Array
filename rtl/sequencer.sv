// ============================================================================
// Sequencer: every address and control strobe for one batch of inference.
//
// It owns no memories and no datapath. It only produces addresses and controls, so it can be tested
// without any memory. The top level wires these outputs to the weight ROM, the input and hidden
// buffers, the bias ROM, the systolic array, the accumulator bank, and the output stage.
//
// TIMING MODEL (verified against a cycle-level emulation for S = 4 and 8, MEM_LAT = 1 and 2)
//   One "tile pass" streams B activation words through the array. Passes run back to back, one every
//   PASS_LEN = max(B, 3*S-1) cycles. The counter p runs 0 .. PASS_LEN-1 within a pass, and p = 0 is
//   the cycle the first activation address (image 0) is issued.
//
//   p = 0 .. B-1     activation read address issued for image m = p (token created here)
//   p = 0            marker pulse created; delayed MEM_LAT so it meets image 0 at array row 0
//   p = 0, kt == 0   bias word read for this output tile
//   p = 2S-1 .. 3S-2 ROM read of the NEXT tile's weights, one array row per cycle, bottom row first;
//                    shift_en is that read enable delayed MEM_LAT, so it lines up with the data.
//                    (The commit wave of this pass ends 2S-2 cycles after the marker, so the shadow
//                    registers are free exactly at 2S-1, and the shifts finish before the next marker.)
//   token delay      MEM_LAT + S + 1   -> accumulator write of image m (column 0)
//   token delay      MEM_LAT + 2S + 1  -> drain read of image m (all columns complete)
//
//   Before the first pass, a PROLOGUE of S cycles reads tile 0's weights.
//   Memory contract: the weight ROM, input buffer, hidden buffer, and bias ROM must all use
//   READ_LATENCY = MEM_LAT.
//
// TODO (what is left to implement; each item is also marked where it belongs):
//   [TODO-1] Top level: instantiate mem_rom (weights, bias), mem_sdp (input buffer, hidden buffer),
//            act_skew, a bias holding register (load on b_load), and connect everything below.
//            Hidden buffer write data comes from the output stage; select the activation memory data
//            with a_sel_hidden (already aligned with the read data).
//   [TODO-2] Layer-2 logits: the output stage only exports requantized bytes. Add a raw 32-bit
//            accumulator bypass for logit_valid, then an argmax block (strictly-greater compare so
//            ties go to the lowest index, ignore lanes >= N2). 'done' should wait for argmax.
//   [TODO-3] Input fill path (UART -> input buffer, byte-enable writes) and the start handshake.
//   [TODO-4] Assertions: markers at least 3S-1 cycles apart; exactly one marker per tile pass and
//            TOTAL_TILES in total; shift_en never overlaps a commit wave; no accumulator address is
//            overwritten before its drain read; every memory address in range.
//   [TODO-5] Bias hazard if a layer ever has a single K-tile (the bias register could change while
//            the previous output tile is still being written). Not an issue for 784-64-10.
//   [TODO-6] Optional: separate token chains for the write and drain taps (saves flip-flops), a
//            second input buffer for double buffering, and an error flag for out-of-range counts.
// ============================================================================

module sequencer #(
    parameter int S       = 8,      // array dimension
    parameter int B       = 64,     // images per batch (must be >= S)
    parameter int K1      = 784,    // layer 1 inputs
    parameter int N1      = 64,     // layer 1 outputs = layer 2 inputs
    parameter int N2      = 10,     // layer 2 outputs
    parameter int MEM_LAT = 1,      // read latency of every memory (1 or 2)

    // ---- derived values: do not override ----
    parameter int K1T         = (K1 + S - 1) / S,
    parameter int N1T         = (N1 + S - 1) / S,
    parameter int K2T         = N1T,
    parameter int N2T         = (N2 + S - 1) / S,
    parameter int TOTAL_TILES = N1T * K1T + N2T * K2T,
    parameter int PASS_LEN    = (B > 3*S - 1) ? B : 3*S - 1,
    parameter int MAXKT       = (K1T > K2T) ? K1T : K2T,
    parameter int MAXNT       = (N1T > N2T) ? N1T : N2T,
    parameter int KT_W        = (MAXKT > 1) ? $clog2(MAXKT) : 1,
    parameter int NT_W        = (MAXNT > 1) ? $clog2(MAXNT) : 1,
    parameter int M_W         = (B > 1) ? $clog2(B) : 1,
    parameter int PASS_W      = $clog2(PASS_LEN),
    parameter int IDX_W       = $clog2(TOTAL_TILES + 1),
    parameter int W_ADDR_W    = $clog2(TOTAL_TILES * S),
    parameter int X_ADDR_W    = $clog2(K1T * B),
    parameter int H_ADDR_W    = $clog2(N1T * B),
    parameter int B_ADDR_W    = $clog2(N1T + N2T)
)(
    input  logic clk,
    input  logic rst_n,
    input  logic start,                       // pulse: run one batch (inputs already in the input buffer)
    output logic busy,
    output logic done,                        // pulse when the last logits have been drained (see TODO-2)

    // weight ROM (tile-major, bottom row first) and the array's shadow-weight shift chain
    output logic                 w_rd_en,
    output logic [W_ADDR_W-1:0]  w_rd_addr,
    output logic                 shift_en,    // aligned with the weight ROM read data
    output logic                 new_tile_in, // marker into the array, aligned with image 0 on row 0

    // activation memories: input buffer (layer 1) and hidden buffer (layer 2), same address
    output logic                 xin_rd_en,
    output logic                 xh_rd_en,
    output logic [X_ADDR_W-1:0]  x_rd_addr,
    output logic                 a_sel_hidden, // aligned with the read data: 1 = hidden buffer

    // bias ROM and the bias holding register
    output logic                 b_rd_en,
    output logic [B_ADDR_W-1:0]  b_rd_addr,
    output logic                 b_load,       // aligned with the bias data: load the holding register

    // accumulator bank write side (aligned to column 0; the bank skews the other columns itself)
    output logic                 wr_valid,
    output logic                 first_k_tile, // level, high for the B writes of a first-K pass
    output logic                 last_k_tile,  // level, high for the B writes of a last-K pass
    output logic [M_W-1:0]       wr_addr,      // image index m

    // drain: read finished sums, one image per cycle
    output logic [M_W-1:0]       out_rd_addr,
    output logic                 h_we,         // write layer-1 output into the hidden buffer
    output logic [H_ADDR_W-1:0]  h_waddr,
    output logic                 logit_valid,  // layer-2 sums are on the drain read data (TODO-2)
    output logic [NT_W-1:0]      logit_nt,
    output logic [M_W-1:0]       logit_m
);

    localparam int D1 = MEM_LAT + S + 1;       // token delay to the accumulator write
    localparam int D2 = MEM_LAT + 2*S + 1;     // token delay to the drain read

    // ------------------------------------------------------------------ state and counters
    typedef enum logic [1:0] {IDLE, PROLOGUE, RUN, FINISH} state_t;
    state_t state;

    logic                    layer;            // 0 = layer 1, 1 = layer 2
    logic [NT_W-1:0]         nt;               // output tile
    logic [KT_W-1:0]         kt;               // K tile
    logic [PASS_W-1:0]       p;                // cycle within the pass
    logic [IDX_W-1:0]        pidx;             // pass index 0 .. TOTAL_TILES-1 (= weight tile index)
    logic [$clog2(S+1)-1:0]  r_cnt;            // weight row counter, prologue only

    logic k_last, n_last, last_pass, has_next;
    assign k_last    = layer ? (kt == K2T-1) : (kt == K1T-1);
    assign n_last    = layer ? (nt == N2T-1) : (nt == N1T-1);
    assign last_pass = layer && n_last && k_last;
    assign has_next  = (pidx != TOTAL_TILES-1);

    // ------------------------------------------------------------------ token passed down the pipeline
    typedef struct packed {
        logic            valid;
        logic            first_k;
        logic            last_k;
        logic            layer;
        logic [NT_W-1:0] nt;
        logic [M_W-1:0]  m;
    } tok_t;

    tok_t tok_in;
    logic pass_start;

    // ------------------------------------------------------------------ issue-time outputs (combinational)
    always_comb begin
        w_rd_en    = 1'b0;
        w_rd_addr  = '0;
        xin_rd_en  = 1'b0;
        xh_rd_en   = 1'b0;
        x_rd_addr  = '0;
        b_rd_en    = 1'b0;
        b_rd_addr  = '0;
        pass_start = 1'b0;
        tok_in     = '0;

        case (state)
            PROLOGUE: begin
                // tile 0's S weight rows, bottom row first
                w_rd_en   = 1'b1;
                w_rd_addr = W_ADDR_W'(r_cnt);
            end
            RUN: begin
                pass_start = (p == 0);

                // activation word for image m = p of K tile kt
                if (p < B) begin
                    xin_rd_en      = !layer;
                    xh_rd_en       = layer;
                    x_rd_addr      = X_ADDR_W'(32'(kt) * B + 32'(p));
                    tok_in.valid   = 1'b1;
                    tok_in.first_k = (kt == 0);
                    tok_in.last_k  = k_last;
                    tok_in.layer   = layer;
                    tok_in.nt      = nt;
                    tok_in.m       = M_W'(p);
                end

                // prefetch the NEXT tile's weights into the shadow registers
                if (has_next && p >= 2*S-1 && p < 3*S-1) begin
                    w_rd_en   = 1'b1;
                    w_rd_addr = W_ADDR_W'((32'(pidx) + 1) * S + (32'(p) - (2*S-1)));
                end

                // bias word for this output tile (read once, at its first K tile)
                if (p == 0 && kt == 0) begin
                    b_rd_en   = 1'b1;
                    b_rd_addr = layer ? B_ADDR_W'(N1T + 32'(nt)) : B_ADDR_W'(nt);
                end
            end
            default: ;
        endcase
    end

    // ------------------------------------------------------------------ FSM
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            layer <= 1'b0;
            nt    <= '0;
            kt    <= '0;
            p     <= '0;
            pidx  <= '0;
            r_cnt <= '0;
            busy  <= 1'b0;
        end else begin
            case (state)
                IDLE: begin
                    if (start) begin
                        layer <= 1'b0;
                        nt    <= '0;
                        kt    <= '0;
                        p     <= '0;
                        pidx  <= '0;
                        r_cnt <= '0;
                        busy  <= 1'b1;
                        state <= PROLOGUE;
                    end
                end

                PROLOGUE: begin
                    if (r_cnt == S-1) begin
                        r_cnt <= '0;
                        state <= RUN;                 // pass 0 starts the cycle after the last weight read
                    end else begin
                        r_cnt <= r_cnt + 1'b1;
                    end
                end

                RUN: begin
                    if (p == PASS_LEN-1) begin
                        p <= '0;
                        if (last_pass) begin
                            state <= FINISH;
                        end else begin
                            pidx <= pidx + 1'b1;
                            if (k_last) begin
                                kt <= '0;
                                if (n_last) begin     // only reachable at the end of layer 1 here
                                    nt    <= '0;
                                    layer <= 1'b1;
                                end else begin
                                    nt <= nt + 1'b1;
                                end
                            end else begin
                                kt <= kt + 1'b1;
                            end
                        end
                    end else begin
                        p <= p + 1'b1;
                    end
                end

                FINISH: begin
                    // wait for the last logits to drain; the token pipeline keeps running
                    if (done) begin
                        busy  <= 1'b0;
                        state <= IDLE;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------ aligned controls (delayed MEM_LAT)
    // {marker, weight read enable, bias read enable, layer}: the first three line up with the data coming
    // back from the memories, the last selects which activation memory's data to use.
    logic [3:0] ctl_pipe [0:MEM_LAT-1];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < MEM_LAT; i++) ctl_pipe[i] <= '0;
        end else begin
            ctl_pipe[0] <= {pass_start, w_rd_en, b_rd_en, layer};
            for (int i = 1; i < MEM_LAT; i++) ctl_pipe[i] <= ctl_pipe[i-1];
        end
    end
    assign new_tile_in  = ctl_pipe[MEM_LAT-1][3];
    assign shift_en     = ctl_pipe[MEM_LAT-1][2];
    assign b_load       = ctl_pipe[MEM_LAT-1][1];
    assign a_sel_hidden = ctl_pipe[MEM_LAT-1][0];

    // ------------------------------------------------------------------ token pipeline and its two taps
    tok_t tok [0:D2-1];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < D2; i++) tok[i] <= '0;
        end else begin
            tok[0] <= tok_in;
            for (int i = 1; i < D2; i++) tok[i] <= tok[i-1];
        end
    end

    tok_t tok_wr, tok_dr;
    assign tok_wr = tok[D1-1];
    assign tok_dr = tok[D2-1];

    // accumulator bank write side
    assign wr_valid     = tok_wr.valid;
    assign first_k_tile = tok_wr.valid && tok_wr.first_k;
    assign last_k_tile  = tok_wr.valid && tok_wr.last_k;
    assign wr_addr      = tok_wr.m;

    // drain: only tokens of a last-K pass carry finished sums
    logic drain_v;
    assign drain_v     = tok_dr.valid && tok_dr.last_k;
    assign out_rd_addr = tok_dr.m;
    assign h_we        = drain_v && !tok_dr.layer;
    assign h_waddr     = H_ADDR_W'(32'(tok_dr.nt) * B + 32'(tok_dr.m));
    assign logit_valid = drain_v && tok_dr.layer;
    assign logit_nt    = tok_dr.nt;
    assign logit_m     = tok_dr.m;

    // done: the very last image of the very last output tile has been drained
    // TODO-2: delay this until the argmax result for that image has been written.
    logic last_drain;
    assign last_drain = logit_valid && (tok_dr.nt == N2T-1) && (tok_dr.m == B-1);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) done <= 1'b0;
        else        done <= last_drain;
    end

    // synthesis translate_off
    initial begin
        if (MEM_LAT < 1 || MEM_LAT > 2) $error("sequencer: MEM_LAT must be 1 or 2");
        if (B < S)                      $error("sequencer: B must be >= S (accumulator drain hazard)");
    end
    // synthesis translate_on

endmodule
