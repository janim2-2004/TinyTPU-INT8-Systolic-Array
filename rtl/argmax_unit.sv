// Argmax over the layer-2 logits, one drained word (S lanes) per cycle.
//
// The drain delivers output tile 0 for all B images, then output tile 1, and so on. So each image keeps a
// running best (value and global class index) that is merged tile by tile:
//   * lanes whose global index is >= N2 are padding and are never candidates
//   * strictly greater replaces, so ties go to the lowest index (lower lanes first, earlier tiles first)
//   * after the last tile the winning index is written out as the prediction
//
// Two stages: (1) reduce the S lanes of the incoming word, register; (2) merge with the stored best.
// TODO (timing): the S-lane reduction is combinational. If 100 MHz timing fails on it, register after
// each comparison level.

module argmax_unit #(
    parameter int S     = 8,
    parameter int B     = 64,
    parameter int N2    = 10,
    parameter int ACC_W = 32,
    parameter int NT_W  = 1,                         // width of the nt input: match the sequencer's NT_W
    parameter int N2T   = (N2 + S - 1) / S,
    parameter int M_W   = (B > 1) ? $clog2(B) : 1,
    parameter int IDX_W = $clog2(N2T * S)
)(
    input  logic                           clk,
    input  logic                           rst_n,
    input  logic                           valid,    // a drained layer-2 word is on data
    input  logic [NT_W-1:0]                nt,
    input  logic [M_W-1:0]                 m,
    input  logic signed [S-1:0][ACC_W-1:0] data,

    output logic                           pred_we,
    output logic [M_W-1:0]                 pred_addr,
    output logic [IDX_W-1:0]               pred_val,
    output logic                           last      // pulse, one cycle after the final prediction is written
);

    // ---------------------------------------------------------------- stage 1: best lane of this word
    logic signed [ACC_W-1:0] lane_val;
    logic [IDX_W-1:0]        lane_idx;
    logic                    lane_any;

    always_comb begin
        logic signed [ACC_W-1:0] d;
        lane_val = '0;
        lane_idx = '0;
        lane_any = 1'b0;
        for (int l = 0; l < S; l++) begin
            d = data[l];
            if ((32'(nt) * S + l) < N2) begin
                if (!lane_any || d > lane_val) begin
                    lane_val = d;
                    lane_idx = IDX_W'(32'(nt) * S + l);
                    lane_any = 1'b1;
                end
            end
        end
    end

    logic                    v1, any1;
    logic [NT_W-1:0]         nt1;
    logic [M_W-1:0]          m1;
    logic signed [ACC_W-1:0] val1;
    logic [IDX_W-1:0]        idx1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0;  any1 <= 1'b0;  nt1 <= '0;  m1 <= '0;  val1 <= '0;  idx1 <= '0;
        end else begin
            v1 <= valid;  any1 <= lane_any;  nt1 <= nt;  m1 <= m;  val1 <= lane_val;  idx1 <= lane_idx;
        end
    end

    // ---------------------------------------------------------------- stage 2: merge with the stored best
    logic signed [ACC_W-1:0] best_val_mem [0:B-1];
    logic [IDX_W-1:0]        best_idx_mem [0:B-1];

    logic signed [ACC_W-1:0] stored_val, new_val;
    logic [IDX_W-1:0]        stored_idx, new_idx;
    logic                    is_last_tile;

    assign stored_val   = best_val_mem[m1];
    assign stored_idx   = best_idx_mem[m1];
    assign is_last_tile = (32'(nt1) == N2T - 1);

    always_comb begin
        new_val = stored_val;
        new_idx = stored_idx;
        if (v1 && any1 && (nt1 == 0 || val1 > stored_val)) begin
            new_val = val1;
            new_idx = idx1;
        end
    end

    always_ff @(posedge clk) begin
        if (v1) begin
            best_val_mem[m1] <= new_val;
            best_idx_mem[m1] <= new_idx;
        end
    end

    assign pred_we   = v1 && is_last_tile;
    assign pred_addr = m1;
    assign pred_val  = new_idx;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) last <= 1'b0;
        else        last <= v1 && is_last_tile && (m1 == B - 1);
    end

endmodule
