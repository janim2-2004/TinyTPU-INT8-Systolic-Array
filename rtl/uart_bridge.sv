// UART command bridge between the PC and tpu_core.
//
// Protocol (all multi-byte fields big-endian, host to board unless stated):
//   'E' (0x45), x          echo test: the board replies with the single byte x
//   'L' (0x4C), m, p0..pK-1  load image m (0..B-1): K1 raw pixel bytes (0..255). The bridge halves each
//                          pixel (pixel >> 1) and writes it into the input buffer. No reply.
//   'G' (0x47)             run the batch. Ignored while the core is busy. When the core finishes the board
//                          replies with B prediction bytes (digit 0..9 per image index 0..B-1) followed by
//                          4 bytes: the number of clock cycles from start to done.
// Anything else received while idle is ignored.
//
// TODO: a timeout/error reply if the core never finishes, and an acknowledgement byte for 'L'.

module uart_bridge #(
    parameter int S         = 8,
    parameter int B         = 64,
    parameter int K1        = 784,
    parameter int K1T       = (K1 + S - 1) / S,
    parameter int KT_W      = (K1T > 1) ? $clog2(K1T) : 1,
    parameter int M_W       = (B > 1) ? $clog2(B) : 1,
    parameter int IN_ADDR_W = $clog2(K1T * B),
    parameter int PRED_W    = 4
)(
    input  logic                  clk,
    input  logic                  rst_n,

    // UART side
    input  logic [7:0]            rx_data,
    input  logic                  rx_valid,
    output logic [7:0]            tx_data,
    output logic                  tx_valid,
    input  logic                  tx_ready,

    // tpu_core side
    output logic [S-1:0]          in_we,
    output logic [IN_ADDR_W-1:0]  in_waddr,
    output logic [8*S-1:0]        in_wdata,
    output logic                  start,
    input  logic                  busy,
    input  logic                  done,
    output logic [M_W-1:0]        pred_rd_addr,
    input  logic [PRED_W-1:0]     pred_rd_data
);

    localparam logic [7:0] CMD_LOAD = 8'h4C;
    localparam logic [7:0] CMD_GO   = 8'h47;
    localparam logic [7:0] CMD_ECHO = 8'h45;

    typedef enum logic [3:0] {IDLE, L_IDX, L_PIX, ECHO_RX, ECHO_TX, GO_WAIT, SEND_PRED, SEND_CYC} state_t;
    state_t state;

    logic [M_W-1:0]             img;          // image being loaded
    logic [$clog2(S)-1:0]       lane_cnt;     // pixel % S
    logic [KT_W-1:0]            kt_cnt;       // pixel / S
    logic [$clog2(K1+1)-1:0]    p_cnt;        // pixels received so far
    logic [M_W-1:0]             idx;          // prediction being sent
    logic [31:0]                cyc_cnt, cyc_sh;
    logic [1:0]                 byte_cnt;
    logic [7:0]                 echo_byte;

    assign pred_rd_addr = idx;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= IDLE;
            img       <= '0;
            lane_cnt  <= '0;
            kt_cnt    <= '0;
            p_cnt     <= '0;
            idx       <= '0;
            cyc_cnt   <= '0;
            cyc_sh    <= '0;
            byte_cnt  <= '0;
            echo_byte <= '0;
            tx_data   <= '0;
            tx_valid  <= 1'b0;
            in_we     <= '0;
            in_waddr  <= '0;
            in_wdata  <= '0;
            start     <= 1'b0;
        end else begin
            in_we <= '0;                 // single-cycle write strobe
            start <= 1'b0;               // single-cycle start pulse

            case (state)
                IDLE: begin
                    if (rx_valid) begin
                        case (rx_data)
                            CMD_LOAD: state <= L_IDX;
                            CMD_ECHO: state <= ECHO_RX;
                            CMD_GO: begin
                                if (!busy) begin
                                    start   <= 1'b1;
                                    cyc_cnt <= '0;
                                    state   <= GO_WAIT;
                                end
                            end
                            default: ;
                        endcase
                    end
                end

                // ---- image load: index byte, then K1 pixel bytes
                L_IDX: begin
                    if (rx_valid) begin
                        img      <= rx_data[M_W-1:0];
                        lane_cnt <= '0;
                        kt_cnt   <= '0;
                        p_cnt    <= '0;
                        state    <= L_PIX;
                    end
                end
                L_PIX: begin
                    if (rx_valid) begin
                        in_we    <= S'(1) << lane_cnt;                          // one byte lane
                        in_waddr <= IN_ADDR_W'(32'(kt_cnt) * B + 32'(img));      // K-tile-major layout
                        in_wdata <= {S{1'b0, rx_data[7:1]}};                     // pixel >> 1 in every lane
                        if (p_cnt == K1 - 1) begin
                            state <= IDLE;
                        end else begin
                            p_cnt <= p_cnt + 1'b1;
                            if (lane_cnt == S - 1) begin
                                lane_cnt <= '0;
                                kt_cnt   <= kt_cnt + 1'b1;
                            end else begin
                                lane_cnt <= lane_cnt + 1'b1;
                            end
                        end
                    end
                end

                // ---- echo test
                ECHO_RX: begin
                    if (rx_valid) begin
                        echo_byte <= rx_data;
                        state     <= ECHO_TX;
                    end
                end
                ECHO_TX: begin
                    if (!tx_valid) begin
                        tx_data  <= echo_byte;
                        tx_valid <= 1'b1;
                    end else if (tx_ready) begin
                        tx_valid <= 1'b0;
                        state    <= IDLE;
                    end
                end

                // ---- run, then reply
                GO_WAIT: begin
                    cyc_cnt <= cyc_cnt + 1'b1;
                    if (done) begin
                        idx   <= '0;
                        state <= SEND_PRED;
                    end
                end
                SEND_PRED: begin
                    if (!tx_valid) begin
                        tx_data  <= {{(8-PRED_W){1'b0}}, pred_rd_data};
                        tx_valid <= 1'b1;
                    end else if (tx_ready) begin
                        tx_valid <= 1'b0;
                        if (idx == B - 1) begin
                            idx      <= '0;
                            cyc_sh   <= cyc_cnt;
                            byte_cnt <= '0;
                            state    <= SEND_CYC;
                        end else begin
                            idx <= idx + 1'b1;
                        end
                    end
                end
                SEND_CYC: begin
                    if (!tx_valid) begin
                        tx_data  <= cyc_sh[31:24];
                        tx_valid <= 1'b1;
                    end else if (tx_ready) begin
                        tx_valid <= 1'b0;
                        cyc_sh   <= cyc_sh << 8;
                        if (byte_cnt == 2'd3) state <= IDLE;
                        else                  byte_cnt <= byte_cnt + 1'b1;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
