// UART receiver, 8N1, LSB first. rx must already be synchronized to clk (2 flip-flops in the top level).
// valid pulses for one cycle when data holds a new byte. Frames with a bad stop bit are dropped.

module uart_rx #(
    parameter int CLKS_PER_BIT = 868               // clock frequency / baud rate
)(
    input  logic       clk,
    input  logic       rst_n,
    input  logic       rx,
    output logic [7:0] data,
    output logic       valid
);

    typedef enum logic [1:0] {IDLE, START, DATA, STOP} state_t;
    state_t state;

    logic [$clog2(CLKS_PER_BIT)-1:0] cnt;
    logic [2:0]                      bit_idx;
    logic [7:0]                      shreg;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state   <= IDLE;
            cnt     <= '0;
            bit_idx <= '0;
            shreg   <= '0;
            data    <= '0;
            valid   <= 1'b0;
        end else begin
            valid <= 1'b0;
            case (state)
                IDLE: begin
                    if (!rx) begin                         // falling edge: start bit begins
                        cnt   <= '0;
                        state <= START;
                    end
                end
                START: begin
                    if (cnt == CLKS_PER_BIT/2 - 1) begin   // middle of the start bit
                        cnt <= '0;
                        if (!rx) begin
                            bit_idx <= '0;
                            state   <= DATA;
                        end else begin
                            state <= IDLE;                 // glitch, not a start bit
                        end
                    end else begin
                        cnt <= cnt + 1'b1;
                    end
                end
                DATA: begin
                    if (cnt == CLKS_PER_BIT - 1) begin     // middle of each data bit
                        cnt   <= '0;
                        shreg <= {rx, shreg[7:1]};
                        if (bit_idx == 3'd7) state <= STOP;
                        else                 bit_idx <= bit_idx + 1'b1;
                    end else begin
                        cnt <= cnt + 1'b1;
                    end
                end
                STOP: begin
                    if (cnt == CLKS_PER_BIT - 1) begin     // middle of the stop bit
                        cnt   <= '0;
                        state <= IDLE;
                        if (rx) begin
                            data  <= shreg;
                            valid <= 1'b1;
                        end
                    end else begin
                        cnt <= cnt + 1'b1;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end

endmodule
