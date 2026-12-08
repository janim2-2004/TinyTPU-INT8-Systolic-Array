// Basys 3 top level: UART bridge + tpu_core + display. Port names match constraints/tinytpu_basys3.xdc.
//
//   RsRx --> 2FF sync --> uart_rx --> uart_bridge --> tpu_core
//   RsTx <-- uart_tx  <-- uart_bridge
//   switches sw[5:0] select an image index; its predicted digit shows on the rightmost 7-segment digit
//   once a batch has finished.  LEDs: 0 busy, 1 done (latched), 15 heartbeat, 13:8 selected image index.
//
// Add golden/packed/w_S8.mem and b_S8.mem to the Vivado project (design sources) so synthesis can
// initialize the ROMs. If timing at 100 MHz fails, see the argmax_unit TODO first.

module tpu_board_top #(
    parameter int    CLK_HZ = 100_000_000,
    parameter int    BAUD   = 115_200,
    parameter int    S      = 8,
    parameter int    B      = 64,
    parameter int    K1     = 784,
    parameter int    N1     = 64,
    parameter int    N2     = 10,
    parameter int    SHIFT  = 10,                  // n1 from golden/params.json
    parameter string W_INIT = "w_S8.mem",
    parameter string B_INIT = "b_S8.mem"
)(
    input  logic        clk,
    input  logic        btnC,                      // reset, active high
    input  logic [15:0] sw,
    output logic [15:0] led,
    output logic [6:0]  seg,                       // active low
    output logic        dp,
    output logic [3:0]  an,
    input  logic        RsRx,
    output logic        RsTx
);

    localparam int CLKS_PER_BIT = CLK_HZ / BAUD;
    localparam int K1T       = (K1 + S - 1) / S;
    localparam int N2T       = (N2 + S - 1) / S;
    localparam int M_W       = (B > 1) ? $clog2(B) : 1;
    localparam int IN_ADDR_W = $clog2(K1T * B);
    localparam int PRED_W    = $clog2(N2T * S);

    // ---------------------------------------------------------------- reset and input synchronizers
    (* ASYNC_REG = "TRUE" *) logic [1:0] rst_sync;
    logic rst_n;
    always_ff @(posedge clk or posedge btnC) begin
        if (btnC) rst_sync <= 2'b00;
        else      rst_sync <= {rst_sync[0], 1'b1};
    end
    assign rst_n = rst_sync[1];

    (* ASYNC_REG = "TRUE" *) logic [1:0] rx_sync;
    always_ff @(posedge clk) begin
        if (!rst_n) rx_sync <= 2'b11;
        else        rx_sync <= {rx_sync[0], RsRx};
    end

    // ---------------------------------------------------------------- UART and bridge
    logic [7:0] rx_data, tx_data;
    logic       rx_valid, tx_valid, tx_ready;

    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk(clk), .rst_n(rst_n), .rx(rx_sync[1]), .data(rx_data), .valid(rx_valid)
    );
    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (
        .clk(clk), .rst_n(rst_n), .data(tx_data), .valid(tx_valid), .ready(tx_ready), .tx(RsTx)
    );

    logic [S-1:0]          in_we;
    logic [IN_ADDR_W-1:0]  in_waddr;
    logic [8*S-1:0]        in_wdata;
    logic                  start, busy, done;
    logic [M_W-1:0]        pred_addr_a, pred_addr_b;
    logic [PRED_W-1:0]     pred_data_a, pred_data_b;

    uart_bridge #(.S(S), .B(B), .K1(K1), .PRED_W(PRED_W)) bridge (
        .clk(clk), .rst_n(rst_n),
        .rx_data(rx_data), .rx_valid(rx_valid),
        .tx_data(tx_data), .tx_valid(tx_valid), .tx_ready(tx_ready),
        .in_we(in_we), .in_waddr(in_waddr), .in_wdata(in_wdata),
        .start(start), .busy(busy), .done(done),
        .pred_rd_addr(pred_addr_a), .pred_rd_data(pred_data_a)
    );

    // ---------------------------------------------------------------- the accelerator
    tpu_core #(
        .S(S), .B(B), .K1(K1), .N1(N1), .N2(N2), .SHIFT(SHIFT), .W_INIT(W_INIT), .B_INIT(B_INIT)
    ) core (
        .clk(clk), .rst_n(rst_n),
        .in_we(in_we), .in_waddr(in_waddr), .in_wdata(in_wdata),
        .start(start), .busy(busy), .done(done),
        .pred_rd_addr_a(pred_addr_a), .pred_rd_data_a(pred_data_a),
        .pred_rd_addr_b(pred_addr_b), .pred_rd_data_b(pred_data_b),
        .dbg_logit_valid(), .dbg_logit_nt(), .dbg_logit_m(), .dbg_logit_data()
    );

    // ---------------------------------------------------------------- display and LEDs
    assign pred_addr_b = sw[M_W-1:0];

    logic done_latched;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)     done_latched <= 1'b0;
        else if (busy)  done_latched <= 1'b0;
        else if (done)  done_latched <= 1'b1;
    end

    logic [26:0] hb_cnt;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) hb_cnt <= '0;
        else        hb_cnt <= hb_cnt + 1'b1;
    end

    always_comb begin
        led       = '0;
        led[0]    = busy;
        led[1]    = done_latched;
        led[13:8] = sw[5:0];
        led[15]   = hb_cnt[26];
    end

    function automatic logic [6:0] seg_dec(input logic [3:0] d);      // {g,f,e,d,c,b,a}, active low
        case (d)
            4'd0: seg_dec = 7'b1000000;
            4'd1: seg_dec = 7'b1111001;
            4'd2: seg_dec = 7'b0100100;
            4'd3: seg_dec = 7'b0110000;
            4'd4: seg_dec = 7'b0011001;
            4'd5: seg_dec = 7'b0010010;
            4'd6: seg_dec = 7'b0000010;
            4'd7: seg_dec = 7'b1111000;
            4'd8: seg_dec = 7'b0000000;
            4'd9: seg_dec = 7'b0010000;
            default: seg_dec = 7'b0111111;                            // dash
        endcase
    endfunction

    assign seg = done_latched ? seg_dec(4'(pred_data_b)) : 7'b1111111;
    assign an  = 4'b1110;
    assign dp  = 1'b1;

endmodule
