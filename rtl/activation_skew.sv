// Activation skew: lane k is delayed by k clock cycles, lane 0 passes straight through.
// Row k of the array must see image m's activation k cycles after row 0 does.
//
// a_word packs one activation per lane, lane 0 in bits [DATA_W-1:0].

module act_skew #(
    parameter int S      = 8,
    parameter int DATA_W = 8
)(
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic [S*DATA_W-1:0]      a_word,
    output logic signed [DATA_W-1:0] a_skewed [S-1:0]   // connect to systolic_array a_in
);

    genvar k;
    generate
        for (k = 0; k < S; k++) begin : g_lane
            if (k == 0) begin : g_none
                assign a_skewed[k] = a_word[k*DATA_W +: DATA_W];
            end else begin : g_delay
                logic signed [DATA_W-1:0] stage [0:k-1];      // exactly k registers
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        for (int i = 0; i < k; i++) stage[i] <= '0;
                    end else begin
                        stage[0] <= a_word[k*DATA_W +: DATA_W];
                        for (int i = 1; i < k; i++) stage[i] <= stage[i-1];
                    end
                end
                assign a_skewed[k] = stage[k-1];
            end
        end
    endgenerate

endmodule
