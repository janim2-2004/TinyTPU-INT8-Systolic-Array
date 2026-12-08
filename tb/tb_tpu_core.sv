// End-to-end self-checking testbench for tpu_core against the Python golden files.
//
// Needs these files from the Python flow (run run_all.py, then pack_mem.py --S 8). Add them to the Vivado
// project as SIMULATION sources (or pass absolute paths in the parameters below):
//   golden/packed/w_S8.mem  b_S8.mem  x_S8.mem  exp_h1_S8.mem  exp_acc2_S8.mem      golden/exp_pred.mem
//
// What it checks:
//   1. fills the input buffer through the byte-enable write port, starts the core, waits for done
//   2. every layer-2 logit word the drain delivers, against exp_acc2   (catches array/bank/bias/skew/sequencer bugs)
//   3. the whole hidden buffer against exp_h1                          (catches output-stage/requant bugs)
//   4. all B predictions against exp_pred                               (catches argmax/pred memory bugs)
// Prints one PASS or FAIL line and the cycle count from start to done.

module tb_tpu_core #(
    parameter int    S       = 8,
    parameter int    B       = 64,
    parameter int    K1      = 784,
    parameter int    N1      = 64,
    parameter int    N2      = 10,
    parameter int    MEM_LAT = 1,
    parameter int    SHIFT   = 10,                       // n1 from golden/params.json
    parameter string W_FILE  = "w_S8.mem",
    parameter string B_FILE  = "b_S8.mem",
    parameter string X_FILE  = "x_S8.mem",
    parameter string H_FILE  = "exp_h1_S8.mem",
    parameter string A2_FILE = "exp_acc2_S8.mem",
    parameter string P_FILE  = "exp_pred.mem"
);

    localparam int K1T       = (K1 + S - 1) / S;
    localparam int N1T       = (N1 + S - 1) / S;
    localparam int N2T       = (N2 + S - 1) / S;
    localparam int TOTAL     = N1T * K1T + N2T * N1T;
    localparam int PASS_LEN  = (B > 3*S - 1) ? B : 3*S - 1;
    localparam int MAXNT     = (N1T > N2T) ? N1T : N2T;
    localparam int NT_W      = (MAXNT > 1) ? $clog2(MAXNT) : 1;
    localparam int M_W       = (B > 1) ? $clog2(B) : 1;
    localparam int IN_ADDR_W = $clog2(K1T * B);
    localparam int PRED_W    = $clog2(N2T * S);

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic                  rst_n;
    logic [S-1:0]          in_we;
    logic [IN_ADDR_W-1:0]  in_waddr;
    logic [8*S-1:0]        in_wdata;
    logic                  start, busy, done;
    logic [M_W-1:0]        pa, pb;
    logic [PRED_W-1:0]     pda, pdb;
    logic                  dbg_valid;
    logic [NT_W-1:0]       dbg_nt;
    logic [M_W-1:0]        dbg_m;
    logic signed [S-1:0][31:0] dbg_data;

    tpu_core #(
        .S(S), .B(B), .K1(K1), .N1(N1), .N2(N2), .MEM_LAT(MEM_LAT), .SHIFT(SHIFT),
        .W_INIT(W_FILE), .B_INIT(B_FILE)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .in_we(in_we), .in_waddr(in_waddr), .in_wdata(in_wdata),
        .start(start), .busy(busy), .done(done),
        .pred_rd_addr_a(pa), .pred_rd_data_a(pda), .pred_rd_addr_b(pb), .pred_rd_data_b(pdb),
        .dbg_logit_valid(dbg_valid), .dbg_logit_nt(dbg_nt), .dbg_logit_m(dbg_m), .dbg_logit_data(dbg_data)
    );

    // ---------------------------------------------------------------- reference data
    logic [8*S-1:0]  xmem   [0:K1T*B-1];
    logic [8*S-1:0]  hmem   [0:N1T*B-1];
    logic [32*S-1:0] a2mem  [0:N2T*B-1];
    logic [7:0]      pmem   [0:B-1];

    int errors = 0;
    task automatic fail(input string msg);
        errors++;
        if (errors <= 12) $display("  ERROR: %s", msg);
    endtask

    task automatic tick();
        @(posedge clk); #1;
    endtask

    // ---------------------------------------------------------------- logit monitor (every drained layer-2 word)
    int n_logits = 0;
    always @(posedge clk) begin
        if (dbg_valid) begin
            int idx;
            idx = dbg_nt * B + dbg_m;
            n_logits++;
            if (dbg_data !== a2mem[idx])
                fail($sformatf("logit word nt=%0d m=%0d: got %h expected %h", dbg_nt, dbg_m, dbg_data, a2mem[idx]));
        end
    end

    // ---------------------------------------------------------------- test
    int cycles;
    int limit;

    initial begin
        rst_n = 1'b0; start = 1'b0; in_we = '0; in_waddr = '0; in_wdata = '0; pa = '0; pb = '0;

        $readmemh(X_FILE,  xmem);
        $readmemh(H_FILE,  hmem);
        $readmemh(A2_FILE, a2mem);
        $readmemh(P_FILE,  pmem);
        if (^xmem[0] === 1'bx || ^hmem[0] === 1'bx || ^a2mem[0] === 1'bx || ^pmem[0] === 1'bx) begin
            $display("FAIL: reference files did not load (add them to the project or use absolute paths)");
            $finish;
        end
        if (^dut.weight_rom.g_block.mem[0] === 1'bx) begin
            $display("FAIL: weight ROM did not initialize (W_FILE path?)");
            $finish;
        end

        repeat (4) @(posedge clk);
        #1 rst_n = 1'b1;
        repeat (2) tick();

        // 1. fill the input buffer through the write port
        for (int i = 0; i < K1T * B; i++) begin
            in_we = '1; in_waddr = i; in_wdata = xmem[i];
            tick();
        end
        in_we = '0;
        tick();

        // 2. run
        start = 1'b1; tick(); start = 1'b0;
        cycles = 0;
        limit  = 2 * (S + TOTAL * PASS_LEN + 500);
        while (!done && cycles < limit) begin
            tick();
            cycles++;
        end
        if (!done) fail($sformatf("timeout: done never rose after %0d cycles", limit));
        repeat (3) tick();

        // 3. checks
        if (n_logits != N2T * B) fail($sformatf("expected %0d drained logit words, saw %0d", N2T * B, n_logits));
        for (int i = 0; i < N1T * B; i++) begin
            if (dut.hid_buf.mem[i] !== hmem[i])
                fail($sformatf("hidden buffer word %0d (ktile %0d, image %0d): got %h expected %h",
                               i, i / B, i % B, dut.hid_buf.mem[i], hmem[i]));
        end
        for (int m = 0; m < B; m++) begin
            pa = m; #1;
            if (pda !== pmem[m][PRED_W-1:0])
                fail($sformatf("prediction image %0d: got %0d expected %0d", m, pda, pmem[m]));
        end
        if (busy) fail("busy still high after done");

        if (errors == 0) $display("PASS: tb_tpu_core, %0d images, %0d cycles from start to done", B, cycles);
        else             $display("FAIL: tb_tpu_core, %0d errors", errors);
        $finish;
    end

endmodule
