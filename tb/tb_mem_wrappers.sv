// Self-checking testbench for mem_sdp and mem_rom.   Prints one PASS or FAIL line at the end.
//
// Run twice, once per latency:      xelab tb_mem_wrappers -generic_top "LAT=1" ...   and   -generic_top "LAT=2"
// ROM_FILE / ROM_DEPTH default to the packed weight image (6400 words at S = 8, B = 64). If the simulator
// cannot find the file, pass an absolute path:   -generic_top "ROM_FILE=C:/path/TinyTPU/golden/packed/w_S8.mem"

module tb_mem_wrappers #(
  parameter int    LAT       = 1,
  parameter string ROM_FILE  = "w_S8.mem",
  parameter int    ROM_DEPTH = 6400
);

  localparam int W      = 64;
  localparam int BYTES  = W / 8;
  localparam int DEPTH  = 64;
  localparam int AW     = $clog2(DEPTH);
  localparam int ROM_AW = $clog2(ROM_DEPTH);

  logic clk = 1'b0;
  always #5 clk = ~clk;

  int errors = 0;
  task automatic fail(input string msg);
    errors++;
    if (errors <= 10) $display("  ERROR: %s", msg);
  endtask

  // ---------------------------------------------------------------- RAM under test
  logic [BYTES-1:0] we;
  logic [AW-1:0]    waddr, raddr;
  logic [W-1:0]     wdata, rdata;
  logic             re;

  mem_sdp #(.WIDTH(W), .DEPTH(DEPTH), .READ_LATENCY(LAT)) ram (
    .clk(clk), .we(we), .waddr(waddr), .wdata(wdata), .re(re), .raddr(raddr), .rdata(rdata)
  );

  // ---------------------------------------------------------------- ROM under test
  logic                rom_en;
  logic [ROM_AW-1:0]   rom_addr;
  logic [W-1:0]        rom_data;
  logic [W-1:0]        rom_ref [0:ROM_DEPTH-1];

  mem_rom #(.WIDTH(W), .DEPTH(ROM_DEPTH), .INIT_FILE(ROM_FILE), .READ_LATENCY(LAT)) rom (
    .clk(clk), .en(rom_en), .addr(rom_addr), .rdata(rom_data)
  );
  initial $readmemh(ROM_FILE, rom_ref);

  // Everything is driven 1 ns after a clock edge and sampled 1 ns after a clock edge.
  task automatic tick();
    @(posedge clk); #1;
  endtask

  task automatic wr(input int a, input logic [W-1:0] d, input logic [BYTES-1:0] be);
    waddr = a; wdata = d; we = be;
    tick();
    we = '0;
  endtask

  // single read: returns the data once it is due
  task automatic rd(input int a, output logic [W-1:0] d);
    raddr = a; re = 1'b1;
    tick();
    re = 1'b0;
    repeat (LAT - 1) tick();
    d = rdata;
  endtask

  function automatic logic [W-1:0] pattern(input int a);
    return {32'hA5A50000 + a[15:0], 32'h0F0F0000 ^ (a * 32'h01010101)};
  endfunction

  logic [W-1:0] got;

  initial begin
    we = '0; waddr = '0; wdata = '0; re = 1'b0; raddr = '0; rom_en = 1'b0; rom_addr = '0;
    repeat (3) @(posedge clk);
    #1;

    // 1. write every word, read every word back one at a time
    for (int a = 0; a < DEPTH; a++) wr(a, pattern(a), '1);
    for (int a = 0; a < DEPTH; a++) begin
      rd(a, got);
      if (got !== pattern(a)) fail($sformatf("RAM readback addr %0d: got %h expected %h", a, got, pattern(a)));
    end

    // 2. streaming reads, one new address every cycle: data must arrive exactly LAT cycles later
    for (int i = 0; i < DEPTH + LAT; i++) begin
      raddr = i % DEPTH; re = 1'b1;
      tick();
      if (i >= LAT - 1 && i - (LAT - 1) < DEPTH) begin
        if (rdata !== pattern(i - (LAT - 1)))
          fail($sformatf("RAM streaming latency: cycle %0d got %h expected %h", i, rdata, pattern(i - (LAT - 1))));
      end
    end
    re = 1'b0;

    // 3. byte enables: only lanes 0 and 2 change
    wr(5, 64'hFFFF_FFFF_FFFF_FFFF, '1);
    wr(5, 64'h0000_0000_0000_0000, 8'b0000_0101);
    rd(5, got);
    if (got !== 64'hFFFF_FFFF_FF00_FF00) fail($sformatf("RAM byte enables: got %h", got));

    // 4. read during write of the same address returns the OLD data, then the new data on the next read
    wr(7, 64'h1111_1111_1111_1111, '1);
    waddr = 7; wdata = 64'h2222_2222_2222_2222; we = '1; raddr = 7; re = 1'b1;
    tick();
    we = '0; re = 1'b0;
    repeat (LAT - 1) tick();
    if (rdata !== 64'h1111_1111_1111_1111) fail($sformatf("RAM read-during-write: got %h expected old data", rdata));
    rd(7, got);
    if (got !== 64'h2222_2222_2222_2222) fail($sformatf("RAM after write: got %h", got));

    // 5. the first read stage holds its value while re is low
    rd(3, got);
    repeat (4) tick();
    if (rdata !== pattern(3)) fail($sformatf("RAM output did not hold with re low: got %h", rdata));

    // 6. ROM contents match the file, streaming one address per cycle with exact latency
    for (int i = 0; i < ROM_DEPTH + LAT; i++) begin
      rom_addr = i % ROM_DEPTH; rom_en = 1'b1;
      tick();
      if (i >= LAT - 1 && i - (LAT - 1) < ROM_DEPTH) begin
        if (rom_data !== rom_ref[i - (LAT - 1)])
          fail($sformatf("ROM word %0d: got %h expected %h (file not found or not initialized?)",
                         i - (LAT - 1), rom_data, rom_ref[i - (LAT - 1)]));
      end
    end
    rom_en = 1'b0;
    if (^rom_ref[0] === 1'bx) fail("ROM reference file did not load: check ROM_FILE path");

    if (errors == 0) $display("PASS: tb_mem_wrappers (LAT=%0d)", LAT);
    else             $display("FAIL: tb_mem_wrappers (LAT=%0d), %0d errors", LAT, errors);
    $finish;
  end

endmodule
