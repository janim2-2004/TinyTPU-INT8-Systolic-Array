// Generic synchronous ROM, initialized from a hex file ($readmemh format, one WIDTH-bit word per line).
//
// Latency contract: an address presented while en is high in cycle t gives data in cycle t + READ_LATENCY.
//   READ_LATENCY = 1 : data comes straight from the memory's read latch
//   READ_LATENCY = 2 : adds an output register (better timing; Vivado absorbs it into the block RAM)
// With en low the first stage holds its value. The second stage is free-running, so the data for a given
// address always arrives exactly READ_LATENCY cycles later, and the sequencer tracks validity.
//
// Vendor-neutral on purpose: Vivado infers block RAM (or LUT ROM) from this style, and the ASIC flow can
// replace this module without touching anything else.

module mem_rom #(
  parameter int    WIDTH        = 64,
  parameter int    DEPTH        = 6400,
  parameter string INIT_FILE    = "..\\golden\\packed\\w_S8.mem",       // must be set; the ROM is useless without contents
  parameter int    READ_LATENCY = 1,        // 1 or 2
  parameter bit    USE_BRAM     = 1'b1,     // 1 = block RAM, 0 = LUT ROM (use for tiny ROMs such as biases)
  parameter int    ADDR_W       = $clog2(DEPTH)
)(
  input  logic              clk,
  input  logic              en,
  input  logic [ADDR_W-1:0] addr,
  output logic [WIDTH-1:0]  rdata
);

  logic [WIDTH-1:0] r0, r1;

  generate
    if (USE_BRAM) begin : g_block
      (* rom_style = "block" *) logic [WIDTH-1:0] mem [0:DEPTH-1];
      initial begin
        if (INIT_FILE != "") $readmemh(INIT_FILE, mem);
      end
      always_ff @(posedge clk) begin
        if (en) r0 <= mem[addr];
      end
    end else begin : g_dist
      (* rom_style = "distributed" *) logic [WIDTH-1:0] mem [0:DEPTH-1];
      initial begin
        if (INIT_FILE != "") $readmemh(INIT_FILE, mem);
      end
      always_ff @(posedge clk) begin
        if (en) r0 <= mem[addr];
      end
    end

    if (READ_LATENCY == 1) begin : g_lat1
      assign rdata = r0;
    end else begin : g_lat2
      always_ff @(posedge clk) r1 <= r0;
      assign rdata = r1;
    end
  endgenerate

  // synthesis translate_off
  initial begin
    if (INIT_FILE == "") $error("mem_rom: INIT_FILE is empty, the ROM would contain nothing");
    if (READ_LATENCY != 1 && READ_LATENCY != 2) $error("mem_rom: READ_LATENCY must be 1 or 2");
  end
  always_ff @(posedge clk) begin
    if (en && addr >= DEPTH) $error("mem_rom: address %0d is out of range (DEPTH = %0d)", addr, DEPTH);
  end
  // synthesis translate_on

endmodule
