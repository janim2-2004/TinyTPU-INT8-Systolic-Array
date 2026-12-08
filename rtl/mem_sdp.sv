// Generic simple dual-port RAM: one write port with byte enables, one read port, shared clock.
//
// Latency contract: an address presented with re high in cycle t gives data in cycle t + READ_LATENCY.
// Read-during-write to the SAME address returns the OLD data (read-first); the new data shows up on the
// next read. The sequencer should avoid that case, and a simulation-only warning flags it.
//   we[b] = 1 writes byte lane b (lane 0 = bits [7:0]).
//
// Vendor-neutral on purpose: Vivado infers block RAM with byte-write enables from this style, and the
// ASIC flow can replace this module without touching anything else.

module mem_sdp #(
  parameter int    WIDTH        = 64,       // multiple of 8
  parameter int    DEPTH        = 6272,
  parameter string INIT_FILE    = "",       // "" = start at zero
  parameter int    READ_LATENCY = 1,        // 1 or 2
  parameter int    ADDR_W       = $clog2(DEPTH),
  parameter int    BYTES        = WIDTH / 8
)(
  input  logic              clk,

  // write port
  input  logic [BYTES-1:0]  we,
  input  logic [ADDR_W-1:0] waddr,
  input  logic [WIDTH-1:0]  wdata,

  // read port
  input  logic              re,
  input  logic [ADDR_W-1:0] raddr,
  output logic [WIDTH-1:0]  rdata
);

  (* ram_style = "block" *) logic [WIDTH-1:0] mem [0:DEPTH-1];

  initial begin
    for (int i = 0; i < DEPTH; i++) mem[i] = '0;
    if (INIT_FILE != "") $readmemh(INIT_FILE, mem);
  end

  logic [WIDTH-1:0] r0, r1;

  always_ff @(posedge clk) begin
    for (int b = 0; b < BYTES; b++) begin
      if (we[b]) mem[waddr][8*b +: 8] <= wdata[8*b +: 8];
    end
    if (re) r0 <= mem[raddr];
  end

  generate
    if (READ_LATENCY == 1) begin : g_lat1
      assign rdata = r0;
    end else begin : g_lat2
      always_ff @(posedge clk) r1 <= r0;
      assign rdata = r1;
    end
  endgenerate

  // synthesis translate_off
  initial begin
    if (WIDTH % 8 != 0) $error("mem_sdp: WIDTH must be a multiple of 8");
    if (READ_LATENCY != 1 && READ_LATENCY != 2) $error("mem_sdp: READ_LATENCY must be 1 or 2");
  end
  always_ff @(posedge clk) begin
    if ((|we) && waddr >= DEPTH) $error("mem_sdp: write address %0d out of range (DEPTH = %0d)", waddr, DEPTH);
    if (re && raddr >= DEPTH)    $error("mem_sdp: read address %0d out of range (DEPTH = %0d)", raddr, DEPTH);
    if ((|we) && re && waddr == raddr) $warning("mem_sdp: read and write of address %0d in the same cycle (read returns old data)", waddr);
  end
  // synthesis translate_on

endmodule
