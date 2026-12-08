# TinyTPU

A small INT8 weight-stationary systolic-array accelerator that runs quantized MNIST digit inference, built for the Digilent Basys 3 (Artix-7 XC7A35T). The goal is a complete, measured design flow: parameterizable RTL, a bit-exact software reference, a UVM verification environment with a bug-injection study, FPGA implementation, and (stretch) an open-source ASIC flow.

> **Status: work in progress.** The software model, golden files, and the full RTL (compute core, sequencer, memories, argmax, UART bridge, and Basys 3 top level) are written. Simulation sign-off against the golden files, UVM verification, and FPGA implementation are still to come. Nothing in the hardware results section has been measured yet. See [Status](#status).

## Overview

- **Network:** 784 → 64 (ReLU) → 10, trained in floating point, quantized post-training to INT8 weights and activations with INT32 accumulation.
- **Software accuracy (full 10,000-image MNIST test set):** 97.30% float, 97.28% integer model, with the two agreeing on 99.74% of images.
- **Hardware:** an S×S array of INT8 multiply-accumulate processing elements (S = 4 for development, 8 for the demo), per-column accumulator memories, and an output stage that adds bias, requantizes, applies ReLU, and saturates. A hardware argmax unit turns the layer-2 logits into a predicted digit per image.
- **Dataflow:** weight-stationary. Each PE holds a shadow weight register, so the next tile's weights are shifted in while the current tile is still computing. Activations stream in from the left (skewed), partial sums flow down. Images are processed in batches (B = 64) so each weight tile is reused across the whole batch.
- **Control:** a single sequencer generates every address and strobe for a batch. It owns no memory and no datapath, so it can be tested on its own.
- **Demo:** images sent over UART from a PC, run as one batch of 64, predictions returned over UART and shown on the board's 7-segment display.
- **Verification (planned):** UVM 1.2 testbench with constrained-random stimulus, a scoreboard against a bit-exact reference, functional coverage, SVA assertions, and a bug-injection study (about ten planted bugs, with the catch rate reported).

```
  +------------------------------------------------------------+
  | sequencer: every address and strobe for one batch          |
  | (controls all of the blocks below; no data passes through) |
  +------------------------------------------------------------+
 
  PC --UART--> uart_rx --> uart_bridge --> input buffer
                                                |
                  weight ROM --> shadow --------+
                                 weights        |
                                                v
                                        activation skew
                                                |
                                                v
                                   S x S weight-stationary PE array
                                                |
                                                v
                                        accumulator bank
                                (B x S INT32, bias on first K-tile)
                                                |
                                                v
                                           output stage
                                (bias, requantize, ReLU, clamp)
                                       |                  |
                                layer 1|                  |layer 2
                                       v                  v
                                 hidden buffer         argmax unit
                            (feeds back into array)       |
                                                          v
  PC <--UART-- uart_tx <-- uart_bridge <------------ prediction memory
```

## Numeric specification

The executable reference is `model/intmodel.py`; the full decision table is in [`docs/spec.md`](docs/spec.md). In short:

| Item | Choice |
|---|---|
| Input | `pixel >> 1`, giving 0..127 (done by the UART bridge in hardware) |
| Weights / biases | INT8 symmetric (−127..127) / INT32 |
| Accumulator | 32-bit signed (worst case needs 25 bits) |
| Requantization | arithmetic right shift by `n1` (10 for the trained model), round to nearest (add 2^(n1−1) first), then ReLU and clamp to 0..127 |
| Final layer | no requantization; argmax on INT32 logits, ties to the lowest index, padded columns excluded |
| Tiling | N-tile outer, K-tile inner, zero-padded to multiples of S; accumulator bank holds B×S INT32 |

## Repository layout

| Path | Contents |
|---|---|
| `rtl/pe.sv`, `systolic_array.sv`, `activation_skew.sv` | Processing element (with shadow weight register), S×S array, input skew |
| `rtl/accum_bank.sv`, `output_stage.sv`, `argmax_unit.sv` | Per-column accumulators (LUTRAM), bias/requantize/ReLU/clamp, argmax over the 10 real logits |
| `rtl/sequencer.sv` | All addresses and control strobes for one batch of inference |
| `rtl/mem_rom.sv`, `mem_sdp.sv` | Weight/bias ROM and simple-dual-port RAM wrappers (read latency 1 or 2) |
| `rtl/tpu_core.sv` | The whole accelerator without board I/O: sequencer, memories, array, output stage, argmax, prediction memory |
| `rtl/uart_rx.sv`, `uart_tx.sv`, `uart_bridge.sv` | UART and the command bridge between the PC and `tpu_core` |
| `constraints/tpu_board_top.sv` | Basys 3 top level (`tpu_board_top`): UART, `tpu_core`, switches, LEDs, 7-segment display |
| `constraints/tinytpu_basys3.xdc` | Basys 3 pin and clock constraints (port names must match the top level) |
| `tb/` | `tb_tpu_core` (end-to-end against the golden files), `tb_mem_wrappers`; UVM environment planned |
| `model/` | NumPy training, quantization, bit-exact integer model, cycle-level array model, performance model, golden-file packer and random-case generators |
| `docs/spec.md` | Numeric and interface specification |
| `scripts/` | Vivado project creation and FPGA build/report scripts |
| `checks/xsim_capability/` | Small testbenches that check which features the Vivado simulator supports |

`golden/`, `golden_random/`, `build/`, `model/data/`, and `model/artifacts/` are git-ignored and are regenerated by the steps below.

## Getting started

**1. Software model and golden files** (Python with NumPy; scikit-learn is only needed for the offline `digits` stand-in dataset):

```
pip install -r model/requirements.txt
python model/check_model.py                  # model self-checks
python model/run_all.py --dataset mnist      # train, quantize, write golden/ (downloads MNIST)
python model/pack_mem.py --golden golden --S 8   # wide-word memory images in golden/packed/
python model/gen_random.py --seeds 50        # random verification cases
python model/perf_model.py                   # analytical performance table
```

`run_all.py` writes `n1` (the requantization shift) to `golden/params.json`; the RTL parameter `SHIFT` must match it (currently 10).

**2. Simulation** (Vivado xsim). Add the RTL and testbenches, plus these files as simulation sources (or pass absolute paths through the testbench parameters): `golden/packed/w_S8.mem`, `b_S8.mem`, `x_S8.mem`, `exp_h1_S8.mem`, `exp_acc2_S8.mem`, and `golden/exp_pred.mem`.

- `tb_tpu_core` fills the input buffer, runs a batch, and checks every layer-2 logit word, the whole hidden buffer, and all 64 predictions against the golden files. It prints one PASS or FAIL line plus the cycle count from start to done.
- `tb_mem_wrappers` checks the ROM and RAM wrappers; run it once with `LAT=1` and once with `LAT=2`.

**3. Vivado project and FPGA build** (run from a Vivado shell, or `source` the scripts in the Vivado Tcl console):

```
vivado -mode batch -source scripts/create_vivado_project.tcl
vivado -mode batch -source scripts/build_fpga.tcl
```

Before the first build:

- In `scripts/create_vivado_project.tcl`, set `top_rtl` to `tpu_board_top` (the script's default, `tpu_top`, does not exist) and make sure `constraints/tpu_board_top.sv` is added as a design source (the script only adds `rtl/` automatically).
- Add `golden/packed/w_S8.mem` and `b_S8.mem` as design sources so synthesis can initialize the ROMs. If they are missing, Vivado only warns and the weights are silently left uninitialized.

Both Vivado scripts are untested against a clean install by the author; read the console output on first run. The simulator capability checks live in `checks/xsim_capability/` (`run_checks.tcl` inside the Vivado Tcl shell, or the `.bat` / `.sh` scripts from a normal shell).

## UART protocol

The board runs at 115,200 baud. All multi-byte fields are big-endian.

| Command | Bytes from PC | Board reply |
|---|---|---|
| Echo test | `'E'` (0x45), `x` | the single byte `x` |
| Load image | `'L'` (0x4C), `m`, then 784 raw pixel bytes (0..255) | none. The bridge halves each pixel and writes it to input-buffer slot `m` (0..63) |
| Run batch | `'G'` (0x47) | 64 prediction bytes (digit 0..9 per image), then 4 bytes giving the clock cycles from start to done. Ignored while the core is busy |

On the board, switches `sw[5:0]` select an image index and its predicted digit shows on the rightmost 7-segment digit once a batch has finished. LEDs: 0 busy, 1 done (latched), 13:8 selected index, 15 heartbeat. A host-side script for the demo is not included yet; `golden/test_pred_int.txt` and `golden/test_labels.txt` hold the integer-model prediction and the label for every test image to compare against.

## Status

| Component | State |
|---|---|
| Software model, golden files, random cases, performance model | Implemented |
| Numeric spec and tool setup (Vivado scripts, xsim capability check) | Done |
| PE, systolic array, activation skew, accumulator bank, output stage | Written |
| Sequencer, ROM/RAM wrappers, argmax unit, `tpu_core` integration | Written |
| UART RX/TX, command bridge, Basys 3 top level | Written |
| Simulation sign-off: `tb_tpu_core` and `tb_mem_wrappers` passing against the golden files | Pending |
| Sequencer assertions, UART bridge timeout/ack | Not started |
| UVM environment, coverage, assertions | Not started |
| Bug-injection study | Not started |
| FPGA implementation, timing closure, and board demo | Not started |
| Open-source ASIC flow (Yosys / OpenROAD) | Stretch goal |

## Performance model (estimates, not measurements)

From `model/perf_model.py` at B = 64 and 100 MHz, ignoring memory stalls:

| S | Weight load | Cycles per batch | Array utilization | Images / s |
|---|---|---|---|---|
| 4 | serial | 235,616 | 86% | ~27,000 |
| 8 | serial | 68,800 | 74% | ~93,000 |
| 8 | hidden behind compute | 62,400 | 81% | ~103,000 |
| 8 | fully overlapped | 51,420 | 99% | ~124,000 |

The RTL is built around the last case: with S = 8 and B = 64 the sequencer issues one tile pass every 64 cycles, 800 tile passes per batch (784 for layer 1, 16 for layer 2), so roughly 51,200 cycles plus pipeline fill and drain. The cycle count reported by the board will confirm this once the design runs.

These numbers assume the memory delivers S bytes per cycle. The UART demo is limited by the serial link (about 68 ms per image at 115,200 baud, so about 4.4 s to load a batch of 64), not by the array.

## Results

Software results are measured; hardware rows are still to be filled in. A first Vivado synthesis of `tpu_core` ran without the weight files loaded, so its utilization figures are not meaningful and are not reported here.

| Metric | Value |
|---|---|
| MNIST accuracy, float baseline (10,000 test images) | 97.30% |
| MNIST accuracy, integer model (10,000 test images) | 97.28% |
| Float vs. integer prediction agreement | 99.74% |
| MNIST accuracy, hardware | TBD |
| Fmax and WNS on Artix-7 (S = 4 / S = 8) | TBD |
| LUTs / FFs / DSPs / BRAMs (S = 4 / S = 8) | TBD |
| Measured cycles per batch, array utilization, throughput | TBD |
| Functional coverage achieved | TBD |
| Bug-injection catch rate (before / after testbench fixes) | TBD |
| ASIC-flow area / timing / power (stretch) | TBD |

## Roadmap

- [x] M0: model, numeric spec, golden files, tool setup
- [x] M1: compute core (PE, array, accumulator bank, output stage) matching the model bit for bit (RTL written, simulation sign-off pending)
- [x] M2: memories, sequencer, end-to-end inference in simulation (RTL written, simulation sign-off pending)
- [ ] M3: UVM verification environment
- [ ] M4: bug injection, coverage closure, FPGA implementation
- [ ] M5: UART demo on the board, ASIC flow, final report

## License

Not yet specified.