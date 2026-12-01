# TinyTPU

A small INT8 weight-stationary systolic-array accelerator that runs quantized MNIST digit inference, built for the Digilent Basys 3 (Artix-7 XC7A35T). The goal is a complete, measured design flow: parameterizable RTL, a bit-exact software reference, a UVM verification environment with a bug-injection study, FPGA implementation, and (stretch) an open-source ASIC flow.

> **Status: work in progress.** The software model and tooling are in place; the compute-core RTL is drafted and under bring-up. Nothing in the results section below has been measured yet. See [Status](#status).

## Overview

- **Network:** 784 → 64 (ReLU) → 10, trained in floating point, quantized post-training to INT8 weights and activations with INT32 accumulation.
- **Hardware:** an S×S array of INT8 multiply-accumulate processing elements (S = 4 for development, 8 for the demo), per-column accumulator memories, and an output stage that adds bias, requantizes, applies ReLU, and saturates.
- **Dataflow:** weight-stationary. Weights are loaded once per tile and stay in the PEs; activations stream in from the left, partial sums flow down. Images are processed in batches so each weight tile is reused across many images.
- **Verification (planned):** UVM 1.2 testbench with constrained-random stimulus, a scoreboard against a bit-exact reference, functional coverage, SVA assertions, and a bug-injection study (about ten planted bugs, with the catch rate reported).
- **Demo (planned):** images sent over UART from a PC, predicted digit shown on the board, accuracy of the quantized hardware compared with the floating-point baseline.

```
 weights / images        tile loader         S×S weight-stationary        per-column          output stage
 (BRAM, UART)   ─────►  (AXI-Stream-  ─────►  PE array (skewed inputs) ─────►  accumulator  ─────►  bias, requantize,
                         style)                                               bank (LUTRAM)         ReLU, saturate
                                                                              bias folded in
                                                                              on first K-tile
```

## Numeric specification

The executable reference is `model/intmodel.py`; the full decision table is in [`docs/spec.md`](docs/spec.md). In short:

| Item | Choice |
|---|---|
| Input | `pixel >> 1`, giving 0..127 |
| Weights / biases | INT8 symmetric (−127..127) / INT32 |
| Accumulator | 32-bit signed (worst case needs 25 bits) |
| Requantization | arithmetic right shift by `n1`, round to nearest (add 2^(n1−1) first), then ReLU and clamp to 0..127 |
| Final layer | no requantization; argmax on INT32 logits, ties to the lowest index, padded columns excluded |
| Tiling | N-tile outer, K-tile inner, zero-padded to multiples of S; accumulator bank holds B×S INT32 |

## Repository layout

| Path | Contents |
|---|---|
| `rtl/` | SystemVerilog: `pe`, `systolic_array`, `accum_bank`, `output_stage`, `tpu_top` |
| `tb/` | Testbenches (UVM environment planned) |
| `model/` | NumPy training, quantization, bit-exact integer model, cycle-level array model, performance model, golden-file and random-case generators |
| `docs/spec.md` | Numeric and interface specification |
| `scripts/` | Vivado project creation and FPGA build/report scripts |
| `checks/xsim_capability/` | Small testbenches that check which features the Vivado simulator supports |
| `constraints/` | Basys 3 constraints (port names must match the top level) |

## Getting started

**Software model** (Python with NumPy; scikit-learn is only needed for the offline `digits` stand-in dataset):

```
pip install -r model/requirements.txt
python model/check_model.py                  # model self-checks
python model/run_all.py --dataset mnist      # train, quantize, write golden/ (downloads MNIST)
python model/gen_random.py --seeds 50        # random verification cases
python model/perf_model.py                   # analytical performance table
```

**Vivado** (run from a Vivado shell, or `source` the script in the Vivado Tcl console):

```
vivado -mode batch -source scripts/create_vivado_project.tcl
```

Set `top_rtl` near the top of `scripts/create_vivado_project.tcl` to your synthesis top module. The simulator capability checks live in `checks/xsim_capability/` (`run_checks.tcl` inside the Vivado Tcl shell, or the `.bat` / `.sh` scripts from a normal shell).

## Status

| Component | State |
|---|---|
| Software model, golden files, random cases, performance model | Implemented |
| Numeric spec and tool setup (Vivado scripts, xsim capability check) | Done |
| PE, systolic array, accumulator bank, output stage | Drafted, being brought up (not yet verified against the model) |
| Tile loader, sequencer, memory wrappers, top-level integration | Not started |
| UVM environment, coverage, assertions | Not started |
| Bug-injection study | Not started |
| FPGA implementation and board demo | Not started |
| Open-source ASIC flow (Yosys / OpenROAD) | Stretch goal |

## Performance model (estimates, not measurements)

From `model/perf_model.py` at B = 64 and 100 MHz, ignoring memory stalls:

| S | Weight load | Cycles per batch | Array utilization | Images / s |
|---|---|---|---|---|
| 4 | serial | 235,616 | 86% | ~27,000 |
| 8 | serial | 68,800 | 74% | ~93,000 |
| 8 | hidden behind compute | 62,400 | 81% | ~103,000 |
| 8 | fully overlapped | 51,420 | 99% | ~124,000 |

These numbers assume the memory delivers S bytes per cycle. The UART demo is limited by the serial link (about 68 ms per image at 115,200 baud), not by the array.

## Results

To be filled in with measured numbers.

| Metric | Value |
|---|---|
| MNIST accuracy: float baseline / integer model / hardware | TBD |
| Fmax and WNS on Artix-7 (S = 4 / S = 8) | TBD |
| LUTs / FFs / DSPs / BRAMs (S = 4 / S = 8) | TBD |
| Measured array utilization and throughput | TBD |
| Functional coverage achieved | TBD |
| Bug-injection catch rate (before / after testbench fixes) | TBD |
| ASIC-flow area / timing / power (stretch) | TBD |

## Roadmap

- [x] M0: model, numeric spec, golden files, tool setup
- [ ] M1: compute core (PE, array, accumulator bank, output stage) matching the model bit for bit
- [ ] M2: memories, tile loader, sequencer, end-to-end inference in simulation
- [ ] M3: UVM verification environment
- [ ] M4: bug injection, coverage closure, FPGA implementation
- [ ] M5: UART demo, ASIC flow, final report

## License

Not yet specified.