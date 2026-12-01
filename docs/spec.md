# TinyTPU numeric and interface specification (Milestone 0)

The executable form of every rule below is in `model/` (`intmodel.py` is the bit-exact reference).
If this document and the model ever disagree, fix whichever is wrong and regenerate the golden files.

## 1. Network

784 inputs -> 64 neurons (ReLU) -> 10 neurons (logits) -> argmax. Matrices are oriented
`y = x @ W + b` with `W[input][output]`, the same orientation the array uses (array row k = input
index, array column j = output index). Array size `S` is a parameter (4 for development, 8 for the demo).

## 2. Decisions

| # | Decision | Value |
|---|---|---|
| 1 | Array size S | parameter; build and verify at 4 and 8 |
| 2 | Batch size B | 64 (golden batch = first 64 test images) |
| 3 | Input encoding | `x_q = pixel >> 1` (0..127). The float model is trained on `x_q / 127`, so input quantization is exact |
| 4 | Weights | INT8, symmetric -127..+127, one scale per layer. Verification stimulus uses the full -128..+127 |
| 5 | Biases | INT32 at scale `s_w * s_x` |
| 6 | Accumulator | signed 32 bits (worst case needs 25, see section 3) |
| 7 | Requantization (layer 1) | `n1`-bit arithmetic right shift (`n1 >= 1`, value in `golden/params.json`), after adding `2^(n1-1)`: round to nearest, ties toward +infinity |
| 8 | Activation | ReLU then clamp to 0..127 (one clamp of the shifted value) |
| 9 | Final layer | no requantization; logits are the INT32 accumulators including bias; argmax over the 10 real columns only (padded columns are excluded); ties go to the lowest index |
| 10 | Weight loading | S bytes per cycle, one array row per cycle, S cycles per tile; shadow registers (hide the load) are an optional later optimization |
| 11 | Stall policy | OPEN. Recommended: the loader buffers a whole slice before the array starts (no mid-pass stalls) |
| 12 | Internal stream format | **S bytes wide** (64 bits at S = 8), `last` on the final beat of each tile or slice. The UART bridge is 8 bits wide and needs a width converter or writes into buffer memory. An 8-bit internal stream would take S*S cycles per weight tile and cut utilization sharply |
| 13 | Padding | zero-pad K and N up to multiples of S (layer 2: N 10 -> 16 at S = 8, -> 12 at S = 4); hidden vector 64 needs none |
| 14 | Tile order | N-tile outer, K-tile inner; bias folded into first K-tile; accumulator bank holds B x S INT32 |

## 3. Derived bit widths (worst case, full INT8 operands; also printed by `model/spec.py`)

| Quantity | Largest magnitude | Signed bits |
|---|---|---|
| INT8 x INT8 product | 16,384 | 16 |
| Tile partial sum, S = 4 | 65,536 | 18 |
| Tile partial sum, S = 8 | 131,072 | 19 |
| Layer-1 accumulator (K = 784) | 12,845,056 (trained-weight range: 12,645,136) | 25 |
| Layer-2 accumulator (K = 64, trained range) | 1,032,256 | 21 |
| Activation after ReLU and clamp | 127 | 7 (stored in 8) |

Observed ranges on real data are written to `golden/params.json` after `run_all.py`; they are normally
much smaller than the worst case. Keep 32 bits anyway: DSP blocks produce wide results for free and a
silent overflow is the worst kind of bug. Also check `acc + 2^(n1-1)` stays inside 32 bits (the model does).

## 4. Files (`golden/` from `run_all.py`, `golden_random/seedN_S{S}/` from `gen_random.py`)

| File | Contents |
|---|---|
| `w1_S{S}.mem`, `w2_S{S}.mem` | INT8 weights, tile-major: for each N-tile (outer) and K-tile (inner), the S x S tile row by row |
| `b1_S{S}.mem`, `b2_S{S}.mem` | INT32 biases, zero-padded to the padded output width |
| `x_batch_S{S}.mem` | B images, image-major, each row padded to Kp bytes |
| `exp_acc1_S{S}.mem`, `exp_h1_S{S}.mem`, `exp_acc2_S{S}.mem` | expected stage outputs, image-major, padded row width |
| `exp_logits.mem`, `exp_pred.mem` | unpadded INT32 logits; predicted digit per image |
| `tile_w`, `tile_a`, `tile_psum` `_S{S}.mem` | one single-tile test with full-range INT8 operands |
| `params.json` | shapes, padded sizes, `n1`, scales, derived widths, observed ranges, accuracies |
| `test_pred_int.txt`, `test_labels.txt` | integer-model prediction and label for the whole test set (for the UART demo) |

Byte files: one INT8 per line, two hex digits. Word files: one INT32 per line, eight hex digits. Both load with `$readmemh`.

## 5. Simulator capability check (Vivado 2026.1 xsim, run on the project machine)

| Check | Result |
|---|---|
| randomize with `dist` | works |
| covergroup with cross | works; instance coverage reported (77.8% in the check, as expected because the zero bin is never hit) |
| concurrent assertion with `disable iff` and `##[1:3]` | works; failures are reported with time, file, and line |
| `cover property` | compiles but is ignored (xelab warning XSIM 43-4127, "not supported yet for simulation"); measure sequence-style coverage with covergroups |
| UVM 1.2 `run_test` | works with `-L uvm` (no UVM errors or warnings); the optional component-name check is skipped because DPI is not enabled |

Consequences: Milestone 3 can run entirely in xsim. Add an action block with `$error` to every assertion so failures
carry a useful message. Write the scoreboard's reference model as a SystemVerilog class (no DPI needed).

## 6. Open items for you

1. Stall policy (row 11).
2. Whether to hide the weight load with shadow registers (see `python model/perf_model.py`).
3. Rounding and shift choices are fixed by the model; change them only in `intmodel.py` and regenerate.
