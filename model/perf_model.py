"""Analytical performance model for design-space exploration ("how do I make it faster?").

Per-layer cycle models (S x S array, batch B, layer K x N, tiles padded up to multiples of S):
  serial     each tile pass = S (weight load) + B (stream) + 2S-2 (fill/drain)
  hide_load  weight load hidden behind compute with shadow weight registers; a tile cannot
             finish sooner than its S-cycle load, so per tile = max(B, S) + 2S-2
  overlap    back-to-back tiles, drain once per output tile: nt * (S + kt*max(B,S) + 2S-2)
Bandwidth assumption: weights and activations move S bytes per cycle (one array row/column per
cycle), i.e. the memory wrapper must deliver S bytes per clock.
The output stage is assumed to be pipelined behind the array. Validate against your own RTL
simulation before trusting any figure; 'overlap' is an optimistic bound.
"""
from __future__ import annotations
import argparse, math

MODES = ("serial", "hide_load", "overlap")
LAYERS = ((784, 64), (64, 10))


def layer_cycles(K, N, S, B, mode):
    kt, nt = math.ceil(K / S), math.ceil(N / S)
    drain = 2 * S - 2
    if mode == "serial":
        return kt * nt * (S + B + drain)
    if mode == "hide_load":
        return kt * nt * (max(B, S) + drain)
    if mode == "overlap":
        return nt * (S + kt * max(B, S) + drain)
    raise ValueError(mode)


def report(S, B, mode, f_hz=100e6, layers=LAYERS):
    cycles = sum(layer_cycles(K, N, S, B, mode) for K, N in layers)
    macs = sum(B * K * N for K, N in layers)
    util = macs / (S * S * cycles)
    t = cycles / f_hz
    return {"S": S, "B": B, "mode": mode, "cycles": cycles, "util": util,
            "latency_ms": t * 1e3, "img_per_s": B / t, "dsp": S * S,
            "input_buf_B": B * layers[0][0], "acc_bank_B": B * S * 4,
            "uart_ms_per_image": {115200: 784 * 10 / 115200 * 1e3, 921600: 784 * 10 / 921600 * 1e3}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f-mhz", type=float, default=100.0)
    ap.add_argument("--S", type=int, nargs="*", default=[4, 8])
    ap.add_argument("--B", type=int, nargs="*", default=[1, 8, 16, 32, 64, 128, 256])
    a = ap.parse_args()
    print(f"clock {a.f_mhz:g} MHz; DSP48E1 budget on XC7A35T = 90 (one per PE assumed)")
    print(f"{'S':>2} {'B':>4} {'mode':>9} {'cycles':>9} {'util%':>6} {'ms/batch':>9} {'img/s':>10} "
          f"{'DSP':>4} {'accBank':>8}")
    for S in a.S:
        for mode in MODES:
            for B in a.B:
                r = report(S, B, mode, a.f_mhz * 1e6)
                flag = " (>90 DSP!)" if r["dsp"] > 90 else ""
                print(f"{S:>2} {B:>4} {mode:>9} {r['cycles']:>9} {r['util'] * 100:>6.1f} "
                      f"{r['latency_ms']:>9.3f} {r['img_per_s']:>10.0f} {r['dsp']:>4} "
                      f"{r['acc_bank_B']:>7}B{flag}")
    u = report(8, 1, "serial")["uart_ms_per_image"]
    print(f"\nUART per 784-byte image: {u[115200]:.1f} ms @115200 baud, {u[921600]:.1f} ms @921600 baud "
          "(the end-to-end demo is UART-bound, not array-bound)")


if __name__ == "__main__":
    main()
