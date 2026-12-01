"""Self-checks for the model (run before trusting any golden file):  python model/check_model.py

 1. worked examples from the project manual
 2. tile-by-tile accumulation == plain matrix multiply (with padding)
 3. NumPy model == independent pure-Python big-integer model on random networks
 4. padded columns never win the argmax; ties go to the lowest index
 5. cycle-level array model: manual's 2x2 trace, latency, utilization formulas
 6. perf model agrees with the cycle model for one tile pass
 7. bit-width helper is minimal and sufficient
"""
from __future__ import annotations
import sys
import numpy as np
from spec import bits_signed, derive_widths
from intmodel import (layer_accumulate, round_shift, requant_relu_sat, forward, forward_ref,
                      _chk32)
from systolic_ref import simulate
from perf_model import layer_cycles
from gen_random import make_case

passed = 0


def ok(cond, msg):
    global passed
    if not cond:
        print(f"FAIL: {msg}")
        sys.exit(1)
    passed += 1


def test_manual_examples():
    ok(int(round_shift(np.array([15]), 4)[0]) == 1, "15 -> 1")
    ok(int(round_shift(np.array([-67]), 4)[0]) == -4, "-67 -> -4 before ReLU")
    ok(int(requant_relu_sat(np.array([-67]), 4)[0]) == 0, "-67 -> 0 after ReLU")
    ok(int(round_shift(np.array([5000]), 4)[0]) == 313, "5000 -> 313")
    ok(int(requant_relu_sat(np.array([5000]), 4)[0]) == 127, "5000 saturates to 127")
    ok(int(round_shift(np.array([8]), 4)[0]) == 1 and int(round_shift(np.array([-8]), 4)[0]) == 0,
       "ties round toward +infinity")
    W = np.array([[3, 2], [-1, -4]], np.int8)        # manual: W=[[3,-1],[2,-4]] as [out,in]
    x = np.array([[10, 20]], np.int8)
    acc = layer_accumulate(x, W, np.array([5, -7], np.int32), 4)[:, :2]
    ok(acc.tolist() == [[15, -67]], "worked-example accumulators")


def test_tiling():
    rng = np.random.default_rng(0)
    for S in (4, 8):
        for (M, K, N) in ((5, 13, 10), (16, 64, 16), (3, 784, 64)):
            A = rng.integers(-128, 128, (M, K)).astype(np.int8)
            W = rng.integers(-128, 128, (K, N)).astype(np.int8)
            b = rng.integers(-1000, 1000, N).astype(np.int32)
            ref = A.astype(np.int64) @ W.astype(np.int64) + b
            got = layer_accumulate(A, W, b, S)[:, :N]
            ok((ref == got).all(), f"tiling S={S} {M}x{K}x{N}")


def test_vs_bigint():
    for seed in range(30):
        S = (4, 8)[seed % 2]
        q, x = make_case(seed, S, 6, 29, 14, 10, ("uniform", "sparse", "maxed", "mixed")[seed % 4],
                         ("dense", "sparse", "extreme")[seed % 3])
        st = forward(x, q, S)
        ref = forward_ref(x, q)
        for i, r in enumerate(ref):
            ok(st["acc1"][i, :14].tolist() == r["acc1"], f"acc1 seed {seed}")
            ok(st["h1"][i, :14].tolist() == r["h1"], f"h1 seed {seed}")
            ok(st["acc2"][i, :10].tolist() == r["acc2"], f"acc2 seed {seed}")
            ok(int(st["pred"][i]) == r["pred"], f"pred seed {seed}")


def test_argmax_rules():
    S = 8
    q = {"W1": np.ones((8, 8), np.int8), "b1": np.zeros(8, np.int32), "n1": 1,
         "W2": -np.ones((8, 10), np.int8), "b2": np.full(10, -100, np.int32)}
    x = np.full((1, 8), 100, np.int8)
    st = forward(x, q, S)
    ok((st["acc2"][0, 10:] == 0).all() and (st["acc2"][0, :10] < 0).all(), "pad columns are zero")
    ok(int(st["pred"][0]) < 10, "padded column must not win argmax")
    q2 = {"W1": np.zeros((8, 8), np.int8), "b1": np.zeros(8, np.int32), "n1": 1,
          "W2": np.zeros((8, 10), np.int8), "b2": np.zeros(10, np.int32)}
    ok(int(forward(x, q2, S)["pred"][0]) == 0, "ties go to the lowest index")
    try:
        _chk32(np.array([2 ** 31], dtype=np.int64), "x")
        ok(False, "overflow guard")
    except OverflowError:
        ok(True, "overflow guard")


def test_systolic():
    r = simulate([[1, 2], [3, 4]], [[5, 6], [7, 8]])
    ok(r["C"].tolist() == [[19, 22], [43, 50]], "2x2 result")
    ok(r["visible"].tolist() == [[2, 3], [3, 4]], "2x2 visibility cycles")
    ok(r["macs_per_cycle"][:4] == [1, 3, 3, 1], "2x2 MACs per cycle")
    ok(r["trace"][1][(1, 0)] == "5 + 2x7 = 19" and r["trace"][2][(1, 1)] == "6 + 2x8 = 22",
       "2x2 trace entries")
    rng = np.random.default_rng(1)
    for S in (2, 4, 8):
        for M in (1, 3, 16):
            A = rng.integers(-128, 128, (M, S))
            W = rng.integers(-128, 128, (S, S))
            r = simulate(A, W)
            ok((r["C"] == A @ W).all(), f"array result S={S} M={M}")
            ok(r["last_visible"] == M + 2 * S - 2, f"latency S={S} M={M}")
            ok(sum(r["macs_per_cycle"]) == M * S * S, f"MAC count S={S} M={M}")
            m, j = np.indices((M, S))
            ok((r["visible"] == m + j + S).all(), f"visible cycle formula S={S} M={M}")
            util = sum(r["macs_per_cycle"]) / (S * S * (M + 2 * S - 2))
            ok(abs(util - M / (M + 2 * S - 2)) < 1e-12, "utilization formula")


def test_perf_vs_cycle_model():
    for S in (4, 8):
        M = 16
        r = simulate(np.ones((M, S), dtype=np.int64), np.ones((S, S), dtype=np.int64))
        ok(layer_cycles(S, S, S, M, "serial") == S + r["last_visible"], f"serial tile cycles S={S}")


def test_widths():
    ok(bits_signed(16384) == 16 and bits_signed(131072) == 19 and bits_signed(12845056) == 25,
       "manual's bit widths")
    for v in (1, 127, 128, 16384, 131072, 12845056):
        w = bits_signed(v)
        ok(2 ** (w - 1) - 1 >= v and -(2 ** (w - 1)) <= -v, f"width sufficient v={v}")
        ok(w == 2 or 2 ** (w - 2) - 1 < v, f"width minimal v={v}")
    d = derive_widths(8)
    ok(d["tile_partial_sum_bits"] == 19 and d["layer1_acc_bits_full_int8"] == 25, "derive_widths(8)")


if __name__ == "__main__":
    for t in (test_manual_examples, test_tiling, test_vs_bigint, test_argmax_rules, test_systolic,
              test_perf_vs_cycle_model, test_widths):
        t()
        print(f"ok  {t.__name__}")
    print(f"\nall model checks passed ({passed} assertions)")
