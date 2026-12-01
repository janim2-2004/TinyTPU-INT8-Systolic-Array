"""Random test-case generator for verification (full INT8 operand range, odd shapes, extremes).

Trained MNIST weights never contain -128, never saturate much and never need much padding, so the
UVM environment needs cases that do. Output folders use the same file names as golden/ so a
testbench can load either.

    python model/gen_random.py --seeds 20 --S 4 8
"""
from __future__ import annotations
import argparse, os
import numpy as np
from intmodel import layer_accumulate
from goldenio import write_case

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACT_MODES = ("uniform", "sparse", "maxed", "zero", "mixed")
W_MODES = ("dense", "sparse", "extreme")


def _acts(rng, B, K, mode):
    if mode == "mixed":
        rows = [_acts(rng, 1, K, rng.choice(ACT_MODES[:4]))[0] for _ in range(B)]
        return np.stack(rows)
    if mode == "uniform":
        return rng.integers(0, 128, (B, K)).astype(np.int8)
    if mode == "sparse":
        return (rng.integers(0, 128, (B, K)) * (rng.random((B, K)) > 0.9)).astype(np.int8)
    if mode == "maxed":
        return np.full((B, K), 127, np.int8)
    return np.zeros((B, K), np.int8)


def _weights(rng, shape, mode):
    if mode == "dense":
        return rng.integers(-128, 128, shape).astype(np.int8)
    if mode == "sparse":
        return (rng.integers(-128, 128, shape) * (rng.random(shape) > 0.8)).astype(np.int8)
    return rng.choice(np.array([-128, 127, 0], np.int8), size=shape)


def make_case(seed, S, B, K1, N1, N2, act_mode, w_mode, bias_bits=20):
    rng = np.random.default_rng(seed)
    bmax = 1 << bias_bits
    q = {
        "W1": _weights(rng, (K1, N1), w_mode),
        "b1": rng.integers(-bmax, bmax, N1).astype(np.int32),
        "W2": _weights(rng, (N1, N2), w_mode),
        "b2": rng.integers(-bmax, bmax, N2).astype(np.int32),
    }
    x = _acts(rng, B, K1, act_mode)
    raw = layer_accumulate(x, q["W1"], q["b1"], S)[:, :N1].astype(np.float64)
    spread = max(float(raw.std()), 1.0)
    # target spread of the requantized values: small (mostly ReLU-clamped), medium, or large
    # (heavy saturation), so every output-stage branch gets exercised across seeds
    target = float(rng.choice([20.0, 60.0, 150.0, 400.0]))
    q["n1"] = int(np.clip(round(np.log2(spread / target)), 1, 24))
    return q, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--S", type=int, nargs="*", default=[4, 8])
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--dims", type=int, nargs=3, default=[37, 21, 10], metavar=("K1", "N1", "N2"))
    ap.add_argument("--out", default=os.path.join(ROOT, "golden_random"))
    a = ap.parse_args()
    for i in range(a.seeds):
        seed = a.seed0 + i
        rng = np.random.default_rng(10_000 + seed)
        am, wm = str(rng.choice(ACT_MODES)), str(rng.choice(W_MODES))
        for S in a.S:
            q, x = make_case(seed, S, a.B, *a.dims, am, wm)
            meta = {"random": True, "seed": seed, "act_mode": am, "weight_mode": wm}
            write_case(os.path.join(a.out, f"seed{seed}_S{S}"), q, x, S, meta, tile_seed=seed)
        print(f"seed {seed}: acts={am:8s} weights={wm:8s} n1={q['n1']}")
    print(f"written to {a.out}")


if __name__ == "__main__":
    main()
