"""Bit-exact integer reference model of the TinyTPU datapath.

This is the single source of truth for the hardware, the UVM scoreboard and the golden files.
All arithmetic is done in int64 and every value that the hardware stores in 32 bits is
range-checked, because NumPy int8/int32 arithmetic would wrap silently.

Tiling order matches the hardware plan: N-tile outer, K-tile inner, bias added after the last
K-tile, K and N zero-padded up to multiples of S.
"""
from __future__ import annotations
import numpy as np
from spec import ACT_MAX, I32_MAX, I32_MIN, pad_to_multiple


def pixels_to_q(pixels_u8) -> np.ndarray:
    """uint8 pixels -> int8 activations in 0..127 (halve)."""
    return (np.asarray(pixels_u8, dtype=np.uint8) >> 1).astype(np.int8)


def _chk32(a64: np.ndarray, what: str) -> np.ndarray:
    if a64.size and (a64.min() < I32_MIN or a64.max() > I32_MAX):
        raise OverflowError(f"{what} does not fit in int32")
    return a64.astype(np.int32)


def pad2d(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    out = np.zeros((rows, cols), dtype=a.dtype)
    out[: a.shape[0], : a.shape[1]] = a
    return out


def tile_psum(a_slice: np.ndarray, w_tile: np.ndarray) -> np.ndarray:
    """One array pass: [M,S] int8 activations x [S,S] int8 weights -> [M,S] int32 partial sums."""
    p = a_slice.astype(np.int64) @ w_tile.astype(np.int64)
    return _chk32(p, "tile partial sum")


def layer_accumulate(A: np.ndarray, W: np.ndarray, b: np.ndarray, S: int) -> np.ndarray:
    """acc = A @ W + b accumulated tile by tile. Returns int32 [M, Npad]."""
    M, K = A.shape
    K2, N = W.shape
    assert K == K2 and b.shape == (N,)
    Kp, Np = pad_to_multiple(K, S), pad_to_multiple(N, S)
    Ap, Wp = pad2d(A, M, Kp), pad2d(W, Kp, Np)
    bp = np.zeros(Np, np.int64)
    bp[:N] = b
    acc = np.zeros((M, Np), np.int64)
    for nt in range(Np // S):
        cols = slice(nt * S, (nt + 1) * S)
        for kt in range(Kp // S):
            ps = tile_psum(Ap[:, kt * S:(kt + 1) * S], Wp[kt * S:(kt + 1) * S, cols])
            acc[:, cols] += ps
            _chk32(acc[:, cols], "accumulator")
    acc += bp
    return _chk32(acc, "accumulator + bias")


def round_shift(acc: np.ndarray, n: int) -> np.ndarray:
    """Round-to-nearest (half up): add 2^(n-1), then arithmetic shift right by n. Pre-ReLU."""
    assert n >= 1
    r = acc.astype(np.int64) + (1 << (n - 1))
    _chk32(r, "rounded accumulator")
    return r >> n


def requant_relu_sat(acc: np.ndarray, n: int) -> np.ndarray:
    """round_shift, then ReLU and clamp to 0..127 (one np.clip does both)."""
    return np.clip(round_shift(acc, n), 0, ACT_MAX).astype(np.int8)


def forward(x_q: np.ndarray, q: dict, S: int) -> dict:
    """Run the whole network. Returns every stage so hardware can be compared stage by stage."""
    N1, N2 = q["W1"].shape[1], q["W2"].shape[1]
    acc1 = layer_accumulate(x_q, q["W1"], q["b1"], S)           # [B, N1pad]
    h1 = requant_relu_sat(acc1, q["n1"])                        # [B, N1pad], pad columns are 0
    acc2 = layer_accumulate(h1[:, :N1], q["W2"], q["b2"], S)    # [B, N2pad]
    logits = acc2[:, :N2]                                       # pad columns are NOT candidates
    pred = np.argmax(logits, axis=1).astype(np.uint8)           # ties -> lowest index
    return {"acc1": acc1, "h1": h1, "acc2": acc2, "logits": logits, "pred": pred}


def predict(x_q: np.ndarray, q: dict, S: int = 8, chunk: int = 1000) -> np.ndarray:
    return np.concatenate([forward(x_q[i:i + chunk], q, S)["pred"]
                           for i in range(0, len(x_q), chunk)])


# ---- slow, independent reference using Python arbitrary-precision integers -------------------
def forward_ref(x_q_rows, q):
    """Pure-Python big-int implementation of the same spec (no NumPy arithmetic)."""
    W1 = [[int(v) for v in r] for r in q["W1"]]
    W2 = [[int(v) for v in r] for r in q["W2"]]
    b1 = [int(v) for v in q["b1"]]
    b2 = [int(v) for v in q["b2"]]
    n1 = int(q["n1"])
    out = []
    for xr in x_q_rows:
        x = [int(v) for v in xr]
        acc1 = [b1[j] + sum(x[i] * W1[i][j] for i in range(len(x))) for j in range(len(b1))]
        h = [min(max((a + (1 << (n1 - 1))) >> n1, 0), ACT_MAX) for a in acc1]
        acc2 = [b2[j] + sum(h[i] * W2[i][j] for i in range(len(h))) for j in range(len(b2))]
        best = max(range(len(acc2)), key=lambda j: (acc2[j], -j))   # ties -> lowest index
        out.append({"acc1": acc1, "h1": h, "acc2": acc2, "pred": best})
    return out
