"""Writers for golden / random test-case files (hex text for $readmemh, plus params.json).

File formats
  *.mem for bytes : one INT8 value per line, two hex digits (two's complement), $readmemh-ready
  *.mem for words : one INT32 value per line, eight hex digits (two's complement)
Layouts (S = array dimension, Kp/Np = K/N zero-padded up to multiples of S)
  w1_S{S}.mem, w2_S{S}.mem : weights in tile-major order. For nt in N-tiles (outer), kt in K-tiles
                             (inner): the S x S tile W[kt*S:(kt+1)*S, nt*S:(nt+1)*S] row by row
                             (row = array row k, i.e. the input index; S bytes per row).
  b1_S{S}.mem, b2_S{S}.mem : biases, INT32, zero-padded to Np.
  x_batch_S{S}.mem         : B images, image-major, each row Kp bytes (zero padded).
  exp_acc1/h1/acc2_S{S}    : expected stage outputs, image-major, padded row width.
  exp_logits.mem, exp_pred.mem : unpadded logits (INT32) and predicted digit per image (byte).
  tile_w/tile_a/tile_psum_S{S}.mem : one single-tile test (full-range INT8 operands, M rows).
"""
from __future__ import annotations
import json, os
import numpy as np
from spec import derive_widths, pad_to_multiple
from intmodel import forward, pad2d, tile_psum


def write_bytes_mem(path, arr):
    a = np.asarray(arr).astype(np.int64).ravel()
    with open(path, "w") as f:
        for v in a:
            f.write(f"{int(v) & 0xFF:02x}\n")


def write_words_mem(path, arr):
    a = np.asarray(arr).astype(np.int64).ravel()
    with open(path, "w") as f:
        for v in a:
            f.write(f"{int(v) & 0xFFFFFFFF:08x}\n")


def tile_major(W: np.ndarray, S: int) -> np.ndarray:
    K, N = W.shape
    Kp, Np = pad_to_multiple(K, S), pad_to_multiple(N, S)
    Wp = pad2d(W, Kp, Np)
    out = []
    for nt in range(Np // S):
        for kt in range(Kp // S):
            out.append(Wp[kt * S:(kt + 1) * S, nt * S:(nt + 1) * S].ravel())
    return np.concatenate(out)


def write_case(out_dir: str, q: dict, x_q: np.ndarray, S: int, meta: dict, tile_m: int = 16,
               tile_seed: int = 1) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    B, K1 = x_q.shape
    N1, N2 = q["W1"].shape[1], q["W2"].shape[1]
    K1p, N1p, N2p = (pad_to_multiple(K1, S), pad_to_multiple(N1, S), pad_to_multiple(N2, S))
    st = forward(x_q, q, S)
    p = lambda name: os.path.join(out_dir, name)

    write_bytes_mem(p(f"w1_S{S}.mem"), tile_major(q["W1"], S))
    write_bytes_mem(p(f"w2_S{S}.mem"), tile_major(q["W2"], S))
    b1p = np.zeros(N1p, np.int64); b1p[:N1] = q["b1"]
    b2p = np.zeros(N2p, np.int64); b2p[:N2] = q["b2"]
    write_words_mem(p(f"b1_S{S}.mem"), b1p)
    write_words_mem(p(f"b2_S{S}.mem"), b2p)
    write_bytes_mem(p(f"x_batch_S{S}.mem"), pad2d(x_q, B, K1p))
    write_words_mem(p(f"exp_acc1_S{S}.mem"), st["acc1"])
    write_bytes_mem(p(f"exp_h1_S{S}.mem"), st["h1"])
    write_words_mem(p(f"exp_acc2_S{S}.mem"), st["acc2"])
    write_words_mem(p("exp_logits.mem"), st["logits"])
    write_bytes_mem(p("exp_pred.mem"), st["pred"])

    rng = np.random.default_rng(tile_seed)
    tw = rng.integers(-128, 128, size=(S, S)).astype(np.int8)
    ta = rng.integers(-128, 128, size=(tile_m, S)).astype(np.int8)
    write_bytes_mem(p(f"tile_w_S{S}.mem"), tw)
    write_bytes_mem(p(f"tile_a_S{S}.mem"), ta)
    write_words_mem(p(f"tile_psum_S{S}.mem"), tile_psum(ta, tw))

    params = {
        "S": S, "B": int(B), "K1": K1, "N1": N1, "N2": N2, "K1p": K1p, "N1p": N1p, "N2p": N2p,
        "n1": int(q["n1"]), "tile_test_rows": tile_m,
        "rounding": "add 2^(n-1) then arithmetic shift right by n",
        "activation": "ReLU then clamp to 0..127 (layer 1 only); layer 2 argmax on INT32, ties -> lowest index",
        "weight_order": "tile-major: N-tile outer, K-tile inner, rows of S bytes",
        "derived_widths": derive_widths(S, K1, N1),
        "act_max_observed_acc1": [int(st["acc1"].min()), int(st["acc1"].max())],
        "act_max_observed_acc2": [int(st["acc2"].min()), int(st["acc2"].max())],
        "h1_saturated_fraction": float((st["h1"][:, :N1] == 127).mean()),
        "h1_zero_fraction": float((st["h1"][:, :N1] == 0).mean()),
    }
    if "scales" in q:
        params["scales"] = {k: float(v) for k, v in q["scales"].items()}
    params.update(meta)
    with open(p("params.json"), "w") as f:
        json.dump(params, f, indent=2)
    return st
