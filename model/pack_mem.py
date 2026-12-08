"""Pack the golden byte/word files into the wide-word memory images the RTL memory wrappers load.

    python model/pack_mem.py --golden golden --S 8        (run after run_all.py)

Outputs go to <golden>/packed/ as hex text, one word per line, lane 0 in the least-significant bits:
  w_S{S}.mem         weights, layer 1 then layer 2. Each S x S tile is S words (one array row per word),
                     BOTTOM ROW FIRST, so a loader that counts addresses upward shifts them in the right order.
                     Tiles are N-tile outer, K-tile inner.
  b_S{S}.mem         biases, S x 32-bit lanes per word, one word per N-tile (layer 1 then layer 2)
  x_S{S}.mem         input batch, K-tile-major: for each K-tile, B words (one per image), S bytes per word
  exp_acc1_S{S}.mem  expected layer-1 accumulators, N-tile-major: B words per N-tile, S x 32-bit lanes
  exp_h1_S{S}.mem    expected layer-1 activations in layer-2 input order (K-tile-major), S bytes per word
  exp_acc2_S{S}.mem  expected layer-2 accumulators, N-tile-major
  mem_map_S{S}.json and mem_map_S{S}.svh   sizes and base addresses (words)
The script re-reads what it wrote and checks it before finishing.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np


def pad(n, s):
    return ((n + s - 1) // s) * s


def read_hex(path, bits):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                v = int(line, 16)
                out.append(v - (1 << bits) if v >= 1 << (bits - 1) else v)
    return np.array(out, dtype=np.int64)


def w_bytes(lanes):                  # lane 0 -> least-significant byte -> last two hex digits
    return "".join(f"{int(v) & 0xFF:02x}" for v in reversed(list(lanes)))


def w_i32(lanes):
    return "".join(f"{int(v) & 0xFFFFFFFF:08x}" for v in reversed(list(lanes)))


def unpack(word_hex, lane_bits):
    n = lane_bits // 4
    lanes = [int(word_hex[len(word_hex) - (j + 1) * n: len(word_hex) - j * n], 16)
             for j in range(len(word_hex) // n)]
    return [v - (1 << lane_bits) if v >= 1 << (lane_bits - 1) else v for v in lanes]


def write(path, words):
    with open(path, "w") as f:
        f.write("\n".join(words) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="golden")
    ap.add_argument("--S", type=int, default=8)
    a = ap.parse_args()
    S, g = a.S, a.golden
    p = json.load(open(os.path.join(g, "params.json")))
    B, K1, N1, N2 = p["B"], p["K1"], p["N1"], p["N2"]
    K1p, N1p, N2p = pad(K1, S), pad(N1, S), pad(N2, S)
    out = os.path.join(g, "packed")
    os.makedirs(out, exist_ok=True)

    w1 = read_hex(os.path.join(g, f"w1_S{S}.mem"), 8).reshape(N1p // S, K1p // S, S, S)
    w2 = read_hex(os.path.join(g, f"w2_S{S}.mem"), 8).reshape(N2p // S, N1p // S, S, S)
    wwords = []
    for tiles in (w1, w2):
        for nt in range(tiles.shape[0]):
            for kt in range(tiles.shape[1]):
                for r in reversed(range(S)):                    # bottom row first
                    wwords.append(w_bytes(tiles[nt][kt][r]))
    write(os.path.join(out, f"w_S{S}.mem"), wwords)

    b1 = read_hex(os.path.join(g, f"b1_S{S}.mem"), 32).reshape(N1p // S, S)
    b2 = read_hex(os.path.join(g, f"b2_S{S}.mem"), 32).reshape(N2p // S, S)
    bwords = [w_i32(r) for r in np.concatenate([b1, b2])]
    write(os.path.join(out, f"b_S{S}.mem"), bwords)

    def ktile_major(mat):        # [B, cols] int8 -> K-tile-major words of S byte lanes
        return [w_bytes(mat[m, kt * S:(kt + 1) * S]) for kt in range(mat.shape[1] // S) for m in range(mat.shape[0])]

    def ntile_major(mat):        # [B, cols] int32 -> N-tile-major words of S int32 lanes
        return [w_i32(mat[m, nt * S:(nt + 1) * S]) for nt in range(mat.shape[1] // S) for m in range(mat.shape[0])]

    x = read_hex(os.path.join(g, f"x_batch_S{S}.mem"), 8).reshape(B, K1p)
    h1 = read_hex(os.path.join(g, f"exp_h1_S{S}.mem"), 8).reshape(B, N1p)
    acc1 = read_hex(os.path.join(g, f"exp_acc1_S{S}.mem"), 32).reshape(B, N1p)
    acc2 = read_hex(os.path.join(g, f"exp_acc2_S{S}.mem"), 32).reshape(B, N2p)
    write(os.path.join(out, f"x_S{S}.mem"), ktile_major(x))
    write(os.path.join(out, f"exp_h1_S{S}.mem"), ktile_major(h1))
    write(os.path.join(out, f"exp_acc1_S{S}.mem"), ntile_major(acc1))
    write(os.path.join(out, f"exp_acc2_S{S}.mem"), ntile_major(acc2))

    l1w, l2w = (N1p // S) * (K1p // S) * S, (N2p // S) * (N1p // S) * S
    mm = {"S": S, "B": B, "W_L1_BASE": 0, "W_L1_WORDS": l1w, "W_L2_BASE": l1w, "W_L2_WORDS": l2w,
          "W_TOTAL_WORDS": l1w + l2w, "B_L1_BASE": 0, "B_L1_WORDS": N1p // S, "B_L2_BASE": N1p // S,
          "B_L2_WORDS": N2p // S, "B_TOTAL_WORDS": N1p // S + N2p // S, "X_WORDS": (K1p // S) * B,
          "H_WORDS": (N1p // S) * B, "W_WORD_BITS": 8 * S, "B_WORD_BITS": 32 * S,
          "K1_TILES": K1p // S, "N1_TILES": N1p // S, "K2_TILES": N1p // S, "N2_TILES": N2p // S}
    json.dump(mm, open(os.path.join(out, f"mem_map_S{S}.json"), "w"), indent=2)
    with open(os.path.join(out, f"mem_map_S{S}.svh"), "w") as f:
        f.write(f"// generated by pack_mem.py (S={S}, B={B}); word addresses\n")
        for k, v in mm.items():
            f.write(f"localparam int MM_{k} = {v};\n")

    # ---- re-read what was written and check it independently -------------------------------------
    lines = open(os.path.join(out, f"w_S{S}.mem")).read().split()
    assert len(lines) == mm["W_TOTAL_WORDS"] and all(len(l) == 2 * S for l in lines)
    pos = 0
    for tiles in (w1, w2):
        for nt in range(tiles.shape[0]):
            for kt in range(tiles.shape[1]):
                chain = [None] * S                              # emulate S shifts down a column
                for _ in range(S):
                    chain = [unpack(lines[pos], 8)] + chain[:-1]
                    pos += 1
                for k in range(S):                               # row k must hold tile row k
                    assert chain[k] == tiles[nt][kt][k].tolist(), "weight order"
    bl = open(os.path.join(out, f"b_S{S}.mem")).read().split()
    assert len(bl) == mm["B_TOTAL_WORDS"] and all(len(l) == 8 * S for l in bl)
    assert [unpack(l, 32) for l in bl] == np.concatenate([b1, b2]).tolist(), "biases"
    xl = open(os.path.join(out, f"x_S{S}.mem")).read().split()
    assert len(xl) == mm["X_WORDS"]
    for kt in range(K1p // S):
        for m in range(B):
            assert unpack(xl[kt * B + m], 8) == x[m, kt * S:(kt + 1) * S].tolist(), "input layout"
    hl = open(os.path.join(out, f"exp_h1_S{S}.mem")).read().split()
    assert len(hl) == mm["H_WORDS"]
    for kt in range(N1p // S):
        for m in range(B):
            assert unpack(hl[kt * B + m], 8) == h1[m, kt * S:(kt + 1) * S].tolist(), "hidden layout"
    for name, mat in (("exp_acc1", acc1), ("exp_acc2", acc2)):
        al = open(os.path.join(out, f"{name}_S{S}.mem")).read().split()
        for nt in range(mat.shape[1] // S):
            for m in range(B):
                assert unpack(al[nt * B + m], 32) == mat[m, nt * S:(nt + 1) * S].tolist(), name
    print(f"packed files written to {out} and verified")
    for k in ("W_TOTAL_WORDS", "W_L2_BASE", "B_TOTAL_WORDS", "X_WORDS", "H_WORDS", "W_WORD_BITS", "B_WORD_BITS"):
        print(f"  {k:14s} = {mm[k]}")


if __name__ == "__main__":
    main()
