"""Cycle-level reference model of an S x S weight-stationary systolic array.

Conventions (identical to docs/spec.md and the project manual):
  * PE(k, j) holds W[k][j]; k = row (input index), j = column (output index).
  * Activation A[m][k] enters row k at cycle m + k (input skew of one cycle per row) and moves
    right one PE per cycle. Partial sums start at 0 at the top and move down one PE per cycle.
  * A PE uses the inputs present in cycle t; its registered outputs reach neighbours in t + 1.
  * The result for (m, j) is computed by the bottom PE in cycle m + (S-1) + j and is visible at
    the bottom of column j in cycle m + j + S.
This is the executable waveform checklist for Milestone 1.
"""
from __future__ import annotations
import numpy as np


def simulate(A, W):
    A = np.asarray(A, dtype=np.int64)
    W = np.asarray(W, dtype=np.int64)
    M, K = A.shape
    S = W.shape[0]
    assert W.shape == (S, S) and K == S, "model handles one S x S tile per pass"
    a_reg = [[0] * S for _ in range(S)]
    a_val = [[False] * S for _ in range(S)]
    p_reg = [[0] * S for _ in range(S)]
    C = np.zeros((M, S), dtype=np.int64)
    visible = np.full((M, S), -1, dtype=np.int64)
    trace, macs_per_cycle = [], []
    for t in range(M + 2 * S):
        n_a = [[0] * S for _ in range(S)]
        n_v = [[False] * S for _ in range(S)]
        n_p = [[0] * S for _ in range(S)]
        cells, macs = {}, 0
        for k in range(S):
            for j in range(S):
                if j == 0:
                    m = t - k
                    a_in, v_in = (int(A[m][k]), True) if 0 <= m < M else (0, False)
                else:
                    a_in, v_in = a_reg[k][j - 1], a_val[k][j - 1]
                p_in = p_reg[k - 1][j] if k > 0 else 0
                p_out = p_in + a_in * int(W[k][j])
                n_a[k][j], n_v[k][j], n_p[k][j] = a_in, v_in, p_out
                if v_in:
                    macs += 1
                    cells[(k, j)] = f"{p_in} + {a_in}x{int(W[k][j])} = {p_out}"
                    if k == S - 1:
                        m_out = t - (S - 1) - j
                        C[m_out][j] = p_out
                        visible[m_out][j] = t + 1
                else:
                    cells[(k, j)] = "idle"
        a_reg, a_val, p_reg = n_a, n_v, n_p
        trace.append(cells)
        macs_per_cycle.append(macs)
    return {"C": C, "visible": visible, "trace": trace, "macs_per_cycle": macs_per_cycle,
            "last_visible": int(visible.max())}


def format_trace(res, S):
    lines = []
    head = ["t"] + [f"PE({k},{j})" for k in range(S) for j in range(S)] + ["visible at bottom"]
    lines.append(" | ".join(head))
    vis = res["visible"]
    for t, cells in enumerate(res["trace"]):
        outs = [f"C[{m}][{j}]={res['C'][m][j]}" for m in range(vis.shape[0])
                for j in range(vis.shape[1]) if vis[m][j] == t]
        row = [str(t)] + [cells[(k, j)] for k in range(S) for j in range(S)] + [", ".join(outs) or "none"]
        lines.append(" | ".join(row))
    return "\n".join(lines)


if __name__ == "__main__":
    r = simulate([[1, 2], [3, 4]], [[5, 6], [7, 8]])
    print(format_trace(r, 2))
    print("C =", r["C"].tolist(), " MACs per cycle:", r["macs_per_cycle"])
