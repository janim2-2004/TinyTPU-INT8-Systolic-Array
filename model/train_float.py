"""Train the 784-64-10 float MLP in plain NumPy (no deep-learning framework needed).

The float network is trained on exactly the inputs the hardware sees:
    x_f = (pixel >> 1) / 127        (so the quantized input is exact: x_q = pixel >> 1)
Layout: y = x @ W + b with W shaped [inputs, outputs], the same orientation the array uses.
"""
from __future__ import annotations
import argparse, os
import numpy as np
from mnist_data import load
from spec import INPUT_DEN, K1, N1, N2

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")


def float_input(pixels_u8: np.ndarray) -> np.ndarray:
    return (np.asarray(pixels_u8, dtype=np.uint8) >> 1).astype(np.float32) / INPUT_DEN


def forward(p, x):
    h = np.maximum(x @ p["W1"] + p["b1"], 0.0)
    return h, h @ p["W2"] + p["b2"]


def accuracy(p, x_u8, y):
    _, z = forward(p, float_input(x_u8))
    return float((z.argmax(1) == y).mean())


def train(x_u8, y, epochs=15, batch=128, lr=1e-3, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    p = {
        "W1": (rng.standard_normal((K1, N1)) * np.sqrt(2.0 / K1)).astype(np.float32),
        "b1": np.zeros(N1, np.float32),
        "W2": (rng.standard_normal((N1, N2)) * np.sqrt(2.0 / N1)).astype(np.float32),
        "b2": np.zeros(N2, np.float32),
    }
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(val) for k, val in p.items()}
    x = float_input(x_u8)
    n = len(x)
    t = 0
    b1_, b2_, eps = 0.9, 0.999, 1e-8
    for ep in range(epochs):
        perm = rng.permutation(n)
        lr_ep = lr * (0.5 * (1 + np.cos(np.pi * ep / epochs)))        # cosine decay
        loss_sum = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, yb = x[idx], y[idx]
            h, z = forward(p, xb)
            z -= z.max(1, keepdims=True)
            e = np.exp(z)
            pr = e / e.sum(1, keepdims=True)
            loss_sum += -np.log(pr[np.arange(len(yb)), yb] + 1e-12).sum()
            dz = pr
            dz[np.arange(len(yb)), yb] -= 1.0
            dz /= len(yb)
            g = {"W2": h.T @ dz, "b2": dz.sum(0)}
            dh = dz @ p["W2"].T
            dh[h <= 0] = 0.0
            g["W1"] = xb.T @ dh
            g["b1"] = dh.sum(0)
            t += 1
            for k in p:
                m[k] = b1_ * m[k] + (1 - b1_) * g[k]
                v[k] = b2_ * v[k] + (1 - b2_) * g[k] ** 2
                mh = m[k] / (1 - b1_ ** t)
                vh = v[k] / (1 - b2_ ** t)
                p[k] -= (lr_ep * mh / (np.sqrt(vh) + eps)).astype(np.float32)
        if verbose:
            print(f"  epoch {ep + 1:2d}/{epochs}  train loss {loss_sum / n:.4f}")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "digits"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    x_tr, y_tr, x_te, y_te = load(a.dataset)
    p = train(x_tr, y_tr, epochs=a.epochs, seed=a.seed)
    acc = accuracy(p, x_te, y_te)
    print(f"float test accuracy: {acc * 100:.2f}%")
    os.makedirs(ART, exist_ok=True)
    np.savez(os.path.join(ART, "float_model.npz"), float_acc=acc, **p)


if __name__ == "__main__":
    main()
