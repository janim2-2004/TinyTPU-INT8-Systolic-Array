"""One command: train -> quantize -> verify the integer model -> write golden files.

    python model/run_all.py --dataset mnist          # real flow (downloads MNIST on first run)
    python model/run_all.py --dataset digits         # offline pipeline self-test (NOT MNIST numbers)
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
from mnist_data import load
from train_float import train, accuracy, ART
from quantize import quantize
from intmodel import pixels_to_q, predict
from goldenio import write_case

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "digits"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pct", type=float, default=99.9, help="activation calibration percentile")
    ap.add_argument("--B", type=int, default=64, help="golden batch size")
    ap.add_argument("--S", type=int, nargs="*", default=[4, 8])
    ap.add_argument("--out", default=os.path.join(ROOT, "golden"))
    a = ap.parse_args()
    epochs = a.epochs or (15 if a.dataset == "mnist" else 60)

    x_tr, y_tr, x_te, y_te = load(a.dataset)
    print(f"dataset {a.dataset}: {len(x_tr)} train / {len(x_te)} test")
    p = train(x_tr, y_tr, epochs=epochs, seed=a.seed)
    acc_f = accuracy(p, x_te, y_te)

    q = quantize(p, x_tr[:10000], pct=a.pct)
    x_q = pixels_to_q(x_te)
    pred_i = predict(x_q, q, S=8)
    acc_i = float((pred_i == y_te).mean())
    pred_i4 = predict(x_q[:2000], q, S=4)
    assert (pred_i4 == pred_i[:2000]).all(), "results must not depend on S"
    agree = float((pred_i == np.argmax(
        (np.maximum(((x_q.astype(np.float32) / 127.0) @ p['W1']) + p['b1'], 0) @ p['W2'] + p['b2']), 1)).mean())

    print(f"\nfloat test accuracy   : {acc_f * 100:6.2f}%")
    print(f"integer test accuracy : {acc_i * 100:6.2f}%   (n1 = {q['n1']}, pct = {a.pct})")
    print(f"float/int prediction agreement: {agree * 100:.2f}%")
    if acc_f - acc_i > 0.01:
        print("WARNING: integer model is >1 point below float; try --pct 99.99 or 99.5 or more epochs")

    os.makedirs(ART, exist_ok=True)
    np.savez(os.path.join(ART, "quant_model.npz"), W1=q["W1"], b1=q["b1"], n1=q["n1"],
             W2=q["W2"], b2=q["b2"])
    meta = {"dataset": a.dataset, "float_acc": acc_f, "int_acc": acc_i, "seed": a.seed,
            "batch_source": "first B test images"}
    xb = x_q[:a.B]
    for S in a.S:
        write_case(a.out, q, xb, S, meta)
    np.savetxt(os.path.join(a.out, "test_pred_int.txt"), pred_i, fmt="%d")
    np.savetxt(os.path.join(a.out, "test_labels.txt"), y_te, fmt="%d")
    with open(os.path.join(ART, "summary.json"), "w") as f:
        json.dump({"dataset": a.dataset, "float_acc": acc_f, "int_acc": acc_i, "n1": q["n1"],
                   "agreement_float_int": agree, "epochs": epochs}, f, indent=2)
    print(f"\ngolden files written to {a.out}")


if __name__ == "__main__":
    main()
