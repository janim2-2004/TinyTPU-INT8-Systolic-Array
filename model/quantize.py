"""Post-training quantization to the TinyTPU integer scheme (see docs/spec.md).

Scheme: symmetric per-tensor INT8 weights (-127..127), input x_q = pixel >> 1 (scale 1/127),
INT32 biases at scale s_w * s_x, power-of-two requantization (right shift n1) after layer 1,
ReLU + clamp to 0..127. The final layer is not requantized (argmax on INT32 accumulators).

The power-of-two constraint is met without hurting the *activation* scale: any slack goes
into the weight scale (weights then use 50-100% of the int8 range).
"""
from __future__ import annotations
import math
import numpy as np
from spec import ACT_MAX, INPUT_DEN, W_TRAINED_MAX
from train_float import float_input


def quantize(p: dict, x_calib_u8: np.ndarray, pct: float = 99.9) -> dict:
    s_x0 = 1.0 / INPUT_DEN
    xf = float_input(x_calib_u8)
    h = np.maximum(xf @ p["W1"] + p["b1"], 0.0)
    pos = h[h > 0]
    s_h_target = float(np.percentile(pos, pct)) / ACT_MAX

    s_w1_min = float(np.abs(p["W1"]).max()) / W_TRAINED_MAX
    n1 = math.floor(math.log2(s_h_target / (s_x0 * s_w1_min)))
    n1 = max(n1, 1)                                   # hardware needs a shift of at least 1
    s_w1 = max(s_w1_min, s_h_target / (s_x0 * 2.0 ** n1))
    s_h = s_w1 * s_x0 * 2.0 ** n1

    s_w2 = float(np.abs(p["W2"]).max()) / W_TRAINED_MAX
    q = {
        "W1": np.clip(np.rint(p["W1"] / s_w1), -W_TRAINED_MAX, W_TRAINED_MAX).astype(np.int8),
        "b1": np.rint(p["b1"] / (s_w1 * s_x0)).astype(np.int32),
        "n1": int(n1),
        "W2": np.clip(np.rint(p["W2"] / s_w2), -W_TRAINED_MAX, W_TRAINED_MAX).astype(np.int8),
        "b2": np.rint(p["b2"] / (s_w2 * s_h)).astype(np.int32),
        "scales": {"s_x0": s_x0, "s_w1": s_w1, "s_h": s_h, "s_w2": s_w2,
                   "s_h_target": s_h_target, "pct": pct},
    }
    return q
