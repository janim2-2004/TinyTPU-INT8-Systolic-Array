"""Shared constants and derived-width helpers for the TinyTPU software model.

Everything numeric that the hardware must reproduce lives in docs/spec.md; the
constants here are the executable form of that document.
"""
from __future__ import annotations

ACT_MAX = 127                 # post-ReLU activations are clamped to 0..127
W_TRAINED_MAX = 127           # trained weights use the symmetric range -127..+127
INPUT_DEN = 127               # float input = (pixel >> 1) / 127
I8_MIN, I8_MAX = -128, 127
I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1

K1, N1, N2 = 784, 64, 10      # recommended network: 784 -> 64 -> 10


def pad_to_multiple(n: int, s: int) -> int:
    return ((n + s - 1) // s) * s


def bits_signed(v: int) -> int:
    """Minimum two's-complement width that holds every integer in [-v, +v]."""
    return int(v).bit_length() + 1


def derive_widths(S: int, k1: int = K1, k2: int = N1) -> dict:
    """Bit-width derivation for the datapath (worst case = full int8 x int8 operands)."""
    prod = 128 * 128                              # largest |int8 * int8|
    spec_prod = W_TRAINED_MAX * ACT_MAX           # trained weights x post-ReLU activations
    return {
        "product_bits": bits_signed(prod),
        "tile_partial_sum_max": S * prod,
        "tile_partial_sum_bits": bits_signed(S * prod),
        "layer1_acc_max_full_int8": k1 * prod,
        "layer1_acc_bits_full_int8": bits_signed(k1 * prod),
        "layer1_acc_max_spec_range": k1 * spec_prod,
        "layer1_acc_bits_spec_range": bits_signed(k1 * spec_prod),
        "layer2_acc_max_spec_range": k2 * spec_prod,
        "layer2_acc_bits_spec_range": bits_signed(k2 * spec_prod),
        "activation_bits_after_relu_clamp": ACT_MAX.bit_length(),   # 7 (stored in 8)
        "accumulator_bits_chosen": 32,
    }
