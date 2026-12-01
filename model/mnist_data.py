"""Dataset loading.

--dataset mnist   MNIST idx files cached in model/data/ (downloaded from public mirrors if absent).
--dataset digits  scikit-learn's bundled 8x8 digits upsampled to 28x28. Offline stand-in used ONLY
                  to self-test the pipeline; its accuracy numbers are not MNIST numbers.
"""
from __future__ import annotations
import gzip, os, struct, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
FILES = {
    "x_train": "train-images-idx3-ubyte.gz",
    "y_train": "train-labels-idx1-ubyte.gz",
    "x_test": "t10k-images-idx3-ubyte.gz",
    "y_test": "t10k-labels-idx1-ubyte.gz",
}


def _fetch(name: str) -> str:
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, name)
    if os.path.exists(path):
        return path
    last = None
    for base in MIRRORS:
        try:
            print(f"downloading {base}{name}")
            urllib.request.urlretrieve(base + name, path)
            return path
        except Exception as e:           # noqa: BLE001 - try the next mirror
            last = e
            if os.path.exists(path):
                os.remove(path)
    raise RuntimeError(
        f"Could not download {name} ({last}). Download the four MNIST idx .gz files manually "
        f"and place them in {DATA_DIR}"
    )


def _read_idx(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)


def load_mnist():
    x_tr = _read_idx(_fetch(FILES["x_train"])).reshape(-1, 784)
    y_tr = _read_idx(_fetch(FILES["y_train"]))
    x_te = _read_idx(_fetch(FILES["x_test"])).reshape(-1, 784)
    y_te = _read_idx(_fetch(FILES["y_test"]))
    return x_tr, y_tr, x_te, y_te


def load_digits_standin(seed: int = 0):
    from sklearn.datasets import load_digits
    d = load_digits()
    img = (d.images * (255.0 / 16.0)).round().astype(np.uint8)          # [n,8,8] 0..255
    big = np.kron(img, np.ones((3, 3), dtype=np.uint8))                  # [n,24,24]
    big = np.pad(big, ((0, 0), (2, 2), (2, 2)))                          # [n,28,28]
    x = big.reshape(-1, 784)
    y = d.target.astype(np.uint8)
    idx = np.random.default_rng(seed).permutation(len(x))
    x, y = x[idx], y[idx]
    n_tr = 1500
    return x[:n_tr], y[:n_tr], x[n_tr:], y[n_tr:]


def load(dataset: str = "mnist"):
    if dataset == "mnist":
        return load_mnist()
    if dataset == "digits":
        return load_digits_standin()
    raise ValueError(dataset)
