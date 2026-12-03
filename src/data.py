"""MNIST loading: downloads the IDX gzip files and parses them with NumPy."""
import gzip
import os
import urllib.request

import numpy as np

BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "x_train": "train-images-idx3-ubyte.gz",
    "y_train": "train-labels-idx1-ubyte.gz",
    "x_test": "t10k-images-idx3-ubyte.gz",
    "y_test": "t10k-labels-idx1-ubyte.gz",
}


def _read_images(path):
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    return data.reshape(-1, 28, 28).astype(np.float32) / 255.0


def _read_labels(path):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8).astype(np.int64)


def load_mnist(cache_dir="data"):
    os.makedirs(cache_dir, exist_ok=True)
    out = {}
    for key, fname in FILES.items():
        path = os.path.join(cache_dir, fname)
        if not os.path.exists(path):
            print(f"downloading {fname} ...")
            urllib.request.urlretrieve(BASE + fname, path)
        out[key] = _read_images(path) if key.startswith("x") else _read_labels(path)
    return out["x_train"], out["y_train"], out["x_test"], out["y_test"]
