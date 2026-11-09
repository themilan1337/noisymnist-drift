"""MNIST download (Keras mirror, mnist.npz). Raw file stays out of git (data/raw/)."""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "mnist.npz"


def load_mnist(path: Path = PATH):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    with np.load(path) as d:
        return d["x_train"], d["y_train"], d["x_test"], d["y_test"]


def sha256(path: Path = PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
