"""Load the real datasets with the feature and label conventions of Datasets.m."""

from gzip import open as gzip_open
from math import prod
from numbers import Integral
from pathlib import Path
from struct import unpack

import numpy as np
from scipy.io import loadmat


class Datasets:
    """Return unscaled arrays so preprocessing can be fitted on training rows."""

    def __init__(self, root_dir="datasets"):
        self.root_dir = Path(root_dir)

    def load_iris(self, path=None):
        source = self.root_dir / "iris/iris.mat" if path is None else path
        return _load_transposed_mat(source, "X", "y")

    def load_glass(self):
        data = np.loadtxt(self.root_dir / "glass/glass.dat", delimiter=",", ndmin=2)
        labels = data[:, 10].astype(int)
        labels[labels > 4] -= 1
        return data[:, 1:10], labels

    def load_libras(self):
        return _load_transposed_mat(self.root_dir / "libras/libras.mat", "DATA", "labels")

    def load_body_poses(self):
        data = np.loadtxt(self.root_dir / "body/posedb.txt", ndmin=2)
        return data[:, [0, 1, 2, 3, 6, 7, 8, 9, 12]], data[:, 13].astype(int)

    def load_mnist(self, num_samples=None):
        """Read local training IDX files as flat, unscaled images and labels 1–10."""
        directory = self.root_dir / "mnist"
        images = _load_idx(_mnist_file(directory, "images", 3), 3)
        labels = _load_idx(_mnist_file(directory, "labels", 1), 1)
        if len(images) != len(labels):
            raise ValueError("MNIST image and label counts must match")
        if np.any(labels > 9):
            raise ValueError("MNIST digit labels must be in 0–9")
        if num_samples is not None and (
            isinstance(num_samples, bool) or not isinstance(num_samples, Integral)
            or not 1 <= num_samples <= len(images)
        ):
            raise ValueError(f"num_samples must be an integer in 1–{len(images)}")
        images, labels = images[:num_samples], labels[:num_samples]
        return images.reshape(len(images), -1).astype(float), labels.astype(int) + 1


def _mnist_file(directory, kind, dimensions):
    name = f"train-{kind}.idx{dimensions}-ubyte"
    for filename in (name, name.replace(".", "-")):
        for suffix in ("", ".gz"):
            path = directory / (filename + suffix)
            if path.is_file():
                return path
    raise FileNotFoundError(f"MNIST IDX file not found at {directory / name}")


def _load_idx(path, dimensions):
    opener = gzip_open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        header = handle.read(4 * (dimensions + 1))
        if len(header) != 4 * (dimensions + 1):
            raise ValueError(f"Incomplete IDX header in {path}")
        magic, *shape = unpack(">" + "I" * (dimensions + 1), header)
        if magic != 0x0800 + dimensions or not all(shape):
            raise ValueError(f"Invalid IDX header in {path}")
        data = np.frombuffer(handle.read(), dtype=np.uint8)
    if data.size != prod(shape):
        raise ValueError(f"IDX payload size does not match its header in {path}")
    return data.reshape(shape)


def _load_transposed_mat(path, features, label_field):
    data = loadmat(path, variable_names=[features, label_field])
    labels = data[label_field].ravel().astype(int)
    if labels.min() == 0:
        labels += 1
    return data[features].T, labels
