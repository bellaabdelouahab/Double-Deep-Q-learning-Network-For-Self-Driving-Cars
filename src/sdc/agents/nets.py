"""The networks every agent uses, and loading their weights into wider ones.

Reward terms are appended to `rewards.TERMS`, and the context ends with their weights, so a
network trained before a term existed has a narrower first layer: its inputs are the new ones
without the trailing context columns. Zero rows for those columns in the first kernel leave
every output unchanged, so an old run resumes, or a new one starts from it, exactly as it was.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import h5py
import keras
import numpy as np


def mlp(inputs: int, outputs: int, hidden: tuple[int, ...]) -> keras.Model:
    x = x_in = keras.Input((inputs,))
    for units in hidden:
        x = keras.layers.Dense(units)(x)
        x = keras.layers.LayerNormalization()(x)
        x = keras.layers.ReLU()(x)
    return keras.Model(x_in, keras.layers.Dense(outputs)(x))


def inputs_of(net: keras.Model) -> int:
    return int(net.input_shape[-1])


def hidden_of(net: keras.Model) -> tuple[int, ...]:
    return tuple(int(layer.units) for layer in net.layers[1:-1] if hasattr(layer, "units"))


def widen_rows(array: np.ndarray, rows: int, trailing: int = 0) -> np.ndarray:
    """A first-layer kernel (or an optimiser moment of one) with zero rows added for new
    context columns. They go before the last `trailing` rows: a critic's inputs end with the
    action, after the context."""
    array = np.asarray(array)
    old = array.shape[0] if array.ndim == 2 else -1
    if old == rows:
        return array
    if array.ndim != 2 or not trailing <= old < rows:
        raise ValueError(f"can't widen weights of shape {array.shape} to {rows} input rows")
    at = old - trailing
    zeros = np.zeros((rows - old, array.shape[1]), array.dtype)
    return np.concatenate([array[:at], zeros, array[at:]])


def widen_columns(array: np.ndarray, columns: int) -> np.ndarray:
    """Rows of a narrower context (or of fewer reward terms) with zeros for the new ones."""
    array = np.asarray(array)
    if array.ndim != 2 or array.shape[1] == columns:
        return array
    if array.shape[1] > columns:
        raise ValueError(f"can't narrow {array.shape[1]} columns to {columns}")
    return np.pad(array, ((0, 0), (0, columns - array.shape[1])))


def fit(weights: list[np.ndarray], like: list[np.ndarray], trailing: int = 0) -> list[np.ndarray]:
    """Saved weights (or optimiser variables) for a net whose own are `like`: any that are
    narrower first-layer kernels get zero rows, the rest must match."""
    if len(weights) != len(like):
        raise ValueError(f"expected {len(like)} arrays, got {len(weights)}")
    out = []
    for w, target in zip(weights, like, strict=True):
        w = np.asarray(w)
        if w.shape != np.shape(target):
            w = widen_rows(w, np.shape(target)[0], trailing)
            if w.shape != np.shape(target):
                raise ValueError(f"weights of shape {w.shape} don't fit {np.shape(target)}")
        out.append(w)
    return out


def saved_inputs(path: Path) -> int:
    """The input width of the network in a `.weights.h5` file, from its first Dense kernel."""
    with h5py.File(path, "r") as f:
        return int(f["layers/dense/vars/0"].shape[0])


def read_weights(path: Path, net: keras.Model) -> list[np.ndarray]:
    """The weights in a `.weights.h5` saved from a net shaped like `net`, maybe narrower."""
    source = mlp(saved_inputs(path), int(net.output_shape[-1]), hidden_of(net))
    source.load_weights(path)
    return list(source.get_weights())


def load_weights(net: keras.Model, path: Path, trailing: int = 0) -> None:
    """`net.load_weights`, also from a net with a narrower context."""
    if saved_inputs(path) == inputs_of(net):
        net.load_weights(path)
    else:
        net.set_weights(fit(read_weights(path, net), net.get_weights(), trailing))


def load_model_weights(net: keras.Model, path: Path) -> None:
    """The weights of a saved `.keras` model (a policy, which ends with the context) into
    `net`, also from a narrower one."""
    saved = keras.models.load_model(path, safe_mode=True).get_weights()
    net.set_weights(fit(saved, net.get_weights()))
