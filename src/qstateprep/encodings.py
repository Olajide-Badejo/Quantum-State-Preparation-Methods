"""Encoders that map classical data to quantum states.

Encoders differ from state preparation: the circuit has a fixed shape and the data only sets
its angles. Real-valued encoders expect angles in ``[0, pi/2]``; use :class:`FeatureScaler`
to bring a data set into that range.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from qiskit import QuantumCircuit

from .methods.exact import schmidt

Array = np.ndarray


class FeatureScaler:
    """Rescale each feature to ``[0, pi/2]`` using its range over a whole data set.

    The range has to come from the data set. Scaling every sample by its own minimum and
    maximum, as version 1 did, makes samples such as (0.1, 0.2, 0.3) and (10, 20, 30)
    indistinguishable.
    """

    def __init__(self, upper: float = np.pi / 2):
        self.upper = upper

    def fit(self, data: Array) -> FeatureScaler:
        data = np.asarray(data, float)
        if data.ndim != 2 or len(data) == 0:
            raise ValueError("expected a non-empty array of shape (samples, features)")
        self.low, high = data.min(axis=0), data.max(axis=0)
        self.span = np.where(high > self.low, high - self.low, 1.0)
        return self

    def transform(self, data: Array) -> Array:
        return (np.asarray(data, float) - self.low) / self.span * self.upper


def _features(x: Array) -> Array:
    x = np.asarray(x, float)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("expected a non-empty one-dimensional array of finite numbers")
    return x


def basis_encode(bits: str) -> QuantumCircuit:
    """Computational basis state; ``bits[i]`` sets qubit ``i``."""
    if not bits or set(bits) - {"0", "1"}:
        raise ValueError("bits must be a non-empty string of 0 and 1")
    circuit = QuantumCircuit(len(bits), name="basis")
    for q, bit in enumerate(bits):
        if bit == "1":
            circuit.x(q)
    return circuit


def angle_encode(x: Array, entangle: bool = False) -> QuantumCircuit:
    """``cos(x_i)|0> + sin(x_i)|1>`` on qubit ``i``, optionally followed by a CNOT chain.

    The "pi/4 angle" encoding of Zang et al. gives the same state, so it is not listed as a
    separate method.
    """
    x = _features(x)
    circuit = QuantumCircuit(x.size, name="angle")
    for q, value in enumerate(x):
        circuit.ry(2 * value, q)
    if entangle:
        for q in range(x.size - 1):
            circuit.cx(q, q + 1)
    return circuit


def iqp_encode(x: Array, layers: int = 2) -> QuantumCircuit:
    """Hadamards, then RZ(x_i) and RZZ(x_i x_j) for every pair, repeated ``layers`` times."""
    x = _features(x)
    if layers < 1:
        raise ValueError("layers must be at least 1")
    circuit = QuantumCircuit(x.size, name="iqp")
    for _ in range(layers):
        circuit.h(range(x.size))
        for q, value in enumerate(x):
            circuit.rz(value, q)
        for a, b in combinations(range(x.size), 2):
            circuit.rzz(x[a] * x[b], a, b)
    return circuit


def amplitude_encode(x: Array) -> QuantumCircuit:
    """Store the vector in the amplitudes, padding with zeros to a power of two."""
    x = _features(x)
    size = max(2, 2 ** int(np.ceil(np.log2(x.size))))
    return schmidt(np.pad(x, (0, size - x.size)))
