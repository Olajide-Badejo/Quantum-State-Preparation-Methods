"""Matrix product state preparation with a staircase of small gates."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from ..states import normalize, num_qubits
from .exact import NEGLIGIBLE, isometry, isometry_block

Array = np.ndarray


def mps(target: Array, bond: int) -> QuantumCircuit:
    """Prepare the matrix product approximation with bond dimension ``bond`` (a power of two).

    Each step acts on ``log2(bond) + 1`` neighbouring qubits (Schon et al.), so the
    CNOT count is linear in ``n`` and no long-range gates are needed. ``bond = 1`` is a
    product state and uses no entangling gates at all.
    """
    target = normalize(target)
    n = num_qubits(target)
    m = bond.bit_length() - 1
    if bond < 1 or 2**m != bond:
        raise ValueError(f"bond must be a power of two, got {bond}")
    if m >= n - 1:
        return isometry(target)

    # Sweep from the last qubit to the first. ``rest`` carries (sites left to do, bond).
    # Afterwards tensors[q][left, bit, right] is an isometry from ``left`` to (bit, right).
    index = np.arange(2**n)
    reversed_index = sum(((index >> q) & 1) << (n - 1 - q) for q in range(n))
    rest = target[np.argsort(reversed_index)].reshape(-1, 1)  # qubit 0 is now the slowest index
    tensors: list[Array] = [None] * n
    for q in range(n - 1, -1, -1):
        right = rest.shape[1]
        u, s, vh = np.linalg.svd(rest.reshape(-1, 2 * right), full_matrices=False)
        keep = min(bond, max(1, int(np.sum(s > NEGLIGIBLE))))
        tensors[q] = vh[:keep].reshape(keep, 2, right)
        rest = u[:, :keep] * (s[:keep] / np.linalg.norm(s[:keep]))
    tensors[0] = np.tensordot(rest, tensors[0], axes=1)
    tensors[0] = tensors[0] / np.linalg.norm(tensors[0])

    circuit = QuantumCircuit(n, name="mps")
    for q in range(n - m):
        qubits = list(range(q, q + m + 1))
        tensor = tensors[q]
        if q == n - m - 1:  # the last gate absorbs all remaining sites
            for later in tensors[q + 1 :]:
                tensor = np.tensordot(tensor, later, axes=1)
            left = tensor.shape[0]
            # axes: left, bit q, bit q+1, ... -> output index with bit q least significant
            tensor = tensor.reshape((left,) + (2,) * (m + 1))
            columns = tensor.transpose(0, *range(m + 1, 0, -1)).reshape(left, -1).T
        else:
            left, _, right = tensor.shape
            padded = np.zeros((left, 2, 2**m), dtype=complex)
            padded[:, :, :right] = tensor
            columns = padded.transpose(0, 2, 1).reshape(left, -1).T
        if q > 0 and left < 2**m:
            columns = _pad_columns(columns, 2**m)
        block, phases = isometry_block(columns)
        if not np.allclose(phases, phases[0]):  # only two-column blocks hand back phases
            circuit.p(np.angle(phases[1] / phases[0]), q)
        circuit.compose(block, qubits, inplace=True)
    return circuit


def _pad_columns(columns: Array, count: int) -> Array:
    """Add orthonormal columns for bond values that never occur."""
    u, _, _ = np.linalg.svd(columns, full_matrices=True)
    have = columns.shape[1]
    return np.hstack([columns, u[:, have:count]])
