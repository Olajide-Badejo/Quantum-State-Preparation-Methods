"""Sparse state preparation: keep the largest amplitudes and merge them one by one."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from ..states import normalize, num_qubits
from .exact import multiplexed_rotation

Array = np.ndarray


def keep_largest(target: Array, k: int) -> Array:
    """Zero all but the ``k`` largest amplitudes and renormalise.

    The fidelity with the original equals the probability mass that is kept.
    """
    target = normalize(target)
    if not 1 <= k <= target.size:
        raise ValueError(f"k must be between 1 and {target.size}, got {k}")
    kept = np.argsort(-np.abs(target), kind="stable")[:k]
    truncated = np.zeros_like(target)
    truncated[kept] = target[kept]
    return normalize(truncated)


def _split(strings: list[int], n: int, used: set[int]) -> tuple[int, int, list[int]]:
    """Pick the qubit that splits ``strings`` most unevenly and return the smaller part."""
    best = None
    for q in range(n):
        if q in used:
            continue
        ones = [s for s in strings if s >> q & 1]
        zeros = [s for s in strings if not s >> q & 1]
        if not ones or not zeros:
            continue
        value, part = (1, ones) if len(ones) < len(zeros) else (0, zeros)
        score = abs(len(ones) - len(zeros))
        if best is None or score > best[0]:
            best = (score, q, value, part)
    _, q, value, part = best
    return q, value, part


def _choose_pair(strings: list[int], n: int) -> tuple[int, int, int, list[tuple[int, int]]]:
    """Two basis states to merge, the qubit telling them apart, and the isolating controls."""
    controls: list[tuple[int, int]] = []
    part = strings
    while len(part) > 1:
        q, value, part = _split(part, n, {c for c, _ in controls})
        controls.append((q, value))
    first = part[0]
    pivot, _ = controls.pop()
    others = [
        s for s in strings if s != first and all((s >> q & 1) == value for q, value in controls)
    ]
    while len(others) > 1:
        q, value, others = _split(others, n, {c for c, _ in controls} | {pivot})
        controls.append((q, value))
    return first, others[0], pivot, controls


def _controlled_su2(
    circuit: QuantumCircuit, gate: Array, controls: list[int], pattern: int, target: int
) -> None:
    """Apply a determinant-one ``gate`` to ``target`` when ``controls`` read ``pattern``.

    ``gate = V RZ(angle) V^dagger``, so only the RZ needs controls. As a multiplexed rotation
    it costs ``2**c`` CNOTs for ``c`` controls, which is cheaper than generic
    multi-controlled synthesis for the few controls needed here.
    """
    if not controls:
        circuit.unitary(gate, [target])
        return
    values, vectors = np.linalg.eig(gate)
    vectors, _ = np.linalg.qr(vectors)
    angle = -2 * np.angle(values[0])
    angles = np.zeros(2 ** len(controls))
    angles[pattern] = angle
    circuit.unitary(vectors.conj().T, [target])
    multiplexed_rotation(circuit, "z", angles, controls, target)
    circuit.cx(controls[-1], target)
    circuit.unitary(vectors, [target])


def sparse(target: Array, k: int | None = None) -> QuantumCircuit:
    """Gleinig-Hoefler preparation of the ``k`` largest amplitudes.

    ``k=None`` keeps every non-zero amplitude, which is exact. The algorithm works backwards:
    it merges basis states pairwise until one is left, and the circuit is the inverse. It
    needs O(k n) CNOTs instead of O(2**n).
    """
    target = normalize(target)
    n = num_qubits(target)
    if k is None:
        k = int(np.sum(np.abs(target) > 1e-12))
    state = keep_largest(target, k)
    amplitude = {int(i): state[i] for i in np.flatnonzero(np.abs(state) > 1e-12)}

    merge = QuantumCircuit(n, name="sparse")  # maps the state to |0...0>
    while len(amplitude) > 1:
        first, second, pivot, controls = _choose_pair(list(amplitude), n)
        moves = []
        for q in range(n):  # make the pair differ in the pivot qubit only
            if q != pivot and (first ^ second) >> q & 1:
                merge.cx(pivot, q)
                moves.append(q)
        flip = sum(1 << q for q in moves)

        def moved(s: int, flip: int = flip, pivot: int = pivot) -> int:
            return s ^ flip if s >> pivot & 1 else s

        amplitude = {moved(s): a for s, a in amplitude.items()}
        first, second = moved(first), moved(second)
        zero, one = (first, second) if second >> pivot & 1 else (second, first)
        a, b = amplitude[zero], amplitude[one]
        norm = np.hypot(abs(a), abs(b))
        rotation = np.array([[np.conj(a), np.conj(b)], [-b, a]]) / norm
        pattern = sum((second >> q & 1) << i for i, (q, _) in enumerate(controls))
        _controlled_su2(merge, rotation, [q for q, _ in controls], pattern, pivot)
        del amplitude[one]
        amplitude[zero] = norm
    last = next(iter(amplitude))
    for q in range(n):
        if last >> q & 1:
            merge.x(q)
    circuit = merge.inverse()
    circuit.name = "sparse"
    return circuit
