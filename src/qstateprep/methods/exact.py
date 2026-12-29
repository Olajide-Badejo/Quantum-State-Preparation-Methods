"""Exact preparation, plus the low-rank approximation that falls out of the Schmidt form."""

from __future__ import annotations

from functools import cache

import numpy as np
from qiskit import QiskitError, QuantumCircuit, transpile
from qiskit.circuit.library import Isometry, RYGate, StatePreparation, UnitaryGate

from ..states import normalize, num_qubits

Array = np.ndarray
NEGLIGIBLE = 1e-6  # singular values below this carry less than 1e-12 of the probability
NUDGES = (0.0, *[1e-7] * 4, *[1e-6] * 4, *[1e-5] * 20)


def isometry(target: Array) -> QuantumCircuit:
    """Qiskit's built-in synthesis, based on the isometry decomposition of Iten et al.

    For some smooth states the built-in code diagonalises a nearly degenerate matrix and then
    rejects the result as "not unitary". A relative change of the amplitudes by 1e-7 to 1e-5
    avoids this and costs at most about 1e-10 in fidelity.
    """
    target = normalize(target)
    n = num_qubits(target)
    rng = np.random.default_rng(0)
    for nudge in NUDGES:
        gate = StatePreparation(normalize(target * (1 + nudge * rng.normal(size=target.size))))
        try:
            gate.definition  # noqa: B018  (synthesis happens on first access)
            break
        except (ValueError, QiskitError):
            continue
    else:
        raise RuntimeError("Qiskit could not synthesise this state")
    circuit = QuantumCircuit(n, name="isometry")
    circuit.append(gate, range(n))
    return circuit


def rotation_tree(target: Array) -> tuple[list[Array], list[Array]]:
    """RY and RZ angles for each level of the binary amplitude tree, root first.

    Level ``j`` holds ``2**j`` angles, one per value of the ``j`` most significant qubits.
    The state equals the tree output up to a global phase.
    """
    target = normalize(target)
    magnitude, phase = np.abs(target), np.angle(target)
    phase = np.where(magnitude > 1e-12, phase, 0.0)
    ry, rz = [], []
    while magnitude.size > 1:
        left, right = magnitude[0::2], magnitude[1::2]
        ry.append(2 * np.arctan2(right, left))
        rz.append(phase[1::2] - phase[0::2])
        phase = (phase[0::2] + phase[1::2]) / 2
        magnitude = np.hypot(left, right)
    return ry[::-1], rz[::-1]


def _gray_angles(angles: Array) -> Array:
    """Turn the angle per control value into the angle per position in the Gray-code circuit."""
    size = angles.size
    index = np.arange(size)
    gray = index ^ (index >> 1)
    parity = np.array([[bin(b & g).count("1") & 1 for b in index] for g in gray])
    return ((1 - 2 * parity) @ angles) / size


def multiplexed_rotation(
    circuit: QuantumCircuit,
    axis: str,
    angles: Array,
    controls: list[int],
    target: int,
    mirror: bool = False,
) -> None:
    """Append a rotation of ``target`` whose angle depends on the value of ``controls``.

    The final CNOT from the last control is left out (first instead of last if ``mirror``).
    Two calls back to back, the second mirrored, cancel it; otherwise the caller adds it.
    """
    rotate = circuit.ry if axis == "y" else circuit.rz
    k = len(controls)
    if k == 0:
        rotate(angles[0], target)
        return
    steps = []
    for i, angle in enumerate(_gray_angles(angles)):
        steps.append(("r", angle))
        if i < 2**k - 1:
            flipped = (i + 1) & -(i + 1)
            steps.append(("cx", controls[flipped.bit_length() - 1]))
    for kind, value in reversed(steps) if mirror else steps:
        if kind == "r":
            rotate(value, target)
        else:
            circuit.cx(value, target)


def multiplexed(target: Array) -> QuantumCircuit:
    """Uniformly controlled rotations (Mottonen et al.), written out from scratch.

    Uses at most ``2**(n+1) - 2n - 2`` CNOTs, and half of that when all amplitudes are real
    and non-negative because the RZ layers vanish.
    """
    target = normalize(target)
    n = num_qubits(target)
    circuit = QuantumCircuit(n, name="multiplexed")
    for level, (ry, rz) in enumerate(zip(*rotation_tree(target))):
        qubit = n - 1 - level
        controls = list(range(qubit + 1, n))
        needs_phase = not np.allclose(rz, 0, atol=1e-12)
        multiplexed_rotation(circuit, "y", ry, controls, qubit, mirror=False)
        if level and not needs_phase:
            circuit.cx(controls[-1], qubit)
        if needs_phase:
            multiplexed_rotation(circuit, "z", rz, controls, qubit, mirror=True)
    return circuit


def controlled_tree(target: Array) -> QuantumCircuit:
    """The same tree with one multi-controlled RY per node; real non-negative targets only.

    This is how version 1 built the circuit. It is correct but needs far more CNOTs than
    ``multiplexed`` and is kept only to show that difference.
    """
    target = normalize(target)
    if np.abs(target.imag).max() > 1e-12 or target.real.min() < -1e-12:
        raise ValueError("controlled_tree supports real non-negative targets only")
    n = num_qubits(target)
    circuit = QuantumCircuit(n, name="controlled_tree")
    for level, angles in enumerate(rotation_tree(target)[0]):
        qubit = n - 1 - level
        for value, angle in enumerate(angles):
            if level == 0:
                circuit.ry(angle, qubit)
            else:
                gate = RYGate(angle).control(level, ctrl_state=value)
                circuit.append(gate, [*range(qubit + 1, n), qubit])
    return circuit


def _complete(columns: Array) -> Array:
    """Extend orthonormal columns to a full unitary."""
    rows, cols = columns.shape
    if rows == cols:
        return columns
    u, _, _ = np.linalg.svd(columns, full_matrices=True)
    return np.hstack([columns, u[:, cols:]])


def _two_cnot_phases(unitary: Array) -> Array:
    """Phases ``p`` such that ``unitary * conj(p)`` needs at most two CNOTs.

    A gate ``u`` in SU(4) needs two CNOTs or fewer exactly when the trace of
    ``u YY u^T YY`` is real (Shende, Bullock and Markov). Multiplying the columns by the
    phases of ``exp(i angle ZZ / 2)`` gives one free parameter, enough to meet it.
    """
    u = (unitary / np.linalg.det(unitary) ** 0.25).T
    yy = np.fliplr(np.diag([-1, 1, 1, -1]))
    m = np.diag(u @ yy @ u.T @ yy)
    even, odd = m[0] + m[3], m[1] + m[2]
    angle = np.arctan2((even + odd).imag, (even - odd).real)
    return np.exp(0.5j * angle * np.array([1, -1, -1, 1]))


def isometry_block(columns: Array) -> tuple[QuantumCircuit, Array]:
    """Circuit and phases with ``columns[:, j] = phases[j] * circuit |j>``.

    Qubits beyond the input index start in zero. The phases are handed back because the
    caller can usually absorb them for free, and two-qubit blocks then need only two CNOTs
    instead of three. For larger blocks Qiskit offers two synthesis routes and neither is
    cheaper in every case, so both are tried and the one with fewer CNOTs is kept.
    """
    rows, cols = columns.shape
    n = rows.bit_length() - 1
    if cols == 1:
        return isometry(columns[:, 0]), np.ones(1)
    if n == 2:
        unitary = _complete(columns)
        phases = _two_cnot_phases(unitary)
        block = QuantumCircuit(2)
        block.unitary(unitary * phases.conj(), [0, 1])
        return block, phases[:cols]
    options = []
    for gate in (Isometry(columns, 0, 0), UnitaryGate(_complete(columns))):
        block = QuantumCircuit(n)
        block.append(gate, range(n))
        try:
            block = transpile(
                block, basis_gates=["cx", "u"], optimization_level=2, seed_transpiler=0
            )
        except QiskitError:  # the isometry route can break down on nearly dependent columns
            continue
        options.append(block)
    if not options:
        raise RuntimeError(f"no synthesis route worked for a {rows} x {cols} block")
    best = min(options, key=lambda c: (c.count_ops().get("cx", 0), c.depth()))
    return best, np.ones(cols)


def _bit_reversal(n: int) -> Array:
    return np.array([int(format(i, f"0{n}b")[::-1], 2) for i in range(2**n)])


@cache
def schmidt_ranks(n: int) -> tuple[int, ...]:
    """Useful ranks for ``n`` qubits: powers of two up to the full rank."""
    return tuple(2**m for m in range(n // 2 + 1))


def schmidt(target: Array, rank: int | None = None) -> QuantumCircuit:
    """Prepare the state through its Schmidt decomposition across the middle cut.

    With ``rank=None`` this is the exact method of Plesch and Brukner. A smaller ``rank``
    keeps only the largest Schmidt coefficients, giving low-rank state preparation.
    """
    target = normalize(target)
    n = num_qubits(target)
    if n == 1:
        return isometry(target)
    n_low = n // 2
    full = 2**n_low
    rank = full if rank is None else rank
    if not 1 <= rank <= full:
        raise ValueError(f"rank must be between 1 and {full}, got {rank}")

    v, s, wh = np.linalg.svd(target.reshape(2 ** (n - n_low), full), full_matrices=False)
    rank = min(rank, int(np.sum(s > NEGLIGIBLE)))
    m = (rank - 1).bit_length()
    width = 2**m
    weights = np.zeros(width)
    weights[:rank] = s[:rank]
    # Both index registers start at the cut, so for small ranks the copy gates stay short.
    low = list(range(n_low - 1, -1, -1))
    high = list(range(n_low, n))

    lower, lower_phase = isometry_block(wh[:width].T[_bit_reversal(n_low)])
    upper, upper_phase = isometry_block(v[:, :width])

    circuit = QuantumCircuit(n, name="schmidt")
    if m:
        circuit.compose(isometry(weights * lower_phase * upper_phase), low[:m], inplace=True)
        for a, b in zip(low[:m], high[:m]):
            circuit.cx(a, b)
    circuit.compose(lower, low, inplace=True)
    circuit.compose(upper, high, inplace=True)
    return circuit
