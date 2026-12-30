"""Trained circuits built from CNOT blocks between neighbours.

One CNOT leaves room for four free angles, so ``k`` CNOTs reach at most ``4 k + 2 n``
parameters. The layers in ``variational.py`` stay well below that limit because their CNOTs
share rotations. Here every CNOT gets its own four, which needs far fewer CNOTs for the same
state, and all of them act on neighbouring qubits, so a chain device needs no routing.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import cycle, islice

import numpy as np
from qiskit import QuantumCircuit

from ..states import normalize, num_qubits
from .variational import GOOD_ENOUGH, descend

Array = np.ndarray
Pair = tuple[int, int]


class Blocks:
    """RY and RZ on every qubit, then for each pair a CNOT followed by RY and RZ on both."""

    def __init__(self, n: int, pairs: Iterable[Pair]):
        self.n, self.pairs = n, tuple(pairs)
        if n < 1 or any(a == b or not (0 <= a < n and 0 <= b < n) for a, b in self.pairs):
            raise ValueError("every pair must name two different qubits of the circuit")
        self.size = 2 * n + 4 * len(self.pairs)
        index = np.arange(2**n)
        # Row a + 2 b of a table lists the basis states in which the pair has bits a and b.
        self._rows = {}
        for a, b in set(self.pairs):
            zero = index[(index >> a) & 1 | (index >> b) & 1 == 0]
            self._rows[a, b] = np.stack(
                [zero, zero | 1 << a, zero | 1 << b, zero | 1 << a | 1 << b]
            )
        self._halves = [index[(index >> q) & 1 == 0] for q in range(n)]

    def _split(self, parameters: Array) -> tuple[Array, Array]:
        first, rest = np.split(np.asarray(parameters, float), [2 * self.n])
        return first.reshape(self.n, 2), rest.reshape(len(self.pairs), 2, 2)

    def circuit(self, parameters: Array) -> QuantumCircuit:
        """Bound circuit for the given parameters."""
        first, rest = self._split(parameters)
        circuit = QuantumCircuit(self.n, name="blocks")

        def rotate(angles: Array, q: int) -> None:
            circuit.ry(angles[0], q)
            circuit.rz(angles[1], q)

        for q in range(self.n):
            rotate(first[q], q)
        for pair, angles in zip(self.pairs, rest, strict=True):
            circuit.cx(*pair)
            rotate(angles[0], pair[0])
            rotate(angles[1], pair[1])
        return circuit

    @staticmethod
    def _rotations(angles: Array) -> Array:
        """RZ times RY for an array of angle pairs."""
        cos, sin = np.cos(angles[..., 0] / 2), np.sin(angles[..., 0] / 2)
        phase = np.exp(-0.5j * angles[..., 1])
        out = np.empty((*angles.shape[:-1], 2, 2), dtype=complex)
        out[..., 0, 0], out[..., 0, 1] = phase * cos, -phase * sin
        out[..., 1, 0], out[..., 1, 1] = phase.conj() * sin, phase.conj() * cos
        return out

    @staticmethod
    def _slopes(reduced: Array, angles: Array, overlap: complex) -> Array:
        """Derivatives with respect to RY and RZ from the 2 by 2 matrix after the rotation."""
        turn = np.exp(1j * angles[..., 1])
        d_ry = 0.5 * (turn * reduced[..., 1, 0] - turn.conj() * reduced[..., 0, 1])
        d_rz = -0.5j * (reduced[..., 0, 0] - reduced[..., 1, 1])
        return -2 * np.real(np.conj(overlap) * np.stack([d_ry, d_rz], axis=-1))

    def loss(self, parameters: Array, target: Array) -> tuple[float, Array]:
        """Infidelity and its exact gradient, from one forward and one backward pass."""
        first, rest = self._split(parameters)
        count = len(self.pairs)
        single, after = self._rotations(first), self._rotations(rest)
        gates = np.einsum("kij,kab->kiajb", after[:, 1], after[:, 0]).reshape(count, 4, 4)
        gates = gates[:, :, [0, 3, 2, 1]]  # the CNOT swaps the rows with the control set

        start = np.ones(1, dtype=complex)
        for q in range(self.n):
            start = np.kron(single[q, :, 0], start)
        state, outputs = start.copy(), []
        for gate, pair in zip(gates, self.pairs, strict=True):
            rows = self._rows[pair]
            outputs.append(gate @ state[rows])
            state[rows] = outputs[-1]
        overlap = np.vdot(target, state)

        back = np.array(target, dtype=complex)
        both = np.empty((count, 4, 4), dtype=complex)
        for k in range(count - 1, -1, -1):
            rows = self._rows[self.pairs[k]]
            part = back[rows]
            both[k] = part.conj() @ outputs[k].T
            back[rows] = gates[k].conj().T @ part
        split = both.reshape(count, 2, 2, 2, 2)  # indices b, a, b', a'
        reduced = np.stack([np.einsum("kbabc->kac", split), np.einsum("kbaca->kbc", split)], axis=1)
        alone = np.empty((self.n, 2, 2), dtype=complex)
        for q, zero in enumerate(self._halves):
            bits = np.stack([zero, zero | 1 << q])
            alone[q] = back[bits].conj() @ start[bits].T
        gradient = np.concatenate(
            [
                self._slopes(alone, first, overlap).reshape(-1),
                self._slopes(reduced, rest, overlap).reshape(-1),
            ]
        )
        return float(1 - abs(overlap) ** 2), gradient


def brick(n: int, count: int, start: int = 0) -> tuple[Pair, ...]:
    """Pairs that alternate between even and odd neighbours, like bricks in a wall."""
    rows = [(q, q + 1) for first in (start, 1 - start) for q in range(first, n - 1, 2)]
    return tuple(islice(cycle(rows), count))


def staircase(n: int, count: int, up: bool = True) -> tuple[Pair, ...]:
    """Pairs that walk along the chain; going down, the control is the higher qubit."""
    steps = [(q, q + 1) for q in range(n - 1)]
    if not up:
        steps = [(b, a) for a, b in reversed(steps)]
    return tuple(islice(cycle(steps), count))


def patterns(n: int, count: int) -> list[tuple[Pair, ...]]:
    """The placements that are tried. No single one is best for all states."""
    options = (brick(n, count), brick(n, count, 1), staircase(n, count), staircase(n, count, False))
    return list(dict.fromkeys(options))


def cnot_limit(n: int) -> int:
    """Fewest CNOTs that can reach every ``n``-qubit state, from counting parameters.

    A state has ``2^(n+1) - 2`` real parameters, the first rotations bring ``2 n`` and every
    CNOT adds room for four. No arrangement of CNOTs and one-qubit gates can beat this.
    """
    return max(0, -((n + 1 - 2**n) // 2))


def block_levels(n: int) -> tuple[int, ...]:
    """CNOT counts worth trying: all small ones, then steps of about a fifth.

    The last one is slightly above the limit, where training reaches any state.
    """
    # Beyond these numbers noise costs more than accuracy gains, even on the best device here.
    most = 85 if n <= 8 else 200
    last = min(cnot_limit(n) + max(0, n - 2), most)
    levels, count = [], 1
    while count < last:
        levels.append(count)
        count += max(1, round(count / 5))
    return (*levels, last)


def train_blocks(
    target: Array,
    cnots: int,
    restarts: int = 3,
    seed: int = 0,
    trial_iterations: int = 50,
    max_iterations: int = 1000,
    finalists: int = 3,
) -> tuple[Blocks, Array, float]:
    """Best circuit with ``cnots`` CNOTs, as ``(ansatz, parameters, fidelity)``.

    Every placement gets a few short runs from random starts, and only the most promising
    ones are finished. That takes a third of the time of finishing all of them, and the
    result is practically the same.
    """
    target = normalize(target)
    n = num_qubits(target)
    if cnots < 0 or (n == 1 and cnots):
        raise ValueError("cnots must not be negative, and one qubit cannot have any")
    trials = []
    for number, pairs in enumerate(patterns(n, cnots)):
        ansatz, rng = Blocks(n, pairs), np.random.default_rng([seed, cnots, number])
        for _ in range(restarts):
            start = rng.uniform(-np.pi, np.pi, ansatz.size)
            run = descend(ansatz, start, target, trial_iterations)
            trials.append((run.fun, ansatz, run.x))
            if run.fun < GOOD_ENOUGH:
                return ansatz, run.x, float(1 - run.fun)
    trials.sort(key=lambda trial: trial[0])
    best = trials[0]
    for _, ansatz, start in trials[:finalists]:
        run = descend(ansatz, start, target, max_iterations)
        if run.fun < best[0]:
            best = run.fun, ansatz, run.x
        if run.fun < GOOD_ENOUGH:
            break
    return best[1], best[2], float(1 - best[0])


def blocks(target: Array, cnots: int, restarts: int = 3, seed: int = 0) -> QuantumCircuit:
    """Best trained circuit with ``cnots`` CNOTs between neighbouring qubits."""
    ansatz, parameters, _ = train_blocks(target, cnots, restarts=restarts, seed=seed)
    return ansatz.circuit(parameters)
