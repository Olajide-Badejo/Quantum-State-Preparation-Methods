"""Variational state preparation with exact gradients."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import OptimizeResult, minimize

from ..states import normalize, num_qubits

Array = np.ndarray


@dataclass(frozen=True)
class Training:
    """Result of one optimisation: best parameters and how every restart ended."""

    parameters: Array
    fidelity: float
    restart_fidelities: tuple[float, ...]
    evaluations: int
    converged: int


class Ansatz:
    """``depth`` layers of RY and RZ on every qubit with a CNOT chain between layers."""

    def __init__(self, n: int, depth: int):
        if n < 1 or depth < 1:
            raise ValueError("n and depth must be positive")
        self.n, self.depth, self.size = n, depth, 2 * n * depth
        index = np.arange(2**n)
        permutation = index
        for q in range(n - 1):
            step = index ^ (((index >> q) & 1) << (q + 1))
            permutation = permutation[step]
        self._chain = permutation  # state after the chain is state[permutation]
        self._unchain = np.argsort(permutation)
        # The state is handled as a matrix: rows are the high qubits, columns the low ones.
        self._low, self._high = range(n // 2), range(n // 2, n)
        self._shape = (2 ** len(self._high), 2 ** len(self._low))

    def circuit(self, parameters: Array) -> QuantumCircuit:
        """Bound circuit for the given parameters."""
        theta = np.asarray(parameters, float).reshape(self.depth, self.n, 2)
        circuit = QuantumCircuit(self.n, name="variational")
        for layer in range(self.depth):
            for q in range(self.n):
                circuit.ry(theta[layer, q, 0], q)
                circuit.rz(theta[layer, q, 1], q)
            if layer < self.depth - 1:
                for q in range(self.n - 1):
                    circuit.cx(q, q + 1)
        return circuit

    @staticmethod
    def _product(gates: Array, qubits: range) -> Array:
        """Tensor product over ``qubits`` for every layer; the first one varies fastest."""
        depth = len(gates)
        out = np.ones((depth, 1, 1), dtype=complex)
        for q in qubits:
            size = 2 * out.shape[1]
            out = np.einsum("dab,dij->daibj", gates[:, q], out).reshape(depth, size, size)
        return out

    @staticmethod
    def _reduced(matrix: Array, k: int) -> Array:
        """Single-qubit blocks ``r[layer, qubit, a, b]`` of a batch of ``k``-qubit matrices."""
        index, bits = np.arange(2**k), 1 << np.arange(k)
        zero = np.array([index[index & bit == 0] for bit in bits]).reshape(k, -1)
        pair = (zero, zero | bits[:, None])
        rows = [[matrix[:, pair[a], pair[b]].sum(axis=-1) for b in (0, 1)] for a in (0, 1)]
        return np.array(rows).transpose(2, 3, 0, 1)

    def loss(self, parameters: Array, target: Array) -> tuple[float, Array]:
        """Infidelity and its exact gradient by the adjoint method (Jones and Gacon).

        One forward and one backward pass give all derivatives, so the cost does not grow
        with the number of parameters the way finite differences do.
        """
        theta = parameters.reshape(self.depth, self.n, 2)
        cos, sin = np.cos(theta[..., 0] / 2), np.sin(theta[..., 0] / 2)
        phase = np.exp(-0.5j * theta[..., 1])
        gates = np.empty((self.depth, self.n, 2, 2), dtype=complex)  # RZ times RY
        gates[..., 0, 0], gates[..., 0, 1] = phase * cos, -phase * sin
        gates[..., 1, 0], gates[..., 1, 1] = phase.conj() * sin, phase.conj() * cos
        high = self._product(gates, self._high)
        low = self._product(gates, self._low).transpose(0, 2, 1)

        forward = np.empty((self.depth, *self._shape), dtype=complex)
        backward = np.empty_like(forward)
        state = np.zeros(self._shape, dtype=complex)
        state[0, 0] = 1
        for i in range(self.depth):
            if i:
                state = state.reshape(-1)[self._chain].reshape(self._shape)
            state = forward[i] = high[i] @ state @ low[i]
        overlap = np.vdot(target, state)
        back = target.reshape(self._shape)
        for i in range(self.depth - 1, -1, -1):
            backward[i] = back
            if i:
                back = high[i].conj().T @ back @ low[i].conj().T
                back = back.reshape(-1)[self._unchain].reshape(self._shape)

        conj = backward.conj()
        r = self._reduced(conj @ forward.transpose(0, 2, 1), len(self._high))
        if len(self._low):
            low_part = self._reduced(conj.transpose(0, 2, 1) @ forward, len(self._low))
            r = np.concatenate([low_part, r], axis=1)
        gradient = np.empty_like(theta)
        turn = phase**2
        d_ry = 0.5 * (turn.conj() * r[..., 1, 0] - turn * r[..., 0, 1])
        d_rz = -0.5j * (r[..., 0, 0] - r[..., 1, 1])
        gradient[..., 0] = -2 * np.real(overlap.conj() * d_ry)
        gradient[..., 1] = -2 * np.real(overlap.conj() * d_rz)
        return float(1 - abs(overlap) ** 2), gradient.reshape(-1)


GOOD_ENOUGH = 1e-7  # infidelity far below anything device noise lets us see


def _stop_when_solved(intermediate_result) -> None:
    if intermediate_result.fun < GOOD_ENOUGH:
        raise StopIteration


def descend(ansatz, start: Array, target: Array, iterations: int) -> OptimizeResult:
    """One L-BFGS run on ``ansatz.loss`` from ``start``."""
    return minimize(
        ansatz.loss,
        start,
        args=(target,),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": iterations, "maxfun": 2 * iterations},
        callback=_stop_when_solved,
    )


def train(
    target: Array, depth: int, restarts: int = 6, seed: int = 0, max_iterations: int = 1000
) -> Training:
    """Fit the ansatz with L-BFGS from several random starts and keep the best run."""
    target = normalize(target)
    ansatz = Ansatz(num_qubits(target), depth)
    rng = np.random.default_rng([seed, depth])
    runs = []
    for _ in range(restarts):
        run = descend(ansatz, rng.uniform(-np.pi, np.pi, ansatz.size), target, max_iterations)
        runs.append(run)
        if run.fun < GOOD_ENOUGH:
            break
    best = min(runs, key=lambda r: r.fun)
    return Training(
        parameters=best.x,
        fidelity=float(1 - best.fun),
        restart_fidelities=tuple(float(1 - r.fun) for r in runs),
        evaluations=int(sum(r.nfev for r in runs)),
        converged=int(sum(bool(r.success) or r.fun < GOOD_ENOUGH for r in runs)),
    )


def train_derivative_free(
    target: Array, depth: int, restarts: int = 8, seed: int = 0, evaluations: int = 80
) -> Training:
    """The version 1 training: COBYLA stopped after 80 evaluations. For comparison only."""
    target = normalize(target)
    ansatz = Ansatz(num_qubits(target), depth)
    runs = []
    for r in range(restarts):
        start = np.random.default_rng(seed + r).uniform(-np.pi, np.pi, ansatz.size)
        runs.append(
            minimize(
                lambda x: ansatz.loss(x, target)[0],
                start,
                method="COBYLA",
                options={"maxiter": evaluations},
            )
        )
    best = min(runs, key=lambda r: r.fun)
    return Training(
        parameters=best.x,
        fidelity=float(1 - best.fun),
        restart_fidelities=tuple(float(1 - r.fun) for r in runs),
        evaluations=int(sum(r.nfev for r in runs)),
        converged=int(sum(bool(r.success) for r in runs)),
    )


def variational(target: Array, depth: int, restarts: int = 6, seed: int = 0) -> QuantumCircuit:
    """Train the ansatz on ``target`` and return the bound circuit."""
    target = normalize(target)
    result = train(target, depth, restarts=restarts, seed=seed)
    return Ansatz(num_qubits(target), depth).circuit(result.parameters)
