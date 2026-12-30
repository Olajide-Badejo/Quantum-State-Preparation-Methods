"""Find the best preparation circuit for one state on one device, and save it.

No noise is simulated here. Every candidate is compiled, its fidelity is predicted from the
calibration data, and the best prediction wins. The benchmark shows how good that choice is.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qasm3, qpy

from .devices import Device
from .evaluate import Estimate, estimate
from .methods import METHODS
from .states import normalize, num_qubits

Array = np.ndarray
FORMATS = (".qasm", ".qpy")


@dataclass(frozen=True)
class Candidate:
    """One circuit for the state, before compilation, with its predicted quality."""

    method: str
    level: int | None
    circuit: QuantumCircuit
    plan: Estimate

    @property
    def name(self) -> str:
        method = METHODS[self.method]
        return method.label + (f", {method.knob} {self.level}" if method.knob else "")


def load_state(path: str | Path, probabilities: bool = False) -> Array:
    """Read amplitudes from ``.npy``, or from a text file with one number per line.

    Text files may contain complex numbers such as ``0.1+0.2j``. With ``probabilities`` the
    numbers are taken as a distribution, whose square root is loaded.
    """
    path = Path(path)
    if path.suffix == ".npy":
        values = np.load(path, allow_pickle=False)
    else:
        values = np.loadtxt(path, dtype=complex, ndmin=1)
    if probabilities:
        if np.any(np.imag(values) != 0) or np.any(np.real(values) < 0):
            raise ValueError("probabilities must be real and not negative")
        values = np.sqrt(np.real(values))
    state = normalize(values)
    num_qubits(state)  # complains if the length is not a power of two
    return state


def _cnots(method: str, level: int, n: int) -> int:
    """CNOTs of a trained circuit after compilation, known before it is trained."""
    count = level if method == "blocks" else (level - 1) * (n - 1)
    return min(count, 1) if n == 2 else count  # on two qubits the compiler merges everything


def _best_case(device: Device, cnots: int) -> float:
    """Highest success probability that a circuit with this many CNOTs can have."""
    errors = [p.error for p in device.target[device.two_qubit_gate].values()]
    return max(0.0, 1 - 1.25 * min(errors)) ** cnots


def search(
    target: Array, device: Device, methods: Iterable[str] = tuple(METHODS), seed: int = 0
) -> Iterator[Candidate]:
    """Try all levels of the given methods and yield every candidate.

    Training is the slow part, so a trained circuit is skipped if the errors of its two-qubit
    gates alone already make it worse than the best circuit of the same method.
    """
    target = normalize(target)
    n = num_qubits(target)
    for name in methods:
        method, best = METHODS[name], 0.0
        for level in method.levels(n):
            if method.trained and _best_case(device, _cnots(name, level, n)) < best:
                continue
            circuit = method.build(target, level, **({"seed": seed} if method.trained else {}))
            candidate = Candidate(name, level, circuit, estimate(circuit, target, device))
            best = max(best, candidate.plan.f_estimated)
            yield candidate


def prepare(
    target: Array, device: Device, methods: Iterable[str] = tuple(METHODS), seed: int = 0
) -> Candidate:
    """Circuit with the highest predicted fidelity for ``target`` on ``device``."""
    return max(search(target, device, methods, seed), key=lambda c: c.plan.f_estimated)


def save_circuit(circuit: QuantumCircuit, path: str | Path, notes: Iterable[str] = ()) -> Path:
    """Write a circuit as OpenQASM 3 (``.qasm``, with notes as comments) or QPY (``.qpy``)."""
    path = Path(path)
    if path.suffix not in FORMATS:
        raise ValueError(f"unknown circuit format {path.suffix!r}; use one of {FORMATS}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".qpy":
        with path.open("wb") as file:
            qpy.dump(circuit, file)
    else:
        text = "".join(f"// {note}\n" for note in notes) + qasm3.dumps(circuit)
        path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path
