"""Simulated devices: a chain of ``n`` qubits cut out of an IBM calibration snapshot.

Large devices cannot be simulated whole. Instead the best connected chain of ``n`` qubits
is selected and rebuilt as an ``n``-qubit backend that keeps the original gate errors, gate
times, T1/T2 and readout errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
from qiskit.circuit import Delay, Measure, Parameter
from qiskit.providers import BackendV2, Options, QubitProperties
from qiskit.transpiler import InstructionProperties, Target
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime import fake_provider

DEVICES = {
    "manila": ("FakeManilaV2", "cx"),
    "sherbrooke": ("FakeSherbrooke", "ecr"),
    "marrakesh": ("FakeMarrakesh", "cz"),
}
MAX_QUBITS = {"manila": 5, "sherbrooke": 127, "marrakesh": 156}
_live: dict[str, BackendV2] = {}
_ONE_QUBIT_GATES = ("rz", "sx", "x", "id")


class ChainBackend(BackendV2):
    """Minimal backend that only carries a target; it is used for compiling, not running."""

    def __init__(self, target: Target, name: str):
        super().__init__(name=name)
        self._target = target

    @property
    def target(self) -> Target:
        return self._target

    @property
    def max_circuits(self) -> None:
        return None

    @classmethod
    def _default_options(cls) -> Options:
        return Options()

    def run(self, run_input, **options):
        raise NotImplementedError("ChainBackend is a compilation target only")


@dataclass(frozen=True, eq=False)
class Device:
    """An ``n``-qubit chain with its noise model."""

    name: str
    qubits: tuple[int, ...]
    noise_scale: float
    two_qubit_gate: str
    backend: ChainBackend
    noise_model: NoiseModel
    readout_error: tuple[tuple[float, float], ...]  # (P(1|0), P(0|1)) per qubit

    @property
    def target(self) -> Target:
        return self.backend.target


def use_backend(backend: BackendV2) -> str:
    """Register a backend, such as a real device, so that its current calibration is used.

    Returns the name to pass to ``get_device`` and ``best_chain``.
    """
    gates = [g for g in ("cz", "ecr", "cx") if g in backend.target.operation_names]
    if not gates:
        raise ValueError(f"{backend.name} has none of the two-qubit gates cz, ecr and cx")
    if backend.name in DEVICES and backend.name not in _live:
        raise ValueError(f"{backend.name!r} is already the name of a built-in device")
    _live[backend.name] = backend
    DEVICES[backend.name] = ("", gates[0])
    MAX_QUBITS[backend.name] = backend.target.num_qubits
    for cached in (_snapshot, best_chain, get_device):
        cached.cache_clear()  # the calibration may have changed since the last call
    return backend.name


@cache
def _snapshot(name: str) -> BackendV2:
    if name in _live:
        return _live[name]
    if name not in DEVICES:
        raise ValueError(f"unknown device {name!r}; choose from {sorted(DEVICES)}")
    return getattr(fake_provider, DEVICES[name][0])()


def _usable(target: Target, gate: str) -> tuple[set[int], dict[tuple[int, int], float]]:
    """Qubits and pairs with complete calibration data, the pairs with their error.

    Real devices report nothing for gates that are out of order, so every entry can be missing.
    """

    def complete(name: str, qubits: tuple[int, ...]) -> bool:
        props = target[name].get(qubits)
        return props is not None and None not in (props.error, props.duration) and props.error < 1

    qubits = {
        q
        for q in range(target.num_qubits)
        if all(complete(name, (q,)) for name in (*_ONE_QUBIT_GATES, "measure"))
        and None not in (target.qubit_properties[q].t1, target.qubit_properties[q].t2)
    }
    pairs = {
        pair: target[gate][pair].error
        for pair in target[gate]
        if qubits.issuperset(pair) and complete(gate, pair)
    }
    return qubits, pairs


@cache
def best_chain(name: str, n: int) -> tuple[int, ...]:
    """Chain of ``n`` connected qubits with the lowest total gate error.

    Each link counts one two-qubit gate plus a general one-qubit gate (two SX) on both of
    its qubits. Looking at two-qubit errors alone would accept qubits with bad SX gates.
    """
    target, gate = _snapshot(name).target, DEVICES[name][1]
    if not 1 <= n <= target.num_qubits:
        raise ValueError(f"{name} has {target.num_qubits} qubits, cannot provide {n}")
    usable, pairs = _usable(target, gate)
    error: dict[tuple[int, int], float] = {}
    for (a, b), pair_error in pairs.items():
        value = pair_error + 2 * (target["sx"][(a,)].error + target["sx"][(b,)].error)
        for edge in ((a, b), (b, a)):
            error[edge] = min(value, error.get(edge, np.inf))
    neighbours: dict[int, list[int]] = {}
    for a, b in error:
        neighbours.setdefault(a, []).append(b)

    best: tuple[float, tuple[int, ...]] = (np.inf, ())
    stack = [(0.0, (q,)) for q in sorted(usable)]
    while stack:
        cost, path = stack.pop()
        if cost > best[0]:
            continue
        if len(path) == n:
            best = min(best, (cost, min(path, path[::-1])))
            continue
        for q in neighbours.get(path[-1], []):
            if q not in path:
                stack.append((cost + error[path[-1], q], (*path, q)))
    if not best[1]:
        raise ValueError(f"no chain of {n} calibrated qubits on {name}")
    return best[1]


def _scaled(value: float | None, factor: float, cap: float = 1.0) -> float | None:
    return None if value is None else min(float(value) * factor, cap)


@cache
def get_device(
    name: str, n: int, noise_scale: float = 1.0, qubits: tuple[int, ...] | None = None
) -> Device:
    """Build the ``n``-qubit chain device.

    ``noise_scale`` multiplies all error rates and divides T1/T2, so 0.1 is a device ten
    times better than the snapshot. ``qubits`` overrides the automatic chain selection.
    """
    if noise_scale <= 0:
        raise ValueError("noise_scale must be positive")
    source, gate = _snapshot(name).target, DEVICES[name][1]
    chain = best_chain(name, n) if qubits is None else tuple(qubits)
    if len(chain) != n:
        raise ValueError(f"expected {n} qubits, got {chain}")
    position = {q: i for i, q in enumerate(chain)}

    target = Target(
        num_qubits=n,
        dt=source.dt,
        granularity=source.granularity,
        min_length=source.min_length,
        pulse_alignment=source.pulse_alignment,
        acquire_alignment=source.acquire_alignment,
        qubit_properties=[
            QubitProperties(
                t1=source.qubit_properties[q].t1 / noise_scale,
                t2=source.qubit_properties[q].t2 / noise_scale,
                frequency=source.qubit_properties[q].frequency,
            )
            for q in chain
        ],
    )
    for op in _ONE_QUBIT_GATES:
        props = {
            (position[q],): InstructionProperties(
                duration=source[op][(q,)].duration,
                error=_scaled(source[op][(q,)].error, noise_scale),
            )
            for q in chain
        }
        target.add_instruction(source.operation_from_name(op), props)
    pairs = {
        (position[a], position[b]): InstructionProperties(
            duration=p.duration, error=_scaled(p.error, noise_scale)
        )
        for (a, b), p in source[gate].items()
        if p is not None and a in position and b in position and abs(position[a] - position[b]) == 1
    }
    target.add_instruction(source.operation_from_name(gate), pairs)
    target.add_instruction(
        Measure(),
        {
            (position[q],): InstructionProperties(
                duration=source["measure"][(q,)].duration,
                error=_scaled(source["measure"][(q,)].error, noise_scale, 0.5),
            )
            for q in chain
        },
    )
    target.add_instruction(Delay(Parameter("t")), {(i,): None for i in range(n)})

    backend = ChainBackend(target, f"{name}-{n}")
    readout = tuple(
        (target["measure"][(i,)].error, target["measure"][(i,)].error) for i in range(n)
    )
    return Device(
        name=name,
        qubits=chain,
        noise_scale=noise_scale,
        two_qubit_gate=gate,
        backend=backend,
        noise_model=NoiseModel.from_backend(backend),
        readout_error=readout,
    )
