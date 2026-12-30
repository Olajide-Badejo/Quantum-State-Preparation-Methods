"""Compile a preparation circuit for a device and measure what noise leaves of it."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.transpiler import PassManager, generate_preset_pass_manager
from qiskit_aer import AerSimulator

from .devices import Device
from .metrics import expectation, normalized_classical_fidelity, state_fidelity

Array = np.ndarray
NOT_GATES = ("delay", "barrier")


@dataclass(frozen=True)
class Compiled:
    """A circuit in device gates. ``layout[q]`` is the device qubit that ends up holding ``q``."""

    circuit: QuantumCircuit
    layout: tuple[int, ...]
    two_qubit_gates: int
    gates: int
    depth: int
    duration: float  # seconds; NaN if the circuit was not scheduled


@lru_cache(maxsize=256)
def _pass_manager(device: Device, level: int, seed: int, options: tuple) -> PassManager:
    """Building the pipeline takes longer than running it on small circuits, so keep it."""
    settings = dict(options)
    if "initial_layout" in settings:
        settings["initial_layout"] = list(settings["initial_layout"])
    return generate_preset_pass_manager(
        optimization_level=level, backend=device.backend, seed_transpiler=seed, **settings
    )


def compile_circuit(
    circuit: QuantumCircuit,
    device: Device,
    optimization_level: int = 2,
    schedule: bool = True,
    seeds: tuple[int, ...] = (0, 1, 2, 3),
    **options,
) -> Compiled:
    """Compile with several transpiler seeds and keep the circuit with fewest two-qubit gates.

    With ``schedule=True`` the gaps in which a qubit waits become explicit delays, so the
    noise model can apply relaxation to idle qubits. The same policy is used for all methods.
    """
    if circuit.num_qubits != device.target.num_qubits:
        raise ValueError("circuit and device must have the same number of qubits")
    if schedule:
        options["scheduling_method"] = "alap"
    frozen = tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in options.items())
    best = None
    for seed in seeds:
        out = _pass_manager(device, optimization_level, seed, frozen).run(circuit)
        two = sum(1 for i in out.data if len(i.qubits) == 2 and i.operation.name != "barrier")
        depth = out.depth(lambda i: i.operation.name not in NOT_GATES)
        if best is None or (two, depth) < best[0]:
            best = ((two, depth), out)
    (two, depth), out = best
    n = circuit.num_qubits
    layout = tuple(range(n)) if out.layout is None else tuple(out.layout.final_index_layout())
    gates = sum(count for name, count in out.count_ops().items() if name not in NOT_GATES)
    duration = out.estimate_duration(device.target, unit="s") if schedule else float("nan")
    return Compiled(out, layout, two, gates, depth, duration)


def _device_index(layout: tuple[int, ...]) -> Array:
    """Map each logical basis index to the matching index on the device qubits."""
    index = np.arange(2 ** len(layout))
    return sum(((index >> q) & 1) << p for q, p in enumerate(layout))


def compiled_state(compiled: Compiled) -> Array:
    """Noise-free output of the compiled circuit, in logical qubit order."""
    bare = compiled.circuit.copy_empty_like()
    for item in compiled.circuit.data:
        if item.operation.name not in NOT_GATES:
            bare.append(item)
    return Statevector(bare).data[_device_index(compiled.layout)]


def noisy_state(compiled: Compiled, device: Device) -> Array:
    """Density matrix after device noise, in logical qubit order."""
    circuit = compiled.circuit.copy()
    circuit.save_density_matrix()
    simulator = AerSimulator(
        method="density_matrix", noise_model=device.noise_model, max_parallel_threads=1
    )
    result = simulator.run(circuit, shots=1).result()
    if not result.success:
        raise RuntimeError(f"simulation failed: {result.status}")
    rho = np.asarray(result.data(0)["density_matrix"])
    index = _device_index(compiled.layout)
    return rho[np.ix_(index, index)]


def measured_distribution(rho: Array, compiled: Compiled, device: Device) -> Array:
    """Exact outcome distribution of ``rho`` including readout errors (no shot noise)."""
    n = len(compiled.layout)
    p = np.clip(np.real(np.diag(rho)), 0, None).reshape((2,) * n)
    for q, physical in enumerate(compiled.layout):
        p10, p01 = device.readout_error[physical]
        confusion = np.array([[1 - p10, p01], [p10, 1 - p01]])
        axis = n - 1 - q
        p = np.moveaxis(np.tensordot(confusion, p, axes=(1, axis)), 0, axis)
    p = p.reshape(-1)
    return p / p.sum()


def idle_fidelity(seconds: float, t1: float, t2: float) -> float:
    """Process fidelity of a qubit that waits for ``seconds``."""
    t2 = min(t2, 2 * t1)
    return float((1 + np.exp(-seconds / t1) + 2 * np.exp(-seconds / t2)) / 4)


def estimated_success(compiled: Compiled, device: Device) -> float:
    """Probability that no error occurs, from calibration data alone (no simulation).

    Product of process fidelities over all gates and idle periods. Cheap to evaluate at any
    size, so it is used to choose the approximation level before running anything. A gate
    cannot be better than the relaxation during its own duration, and the noise model applies
    the same limit. Waiting before the first gate is free: a qubit in zero has nothing to lose.
    """
    target, total = device.target, 0.0
    started: set[int] = set()
    for item in compiled.circuit.data:
        name = item.operation.name
        if name == "barrier":
            continue
        qubits = tuple(compiled.circuit.find_bit(q).index for q in item.qubits)
        if name == "delay":
            if qubits[0] not in started:
                continue
            time = item.operation.duration
            seconds, error = time * target.dt if item.operation.unit == "dt" else time, 0.0
        else:
            seconds, error = target[name][qubits].duration, target[name][qubits].error or 0.0
            if name != "rz":  # a phase leaves a qubit in zero as it is
                started.update(qubits)
        d = 2 ** len(qubits)
        relaxation = 1.0
        for q in qubits:
            props = target.qubit_properties[q]
            relaxation *= idle_fidelity(seconds, props.t1, props.t2)
        total += np.log(max(min(1 - error * (d + 1) / d, relaxation), 1e-12))
    return float(np.exp(total))


@dataclass(frozen=True)
class Estimate:
    """What calibration data alone say about a circuit."""

    compiled: Compiled
    f_ideal: float  # fidelity without noise
    success: float  # probability that nothing goes wrong

    @property
    def f_estimated(self) -> float:
        return self.f_ideal * self.success


def estimate(circuit: QuantumCircuit, target: Array, device: Device, **compile_options) -> Estimate:
    """Compile a circuit and predict its fidelity without simulating any noise."""
    compiled = compile_circuit(circuit, device, **compile_options)
    ideal = Statevector(circuit).data
    overlap = state_fidelity(ideal, compiled_state(compiled))
    if overlap < 1 - 1e-6:  # Qiskit itself rounds each two-qubit block to about 1e-9
        raise RuntimeError(f"compilation changed the state, overlap {overlap:.8f}")
    return Estimate(compiled, state_fidelity(target, ideal), estimated_success(compiled, device))


def simulate(
    plan: Estimate, target: Array, device: Device, observable: Array | None = None
) -> dict:
    """Simulate a compiled circuit with noise and return a flat dictionary of results.

    With an ``observable`` (a Hermitian matrix) its expectation value in the noisy state is
    added as ``answer``.
    """
    compiled = plan.compiled
    rho = noisy_state(compiled, device)
    p_ideal = np.abs(target) ** 2
    result = {
        "two_qubit_gates": compiled.two_qubit_gates,
        "gates": compiled.gates,
        "depth": compiled.depth,
        "duration_us": compiled.duration * 1e6,
        "f_ideal": plan.f_ideal,
        "f_noisy": state_fidelity(target, rho),
        "f_measured": normalized_classical_fidelity(
            p_ideal, measured_distribution(rho, compiled, device)
        ),
        "success": plan.success,
        "f_estimated": plan.f_estimated,
    }
    if observable is not None:
        result["answer"] = expectation(observable, rho)
    return result


def evaluate(
    circuit: QuantumCircuit,
    target: Array,
    device: Device,
    observable: Array | None = None,
    **compile_options,
) -> dict:
    """Compile, simulate and score one circuit."""
    plan = estimate(circuit, target, device, **compile_options)
    return simulate(plan, target, device, observable)
