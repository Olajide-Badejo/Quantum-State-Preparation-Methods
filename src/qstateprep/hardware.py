"""Estimate the state fidelity on a real device, where the density matrix is out of reach.

This is direct fidelity estimation (Flammia and Liu 2011; da Silva, Landon-Cardinal and Poulin
2011). With ``psi(P) = <psi|P|psi>`` the fidelity is the average of ``<P> / psi(P)`` over Pauli
operators ``P`` drawn with probability ``psi(P)^2 / 2^n``, so only the drawn operators have to
be measured.

A Pauli operator is a pair of bit masks ``(x, z)``: qubit ``q`` carries X if only bit ``q`` of
``x`` is set, Z if only bit ``q`` of ``z`` is set, and Y if both are. Its flat index is
``x * 2^n + z``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.providers import BackendV2
from qiskit.transpiler import PassManager, generate_preset_pass_manager
from qiskit.transpiler.passes import BasisTranslator
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

from .evaluate import NOT_GATES, Compiled
from .states import normalize, num_qubits

Array = np.ndarray
MAX_QUBITS = 10  # the table of expectation values has 4^n entries
NEGLIGIBLE = 1e-9  # |psi(P)| below this is rounding noise around zero
SMALLEST_FACTOR = 0.05  # dividing by less would blow the noise up more than twentyfold


@dataclass(frozen=True)
class FidelityEstimate:
    """Result of one run. The estimate is not clipped, so it can come out slightly above 1."""

    fidelity: float
    standard_error: float
    paulis: int  # number of draws, repeats included
    circuits: int
    shots: int  # per circuit
    backend: str
    two_qubit_gates: int


@dataclass(frozen=True)
class Basis:
    """One measurement setting and the Pauli operators that can be read from it."""

    x: int
    z: int
    members: tuple[int, ...]  # flat Pauli indices


@dataclass(frozen=True)
class Prepared:
    """A compiled preparation circuit. ``layout[q]`` is the device qubit that holds ``q``."""

    circuit: QuantumCircuit
    layout: tuple[int, ...]
    two_qubit_gates: int


def _parity(values: Array, bits: int) -> Array:
    out = np.zeros_like(values)
    for q in range(bits):
        out ^= (values >> q) & 1
    return out


def pauli_expectations(state: Array) -> Array:
    """``<P>`` for all Pauli operators, as a ``(2^n, 2^n)`` table indexed by ``[x, z]``.

    ``state`` is a state vector or a density matrix. For a fixed ``x`` the values for all ``z``
    are one Walsh-Hadamard transform, which costs ``n 4^n`` operations in total.
    """
    state = np.asarray(state, dtype=complex)
    n = num_qubits(state)
    if n > MAX_QUBITS:
        raise ValueError(f"at most {MAX_QUBITS} qubits are supported, got {n}")
    rho = np.outer(state, state.conj()) if state.ndim == 1 else state
    if rho.shape != (2**n, 2**n):
        raise ValueError(f"expected a vector or a square matrix, got shape {state.shape}")
    index = np.arange(2**n)
    table = rho[index, index ^ index[:, None]]
    for q in range(n):
        pairs = table.reshape(2**n, -1, 2, 2**q)
        low, high = pairs[:, :, 0], pairs[:, :, 1]
        table = np.stack([low + high, low - high], axis=2).reshape(2**n, 2**n)
    y_count = sum(((index[:, None] & index) >> q) & 1 for q in range(n))
    return np.real(table * 1j**y_count)


def _distribution(psi: Array) -> Array:
    """Sampling probabilities from the table of ``psi(P)``, as a flat array."""
    weights = np.where(np.abs(psi) > NEGLIGIBLE, psi**2, 0.0).ravel()
    return weights / weights.sum()


def sampling_distribution(target: Array) -> Array:
    """Probability ``psi(P)^2 / 2^n`` of drawing each Pauli operator, by flat index."""
    return _distribution(pauli_expectations(normalize(target)))


def sample_paulis(target: Array, count: int, seed: int | np.random.Generator = 0) -> Array:
    """Draw ``count`` flat Pauli indices with replacement."""
    probability = sampling_distribution(target)
    return np.random.default_rng(seed).choice(probability.size, size=count, p=probability)


def group_paulis(paulis: Iterable[int], n: int) -> list[Basis]:
    """Greedy grouping of qubit-wise commuting operators. The identity is left out.

    Heavy operators go first, because they fix most of a basis and light ones then fit in.
    """
    mask = 2**n - 1

    def weight(k: int) -> int:
        return bin((k >> n | k) & mask).count("1")

    groups: list[list] = []
    for k in sorted({int(p) for p in paulis} - {0}, key=lambda k: (-weight(k), k)):
        x, z = k >> n, k & mask
        for group in groups:
            clash = (x | z) & (group[0] | group[1]) & ((x ^ group[0]) | (z ^ group[1]))
            if not clash:
                group[0] |= x
                group[1] |= z
                group[2].append(k)
                break
        else:
            groups.append([x, z, [k]])
    return [Basis(x, z, tuple(members)) for x, z, members in groups]


def compile_preparation(
    circuit: QuantumCircuit, backend: BackendV2, seeds: Sequence[int] = (0, 1, 2, 3)
) -> Prepared:
    """Compile once for ``backend`` and keep the seed with the fewest two-qubit gates."""
    if circuit.num_clbits or circuit.parameters:
        raise ValueError("the circuit must have no classical bits and no free parameters")
    best = None
    for seed in seeds:
        manager = generate_preset_pass_manager(
            optimization_level=2, backend=backend, seed_transpiler=seed
        )
        out = manager.run(circuit)
        two = sum(1 for i in out.data if len(i.qubits) == 2 and i.operation.name != "barrier")
        if best is None or (two, out.depth()) < best[0]:
            best = ((two, out.depth()), out)
    if best is None:
        raise ValueError("need at least one transpiler seed")
    (two, _), out = best
    if out.layout is None:
        layout = tuple(range(circuit.num_qubits))
    else:
        layout = tuple(out.layout.final_index_layout())
    return Prepared(out, layout, two)


def place(compiled: Compiled, qubits: Sequence[int], backend: BackendV2) -> Prepared:
    """Move a circuit compiled for a chain to the matching ``qubits`` of the whole device.

    The gates stay exactly the same. Delays are dropped, since the device does its own timing.
    """
    circuit = QuantumCircuit(backend.num_qubits, global_phase=compiled.circuit.global_phase)
    for item in compiled.circuit.data:
        if item.operation.name not in NOT_GATES:
            chain = (compiled.circuit.find_bit(q).index for q in item.qubits)
            circuit.append(item.operation, [qubits[p] for p in chain])
    layout = tuple(qubits[p] for p in compiled.layout)
    return Prepared(circuit, layout, compiled.two_qubit_gates)


def measurement_circuits(
    prepared: Prepared, bases: Sequence[Basis], backend: BackendV2
) -> list[QuantumCircuit]:
    """Append each basis change and a measurement. Classical bit ``q`` holds logical qubit ``q``.

    Only the appended gates are translated to the backend's gate set, so the preparation is
    the same in every circuit.
    """
    translate = PassManager(
        BasisTranslator(
            SessionEquivalenceLibrary, list(backend.operation_names), target=backend.target
        )
    )
    circuits = []
    for basis in bases:
        change = prepared.circuit.copy_empty_like()
        change.global_phase = 0
        for q, physical in enumerate(prepared.layout):
            if (basis.x >> q) & 1:
                if (basis.z >> q) & 1:
                    change.sdg(physical)
                change.h(physical)
        circuit = prepared.circuit.copy()
        circuit.barrier(prepared.layout)
        circuit.compose(translate.run(change), inplace=True)
        bits = ClassicalRegister(len(prepared.layout), "meas")
        circuit.add_register(bits)
        circuit.measure(prepared.layout, bits)
        circuits.append(circuit)
    return circuits


def _readout_factors(
    rates: Sequence[float] | None, layout: tuple[int, ...], paulis: Array
) -> Array:
    """Factor by which symmetric readout errors shrink each ``<P>``."""
    factors = np.ones(paulis.size)
    if rates is None:
        return factors
    if len(rates) <= max(layout):
        raise ValueError(f"readout_error needs an entry for device qubit {max(layout)}")
    used = np.array([rates[p] for p in layout], dtype=float)
    if not np.all((used >= 0) & (used < 0.5)):
        raise ValueError(f"readout error rates must be at least 0 and below 0.5, got {used}")
    if np.prod(1 - 2 * used) < SMALLEST_FACTOR:
        raise ValueError("readout errors are too large to correct")
    n = len(layout)
    support = (paulis >> n | paulis) & (2**n - 1)
    for q, p in enumerate(used):
        factors[(support >> q) & 1 == 1] *= 1 - 2 * p
    return factors


def _estimate(
    draws: Array,
    psi: Array,
    bases: Sequence[Basis],
    counts: Sequence[dict[int, int]],
    shots: int,
    factors: Array,
) -> tuple[float, float]:
    """Estimate and standard error from the counts of every basis.

    The error is computed from a formula and not by bootstrapping the draws, because repeated
    and grouped operators share their shots and resampling draws would miss that correlation.
    It adds the shot variance of each basis, covariances included, to the variance from drawing
    operators, after removing the shot noise already present in the spread of the drawn values.
    """
    n = num_qubits(np.zeros(psi.shape[0]))
    total, mask = draws.size, 2**n - 1
    unique, inverse, times = np.unique(draws, return_inverse=True, return_counts=True)
    scale = factors * psi.ravel()[unique]
    values = 1 / scale  # the identity is exactly 1, everything else is overwritten below
    term_noise = np.zeros(unique.size)
    shot_variance = 0.0
    for basis, count in zip(bases, counts):
        members = np.array(basis.members)
        rows = np.searchsorted(unique, members)
        outcomes = np.array(list(count))
        frequency = np.array(list(count.values())) / shots
        signs = 1 - 2 * _parity(outcomes[:, None] & ((members >> n | members) & mask), n)
        raw = frequency @ signs
        values[rows] = raw / scale[rows]
        term_noise[rows] = np.clip(1 - raw**2, 0, None) / (shots - 1) / scale[rows] ** 2
        per_shot = signs @ (times[rows] / total / scale[rows])
        spread = frequency @ (per_shot - frequency @ per_shot) ** 2
        shot_variance += spread / (shots - 1)
    drawn = values[inverse]
    sampling_variance = max(drawn.var(ddof=1) - term_noise[inverse].mean(), 0.0) / total
    return float(drawn.mean()), float(np.sqrt(sampling_variance + shot_variance))


def sampled_fidelity(
    target: Array, state: Array, n_paulis: int, seed: int = 0
) -> tuple[float, float]:
    """Estimate and standard error when ``<P>`` of ``state`` is known exactly (no shots).

    Shows how much of the error comes from drawing a finite number of operators.
    """
    if n_paulis < 2:
        raise ValueError("n_paulis must be at least 2")
    psi = pauli_expectations(normalize(target))
    probability = _distribution(psi)
    draws = np.random.default_rng(seed).choice(probability.size, size=n_paulis, p=probability)
    values = pauli_expectations(state).ravel()[draws] / psi.ravel()[draws]
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(n_paulis))


def calibrated_readout_error(backend: BackendV2) -> list[float]:
    """Readout error of every device qubit as reported by the backend's calibration."""
    measure = backend.target["measure"]
    rates = []
    for q in range(backend.num_qubits):
        props = measure.get((q,))
        rates.append(0.0 if props is None or props.error is None else float(props.error))
    return rates


def estimate_fidelity(
    circuit: QuantumCircuit | Prepared | Compiled,
    target: Array,
    backend: BackendV2,
    n_paulis: int = 200,
    shots: int = 1000,
    seed: int = 0,
    readout_error: Sequence[float] | None = None,
    transpiler_seeds: Sequence[int] = (0, 1, 2, 3),
    simulator_seed: int | None = None,
) -> FidelityEstimate:
    """Fidelity between ``target`` and what ``circuit`` prepares on ``backend``.

    All circuits go into one SamplerV2 job. ``backend`` may be a real device, a fake backend
    or an AerSimulator; the last two run locally. A circuit that is already compiled is used
    as it is.

    ``readout_error`` switches on readout correction: one symmetric error rate ``p`` per
    device qubit, indexed like the backend's qubits (see ``calibrated_readout_error``). Each
    ``<P>`` is divided by the product of ``1 - 2 p`` over the qubits ``P`` acts on. This is
    only right if errors are independent between qubits and equally likely in both directions.
    The calibration values carry their own uncertainty, which the standard error leaves out.

    ``seed`` fixes which operators are drawn; ``simulator_seed`` fixes the shots of a local
    simulation.
    """
    target = normalize(target)
    n = num_qubits(target)
    size = circuit.num_qubits if isinstance(circuit, QuantumCircuit) else len(circuit.layout)
    if size != n:
        raise ValueError(f"the circuit has {size} qubits, the target has {n}")
    if n_paulis < 2 or shots < 2:
        raise ValueError("n_paulis and shots must be at least 2")
    psi = pauli_expectations(target)
    probability = _distribution(psi)
    draws = np.random.default_rng(seed).choice(probability.size, size=n_paulis, p=probability)
    if isinstance(circuit, QuantumCircuit):
        prepared = compile_preparation(circuit, backend, transpiler_seeds)
    else:
        prepared = circuit
    factors = _readout_factors(readout_error, prepared.layout, np.unique(draws))
    bases = group_paulis(draws, n)

    counts: list[dict[int, int]] = []
    if bases:
        sampler = SamplerV2(mode=backend)
        if simulator_seed is not None:
            sampler.options.simulator.seed_simulator = simulator_seed
        circuits = measurement_circuits(prepared, bases, backend)
        result = sampler.run(circuits, shots=shots).result()
        counts = [pub.data.meas.get_int_counts() for pub in result]
    fidelity, error = _estimate(draws, psi, bases, counts, shots, factors)
    return FidelityEstimate(
        fidelity, error, n_paulis, len(bases), shots, backend.name, prepared.two_qubit_gates
    )


def connect_backend(name: str | None = None, min_qubits: int = 2) -> BackendV2:
    """A real IBM device, by name or else the least busy one with enough qubits.

    Uses the account stored earlier with ``QiskitRuntimeService.save_account``. Jobs sent to
    the returned backend use up the account's device time.
    """
    service = QiskitRuntimeService()
    if name is not None:
        return service.backend(name)
    return service.least_busy(operational=True, simulator=False, min_num_qubits=min_qubits)
