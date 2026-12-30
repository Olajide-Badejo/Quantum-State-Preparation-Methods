from functools import reduce

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import DensityMatrix, Pauli, Statevector, partial_trace
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from qstateprep.hardware import (
    calibrated_readout_error,
    compile_preparation,
    estimate_fidelity,
    group_paulis,
    measurement_circuits,
    pauli_expectations,
    sample_paulis,
    sampled_fidelity,
    sampling_distribution,
)
from qstateprep.methods import isometry
from qstateprep.metrics import state_fidelity
from qstateprep.states import ghz, haar

# GenericBackendV2 without noise data warns that relaxation is missing, which is the point here
pytestmark = pytest.mark.filterwarnings("ignore:Qiskit backend:UserWarning")


def pauli(x: int, z: int, n: int) -> Pauli:
    bits = np.arange(n)
    return Pauli((((z >> bits) & 1).astype(bool), ((x >> bits) & 1).astype(bool)))


def scrambled(n: int, seed: int) -> QuantumCircuit:
    """Random circuit with a CX between every pair, so a chain of qubits has to swap."""
    rng = np.random.default_rng(seed)
    circuit = QuantumCircuit(n)
    for q in range(n):
        circuit.ry(rng.uniform(0.3, 2.8), q)
        circuit.rz(rng.uniform(0, 6), q)
    for a in range(n):
        for b in range(a + 1, n):
            circuit.cx(a, b)
            circuit.ry(rng.uniform(0.3, 2.8), b)
            circuit.rz(rng.uniform(0, 6), a)
    return circuit


def line_backend(n: int) -> GenericBackendV2:
    """Noise-free chain of qubits."""
    return GenericBackendV2(
        n,
        basis_gates=["rz", "sx", "x", "cx"],
        coupling_map=CouplingMap.from_line(n),
        noise_info=False,
        seed=0,
    )


def density_matrix(prepared, simulator) -> np.ndarray:
    """Exact noisy state of a compiled circuit, reduced to the logical qubits in order."""
    circuit = prepared.circuit.copy()
    circuit.save_density_matrix()
    exact = AerSimulator(method="density_matrix", noise_model=simulator.options.noise_model)
    full = DensityMatrix(exact.run(circuit, shots=1).result().data(0)["density_matrix"])
    others = [q for q in range(full.num_qubits) if q not in prepared.layout]
    reduced = partial_trace(full, others)
    # the remaining qubits keep their device order, so reorder them by logical qubit
    kept = sorted(prepared.layout)
    index = np.arange(2 ** len(kept))
    where = sum(((index >> q) & 1) << kept.index(p) for q, p in enumerate(prepared.layout))
    return reduced.data[np.ix_(where, where)]


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_expectations_agree_with_qiskit(n):
    state = haar(n, n)
    mixed = 0.7 * np.outer(state, state.conj()) + 0.3 * np.eye(2**n) / 2**n
    pure_table, mixed_table = pauli_expectations(state), pauli_expectations(mixed)
    for x in range(2**n):
        for z in range(2**n):
            operator = pauli(x, z, n)
            expected = Statevector(state).expectation_value(operator).real
            assert pure_table[x, z] == pytest.approx(expected, abs=1e-12)
            expected = DensityMatrix(mixed).expectation_value(operator).real
            assert mixed_table[x, z] == pytest.approx(expected, abs=1e-12)


def test_qubit_zero_is_the_rightmost_label():
    circuit = QuantumCircuit(3)
    circuit.x(0)
    circuit.h(1)
    table = pauli_expectations(Statevector(circuit).data)
    assert table[0b000, 0b001] == pytest.approx(-1)  # IIZ
    assert table[0b010, 0b000] == pytest.approx(1)  # IXI
    assert table[0b000, 0b100] == pytest.approx(1)  # ZII


@pytest.mark.parametrize("target", [haar(1, 0), haar(4, 1), ghz(5), np.eye(8)[5]])
def test_sampling_distribution_is_normalised(target):
    probability = sampling_distribution(target)
    assert probability.sum() == pytest.approx(1)
    assert probability.min() >= 0
    assert probability[0] == pytest.approx(1 / len(target))  # the identity


def test_operators_with_zero_expectation_are_never_drawn():
    target = ghz(3)
    table = pauli_expectations(target).ravel()
    assert np.all(np.abs(table[sample_paulis(target, 500)]) > 0.5)


def test_groups_cover_every_operator_and_commute_qubit_wise():
    draws = sample_paulis(haar(4, 0), 300)
    bases = group_paulis(draws, 4)
    members = [k for basis in bases for k in basis.members]
    assert sorted(members) == sorted(set(draws.tolist()) - {0})
    assert len(bases) < len(members)
    for basis in bases:
        for k in basis.members:
            x, z = k >> 4, k & 15
            assert x == basis.x & (x | z) and z == basis.z & (x | z)


def test_estimator_is_unbiased():
    target = haar(3, 0)
    noise = haar(3, 1)
    rho = 0.6 * np.outer(target, target.conj()) + 0.3 * np.outer(noise, noise.conj())
    rho += 0.1 * np.eye(8) / 8
    exact = state_fidelity(target, rho)
    values, errors = np.array([sampled_fidelity(target, rho, 40, seed) for seed in range(400)]).T
    spread = values.std(ddof=1)
    assert values.mean() == pytest.approx(exact, abs=4 * spread / np.sqrt(values.size))
    assert np.median(errors) == pytest.approx(spread, rel=0.3)


def test_preparation_is_identical_in_every_circuit():
    backend = line_backend(3)
    prepared = compile_preparation(scrambled(3, 0), backend)
    bases = group_paulis(range(64), 3)
    length = len(prepared.circuit.data)
    allowed = {"rz", "sx", "x", "cx", "barrier", "measure"}
    for circuit in measurement_circuits(prepared, bases, backend):
        assert circuit.data[:length] == prepared.circuit.data
        assert circuit.data[length].operation.name == "barrier"
        assert {item.operation.name for item in circuit.data[length:]} <= allowed


def test_noiseless_estimate_is_one_although_routing_permutes_the_qubits():
    backend = line_backend(4)
    circuit = scrambled(4, 0)
    target = Statevector(circuit).data
    layout = compile_preparation(circuit, backend).layout
    assert layout != tuple(sorted(layout))
    result = estimate_fidelity(circuit, target, backend, n_paulis=150, shots=1000, simulator_seed=1)
    assert 0 < result.standard_error < 0.05
    assert result.fidelity == pytest.approx(1, abs=4 * result.standard_error)
    assert result.paulis == 150 and result.shots == 1000 and 0 < result.circuits < 150
    assert result.backend == backend.name and result.two_qubit_gates > 6


def test_stabilizer_state_on_a_noiseless_simulator_is_exact():
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    result = estimate_fidelity(circuit, ghz(3), AerSimulator(), n_paulis=30, shots=20)
    assert result.fidelity == pytest.approx(1)
    assert result.standard_error == pytest.approx(0, abs=1e-12)


def test_noisy_estimate_matches_the_density_matrix_and_readout_correction_helps():
    """Both sides share the depolarising and relaxation errors of the preparation gates.

    Idle qubits are noise-free on both sides because nothing is scheduled. Readout errors only
    affect the measured side, so the correction removes them. The basis changes add a few
    one-qubit gate errors on the measured side only, far below the statistical error.
    """
    backend = AerSimulator.from_backend(FakeManilaV2())
    target = haar(3, 2)
    circuit = isometry(target)
    exact = state_fidelity(target, density_matrix(compile_preparation(circuit, backend), backend))
    assert exact < 0.97
    options = dict(n_paulis=600, shots=2000, simulator_seed=3)
    raw = estimate_fidelity(circuit, target, backend, **options)
    rates = calibrated_readout_error(backend)
    corrected = estimate_fidelity(circuit, target, backend, readout_error=rates, **options)
    assert corrected.fidelity == pytest.approx(exact, abs=3 * corrected.standard_error)
    assert abs(corrected.fidelity - exact) < abs(raw.fidelity - exact)
    assert exact - raw.fidelity > 3 * raw.standard_error


@pytest.mark.parametrize(
    "n_paulis, shots",
    [(200, 30), (20, 2000)],  # dominated by shot noise (many repeats), then by the draws
)
def test_reported_error_matches_the_spread_over_runs(n_paulis, shots):
    backend = AerSimulator.from_backend(FakeManilaV2())
    target = haar(2, 0)
    circuit = isometry(target)
    runs = [
        estimate_fidelity(
            circuit,
            target,
            backend,
            n_paulis=n_paulis,
            shots=shots,
            seed=seed,
            simulator_seed=1000 * seed,
            transpiler_seeds=(0,),
        )
        for seed in range(40)
    ]
    spread = np.std([r.fidelity for r in runs], ddof=1)
    reported = reduce(np.hypot, [r.standard_error for r in runs]) / np.sqrt(len(runs))
    assert spread / 1.5 < reported < spread * 1.5


def test_bad_inputs_are_rejected():
    backend = AerSimulator()
    circuit, target = scrambled(2, 0), haar(2, 0)
    for rates, message in (([0.5, 0.0], "below 0.5"), ([0.45, 0.4], "too large"), ([], "entry")):
        with pytest.raises(ValueError, match=message):
            estimate_fidelity(circuit, target, backend, readout_error=rates + [0.0] * bool(rates))
    measured = circuit.copy()
    measured.measure_all()
    with pytest.raises(ValueError, match="classical bits"):
        estimate_fidelity(measured, target, backend)
    with pytest.raises(ValueError, match="qubits"):
        estimate_fidelity(circuit, haar(3, 0), backend)
    with pytest.raises(ValueError, match="at least 2"):
        estimate_fidelity(circuit, target, backend, n_paulis=1)
    with pytest.raises(ValueError, match="norm"):
        estimate_fidelity(circuit, np.zeros(4), backend)
    with pytest.raises(ValueError, match="at most"):
        pauli_expectations(haar(11, 0))
