from itertools import pairwise

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector, average_gate_fidelity
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime import fake_provider

from qstateprep.devices import DEVICES, MAX_QUBITS, best_chain, get_device
from qstateprep.evaluate import (
    Compiled,
    compile_circuit,
    compiled_state,
    estimated_success,
    evaluate,
    idle_fidelity,
    measured_distribution,
    noisy_state,
)
from qstateprep.experiments import V1_COMPILER
from qstateprep.methods import isometry, schmidt, variational
from qstateprep.metrics import state_fidelity
from qstateprep.states import haar


@pytest.mark.parametrize("n,published", [(3, 0.875774), (4, 0.562233), (5, 0.225617)])
def test_version_1_numbers_are_reproduced(n, published):
    """With the old settings the new pipeline must give the numbers printed in version 1."""
    target = haar(n, 42 + 100 * n + 10)
    device = get_device("manila", n, qubits=tuple(range(n)))
    options = V1_COMPILER | {"initial_layout": list(range(n))}
    result = evaluate(isometry(target), target, device, schedule=False, **options)
    assert result["f_noisy"] == pytest.approx(published, abs=2e-6)


@pytest.mark.parametrize("name", DEVICES)
def test_chain_is_connected_and_keeps_the_calibration(name):
    n = min(5, MAX_QUBITS[name])
    device = get_device(name, n)
    source = getattr(fake_provider, DEVICES[name][0])()
    gate = device.two_qubit_gate
    assert len(set(device.qubits)) == n
    for (a, b), props in device.target[gate].items():
        original = source.target[gate][(device.qubits[a], device.qubits[b])]
        assert props.error == original.error and props.duration == original.duration
    for i, q in enumerate(device.qubits):
        assert device.target.qubit_properties[i].t1 == source.target.qubit_properties[q].t1


def test_best_chain_agrees_with_brute_force():
    target = fake_provider.FakeSherbrooke().target
    links = {frozenset(pair): props.error for pair, props in target["ecr"].items()}
    sx = [target["sx"][(q,)].error for q in range(target.num_qubits)]

    def cost(chain):
        pairs = pairwise(chain)
        return sum(links[frozenset(p)] + 2 * (sx[p[0]] + sx[p[1]]) for p in pairs)

    chains = [
        (a, b, c)
        for a in range(target.num_qubits)
        for b in range(target.num_qubits)
        for c in range(a)
        if frozenset((a, b)) in links and frozenset((b, c)) in links
    ]
    chosen = best_chain("sherbrooke", 3)
    assert cost(chosen) == pytest.approx(min(map(cost, chains)))


@pytest.mark.parametrize("n", range(3, 9))
def test_best_chain_avoids_bad_one_qubit_gates(n):
    """Looking at two-qubit errors alone used to pick a Sherbrooke qubit with 0.8% SX error."""
    assert max(p.error for p in get_device("sherbrooke", n).target["sx"].values()) < 1e-3


def test_small_chain_noise_equals_the_full_backend_noise():
    ours = get_device("manila", 5, qubits=(0, 1, 2, 3, 4)).noise_model
    theirs = NoiseModel.from_backend(fake_provider.FakeManilaV2())
    for qubits in ((0, 1), (3, 2)):
        a = ours._local_quantum_errors["cx"][qubits].to_quantumchannel()
        b = theirs._local_quantum_errors["cx"][qubits].to_quantumchannel()
        np.testing.assert_allclose(a.data, b.data, atol=1e-12)


@pytest.mark.parametrize("name", DEVICES)
def test_noise_model_matches_the_calibration(name):
    """Gate error as reported, unless relaxation during the gate is already worse."""
    device = get_device(name, 3)
    for qubits, props in device.target[device.two_qubit_gate].items():
        channel = device.noise_model._local_quantum_errors[device.two_qubit_gate][qubits]
        error = 1 - average_gate_fidelity(channel.to_quantumchannel(), Operator(np.eye(4)))
        times = [device.target.qubit_properties[q] for q in qubits]
        kept = np.prod([idle_fidelity(props.duration, t.t1, t.t2) for t in times])
        assert error == pytest.approx(max(props.error, (1 - kept) * 4 / 5), rel=1e-3)


@pytest.mark.parametrize("name", DEVICES)
def test_compilation_preserves_the_state_even_with_swaps(name):
    circuit = QuantumCircuit(4)
    circuit.h(0)
    for a, b in ((0, 3), (3, 1), (1, 2), (2, 0)):
        circuit.cx(a, b)
        circuit.ry(0.3 * (a + 1), b)
    expected = Statevector(circuit).data
    for level in (0, 1, 2, 3):
        compiled = compile_circuit(circuit, get_device(name, 4), optimization_level=level)
        assert state_fidelity(expected, compiled_state(compiled)) == pytest.approx(1, abs=1e-8)


def test_noise_vanishes_when_scaled_down():
    target = haar(4, 0)
    result = evaluate(schmidt(target), target, get_device("sherbrooke", 4, noise_scale=1e-6))
    assert result["f_noisy"] > 1 - 1e-4
    assert result["f_measured"] > 1 - 1e-4


def test_fidelity_falls_as_noise_grows():
    target = haar(4, 0)
    values = [
        evaluate(schmidt(target), target, get_device("sherbrooke", 4, noise_scale=s))["f_noisy"]
        for s in (0.1, 1.0, 5.0)
    ]
    assert values[0] > values[1] > values[2]


def test_idle_time_costs_fidelity():
    """One qubit waits in superposition while the other two are busy."""
    device = get_device("manila", 3)
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.barrier()
    for _ in range(20):
        circuit.cx(1, 2)
        circuit.ry(0.1, 2)
    circuit.barrier()
    options = dict(initial_layout=[0, 1, 2], optimization_level=1)
    rho = {}
    for schedule in (False, True):
        compiled = compile_circuit(circuit, device, schedule=schedule, **options)
        rho[schedule] = noisy_state(compiled, device)

    def coherence(matrix):  # of qubit 0, after tracing out the other two
        return abs(np.trace(matrix.reshape(4, 2, 4, 2), axis1=0, axis2=2)[0, 1])

    assert coherence(rho[True]) < 0.95 * coherence(rho[False])


def test_density_matrix_is_physical():
    device = get_device("marrakesh", 3)
    compiled = compile_circuit(schmidt(haar(3, 0)), device)
    rho = noisy_state(compiled, device)
    assert np.trace(rho).real == pytest.approx(1)
    np.testing.assert_allclose(rho, rho.conj().T, atol=1e-12)
    assert np.linalg.eigvalsh(rho).min() > -1e-10


def test_readout_error_flips_bits_as_specified():
    device = get_device("manila", 3)
    circuit = QuantumCircuit(3)
    compiled = compile_circuit(circuit, device)
    ground = np.zeros((8, 8))
    ground[0, 0] = 1
    p = measured_distribution(ground, compiled, device)
    errors = [device.readout_error[q][0] for q in compiled.layout]
    assert p.sum() == pytest.approx(1)
    assert p[0b010] == pytest.approx(errors[1] * (1 - errors[0]) * (1 - errors[2]))


def test_success_estimate_tracks_the_simulation():
    device = get_device("sherbrooke", 4)
    for seed in range(3):
        target = haar(4, seed)
        compiled = compile_circuit(schmidt(target), device)
        simulated = state_fidelity(target, noisy_state(compiled, device))
        assert estimated_success(compiled, device) == pytest.approx(simulated, abs=0.03)


def test_invalid_devices_are_rejected():
    with pytest.raises(ValueError):
        get_device("manila", 6)
    with pytest.raises(ValueError):
        get_device("nowhere", 3)
    with pytest.raises(ValueError):
        get_device("manila", 3, noise_scale=0)


def test_rounding_by_the_compiler_is_not_an_error():
    """Regression: this circuit moves by about 2e-9 when compiled, which is harmless."""
    target = haar(6, 18)
    circuit = variational(target, 6, seed=18)
    result = evaluate(circuit, target, get_device("marrakesh", 6))
    assert 0.9 < result["f_ideal"] < 1


def test_waiting_in_zero_costs_nothing():
    """One long wait before the first gate and one after it; only the second may count."""
    device = get_device("sherbrooke", 3)
    early, late = QuantumCircuit(3), QuantumCircuit(3)
    early.delay(100_000, 0, unit="dt")
    early.sx(0)
    late.sx(0)
    late.delay(100_000, 0, unit="dt")
    target = Statevector(early).data
    scores = []
    for circuit in (early, late):
        compiled = Compiled(circuit, (0, 1, 2), 0, 1, 1, 0.0)
        exact = state_fidelity(target, noisy_state(compiled, device))
        scores.append((estimated_success(compiled, device), exact))
    assert scores[0][0] == pytest.approx(1 - 1.5 * device.target["sx"][(0,)].error, abs=1e-6)
    assert scores[0][1] > 0.999
    assert scores[1][0] < 0.95 and scores[1][1] < 0.97
    assert all(estimate <= exact for estimate, exact in scores)


def test_a_changed_state_is_an_error(monkeypatch):
    monkeypatch.setattr("qstateprep.evaluate.compiled_state", lambda compiled: haar(3, 1))
    with pytest.raises(RuntimeError, match="changed the state"):
        evaluate(isometry(haar(3, 0)), haar(3, 0), get_device("manila", 3))
