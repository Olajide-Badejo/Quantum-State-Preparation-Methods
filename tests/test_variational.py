import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qstateprep.methods import Ansatz, train, train_derivative_free, variational
from qstateprep.metrics import state_fidelity
from qstateprep.states import haar


@pytest.mark.parametrize("n,depth", [(1, 2), (2, 1), (3, 3), (4, 2), (5, 3)])
def test_loss_matches_circuit_and_gradient_matches_differences(n, depth):
    ansatz, target = Ansatz(n, depth), haar(n, 1)
    x = np.random.default_rng(0).uniform(-3, 3, ansatz.size)
    loss, gradient = ansatz.loss(x, target)
    assert 1 - loss == pytest.approx(
        state_fidelity(target, Statevector(ansatz.circuit(x)).data), abs=1e-12
    )
    step = 1e-6 * np.eye(ansatz.size)
    numeric = [(ansatz.loss(x + e, target)[0] - ansatz.loss(x - e, target)[0]) / 2e-6 for e in step]
    np.testing.assert_allclose(gradient, numeric, atol=1e-8)


def test_training_reaches_the_target_when_deep_enough():
    result = train(haar(3, 0), depth=3)
    assert result.fidelity > 1 - 1e-6
    circuit = variational(haar(3, 0), depth=3)
    assert state_fidelity(haar(3, 0), Statevector(circuit).data) > 1 - 1e-6


def test_training_is_reproducible():
    a, b = train(haar(3, 4), 2, restarts=2, seed=9), train(haar(3, 4), 2, restarts=2, seed=9)
    np.testing.assert_array_equal(a.parameters, b.parameters)


def test_capped_training_stops_early_and_is_worse():
    target = haar(4, 0)
    capped = train_derivative_free(target, depth=4)
    assert capped.converged == 0
    assert capped.fidelity < train(target, depth=4).fidelity - 0.1


def test_invalid_ansatz_is_rejected():
    with pytest.raises(ValueError):
        Ansatz(3, 0)
