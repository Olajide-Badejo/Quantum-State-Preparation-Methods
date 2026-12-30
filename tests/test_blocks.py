import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qstateprep.devices import get_device
from qstateprep.evaluate import compile_circuit
from qstateprep.methods import Blocks, block_levels, blocks, train_blocks
from qstateprep.methods.blocks import brick, cnot_limit, patterns, staircase
from qstateprep.metrics import state_fidelity
from qstateprep.states import ghz, haar, ising


@pytest.mark.parametrize(
    "n,pairs",
    [
        (1, ()),
        (2, ((0, 1), (1, 0))),
        (3, brick(3, 5)),
        (4, staircase(4, 5, up=False)),
        (5, ((0, 4), (3, 1), (2, 3), (4, 0), (1, 2))),
    ],
)
def test_loss_matches_circuit_and_gradient_matches_differences(n, pairs):
    ansatz, target = Blocks(n, pairs), haar(n, 1)
    x = np.random.default_rng(0).uniform(-3, 3, ansatz.size)
    loss, gradient = ansatz.loss(x, target)
    made = Statevector(ansatz.circuit(x)).data
    assert 1 - loss == pytest.approx(state_fidelity(target, made), abs=1e-12)
    step = 1e-6 * np.eye(ansatz.size)
    numeric = [(ansatz.loss(x + e, target)[0] - ansatz.loss(x - e, target)[0]) / 2e-6 for e in step]
    np.testing.assert_allclose(gradient, numeric, atol=1e-8)


def test_placements():
    assert brick(5, 6) == ((0, 1), (2, 3), (1, 2), (3, 4), (0, 1), (2, 3))
    assert brick(5, 3, 1) == ((1, 2), (3, 4), (0, 1))
    assert staircase(4, 4) == ((0, 1), (1, 2), (2, 3), (0, 1))
    assert staircase(4, 4, up=False) == ((3, 2), (2, 1), (1, 0), (3, 2))
    for n, count in ((2, 3), (3, 4), (6, 9)):
        for pairs in patterns(n, count):
            assert len(pairs) == count
            assert all(abs(a - b) == 1 for a, b in pairs)


def test_limit_and_levels():
    assert [cnot_limit(n) for n in range(1, 7)] == [0, 1, 2, 6, 13, 29]
    assert block_levels(1) == (0,)
    assert block_levels(3) == (1, 2, 3)
    for n in range(2, 11):
        levels = block_levels(n)
        assert list(levels) == sorted(set(levels))
        assert cnot_limit(n) <= levels[-1] or levels[-1] == (85 if n <= 8 else 200)


@pytest.mark.parametrize("n,cnots", [(2, 1), (3, 3), (4, 7), (5, 15)])
def test_random_states_are_reached_close_to_the_limit(n, cnots):
    for seed in range(2):
        *_, fidelity = train_blocks(haar(n, seed), cnots)
        assert fidelity > 1 - 1e-5


def test_below_the_limit_random_states_are_out_of_reach():
    *_, fidelity = train_blocks(haar(4, 0), cnot_limit(4) - 1)
    assert fidelity < 1 - 1e-3


def test_known_states_need_one_cnot_per_link():
    *_, fidelity = train_blocks(ghz(5), 4)
    assert fidelity > 1 - 1e-6


def test_the_reported_fidelity_is_the_one_of_the_circuit():
    target = ising(5, 0)
    ansatz, parameters, fidelity = train_blocks(target, 4, seed=3)
    made = Statevector(ansatz.circuit(parameters)).data
    assert state_fidelity(target, made) == pytest.approx(fidelity, abs=1e-10)
    again = Statevector(blocks(target, 4, seed=3)).data
    np.testing.assert_allclose(made, again, atol=1e-12)


@pytest.mark.parametrize("device", ["sherbrooke", "marrakesh"])
def test_a_chain_needs_no_routing(device):
    compiled = compile_circuit(blocks(haar(5, 0), 9), get_device(device, 5))
    assert compiled.two_qubit_gates == 9


def test_zero_cnots_gives_the_best_product_state():
    circuit = blocks(ghz(3), 0)
    assert "cx" not in circuit.count_ops()
    assert state_fidelity(ghz(3), Statevector(circuit).data) == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize(
    "call",
    [
        lambda: Blocks(3, [(0, 0)]),
        lambda: Blocks(3, [(0, 3)]),
        lambda: Blocks(0, []),
        lambda: blocks(haar(3, 0), -1),
        lambda: blocks(haar(1, 0), 1),
    ],
)
def test_invalid_input_is_rejected(call):
    with pytest.raises(ValueError):
        call()
