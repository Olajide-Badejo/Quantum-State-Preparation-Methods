import numpy as np
import pytest
from qiskit import transpile
from qiskit.quantum_info import Operator, Statevector
from scipy.stats import unitary_group

from qstateprep.methods import METHODS, controlled_tree, keep_largest, mps, multiplexed, schmidt
from qstateprep.methods import sparse as sparse_method
from qstateprep.methods.exact import isometry_block
from qstateprep.metrics import state_fidelity
from qstateprep.states import FAMILIES, ghz, haar, make_target, normalize, smooth, w_state


def fidelity(circuit, target):
    return state_fidelity(target, Statevector(circuit).data)


def cnots(circuit):
    flat = transpile(circuit, basis_gates=["cx", "u"], optimization_level=2, seed_transpiler=0)
    return flat.count_ops().get("cx", 0)


def corner_cases(n):
    """States with zeros, signs and degeneracies that tend to break synthesis code."""
    basis = np.zeros(2**n)
    basis[-2] = 1
    flat = np.ones(2**n)
    signs = np.where(np.arange(2**n) % 3 == 0, -1.0, 1.0)
    phases = np.exp(1j * np.arange(2**n))
    return [ghz(n), w_state(n), basis, *(normalize(v) for v in (flat, signs, phases))]


@pytest.mark.parametrize("name", [m.name for m in METHODS.values() if m.exact])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_exact_methods_are_exact(name, n):
    """Qiskit rounds each two-qubit block to about 1e-9, so do not ask for more than 1e-8."""
    targets = [make_target(f, n, s) for f in FAMILIES for s in range(3) if n > 1]
    for target in [*targets, haar(n, 0), *corner_cases(n)]:
        assert fidelity(METHODS[name].build(target), target) == pytest.approx(1, abs=1e-8)


@pytest.mark.parametrize(
    "name,family,n,seed",
    [
        ("schmidt", "ising", 7, 18),
        ("isometry", "smooth", 9, 3),
        ("isometry", "smooth", 10, 1),
    ],
)
def test_numerically_hard_targets(name, family, n, seed):
    """Targets on which Qiskit's isometry code fails without the workarounds in ``exact.py``."""
    target = make_target(family, n, seed)
    assert fidelity(METHODS[name].build(target), target) == pytest.approx(1, abs=1e-8)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_sparse_is_exact_on_its_support(n):
    for target in [*(make_target("sparse", n, s) for s in range(10)), *corner_cases(n)]:
        assert fidelity(sparse_method(target), target) == pytest.approx(1, abs=1e-8)


@pytest.mark.parametrize("k", [1, 2, 3, 5, 8])
def test_sparse_fidelity_equals_the_kept_probability(k):
    target = haar(4, 5)
    kept = np.sort(np.abs(target) ** 2)[::-1][:k].sum()
    assert fidelity(sparse_method(target, k), target) == pytest.approx(kept)
    assert np.count_nonzero(keep_largest(target, k)) == k


@pytest.mark.parametrize("n,rank", [(4, 1), (4, 2), (4, 3), (5, 2), (6, 4)])
def test_low_rank_fidelity_equals_the_kept_schmidt_weight(n, rank):
    target = haar(n, 11)
    low = n // 2
    s = np.linalg.svd(target.reshape(2 ** (n - low), 2**low), compute_uv=False)
    assert fidelity(schmidt(target, rank), target) == pytest.approx(np.sum(s[:rank] ** 2))


@pytest.mark.parametrize("n", [3, 5, 6])
def test_bond_two_is_exact_for_ghz_and_w(n):
    for target in (ghz(n), w_state(n)):
        assert fidelity(mps(target, 2), target) == pytest.approx(1, abs=1e-8)


def test_mps_improves_with_bond_dimension_and_becomes_exact():
    target = haar(5, 2)
    values = [fidelity(mps(target, b), target) for b in (1, 2, 4)]
    assert values[0] < values[1] < values[2]
    assert values[2] == pytest.approx(1, abs=1e-8)


@pytest.mark.parametrize("n", [3, 5, 7])
def test_mps_uses_two_cnots_per_step(n):
    assert cnots(mps(haar(n, 1), 1)) == 0
    assert cnots(mps(haar(n, 1), 2)) == 1 + 2 * (n - 2)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_multiplexed_gate_count(n):
    assert multiplexed(haar(n, 0)).count_ops()["cx"] == 2 ** (n + 1) - 2 * n - 2
    assert multiplexed(smooth(n, 0)).count_ops()["cx"] == 2**n - 2


def test_schmidt_gate_counts():
    assert [cnots(schmidt(haar(n, 0))) for n in (2, 3, 4)] == [1, 3, 7]


def test_two_qubit_blocks_need_two_cnots():
    for seed in range(20):
        unitary = unitary_group.rvs(4, random_state=seed)
        for columns in (unitary, unitary[:, :2]):
            block, phases = isometry_block(columns)
            made = Operator(block).data[:, : columns.shape[1]] * phases
            np.testing.assert_allclose(made, columns, atol=1e-9)
            assert cnots(block) <= 2


def test_controlled_tree_is_correct_but_expensive():
    target = smooth(5, 0)
    circuit = controlled_tree(target)
    assert fidelity(circuit, target) == pytest.approx(1, abs=1e-8)
    assert cnots(circuit) > 5 * cnots(multiplexed(target))
    with pytest.raises(ValueError):
        controlled_tree(haar(3, 0))


@pytest.mark.parametrize(
    "call",
    [
        lambda t: schmidt(t, 0),
        lambda t: schmidt(t, 5),
        lambda t: mps(t, 3),
        lambda t: mps(t, 0),
        lambda t: sparse_method(t, 0),
        lambda t: sparse_method(t, 17),
    ],
)
def test_invalid_levels_are_rejected(call):
    with pytest.raises(ValueError):
        call(haar(4, 0))


@pytest.mark.parametrize("n", [3, 4])
def test_every_registered_level_builds(n):
    target = haar(n, 0)
    for method in METHODS.values():
        for level in method.levels(n)[:4]:
            circuit = method.build(target, level)
            assert circuit.num_qubits == n
            assert np.linalg.norm(Statevector(circuit).data) == pytest.approx(1)
