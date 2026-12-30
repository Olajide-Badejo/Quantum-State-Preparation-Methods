import numpy as np
import pytest

from qstateprep.metrics import expectation
from qstateprep.states import (
    FAMILIES,
    ghz,
    grid,
    ising,
    make_target,
    normalize,
    num_qubits,
    question,
    w_state,
)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("n", [2, 5])
def test_targets_are_normalized_and_reproducible(family, n):
    a, b = make_target(family, n, 7), make_target(family, n, 7)
    assert a.shape == (2**n,)
    assert np.linalg.norm(a) == pytest.approx(1)
    np.testing.assert_array_equal(a, b)
    assert abs(np.vdot(a, make_target(family, n, 8))) < 0.9999


def test_sparse_has_n_entries():
    assert np.count_nonzero(make_target("sparse", 6, 0)) == 6


def test_ising_is_the_ground_state():
    """Rebuild the Hamiltonian from Kronecker products and compare."""
    n, seed = 4, 3
    rng = np.random.default_rng(seed)
    coupling, field = rng.uniform(0.5, 1.5, n - 1), rng.uniform(0.5, 1.5, n)
    x, z, one = np.array([[0, 1], [1, 0]]), np.diag([1, -1]), np.eye(2)

    def on(ops):  # qubit 0 is the rightmost factor
        out = np.eye(1)
        for q in range(n):
            out = np.kron(ops.get(q, one), out)
        return out

    h = -sum(coupling[i] * on({i: z, i + 1: z}) for i in range(n - 1))
    h = h - sum(field[i] * on({i: x}) for i in range(n))
    state = ising(n, seed)
    energy = np.real(np.vdot(state, h @ state))
    assert energy == pytest.approx(np.linalg.eigvalsh(h)[0])


def test_named_states():
    assert np.flatnonzero(ghz(3)).tolist() == [0, 7]
    assert np.flatnonzero(w_state(3)).tolist() == [1, 2, 4]


@pytest.mark.parametrize("bad", [np.zeros(4), np.array([]), np.eye(2), np.array([np.nan, 1])])
def test_normalize_rejects_invalid_input(bad):
    with pytest.raises(ValueError):
        normalize(bad)


@pytest.mark.parametrize("size", [0, 1, 3, 6])
def test_num_qubits_rejects_other_lengths(size):
    with pytest.raises(ValueError):
        num_qubits(np.ones(size))


def test_questions_have_the_right_answers():
    energy = question("ising", 5, 2)
    lowest = np.linalg.eigvalsh(energy)[0]
    assert expectation(energy, make_target("ising", 5, 2)) == pytest.approx(lowest)
    weights = np.abs(make_target("smooth", 5, 2)) ** 2
    mean = expectation(question("smooth", 5, 2), make_target("smooth", 5, 2))
    assert mean == pytest.approx(np.sum(weights * grid(5)))
    assert question("haar", 5, 2) is None


def test_expectation_is_the_same_for_vector_and_matrix():
    state, operator = make_target("haar", 3, 0), question("ising", 3, 1).astype(complex)
    operator[0, 1] += 0.3j
    operator[1, 0] -= 0.3j
    pure = expectation(operator, state)
    assert expectation(operator, np.outer(state, state.conj())) == pytest.approx(pure)
    mixed = expectation(operator, np.eye(8) / 8)
    assert mixed == pytest.approx(np.trace(operator).real / 8)
