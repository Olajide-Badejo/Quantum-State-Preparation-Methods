import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qstateprep.encodings import (
    FeatureScaler,
    amplitude_encode,
    angle_encode,
    basis_encode,
    iqp_encode,
)
from qstateprep.metrics import (
    bootstrap_mean,
    classical_fidelity,
    normalized_classical_fidelity,
    state_fidelity,
)
from qstateprep.states import haar


def test_state_fidelity_for_vectors_and_matrices():
    a, b = haar(3, 0), haar(3, 1)
    assert state_fidelity(a, a) == pytest.approx(1)
    assert state_fidelity(a, np.outer(b, b.conj())) == pytest.approx(state_fidelity(a, b))
    assert state_fidelity(a, np.eye(8) / 8) == pytest.approx(1 / 8)


def test_classical_fidelity_limits():
    p = np.array([0.5, 0.5, 0, 0])
    assert classical_fidelity(p, p) == pytest.approx(1)
    assert classical_fidelity(p, p[::-1]) == pytest.approx(0)


def test_normalized_fidelity_gives_noise_a_zero():
    p = np.abs(haar(5, 0)) ** 2
    uniform = np.full(32, 1 / 32)
    assert classical_fidelity(p, uniform) > 0.7
    assert normalized_classical_fidelity(p, uniform) == pytest.approx(0)
    assert normalized_classical_fidelity(p, p) == pytest.approx(1)
    with pytest.raises(ValueError):
        normalized_classical_fidelity(uniform, p)


def test_bootstrap_interval_has_the_right_coverage():
    rng = np.random.default_rng(0)
    hits = 0
    for i in range(300):
        _, low, high = bootstrap_mean(rng.normal(1.0, 0.5, 20), resamples=500, seed=i)
        hits += low <= 1.0 <= high
    assert 0.88 <= hits / 300 <= 0.98


def test_basis_encoding_sets_the_right_qubits():
    assert np.argmax(np.abs(Statevector(basis_encode("1010")).data)) == 0b0101
    for bad in ("", "012"):
        with pytest.raises(ValueError):
            basis_encode(bad)


def test_angle_encoding_amplitudes():
    x = np.array([0.3, 1.1])
    expected = np.kron([np.cos(1.1), np.sin(1.1)], [np.cos(0.3), np.sin(0.3)])
    np.testing.assert_allclose(Statevector(angle_encode(x)).data, expected, atol=1e-12)


def test_iqp_matches_the_matrix_definition():
    x = np.array([0.2, 0.9, 1.4])
    index = np.arange(8)
    z = 1 - 2 * ((index[:, None] >> np.arange(3)) & 1)
    phase = -0.5 * (z @ x)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        phase = phase - 0.5 * x[a] * x[b] * z[:, a] * z[:, b]
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    layer = np.diag(np.exp(1j * phase)) @ np.kron(h, np.kron(h, h))
    np.testing.assert_allclose(Statevector(iqp_encode(x)).data, (layer @ layer)[:, 0], atol=1e-12)


def test_different_samples_give_different_states():
    """Version 1 rescaled every sample by its own range and mapped all of these together."""
    data = np.array([[0.1, 0.2, 0.3], [10, 20, 30], [-5, 0, 5]])
    scaled = FeatureScaler().fit(data).transform(data)
    assert scaled.min() == 0 and scaled.max() == pytest.approx(np.pi / 2)
    states = [Statevector(iqp_encode(x)).data for x in scaled]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert state_fidelity(states[i], states[j]) < 0.99


def test_scaler_handles_constant_features():
    data = np.array([[1.0, 2.0], [1.0, 3.0]])
    assert np.all(np.isfinite(FeatureScaler().fit(data).transform(data)))


def test_amplitude_encoding_pads_with_zeros():
    x = np.array([3.0, -1.0, 2.0])
    state = Statevector(amplitude_encode(x)).data
    assert state_fidelity(np.append(x, 0) / np.linalg.norm(x), state) == pytest.approx(1)
