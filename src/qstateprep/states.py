"""Target states used by the benchmarks.

All states are complex vectors of length ``2**n`` in Qiskit's little-endian order
(qubit 0 is the least significant bit of the index). Every random family takes an
explicit seed, so a target is fully described by ``(family, n, seed)``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Array = np.ndarray


def normalize(vector: Array) -> Array:
    """Return ``vector`` as a unit-norm complex array."""
    v = np.asarray(vector, dtype=complex)
    if v.ndim != 1 or v.size == 0:
        raise ValueError("a state must be a non-empty one-dimensional array")
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("a state must have finite, non-zero norm")
    return v / norm


def num_qubits(state: Array) -> int:
    """Number of qubits of ``state``; raises if the length is not a power of two."""
    size = len(state)
    n = size.bit_length() - 1
    if size < 2 or 2**n != size:
        raise ValueError(f"state length must be a power of two and at least 2, got {size}")
    return n


def haar(n: int, seed: int) -> Array:
    """Haar-random state: no structure, the worst case for every method."""
    rng = np.random.default_rng(seed)
    return normalize(rng.normal(size=2**n) + 1j * rng.normal(size=2**n))


def sparse(n: int, seed: int, k: int | None = None) -> Array:
    """``k`` complex Gaussian amplitudes at random positions (default ``k = n``)."""
    k = n if k is None else k
    if not 1 <= k <= 2**n:
        raise ValueError(f"k must be between 1 and {2**n}, got {k}")
    rng = np.random.default_rng(seed)
    vector = np.zeros(2**n, dtype=complex)
    index = rng.choice(2**n, size=k, replace=False)
    vector[index] = rng.normal(size=k) + 1j * rng.normal(size=k)
    return normalize(vector)


def ising_hamiltonian(n: int, seed: int) -> Array:
    """``H = -sum J_i Z_i Z_{i+1} - sum h_i X_i`` with ``J_i, h_i`` uniform in [0.5, 1.5]."""
    rng = np.random.default_rng(seed)
    coupling, field = rng.uniform(0.5, 1.5, n - 1), rng.uniform(0.5, 1.5, n)
    index = np.arange(2**n)
    spins = 1 - 2 * ((index[:, None] >> np.arange(n)) & 1)
    h = np.diag(-(spins[:, :-1] * spins[:, 1:]) @ coupling).astype(float)
    for q in range(n):
        h[index, index ^ (1 << q)] -= field[q]
    return h


def ising(n: int, seed: int) -> Array:
    """Ground state of an open transverse-field Ising chain with random couplings.

    A physically motivated state with limited entanglement.
    """
    ground = np.linalg.eigh(ising_hamiltonian(n, seed))[1][:, 0]
    return normalize(ground * np.sign(ground[np.argmax(np.abs(ground))]))


def grid(n: int) -> Array:
    """Midpoints of ``2**n`` equal cells on the interval from 0 to 1."""
    return (np.arange(2**n) + 0.5) / 2**n


def smooth(n: int, seed: int) -> Array:
    """Square root of a random two-peak Gaussian mixture sampled on a grid.

    Represents loading a classical probability distribution into amplitudes.
    """
    rng = np.random.default_rng(seed)
    x = grid(n)
    centre, width = rng.uniform(0.15, 0.85, 2), rng.uniform(0.06, 0.2, 2)
    weight = rng.uniform(0.3, 0.7)
    peaks = np.exp(-((x[:, None] - centre) ** 2) / (2 * width**2)) / width
    return normalize(np.sqrt(peaks @ np.array([weight, 1 - weight])))


def question(family: str, n: int, seed: int) -> Array | None:
    """What someone would prepare the state for, as an observable; ``None`` if nothing.

    For an Ising state that is the energy, for a loaded distribution its mean on the grid.
    """
    if family == "ising":
        return ising_hamiltonian(n, seed)
    if family == "smooth":
        return np.diag(grid(n))
    return None


def ghz(n: int) -> Array:
    """``(|0...0> + |1...1>) / sqrt(2)``."""
    vector = np.zeros(2**n)
    vector[[0, -1]] = 1
    return normalize(vector)


def w_state(n: int) -> Array:
    """Equal superposition of all basis states with exactly one qubit set."""
    vector = np.zeros(2**n)
    vector[2 ** np.arange(n)] = 1
    return normalize(vector)


FAMILIES: dict[str, Callable[[int, int], Array]] = {
    "haar": haar,
    "sparse": sparse,
    "ising": ising,
    "smooth": smooth,
}


def make_target(family: str, n: int, seed: int) -> Array:
    """Build the benchmark target ``(family, n, seed)``."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose from {sorted(FAMILIES)}")
    return FAMILIES[family](n, seed)
