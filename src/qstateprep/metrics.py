"""Fidelity measures and statistics."""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def state_fidelity(target: Array, prepared: Array) -> float:
    """``|<target|prepared>|^2`` for a vector, ``<target|rho|target>`` for a matrix."""
    target, prepared = np.asarray(target), np.asarray(prepared)
    if prepared.ndim == 1:
        return float(np.abs(np.vdot(target, prepared)) ** 2)
    return float(np.real(np.vdot(target, prepared @ target)))


def expectation(observable: Array, prepared: Array) -> float:
    """Expectation value of a Hermitian matrix in a state vector or density matrix."""
    observable, prepared = np.asarray(observable), np.asarray(prepared)
    if prepared.ndim == 1:
        return float(np.real(np.vdot(prepared, observable @ prepared)))
    return float(np.real(np.sum(observable * prepared.T)))


def classical_fidelity(p: Array, q: Array) -> float:
    """Squared Bhattacharyya coefficient ``(sum sqrt(p q))^2`` of two distributions."""
    p, q = np.clip(np.asarray(p, float), 0, None), np.clip(np.asarray(q, float), 0, None)
    return float(np.sum(np.sqrt(p * q)) ** 2)


def normalized_classical_fidelity(p_ideal: Array, q: Array) -> float:
    """Classical fidelity rescaled so that uniform random output scores 0.

    Without this step the raw value is misleading: for a Haar-random target a device that
    outputs pure noise already reaches about 0.79. Negative values mean "worse than noise".
    """
    p_ideal = np.asarray(p_ideal, float)
    floor = classical_fidelity(p_ideal, np.full(p_ideal.size, 1 / p_ideal.size))
    if 1 - floor < 1e-9:
        raise ValueError("undefined for a uniform target distribution")
    return (classical_fidelity(p_ideal, q) - floor) / (1 - floor)


def bootstrap_mean(
    values: Array, resamples: int = 5000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and 95% percentile-bootstrap interval ``(mean, low, high)``."""
    values = np.asarray(values, float)
    if values.size == 0:
        raise ValueError("need at least one value")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, (resamples, values.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)
