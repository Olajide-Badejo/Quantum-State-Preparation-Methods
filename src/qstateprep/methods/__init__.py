"""Registry of preparation methods.

Every method is a function ``f(target, level)``. ``level`` is the knob that trades accuracy
for circuit size (rank, bond dimension, number of amplitudes, depth); exact methods have none.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit

from .blocks import Blocks, block_levels, blocks, train_blocks
from .exact import controlled_tree, isometry, multiplexed, schmidt, schmidt_ranks
from .mps import mps
from .sparse import keep_largest, sparse
from .variational import Ansatz, train, train_derivative_free, variational

Array = np.ndarray


@dataclass(frozen=True)
class Method:
    """A preparation method and the approximation levels worth trying for ``n`` qubits."""

    name: str
    label: str
    knob: str | None
    build: Callable[..., QuantumCircuit]
    levels: Callable[[int], tuple[int | None, ...]]
    trained: bool = False  # trained methods start from random angles and take a seed

    @property
    def exact(self) -> bool:
        return self.knob is None


def _powers(limit: int) -> tuple[int, ...]:
    return tuple(2**i for i in range(limit.bit_length()) if 2**i <= limit)


def _no_level(build: Callable[[Array], QuantumCircuit]) -> Callable[..., QuantumCircuit]:
    return lambda target, _level=None: build(target)


def _exact(name: str, label: str, build: Callable[[Array], QuantumCircuit]) -> Method:
    return Method(name, label, None, _no_level(build), lambda n: (None,))


METHODS: dict[str, Method] = {
    m.name: m
    for m in (
        _exact("isometry", "Isometry (Qiskit)", isometry),
        _exact("multiplexed", "Multiplexed rotations", multiplexed),
        _exact("schmidt", "Schmidt", schmidt),
        Method("lowrank", "Low-rank Schmidt", "rank", schmidt, lambda n: schmidt_ranks(n)[:-1]),
        Method(
            "mps",
            "Matrix product state",
            "bond",
            mps,
            lambda n: _powers(min(4, 2 ** max(n - 2, 0))),
        ),
        Method(
            "sparse",
            "Largest amplitudes",
            "amplitudes",
            sparse,
            lambda n: tuple(sorted({*_powers(min(16, 2**n)), n})),
        ),
        Method(
            "variational",
            "Variational",
            "depth",
            variational,
            lambda n: tuple(sorted({*range(1, n + 2), *range(n + 3, 2 * n, 2), 2 * n})),
            trained=True,
        ),
        Method("blocks", "CNOT blocks", "cnots", blocks, block_levels, trained=True),
    )
}

__all__ = [
    "METHODS",
    "Ansatz",
    "Blocks",
    "Method",
    "block_levels",
    "blocks",
    "controlled_tree",
    "isometry",
    "keep_largest",
    "mps",
    "multiplexed",
    "schmidt",
    "schmidt_ranks",
    "sparse",
    "train",
    "train_blocks",
    "train_derivative_free",
    "variational",
]
