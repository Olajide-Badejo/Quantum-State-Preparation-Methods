"""Quantum state preparation: methods, noise-aware evaluation and benchmarks."""

import os

__version__ = "2.0.1"


def one_thread_per_process() -> None:
    """Keep numerical libraries to one thread; parallelism comes from separate processes.

    The matrices here are small, so threads bring nothing. On a machine with many cores the
    thread buffers alone can reserve several gigabytes for every process.
    """
    for library in ("OMP", "OPENBLAS", "MKL", "RAYON"):
        os.environ[f"{library}_NUM_THREADS"] = "1"
    os.environ["QISKIT_PARALLEL"] = "FALSE"
