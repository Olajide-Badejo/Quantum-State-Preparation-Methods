"""The experiments behind the report. Each one writes a single CSV file to ``results/``."""

from __future__ import annotations

import json
import multiprocessing
import platform
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from . import __version__, encodings, one_thread_per_process
from .devices import MAX_QUBITS, get_device
from .evaluate import compile_circuit, evaluate, noisy_state, simulate
from .hardware import calibrated_readout_error, estimate_fidelity
from .methods import (
    METHODS,
    Ansatz,
    controlled_tree,
    sparse,
    train,
    train_blocks,
    train_derivative_free,
)
from .methods.blocks import cnot_limit
from .metrics import expectation, state_fidelity
from .prepare import search
from .states import FAMILIES, make_target, question

Row = dict
Task = tuple
V1_COMPILER = {
    "optimization_level": 0,
    "seeds": (42,),
    "initial_layout": [0, 1, 2, 3, 4],
    "layout_method": "trivial",
    "routing_method": "basic",
}


def candidates(target, n: int, seed: int) -> Iterable[tuple[str, int | None, object]]:
    """Every method at every level worth trying, as ``(method, level, circuit)``."""
    for method in METHODS.values():
        for level in method.levels(n):
            options = {"seed": seed} if method.trained else {}
            yield method.name, level, method.build(target, level, **options)


def _exact_answer(target, observable) -> Row:
    return {} if observable is None else {"answer_exact": expectation(observable, target)}


def _benchmark(task: Task) -> list[Row]:
    """Main comparison: all methods and levels on all devices for one target."""
    family, n, seed, devices, scales = task
    target, observable = make_target(family, n, seed), question(family, n, seed)
    exact = _exact_answer(target, observable)
    rows = []
    for method, level, circuit in candidates(target, n, seed):
        for name in devices:
            for scale in scales:
                device = get_device(name, n, noise_scale=scale)
                head = dict(
                    device=name,
                    noise_scale=scale,
                    family=family,
                    n=n,
                    seed=seed,
                    method=method,
                    level=level,
                )
                rows.append(head | evaluate(circuit, target, device, observable) | exact)
    return rows


def _scaling(task: Task) -> list[Row]:
    """Larger targets: only the circuit each method would pick is simulated."""
    family, n, seed, name = task
    target, observable = make_target(family, n, seed), question(family, n, seed)
    exact = _exact_answer(target, observable)
    device = get_device(name, n)
    picks = {}
    for found in search(target, device, seed=seed):
        best = picks.get(found.method)
        if best is None or found.plan.f_estimated > best.plan.f_estimated:
            picks[found.method] = found
    head = dict(device=name, family=family, n=n, seed=seed)
    return [
        head
        | dict(method=method, level=found.level)
        | simulate(found.plan, target, device, observable)
        | exact
        for method, found in picks.items()
    ]


def _measurement(task: Task) -> list[Row]:
    """Fidelity estimated from simulated measurements against the exact value."""
    family, n, seed, name = task
    target, device = make_target(family, n, seed), get_device(name, n)
    # Quick to build and wrong in different ways: exact but noisy, and short but approximate.
    circuits = {"schmidt": (None,), "blocks": (n - 1, 2 * n)}
    backend = AerSimulator.from_backend(device.backend)
    rates = calibrated_readout_error(device.backend)
    rows = []
    for method, levels in circuits.items():
        for level in levels:
            options = {"seed": seed} if METHODS[method].trained else {}
            circuit = METHODS[method].build(target, level, **options)
            compiled = compile_circuit(circuit, device)
            true = state_fidelity(target, noisy_state(compiled, device))
            for readout, correction in (("raw", None), ("corrected", rates)):
                found = estimate_fidelity(
                    compiled,
                    target,
                    backend,
                    seed=seed,
                    simulator_seed=seed,
                    readout_error=correction,
                )
                rows.append(
                    dict(
                        device=name,
                        family=family,
                        n=n,
                        seed=seed,
                        method=method,
                        level=level,
                        readout=readout,
                        f_noisy=true,
                        f_measured=found.fidelity,
                        standard_error=found.standard_error,
                        paulis=found.paulis,
                        circuits=found.circuits,
                        shots=found.shots,
                    )
                )
    return rows


def _ablation(task: Task) -> list[Row]:
    """Version 1 settings against corrected ones, switched on one at a time."""
    family, n, seed = task
    target = make_target(family, n, seed)
    device = get_device("manila", n, qubits=tuple(range(n)))
    circuits = [("exact", None, None, METHODS["isometry"].build(target))]
    for depth in (2, 3, 4):
        for training, fit in (("capped", train_derivative_free), ("gradient", train)):
            result = fit(target, depth, seed=seed)
            circuits.append(
                ("variational", depth, training, Ansatz(n, depth).circuit(result.parameters))
            )
    rows = []
    for compiler, options in (("level 0", V1_COMPILER), ("level 2", {})):
        for idle in (False, True):
            for method, level, training, circuit in circuits:
                head = dict(
                    family=family,
                    n=n,
                    seed=seed,
                    compiler=compiler,
                    idle_noise=idle,
                    method=method,
                    level=level,
                    training=training,
                )
                rows.append(head | evaluate(circuit, target, device, schedule=idle, **options))
    return rows


def _gate_counts(task: Task) -> list[Row]:
    """CNOT counts without connectivity limits or noise."""
    family, n, seed = task
    target = make_target(family, n, seed)
    circuits = {
        name: METHODS[name].build(target) for name in ("isometry", "multiplexed", "schmidt")
    }
    circuits["mps (bond 2)"] = METHODS["mps"].build(target, 2)
    if family == "sparse":
        circuits["sparse (exact)"] = sparse(target)
    if family == "smooth" and n <= 7:
        circuits["controlled tree"] = controlled_tree(target)
    rows = []
    for name, circuit in circuits.items():
        flat = transpile(circuit, basis_gates=["cx", "u"], optimization_level=2, seed_transpiler=0)
        rows.append(
            dict(
                family=family,
                n=n,
                seed=seed,
                method=name,
                cnots=flat.count_ops().get("cx", 0),
                depth=flat.depth(),
            )
        )
    return rows


def _trainability(task: Task) -> list[Row]:
    """How large the trained circuits must be before a random state can be reached."""
    family, n, seed, method, level = task
    target = make_target(family, n, seed)
    row = dict(family=family, n=n, seed=seed, method=method, level=level)
    if method == "blocks":
        ansatz, _, fidelity = train_blocks(target, level, seed=seed)
        size = dict(cnots=level, parameters=ansatz.size, f_ideal=fidelity)
        return [row | size]
    result = train(target, level, restarts=6, seed=seed)
    return [
        row
        | dict(
            cnots=(n - 1) * (level - 1),
            parameters=2 * n * level,
            f_ideal=result.fidelity,
            worst_restart=min(result.restart_fidelities),
            restarts=len(result.restart_fidelities),
            converged=result.converged,
            evaluations=result.evaluations,
        )
    ]


def _encodings(task: Task) -> list[Row]:
    """Cost of the data encoders and how well their output survives on a device."""
    n, seed, name = task
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, np.pi / 2, n)
    circuits = {
        "basis": encodings.basis_encode("".join(rng.choice(["0", "1"], n))),
        "angle": encodings.angle_encode(x),
        "entangled angle": encodings.angle_encode(x, entangle=True),
        "iqp": encodings.iqp_encode(x),
        "amplitude": encodings.amplitude_encode(rng.uniform(0, 1, 2**n)),
    }
    device = get_device(name, n)
    rows = []
    for encoder, circuit in circuits.items():
        result = evaluate_encoder(circuit, Statevector(circuit).data, device)
        rows.append(dict(device=name, n=n, seed=seed, encoder=encoder) | result)
    return rows


def evaluate_encoder(circuit, state, device) -> Row:
    """Score an encoder against its own noise-free output."""
    keep = ("two_qubit_gates", "gates", "depth", "duration_us", "f_noisy")
    result = evaluate(circuit, state, device)
    return {key: result[key] for key in keep}


@dataclass(frozen=True)
class Experiment:
    """A worker function with its list of tasks (full and quick)."""

    run: Callable[[Task], list[Row]]
    tasks: Callable[[bool], list[Task]]


def _devices_for(n: int) -> tuple[str, ...]:
    return tuple(name for name, limit in MAX_QUBITS.items() if n <= limit)


EXPERIMENTS: dict[str, Experiment] = {
    "benchmark": Experiment(
        _benchmark,
        lambda quick: [
            (family, n, seed, _devices_for(n), (1.0,))
            for n in (range(3, 5) if quick else range(8, 2, -1))
            for family in FAMILIES
            for seed in range(1 if quick else 20)
        ],
    ),
    "scaling": Experiment(
        _scaling,
        lambda quick: [
            (family, n, seed, device)
            for n in ((5,) if quick else (10, 9))
            for family in (("ising", "smooth") if quick else FAMILIES)
            for seed in range(1 if quick else 10)
            for device in (("sherbrooke",) if quick else ("sherbrooke", "marrakesh"))
        ],
    ),
    "measurement": Experiment(
        _measurement,
        lambda quick: [
            (family, n, seed, device)
            for n in ((3,) if quick else (6, 5, 4, 3))
            for family in (("haar", "ising") if quick else FAMILIES)
            for seed in range(1 if quick else 5)
            for device in (("sherbrooke",) if quick else ("sherbrooke", "marrakesh"))
        ],
    ),
    "noise_sweep": Experiment(
        _benchmark,
        lambda quick: [
            (
                family,
                3 if quick else 6,
                seed,
                ("sherbrooke",),
                (0.1, 1.0) if quick else (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0),
            )
            for family in ("haar", "ising")
            for seed in range(1 if quick else 20)
        ],
    ),
    "ablation": Experiment(
        _ablation,
        lambda quick: [
            (family, 5, seed) for family in ("haar",) for seed in range(1 if quick else 20)
        ],
    ),
    "gate_counts": Experiment(
        _gate_counts,
        lambda quick: [
            (family, n, seed)
            for n in (range(2, 5) if quick else range(10, 1, -1))
            for family in FAMILIES
            for seed in range(1 if quick else 5)
        ],
    ),
    "trainability": Experiment(
        _trainability,
        lambda quick: [
            ("haar", n, seed, method, level)
            for n in (range(2, 4) if quick else range(6, 1, -1))
            for method, largest in (
                ("variational", int(1.6 * (2 ** (n + 1) - 2) / (2 * n)) + 1),
                ("blocks", cnot_limit(n) + 4),
            )
            for level in range(largest, 0, -1)
            for seed in range(2 if quick else 10)
        ],
    ),
    "encodings": Experiment(
        _encodings,
        lambda quick: [
            (n, seed, "sherbrooke")
            for n in (range(3, 5) if quick else range(3, 9))
            for seed in range(1 if quick else 20)
        ],
    ),
}


def run_experiment(name: str, quick: bool = False, workers: int = 1) -> pd.DataFrame:
    """Run one experiment and return its rows in a stable order."""
    experiment = EXPERIMENTS[name]
    tasks = experiment.tasks(quick)
    results: list[list[Row]] = [[] for _ in tasks]
    if workers <= 1:
        for i, task in enumerate(tasks):
            results[i] = experiment.run(task)
    else:
        one_thread_per_process()
        # Forking, the default on Linux before Python 3.14, deadlocks once numpy has threads.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            futures = {pool.submit(experiment.run, task): i for i, task in enumerate(tasks)}
            for done, future in enumerate(as_completed(futures), start=1):
                try:
                    results[futures[future]] = future.result()
                except Exception as error:
                    pool.shutdown(cancel_futures=True)
                    raise RuntimeError(f"{name} failed on {tasks[futures[future]]}") from error
                if done % max(1, len(tasks) // 10) == 0:
                    print(f"  {name}: {done}/{len(tasks)}", flush=True)
    frame = pd.DataFrame([row for rows in results for row in rows])
    keys = [c for c in ("device", "noise_scale", "family", "n", "seed") if c in frame.columns]
    return frame.sort_values(keys, kind="stable").reset_index(drop=True)


def save(frame: pd.DataFrame, name: str, folder: Path) -> Path:
    """Write the CSV and record the package versions next to it."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.csv"
    frame.to_csv(path, index=False, float_format="%.8g", lineterminator="\n")
    packages = ("qiskit", "qiskit-aer", "qiskit-ibm-runtime", "numpy", "scipy", "pandas")
    info = {
        "qstateprep": __version__,
        "python": platform.python_version(),
        **{p: version(p) for p in packages},
    }
    text = json.dumps(info, indent=2) + "\n"
    (folder / "versions.json").write_text(text, encoding="utf-8", newline="\n")
    return path
