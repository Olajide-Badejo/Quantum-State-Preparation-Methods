"""Command line interface: ``qstateprep compare | prepare | measure | run | figures``."""

from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

from . import one_thread_per_process

MOST_QUBITS = 10  # training and noise simulation get slow beyond that


def _target(args: argparse.Namespace):
    """Target state from a file if one is given, otherwise from a built-in family."""
    from .prepare import load_state
    from .states import make_target, num_qubits

    if args.state:
        try:
            target = load_state(args.state, args.probabilities)
        except (OSError, EOFError, ValueError) as error:
            raise SystemExit(f"cannot use {args.state}: {error}") from error
        name = str(args.state)
    else:
        if args.probabilities:
            raise SystemExit("--probabilities needs a file with the distribution")
        if args.qubits < 2:
            raise SystemExit("--qubits must be at least 2")
        target = make_target(args.family, min(args.qubits, MOST_QUBITS + 1), args.seed)
        name = f"{args.family} state"
    return target, num_qubits(target), name


def _check_size(n: int, device: str) -> None:
    from .devices import MAX_QUBITS

    limit = min(MAX_QUBITS[device], MOST_QUBITS)
    if not 2 <= n <= limit:
        raise SystemExit(f"the number of qubits must be between 2 and {limit} for {device}")


def _table(candidates, best) -> str:
    """Best circuit of every method, by predicted fidelity."""
    import pandas as pd

    rows = [
        {
            "": "*" if c is best else "",
            "method": c.name,
            "two_qubit_gates": c.plan.compiled.two_qubit_gates,
            "depth": c.plan.compiled.depth,
            "f_ideal": c.plan.f_ideal,
            "f_estimated": c.plan.f_estimated,
        }
        for c in candidates
    ]
    frame = pd.DataFrame(rows).sort_values("f_estimated", ascending=False)
    frame = frame[~frame["method"].str.split(",").str[0].duplicated()]
    return frame.to_string(index=False, float_format="%.3f")


def _compare(args: argparse.Namespace) -> None:
    import pandas as pd

    from .devices import get_device
    from .evaluate import evaluate
    from .experiments import candidates
    from .methods import METHODS

    target, n, title = _target(args)
    _check_size(n, args.device)
    device = get_device(args.device, n)
    rows = []
    for method, level, circuit in candidates(target, n, args.seed):
        knob = METHODS[method].knob
        name = METHODS[method].label + (f", {knob} {level}" if knob else "")
        rows.append({"method": name} | evaluate(circuit, target, device))
    frame = pd.DataFrame(rows).sort_values("f_noisy", ascending=False)
    chosen = frame.loc[frame["f_estimated"].idxmax(), "method"]
    columns = ["method", "two_qubit_gates", "depth", "f_ideal", "f_estimated", "f_noisy"]
    print(f"{title}, {n} qubits, {args.device} qubits {device.qubits}\n")
    print(frame[columns].to_string(index=False, float_format="%.3f"))
    print(f"\nPicked from calibration data alone: {chosen}")


def _prepare(args: argparse.Namespace) -> None:
    from .devices import get_device
    from .prepare import FORMATS, save_circuit, search

    if args.out.suffix not in FORMATS:
        raise SystemExit(f"--out must end in {' or '.join(FORMATS)}")
    target, n, title = _target(args)
    _check_size(n, args.device)
    device = get_device(args.device, n)
    print(f"{title}, {n} qubits, {args.device} qubits {device.qubits}\n", flush=True)
    found = list(search(target, device, seed=args.seed))
    best = max(found, key=lambda c: c.plan.f_estimated)
    print(_table(found, best))
    compiled = best.plan.compiled
    notes = [
        f"{best.name}, {compiled.two_qubit_gates} two-qubit gates on {args.device}",
        f"fidelity {best.plan.f_ideal:.4f} without noise, {best.plan.f_estimated:.4f} predicted",
        f"made for the chain of device qubits {', '.join(map(str, device.qubits))}",
    ]
    if args.compiled:
        notes.append(f"state qubits 0, 1, ... end on chain positions {compiled.layout}")
    path = save_circuit(compiled.circuit if args.compiled else best.circuit, args.out, notes)
    print(f"\n{path}: {best.name}, predicted fidelity {best.plan.f_estimated:.3f}")


def _measure(args: argparse.Namespace) -> None:
    from qiskit_aer import AerSimulator

    from .devices import get_device, use_backend
    from .hardware import (
        calibrated_readout_error,
        connect_backend,
        estimate_fidelity,
        place,
    )
    from .prepare import prepare

    name = args.device
    if args.ibm:
        backend = connect_backend(None if args.ibm == "any" else args.ibm)
        name = use_backend(backend)
    target, n, title = _target(args)
    _check_size(n, name)
    device = get_device(name, n)
    best = prepare(target, device, seed=args.seed)
    print(f"{title}, {n} qubits, {name} qubits {device.qubits}")
    print(f"circuit: {best.name}, {best.plan.compiled.two_qubit_gates} two-qubit gates", flush=True)
    if args.ibm:
        circuit = place(best.plan.compiled, device.qubits, backend)
    else:
        circuit, backend = best.plan.compiled, AerSimulator.from_backend(device.backend)
    found = estimate_fidelity(
        circuit,
        target,
        backend,
        n_paulis=args.paulis,
        shots=args.shots,
        seed=args.seed,
        readout_error=calibrated_readout_error(backend if args.ibm else device.backend),
    )
    print(f"measured with {found.circuits} circuits of {found.shots} shots")
    print(f"\npredicted fidelity: {best.plan.f_estimated:.3f}")
    print(f"measured fidelity:  {found.fidelity:.3f} +- {found.standard_error:.3f}")


def _run(args: argparse.Namespace) -> None:
    from .experiments import EXPERIMENTS, run_experiment, save

    for name in args.experiments or EXPERIMENTS:
        start = time.perf_counter()
        frame = run_experiment(name, quick=args.quick, workers=args.workers)
        path = save(frame, name, args.results or Path("results-quick" if args.quick else "results"))
        print(f"{path}: {len(frame)} rows in {time.perf_counter() - start:.0f} s", flush=True)


def _figures(args: argparse.Namespace) -> None:
    from .figures import make_figures
    from .page import build_page
    from .report import write_tables

    for path in [
        *make_figures(args.results, args.figures),
        *write_tables(args.results, args.tables),
        build_page(args.results, args.page),
    ]:
        print(path)


def _at_least(lowest: int):
    def number(text: str) -> int:
        value = int(text)
        if value < lowest:
            raise argparse.ArgumentTypeError(f"must be at least {lowest}")
        return value

    return number


def build_parser() -> argparse.ArgumentParser:
    from .devices import DEVICES
    from .experiments import EXPERIMENTS
    from .states import FAMILIES

    parser = argparse.ArgumentParser(prog="qstateprep", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def add_target(command: argparse.ArgumentParser, qubits: int) -> None:
        command.add_argument("--family", choices=sorted(FAMILIES), default="ising")
        command.add_argument("--qubits", type=int, default=qubits)
        command.add_argument("--device", choices=sorted(DEVICES), default="sherbrooke")
        command.add_argument("--seed", type=_at_least(0), default=0)
        command.add_argument(
            "state",
            nargs="?",
            type=Path,
            help="your own state: a .npy file, or text with one amplitude per line",
        )
        command.add_argument(
            "--probabilities",
            action="store_true",
            help="the file holds a distribution, not amplitudes",
        )

    compare = commands.add_parser("compare", help="simulate every method on one target state")
    add_target(compare, 5)
    compare.set_defaults(action=_compare)

    prepare = commands.add_parser("prepare", help="find the best circuit for a state and save it")
    add_target(prepare, 5)
    prepare.add_argument(
        "--out", type=Path, default=Path("circuit.qasm"), help=".qasm (OpenQASM 3) or .qpy"
    )
    prepare.add_argument(
        "--compiled", action="store_true", help="save the circuit in the gates of the device"
    )
    prepare.set_defaults(action=_prepare)

    measure = commands.add_parser(
        "measure", help="run the best circuit and estimate its fidelity from measurements"
    )
    add_target(measure, 4)
    measure.add_argument(
        "--ibm",
        metavar="NAME",
        help="use this real IBM device ('any' for the least busy one) and its current "
        "calibration; needs a saved account and uses its device time",
    )
    measure.add_argument("--paulis", type=_at_least(2), default=200, help="operators to draw")
    measure.add_argument("--shots", type=_at_least(2), default=1000, help="shots per circuit")
    measure.set_defaults(action=_measure)

    run = commands.add_parser("run", help="run experiments and write CSV files")
    run.add_argument(
        "experiments",
        nargs="*",
        choices=[*EXPERIMENTS, []],
        metavar="experiment",
        help=f"any of: {', '.join(EXPERIMENTS)} (default: all)",
    )
    run.add_argument(
        "--quick",
        action="store_true",
        help="small version for a smoke test, kept in results-quick/",
    )
    run.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    run.add_argument("--results", type=Path, help="output folder (default: results)")
    run.set_defaults(action=_run)

    figures = commands.add_parser("figures", help="redraw figures, report tables and results page")
    figures.add_argument("--results", type=Path, default=Path("results"))
    figures.add_argument("--figures", type=Path, default=Path("figures"))
    figures.add_argument("--tables", type=Path, default=Path("report"))
    figures.add_argument("--page", type=Path, default=Path("docs/index.html"))
    figures.set_defaults(action=_figures)
    return parser


def main(argv: list[str] | None = None) -> None:
    one_thread_per_process()  # must come before numpy is imported
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    args = build_parser().parse_args(argv)
    args.action(args)


if __name__ == "__main__":
    main()
