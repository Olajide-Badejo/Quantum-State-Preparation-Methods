"""Command line interface: ``qstateprep compare | run | figures``."""

from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

from . import one_thread_per_process


def _compare(args: argparse.Namespace) -> None:
    import pandas as pd

    from .devices import MAX_QUBITS, get_device
    from .evaluate import evaluate
    from .experiments import candidates
    from .methods import METHODS
    from .states import make_target

    limit = min(MAX_QUBITS[args.device], 10)  # the noise simulation gets slow beyond that
    if not 2 <= args.qubits <= limit:
        raise SystemExit(f"--qubits must be between 2 and {limit} for {args.device}")
    target = make_target(args.family, args.qubits, args.seed)
    device = get_device(args.device, args.qubits)
    rows = []
    for method, level, circuit in candidates(target, args.qubits, args.seed):
        knob = METHODS[method].knob
        name = METHODS[method].label + (f", {knob} {level}" if knob else "")
        rows.append({"method": name} | evaluate(circuit, target, device))
    frame = pd.DataFrame(rows).sort_values("f_noisy", ascending=False)
    chosen = frame.loc[frame["f_estimated"].idxmax(), "method"]
    columns = ["method", "two_qubit_gates", "depth", "f_ideal", "f_estimated", "f_noisy"]
    print(f"{args.family} state, {args.qubits} qubits, {args.device} qubits {device.qubits}\n")
    print(frame[columns].to_string(index=False, float_format="%.3f"))
    print(f"\nPicked from calibration data alone: {chosen}")


def _run(args: argparse.Namespace) -> None:
    from .experiments import EXPERIMENTS, run_experiment, save

    for name in args.experiments or EXPERIMENTS:
        start = time.perf_counter()
        frame = run_experiment(name, quick=args.quick, workers=args.workers)
        path = save(frame, name, args.results or Path("results-quick" if args.quick else "results"))
        print(f"{path}: {len(frame)} rows in {time.perf_counter() - start:.0f} s", flush=True)


def _figures(args: argparse.Namespace) -> None:
    from .figures import make_figures
    from .report import write_tables

    for path in [
        *make_figures(args.results, args.figures),
        *write_tables(args.results, args.tables),
    ]:
        print(path)


def build_parser() -> argparse.ArgumentParser:
    from .devices import DEVICES
    from .experiments import EXPERIMENTS
    from .states import FAMILIES

    parser = argparse.ArgumentParser(prog="qstateprep", description=__doc__)
    commands = parser.add_subparsers(required=True)

    compare = commands.add_parser("compare", help="try every method on one target state")
    compare.add_argument("--family", choices=sorted(FAMILIES), default="ising")
    compare.add_argument("--qubits", type=int, default=5)
    compare.add_argument("--device", choices=sorted(DEVICES), default="sherbrooke")
    compare.add_argument("--seed", type=int, default=0)
    compare.set_defaults(action=_compare)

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

    figures = commands.add_parser("figures", help="redraw figures and report tables from the CSVs")
    figures.add_argument("--results", type=Path, default=Path("results"))
    figures.add_argument("--figures", type=Path, default=Path("figures"))
    figures.add_argument("--tables", type=Path, default=Path("report"))
    figures.set_defaults(action=_figures)
    return parser


def main(argv: list[str] | None = None) -> None:
    one_thread_per_process()  # must come before numpy is imported
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    args = build_parser().parse_args(argv)
    args.action(args)


if __name__ == "__main__":
    main()
