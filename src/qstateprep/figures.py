"""Draw the figures from the CSV files. No numbers are typed in by hand."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, NullLocator

from .analysis import (
    APPROXIMATE,
    EXACT,
    all_sizes,
    answer_error,
    per_method,
    pick,
    summarize,
)
from .methods import METHODS
from .methods.blocks import cnot_limit

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
RAMP = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e")
HEAT = LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#9dc8f7", "#338ced", "#0e3d7e"])
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

FAMILY_LABELS = {
    "haar": "Random (Haar)",
    "sparse": "Sparse",
    "ising": "Ising ground state",
    "smooth": "Smooth distribution",
}
DEVICE_LABELS = {"manila": "Manila", "sherbrooke": "Sherbrooke", "marrakesh": "Marrakesh"}
GROUPS = (
    (EXACT, BLUE, "Best exact method"),
    (APPROXIMATE, ORANGE, "Best approximate method"),
)
STYLE = {
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.minor.size": 0,
    "ytick.minor.size": 0,
    "lines.linewidth": 1.8,
    "lines.markersize": 5.5,
    "legend.frameon": False,
    "figure.constrained_layout.use": True,
    "svg.hashsalt": "qstateprep",
}


def _line(ax, x, frame: pd.DataFrame, color: str, label: str | None = None, marker: str = "o"):
    """Mean with its confidence band."""
    ax.fill_between(x, frame["low"], frame["high"], color=color, alpha=0.18, linewidth=0)
    ax.plot(x, frame["mean"], color=color, marker=marker, mec="white", mew=0.8, label=label)


def correction(results: Path) -> Figure:
    """What happens to the original comparison as its settings are fixed one by one."""
    from .report import ABLATION_STEPS, ablation_best

    frame = pd.read_csv(results / "ablation.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    x = np.arange(len(ABLATION_STEPS))
    means = {
        method: pd.concat(
            [summarize(ablation_best(frame, step, method), ["method"]) for step in ABLATION_STEPS],
            ignore_index=True,
        )
        for method in ("exact", "variational")
    }
    for method, other, color, label, shift in (
        ("exact", "variational", BLUE, "Exact synthesis", -0.06),
        ("variational", "exact", ORANGE, "Variational, best depth", 0.06),
    ):
        stats = means[method]
        error = [stats["mean"] - stats["low"], stats["high"] - stats["mean"]]
        ax.errorbar(
            x + shift,
            stats["mean"],
            yerr=error,
            color=color,
            marker="o",
            ms=7,
            mec="white",
            mew=0.8,
            elinewidth=1.4,
            linestyle="-",
            linewidth=1.2,
            label=label,
        )
        for xi, value, rival in zip(x, stats["mean"], means[other]["mean"]):
            above = value > rival
            ax.annotate(
                f"{value:.2f}",
                (xi + shift, value),
                xytext=(0, 10 if above else -10),
                textcoords="offset points",
                ha="center",
                va="bottom" if above else "top",
            )
    ax.set_xticks(x, [step.label for step in ABLATION_STEPS])
    ax.set_xlim(-0.4, len(x) - 0.6)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fidelity under noise")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncols=2)
    return fig


def gate_counts(results: Path) -> Figure:
    """CNOTs against qubits on a fully connected device."""
    frame = pd.read_csv(results / "gate_counts.csv")
    styles = {
        "multiplexed": ("Multiplexed", AQUA),
        "isometry": ("Isometry", BLUE),
        "schmidt": ("Schmidt", ORANGE),
        "mps (bond 2)": ("MPS, bond 2 (approximate)", YELLOW),
        "controlled tree": ("Controlled tree (first version)", MAGENTA),
    }
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2), sharey=True)
    for ax, family in zip(axes, ("haar", "smooth")):
        rows = frame[(frame["family"] == family) & (frame["cnots"] > 0)]
        for method, (label, color) in styles.items():
            line = rows[rows["method"] == method].groupby("n")["cnots"].mean()
            if len(line):
                ax.plot(
                    line.index, line, color=color, marker="o", mec="white", mew=0.8, label=label
                )
        ax.set_yscale("log")
        ax.set_title(FAMILY_LABELS[family])
        ax.set_xlabel("Qubits")
        ax.xaxis.set_major_locator(FixedLocator(range(2, 11, 2)))
    axes[0].set_ylabel("CNOT gates")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    return fig


def benchmark(results: Path) -> Figure:
    """Best exact method against best approximate method, for every device and family."""
    frame = all_sizes(results)
    sizes = sorted(frame["n"].unique())
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.6), sharex=True, sharey=True)
    for row, device in zip(axes, DEVICE_LABELS):
        for ax, family in zip(row, FAMILY_LABELS):
            part = frame[(frame["device"] == device) & (frame["family"] == family)]
            for methods, color, label in GROUPS:
                if len(part):
                    stats = summarize(pick(part, methods), ["n"])
                    _line(ax, stats["n"], stats, color, label)
            if device == "manila":
                ax.set_title(FAMILY_LABELS[family])
        row[0].set_ylabel(DEVICE_LABELS[device], color=INK, fontweight="bold")
    axes[0, 0].set_ylim(0, 1.02)
    axes[0, 0].xaxis.set_major_locator(FixedLocator(sizes[1::2] if len(sizes) > 6 else sizes))
    fig.supxlabel("Qubits", fontsize=9, color=MUTED)
    fig.supylabel("Fidelity under noise", fontsize=9, color=MUTED)
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    return fig


def methods(results: Path, n: int = 6) -> Figure:
    """Mean fidelity of each method at one size."""
    frame = pd.read_csv(results / "benchmark.csv")
    n = n if n in frame["n"].to_numpy() else int(frame["n"].max())
    stats = summarize(per_method(frame[frame["n"] == n]), ["device", "method", "family"])
    devices = [d for d in DEVICE_LABELS if d in stats["device"].to_numpy() and d != "manila"]
    fig, axes = plt.subplots(1, len(devices), figsize=(7.2, 3.1), sharey=True, squeeze=False)
    for ax, device in zip(axes[0], devices):
        table = stats[stats["device"] == device].pivot(
            index="method", columns="family", values="mean"
        )
        table = table.loc[list(METHODS), list(FAMILY_LABELS)]
        image = ax.imshow(table, cmap=HEAT, vmin=0, vmax=1, aspect="auto")
        for (i, j), value in np.ndenumerate(table.to_numpy()):
            color = "white" if value > 0.6 else INK
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color)
        ax.set_title(DEVICE_LABELS[device])
        ax.set_xticks(range(4), ["Random", "Sparse", "Ising", "Smooth"])
        ax.set_yticks(range(len(METHODS)), [m.label for m in METHODS.values()])
        ax.set_xticks(np.arange(0.5, 3), minor=True)
        ax.set_yticks(np.arange(0.5, len(METHODS) - 1), minor=True)
        ax.grid(visible=False)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    bar = fig.colorbar(image, ax=axes, shrink=0.9, pad=0.02)
    bar.outline.set_visible(False)
    bar.set_label("Fidelity under noise")
    return fig


def noise_sweep(results: Path) -> Figure:
    """The same comparison on better and worse versions of one device."""
    frame = pd.read_csv(results / "noise_sweep.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
    for ax, family in zip(axes, ("haar", "ising")):
        part = frame[frame["family"] == family]
        for group, color, label in GROUPS:
            stats = summarize(pick(part, group), ["noise_scale"])
            _line(ax, stats["noise_scale"], stats, color, label)
        ax.axvline(1, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.1, 1]))
        ax.set_xticklabels(["0.001", "0.01", "0.1", "1"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title(FAMILY_LABELS[family])
        ax.set_xlabel("Noise relative to the device")
    axes[0].annotate(
        "as calibrated",
        (1, 0.06),
        xytext=(-4, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        color=MUTED,
    )
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Fidelity under noise")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig


def trainability(results: Path) -> Figure:
    """Error left after training against the number of CNOTs, for both trained circuits."""
    frame = pd.read_csv(results / "trainability.csv")
    frame["error"] = (1 - frame["f_ideal"]).clip(lower=1e-8)
    sizes = sorted(frame["n"].unique())[-3:]
    fig, axes = plt.subplots(1, len(sizes), figsize=(7.2, 2.9), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], sizes):
        for method, color, label in (
            ("variational", AQUA, "Variational, layers"),
            ("blocks", ORANGE, "CNOT blocks"),
        ):
            part = frame[(frame["n"] == n) & (frame["method"] == method)]
            line = part.groupby("cnots")["error"].median()
            ax.plot(
                line.index, line, color=color, marker="o", ms=4, mec="white", mew=0.6, label=label
            )
        ax.axvline(cnot_limit(n), color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
        ax.set_yscale("log")
        ax.set_title(f"{n} qubits")
        ax.set_xlabel("CNOT gates")
    axes[0, 0].annotate(
        "lower\nlimit",
        (cnot_limit(sizes[0]), 0.02),
        xycoords=("data", "axes fraction"),
        xytext=(-4, 0),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=MUTED,
    )
    axes[0, 0].set_ylabel("Median infidelity, no noise")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig


def answers(results: Path, device: str = "sherbrooke") -> Figure:
    """What the noise does to the quantity the state was prepared for."""
    frame = all_sizes(results)
    frame = frame[(frame["device"] == device) & frame["answer"].notna()]
    frame = frame.assign(error=answer_error(frame))
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
    for ax, family, title, unit in (
        (axes[0], "ising", "Energy of the Ising chain", "Error in % of the energy"),
        (axes[1], "smooth", "Mean of the distribution", "Error in % of the range"),
    ):
        part = frame[frame["family"] == family]
        for group, color, label in GROUPS:
            stats = summarize(pick(part, group), ["n"], "error")
            _line(ax, stats["n"], stats, color, label)
        ax.set_ylim(bottom=0)
        ax.set_title(title)
        ax.set_xlabel("Qubits")
        ax.set_ylabel(unit)
        ax.xaxis.set_major_locator(FixedLocator(sorted(part["n"].unique())))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig


def measurement(results: Path) -> Figure:
    """Fidelity estimated from measurements against the exact value."""
    frame = pd.read_csv(results / "measurement.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 3.4), sharex=True, sharey=True)
    for ax, (readout, title) in zip(
        axes, (("raw", "As measured"), ("corrected", "Readout errors corrected"))
    ):
        part = frame[frame["readout"] == readout]
        ax.plot([0, 1.1], [0, 1.1], color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
        ax.errorbar(
            part["f_noisy"],
            part["f_measured"],
            yerr=part["standard_error"],
            fmt="o",
            ms=3,
            color=BLUE,
            alpha=0.45,
            mec="none",
            elinewidth=0.7,
            rasterized=True,
        )
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("Exact fidelity")
        ax.xaxis.set_major_locator(FixedLocator([0, 0.5, 1]))
        ax.yaxis.set_major_locator(FixedLocator([0, 0.5, 1]))
    axes[0].set_ylabel("Estimated from measurements")
    return fig


def estimate(results: Path) -> Figure:
    """Fidelity predicted from calibration data against the simulated value."""
    frame = pd.read_csv(results / "benchmark.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9), sharex=True, sharey=True)
    for ax, device in zip(axes, DEVICE_LABELS):
        part = frame[frame["device"] == device]
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
        ax.scatter(
            part["f_estimated"],
            part["f_noisy"],
            s=5,
            color=BLUE,
            alpha=0.25,
            linewidths=0,
            rasterized=True,
        )
        ax.set_title(DEVICE_LABELS[device])
        ax.set_aspect("equal")
        ax.set_xlabel("Estimated")
        ax.xaxis.set_major_locator(FixedLocator([0, 0.5, 1]))
        ax.yaxis.set_major_locator(FixedLocator([0, 0.5, 1]))
    axes[0].set_ylabel("Simulated fidelity")
    return fig


FIGURES: dict[str, Callable[[Path], Figure]] = {
    "correction": correction,
    "gate_counts": gate_counts,
    "benchmark": benchmark,
    "methods": methods,
    "noise_sweep": noise_sweep,
    "trainability": trainability,
    "estimate": estimate,
    "answers": answers,
    "measurement": measurement,
}


def make_figures(results: Path, folder: Path) -> list[Path]:
    """Write every figure as PNG (README) and PDF (report)."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, draw in FIGURES.items():
        with plt.rc_context(STYLE):
            fig = draw(results)
            for suffix, options in (
                ("png", {"dpi": 200, "metadata": {"Software": None}}),
                ("pdf", {"dpi": 300, "metadata": {"CreationDate": None}}),
            ):
                path = folder / f"{name}.{suffix}"
                fig.savefig(path, **options)
                paths.append(path)
            plt.close(fig)
    return paths
