"""Write the numbers and tables used in the LaTeX report, straight from the CSV files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import (
    APPROXIMATE,
    CASE,
    EXACT,
    all_sizes,
    answer_error,
    paired_gain,
    per_method,
    pick,
    selection_quality,
    summarize,
)
from .devices import get_device
from .methods.blocks import block_levels
from .metrics import bootstrap_mean


@dataclass(frozen=True)
class Step:
    """One column of the correction figure."""

    label: str
    compiler: str
    training: str
    idle_noise: bool


ABLATION_STEPS = (
    Step("Original\nsettings", "level 0", "capped", False),
    Step("+ normal\ncompiler", "level 2", "capped", False),
    Step("+ gradient\ntraining", "level 2", "gradient", False),
    Step("+ idle\nnoise", "level 2", "gradient", True),
)


def ablation_best(frame: pd.DataFrame, step: Step, method: str) -> pd.DataFrame:
    """Best row per target for one step; the depth is chosen by the estimate, as elsewhere."""
    rows = frame[
        (frame["compiler"] == step.compiler)
        & (frame["idle_noise"] == step.idle_noise)
        & (frame["method"] == method)
    ]
    if method == "variational":
        rows = rows[rows["training"] == step.training]
    return rows.loc[rows.groupby("seed")["f_estimated"].idxmax()]


FAMILY_NAMES = {"haar": "Random", "sparse": "Sparse", "ising": "Ising", "smooth": "Smooth"}
SCALE_WORDS = {0.001: "Thousandth", 0.01: "Hundredth", 0.1: "Tenth", 1.0: "One", 3.0: "Three"}
NUMBER_WORDS = {
    2: "Two",
    3: "Three",
    4: "Four",
    5: "Five",
    6: "Six",
    7: "Seven",
    8: "Eight",
    9: "Nine",
    10: "Ten",
}


def _correction_numbers(results: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    ablation = pd.read_csv(results / "ablation.csv")
    for key, step in zip(("Old", "Compiler", "Training", "Idle"), ABLATION_STEPS):
        for method in ("exact", "variational"):
            best = ablation_best(ablation, step, method)
            out[f"{method}{key}"] = f"{best['f_noisy'].mean():.2f}"
            out[f"{method}{key}Gates"] = f"{best['two_qubit_gates'].mean():.0f}"
    exact, other = (
        ablation_best(ablation, ABLATION_STEPS[1], method).set_index("seed")["f_noisy"]
        for method in ("exact", "variational")
    )
    out["compilerExactAhead"] = f"{(exact > other).sum()}"
    first = ablation[
        (ablation["compiler"] == "level 0")
        & (ablation["training"] == "capped")
        & (ablation["level"] == 2)
        & ~ablation["idle_noise"]
    ]
    out["variationalOldDepthTwo"] = f"{first['f_noisy'].mean():.2f}"
    capped = ablation[(ablation["training"] == "capped") & (ablation["compiler"] == "level 2")]
    trained = ablation[(ablation["training"] == "gradient") & (ablation["compiler"] == "level 2")]
    for name, rows in (("Capped", capped), ("Trained", trained)):
        for depth, word in ((2, "Two"), (4, "Four")):
            out[f"ideal{name}{word}"] = f"{rows[rows['level'] == depth]['f_ideal'].mean():.2f}"
    return out


def _block_numbers(frame: pd.DataFrame) -> dict[str, str]:
    """The block circuits against the best of the other approximate methods."""
    rest = tuple(m for m in APPROXIMATE if m != "blocks")
    new, old = pick(frame, ("blocks",)), pick(frame, rest)
    difference = new["f_noisy"] - old["f_noisy"]
    return {
        "blocksWins": f"{100 * np.mean(difference > 0):.0f}",
        "blocksGain": f"{difference.mean():.3f}",
        "blocksWorst": f"{-difference.min():.3f}",
        "blocksBest": f"{difference.max():.2f}",
        "blocksRouted": f"{(new['two_qubit_gates'] > new['level']).sum()}",
    }


def _benchmark_numbers(results: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    frame = pd.read_csv(results / "benchmark.csv")
    out["benchmarkRows"] = f"{len(frame):,}"
    out["benchmarkTargets"] = f"{len(frame.groupby(['family', 'n', 'seed'])):,}"
    out["targetsPerCase"] = f"{frame['seed'].nunique()}"
    gain = paired_gain(frame)
    out["pairedCases"] = f"{len(gain):,}"
    large = gain[gain["n"] >= 5]["gain"]
    out["largeCases"], out["largeWins"] = f"{len(large)}", f"{(large > 0).sum()}"
    chosen = pick(frame, APPROXIMATE)
    solved = chosen[chosen["f_ideal"] > 1 - 1e-6]["n"]
    out["solvedCases"], out["solvedLargeCases"] = f"{len(solved)}", f"{(solved >= 5).sum()}"
    random = frame[(frame["family"] == "haar") & (frame["n"] == 6)]
    longest = random[(random["method"] == "blocks") & (random["level"] == block_levels(6)[-1])]
    for device in random["device"].unique():  # the longest block circuit reaches any state
        full = longest[longest["device"] == device]["f_noisy"].mean()
        part = random[random["device"] == device]
        low, high = (pick(part, group)["f_noisy"].mean() for group in (EXACT, APPROXIMATE))
        out[f"{device}FullBlocks"] = f"{full:.2f}"
        out[f"{device}ShortShare"] = f"{100 * (full - low) / (high - low):.0f}"
    if len(longest):
        out["fullBlocksError"] = f"{(1 - longest['f_ideal']).max():.0e}"
    routed = pick(random, EXACT)
    if len(routed):
        out["exactHaarSixGates"] = f"{routed['two_qubit_gates'].mean():.0f}"
    small = gain[gain["n"] == 3].groupby(["device", "family"])["gain"].mean()
    out["threeQubitGap"] = f"{small.abs().max():.3f}"
    gain = paired_gain(all_sizes(results))
    for device in frame["device"].unique():
        for family in frame["family"].unique():
            part = gain[(gain["device"] == device) & (gain["family"] == family)]
            for n in sorted(part["n"].unique()):
                at = part[part["n"] == n]
                key = f"{device}{family.capitalize()}{NUMBER_WORDS[n]}"
                mean, low, high = bootstrap_mean(at["gain"].to_numpy())
                out[f"{key}Exact"] = f"{at['f_noisy_exact'].mean():.2f}"
                out[f"{key}Tailored"] = f"{at['f_noisy_approx'].mean():.2f}"
                out[f"{key}Gain"] = f"{mean:.2f}"
                out[f"{key}Loss"] = f"{1 - at['f_noisy_approx'].mean():.2f}"
                out[f"{key}Low"], out[f"{key}High"] = f"{low:.2f}", f"{high:.2f}"
    out["largerCases"] = f"{(gain['n'] > 8).sum()}"
    out["largerWins"] = f"{(gain[gain['n'] > 8]['gain'] > 0).sum()}"
    out["targetsPerLargerCase"] = f"{gain[gain['n'] > 8]['seed'].nunique()}"
    case = ["device", "family", "n", "seed"]
    score = {
        m: frame[frame["method"] == m].set_index(case)["f_noisy"] for m in ("isometry", "schmidt")
    }
    out["isometryBetter"] = f"{(score['isometry'] > score['schmidt']).sum()}"
    quality = selection_quality(frame)
    out["selectionLoss"] = f"{quality['mean_loss']:.3f}"
    out["selectionMax"] = f"{quality['max_loss']:.2f}"
    out["selectionShare"] = f"{100 * quality['share_within_0.01']:.0f}"
    out["estimateCorrelation"] = f"{frame['f_estimated'].corr(frame['f_noisy']):.3f}"
    gap = frame["f_noisy"] - frame["f_estimated"]
    out["estimateGap"], out["estimateGapMax"] = f"{gap.mean():.2f}", f"{gap.max():.2f}"
    out["estimateTooHigh"] = f"{(gap < -1e-6).sum()}"
    out["estimateOver"] = f"{-gap.min():.3f}"
    out["schmidtPicks"] = f"{(pick(frame, EXACT)['method'] == 'schmidt').sum():,}"
    methods = per_method(frame[frame["device"] == "sherbrooke"]).groupby(["family", "n", "method"])
    for (family, n, method), value in methods["f_noisy"].mean().items():
        if n in (6, 8):
            key = f"mean{family.capitalize()}{NUMBER_WORDS[n]}{method.capitalize()}"
            out[key] = f"{value:.2f}"
    if len(large):
        out |= _block_numbers(frame[frame["n"] >= 5])
    return out


def _gate_numbers(results: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    counts = pd.read_csv(results / "gate_counts.csv").groupby(["family", "method", "n"])["cnots"]
    counts = counts.mean()
    for n, word in ((4, "Four"), (5, "Five"), (6, "Six"), (8, "Eight"), (10, "Ten")):
        for method in ("isometry", "multiplexed", "schmidt"):
            if ("haar", method, n) in counts.index:
                out[f"cnots{method.capitalize()}{word}"] = f"{counts['haar', method, n]:,.0f}"
    if ("smooth", "controlled tree", 5) in counts.index:
        out["cnotsTreeFive"] = f"{counts['smooth', 'controlled tree', 5]:,.0f}"
        out["cnotsMultiplexedRealFive"] = f"{counts['smooth', 'multiplexed', 5]:,.0f}"
    return out


def _sweep_numbers(results: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    sweep = pd.read_csv(results / "noise_sweep.csv")
    gain = paired_gain(sweep)
    out["sweepWins"] = f"{100 * np.mean(gain['gain'] > 0):.0f}"
    means = gain.groupby(["family", "noise_scale"])[["f_noisy_exact", "f_noisy_approx"]].mean()
    for (family, scale), (exact, approx) in zip(means.index, means.to_numpy()):
        if scale in SCALE_WORDS:
            key, digits = f"{family}Sweep{SCALE_WORDS[scale]}", {0.001: 4, 0.01: 3}.get(scale, 2)
            out[f"{key}Exact"], out[f"{key}Tailored"] = (
                f"{exact:.{digits}f}",
                f"{approx:.{digits}f}",
            )
    lowest = sweep[
        (sweep["family"] == "haar") & (sweep["noise_scale"] == sweep["noise_scale"].min())
    ]
    for method in ("schmidt", "variational", "blocks"):
        best = pick(lowest, (method,))
        out[f"lowNoise{method.capitalize()}Gates"] = f"{best['two_qubit_gates'].mean():.0f}"
    return out


def _training_numbers(results: Path) -> dict[str, str]:
    """Fewest CNOTs with which every random target was reached."""
    out: dict[str, str] = {}
    frame = pd.read_csv(results / "trainability.csv")
    frame["solved"] = frame["f_ideal"] > 1 - 1e-6
    for (n, method), part in frame.groupby(["n", "method"]):
        solved = part.groupby("cnots")["solved"].all()
        count = solved[solved].index.min()  # NaN if never
        if n in NUMBER_WORDS and count == count:
            out[f"reach{method.capitalize()}{NUMBER_WORDS[n]}"] = f"{count:.0f}"
    layers = frame[frame["method"] == "variational"]
    enough = layers[layers["parameters"] >= 2 ** (layers["n"] + 1) - 2]
    out["trainedRuns"] = f"{len(enough)}"
    out["trainedSolved"] = f"{enough['solved'].sum()}"
    out["trainedStarts"] = f"{enough['restarts'].sum():.0f}"
    return out


def _answer_numbers(results: Path) -> dict[str, str]:
    """Errors of the energy and of the mean, for the picks of both groups."""
    out: dict[str, str] = {}
    frame = all_sizes(results)
    frame = frame[frame["answer"].notna()]
    frame = frame.assign(error=answer_error(frame))
    for group, name in ((EXACT, "Exact"), (APPROXIMATE, "Tailored")):
        means = pick(frame, group).groupby(["device", "family", "n"])["error"].mean()
        for (device, family, n), value in means.items():
            key = f"{device}{family.capitalize()}{NUMBER_WORDS[n]}"
            out[f"{key}Error{name}"] = f"{value:.1f}"
    chosen = pick(frame[frame["family"] == "ising"], EXACT + APPROXIMATE)
    out["energyRank"] = f"{chosen['error'].corr(1 - chosen['f_noisy'], method='spearman'):.2f}"
    best = frame.loc[frame.groupby(CASE)["error"].idxmin()].sort_values(CASE)
    chosen = pick(frame, EXACT + APPROXIMATE)
    for family in ("ising", "smooth"):
        ours, ideal = (f[f["family"] == family]["error"].mean() for f in (chosen, best))
        out[f"{family}PickError"], out[f"{family}LeastError"] = f"{ours:.2f}", f"{ideal:.2f}"
    return out


def _measurement_numbers(results: Path) -> dict[str, str]:
    """How well the fidelity estimated from measurements agrees with the exact one."""
    out: dict[str, str] = {}
    frame = pd.read_csv(results / "measurement.csv")
    frame["error"] = frame["f_measured"] - frame["f_noisy"]
    for readout, part in frame.groupby("readout"):
        out[f"{readout}Bias"] = f"{-part['error'].mean():.3f}"
        out[f"{readout}Spread"] = f"{part['error'].std():.3f}"
        inside = (part["error"].abs() < 2 * part["standard_error"]).mean()
        out[f"{readout}Coverage"] = f"{100 * inside:.0f}"
    out["measuredCases"] = f"{(frame['readout'] == 'corrected').sum()}"
    out["measuredPaulis"] = f"{frame['paulis'].iloc[0]}"
    out["measuredShots"] = f"{frame['shots'].iloc[0]:,}"
    largest = frame[frame["n"] == frame["n"].max()].groupby("family")["circuits"].mean()
    out["circuitsHaar"], out["circuitsIsing"] = f"{largest['haar']:.0f}", f"{largest['ising']:.0f}"
    return out


def _numbers(results: Path) -> dict[str, str]:
    """Values quoted in the text, keyed by LaTeX macro name."""
    parts = (
        _correction_numbers,
        _benchmark_numbers,
        _gate_numbers,
        _sweep_numbers,
        _training_numbers,
        _answer_numbers,
        _measurement_numbers,
    )
    return {name: value for part in parts for name, value in part(results).items()}


def _device_table() -> str:
    """Mean calibration values over the longest chain simulated on each device."""
    lines = []
    for name, n in (("manila", 5), ("sherbrooke", 10), ("marrakesh", 10)):
        device = get_device(name, n)
        gates = list(device.target[device.two_qubit_gate].values())
        qubits = device.target.qubit_properties
        cells = (
            name.capitalize(),
            str(n),
            device.two_qubit_gate.upper(),
            f"{np.mean([g.error for g in gates]):.4f}",
            f"{1e9 * np.mean([g.duration for g in gates]):.0f}",
            f"{1e6 * np.mean([q.t1 for q in qubits]):.0f}",
            f"{1e6 * np.mean([q.t2 for q in qubits]):.0f}",
        )
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def _benchmark_table(results: Path) -> str:
    """Fidelity of the best exact and best approximate method, by family and size."""
    frame = all_sizes(results)
    lines = []
    for device in ("sherbrooke", "marrakesh"):
        lines.append(rf"\multicolumn{{10}}{{l}}{{\textit{{{device.capitalize()}}}}} \\")
        for family, name in FAMILY_NAMES.items():
            part = frame[(frame["device"] == device) & (frame["family"] == family)]
            for methods, label in ((EXACT, "exact"), (APPROXIMATE, "approx.")):
                stats = summarize(pick(part, methods), ["n"]).set_index("n")["mean"]
                cells = " & ".join(f"{stats.get(n, np.nan):.2f}" for n in range(3, 11))
                lines.append(rf"{name if label == 'exact' else ''} & {label} & {cells} \\")
        if device == "sherbrooke":
            lines.append(r"\midrule")
    return "\n".join(lines) + "\n"


def _choice_table(results: Path) -> str:
    """How often the calibration-based rule picks each method, in percent."""
    best = pick(pd.read_csv(results / "benchmark.csv"), EXACT + APPROXIMATE)
    best["group"] = best["method"].where(~best["method"].isin(EXACT), "exact")
    lines = []
    for family, name in FAMILY_NAMES.items():
        for label, sizes in (("3 to 4", (3, 4)), ("5 to 8", (5, 6, 7, 8))):
            group = best[(best["family"] == family) & best["n"].isin(sizes)]["group"]
            shares = [
                100 * np.mean(group == m) if len(group) else 0 for m in ("exact", *APPROXIMATE)
            ]
            cells = " & ".join(f"{share:.0f}" for share in shares)
            lines.append(rf"{name if sizes[0] == 3 else ''} & {label} & {cells} \\")
    return "\n".join(lines) + "\n"


def readme_table(results: Path) -> str:
    """Markdown table for the README: best exact against best approximate method."""
    gain = paired_gain(all_sizes(results))
    means = gain.groupby(["device", "family", "n"])[["f_noisy_exact", "f_noisy_approx"]].mean()
    lines = [
        "| Device | State | 4 qubits | 6 qubits | 8 qubits | 10 qubits |",
        "|---|---|---|---|---|---|",
    ]
    for device in ("sherbrooke", "marrakesh"):
        for family, name in FAMILY_NAMES.items():
            cells = [
                "{:.2f} / **{:.2f}**".format(*means.loc[(device, family, n)]) for n in (4, 6, 8, 10)
            ]
            lines.append(f"| {device.capitalize()} | {name} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def _encoding_table(results: Path) -> str:
    frame = pd.read_csv(results / "encodings.csv")
    lines = []
    for encoder in ("basis", "angle", "entangled angle", "iqp", "amplitude"):
        cells = []
        for n in (4, 6, 8):
            part = frame[(frame["encoder"] == encoder) & (frame["n"] == n)]
            cells += [f"{part['two_qubit_gates'].mean():.0f}", f"{part['f_noisy'].mean():.2f}"]
        name = "IQP" if encoder == "iqp" else encoder.capitalize()
        lines.append(rf"{name} & {' & '.join(cells)} \\")
    return "\n".join(lines) + "\n"


def write_tables(results: Path, folder: Path) -> list[Path]:
    """Write ``numbers.tex`` and the table bodies."""
    folder.mkdir(parents=True, exist_ok=True)
    numbers = "".join(
        f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in _numbers(results).items()
    )
    files = {
        "numbers.tex": numbers,
        "table_benchmark.tex": _benchmark_table(results),
        "table_choice.tex": _choice_table(results),
        "table_encodings.tex": _encoding_table(results),
        "table_devices.tex": _device_table(),
    }
    paths = []
    for name, text in files.items():
        path = folder / name
        path.write_text(text, encoding="utf-8", newline="\n")
        paths.append(path)
    return paths
