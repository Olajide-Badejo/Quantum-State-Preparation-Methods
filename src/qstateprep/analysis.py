"""Turn raw benchmark rows into the comparisons shown in the report."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .methods import METHODS
from .metrics import bootstrap_mean

EXACT = tuple(m.name for m in METHODS.values() if m.exact)
APPROXIMATE = tuple(m.name for m in METHODS.values() if not m.exact)
CASE = ["device", "noise_scale", "family", "n", "seed"]


def all_sizes(results: Path) -> pd.DataFrame:
    """Benchmark rows together with those of the larger targets, all at normal noise."""
    larger = pd.read_csv(results / "scaling.csv").assign(noise_scale=1.0)
    frame = pd.read_csv(results / "benchmark.csv")
    return pd.concat([frame, larger[larger["n"] > frame["n"].max()]], ignore_index=True)


def answer_error(frame: pd.DataFrame) -> pd.Series:
    """Error of the answer: percent of the energy for Ising states, percent of the grid length
    for the mean of a distribution."""
    error = 100 * (frame["answer"] - frame["answer_exact"]).abs()
    return error.where(frame["family"] != "ising", error / frame["answer_exact"].abs())


def pick(frame: pd.DataFrame, methods: tuple[str, ...], by: str = "f_estimated") -> pd.DataFrame:
    """For every case choose the row with the highest ``by`` among ``methods``.

    The default uses calibration data only, so it is a choice one could make before running
    anything. ``by="f_noisy"`` is the best choice in hindsight.
    """
    rows = frame[frame["method"].isin(methods)]
    best = rows.groupby(CASE)[by].idxmax()
    return rows.loc[best].sort_values(CASE).reset_index(drop=True)


def per_method(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per case and method, with the level chosen by the estimate."""
    return pd.concat([pick(frame, (m,)) for m in frame["method"].unique()], ignore_index=True)


def summarize(frame: pd.DataFrame, by: list[str], value: str = "f_noisy") -> pd.DataFrame:
    """Mean with a 95% bootstrap interval for each group."""
    rows = []
    for key, group in frame.groupby(by, sort=True):
        mean, low, high = bootstrap_mean(group[value].to_numpy())
        rows.append((*(key if isinstance(key, tuple) else (key,)), mean, low, high, len(group)))
    return pd.DataFrame(rows, columns=[*by, "mean", "low", "high", "count"])


def paired_gain(frame: pd.DataFrame) -> pd.DataFrame:
    """Best approximate minus best exact fidelity, computed target by target."""
    exact, approx = pick(frame, EXACT), pick(frame, APPROXIMATE)
    merged = exact[[*CASE, "f_noisy"]].merge(
        approx[[*CASE, "f_noisy", "method", "level"]], on=CASE, suffixes=("_exact", "_approx")
    )
    merged["gain"] = merged["f_noisy_approx"] - merged["f_noisy_exact"]
    return merged


def selection_quality(frame: pd.DataFrame) -> dict[str, float]:
    """How close the calibration-based choice comes to the best choice in hindsight."""
    everything = tuple(METHODS)
    chosen = pick(frame, everything)["f_noisy"].to_numpy()
    oracle = pick(frame, everything, by="f_noisy")["f_noisy"].to_numpy()
    loss = oracle - chosen
    return {
        "mean_loss": float(loss.mean()),
        "max_loss": float(loss.max()),
        "share_within_0.01": float(np.mean(loss <= 0.01)),
    }
