"""Write the results as one interactive HTML page that needs no network."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import pandas as pd

from .analysis import all_sizes, per_method
from .methods import METHODS

DEVICES = {"sherbrooke": "Sherbrooke", "marrakesh": "Marrakesh", "manila": "Manila"}
FAMILIES = {"haar": "Random", "sparse": "Sparse", "ising": "Ising", "smooth": "Smooth"}
KEYS = ["device", "family", "n", "method"]
VALUES = ["f_noisy", "two_qubit_gates", "f_ideal"]


def _numbers(row) -> list[float]:
    values = (row.f_noisy, 4), (row.two_qubit_gates, 2), (row.f_ideal, 4)
    return [round(float(value), digits) for value, digits in values]


def _nest(tree: dict, row) -> dict:
    """The dictionary for the device, family and size of ``row``."""
    return tree.setdefault(row.device, {}).setdefault(row.family, {}).setdefault(str(row.n), {})


def _picked(results: Path) -> dict:
    """Mean over targets of the level each method would choose, at every size."""
    frame = all_sizes(results)
    groups = per_method(frame[frame["noise_scale"] == 1]).groupby(KEYS)
    table = groups[VALUES].mean().assign(targets=groups.size()).reset_index()
    tree: dict = {}
    for row in table.itertuples():
        _nest(tree, row)[row.method] = [*_numbers(row), int(row.targets)]
    return tree


def _levels(results: Path) -> dict:
    """Mean over targets of every level. Only the benchmark sizes have all of them."""
    frame = pd.read_csv(results / "benchmark.csv")
    frame = frame[frame["noise_scale"] == 1]
    table = frame.groupby([*KEYS, "level"], dropna=False)[VALUES].mean().reset_index()
    tree: dict = {}
    for row in table.itertuples():
        level = None if pd.isna(row.level) else int(row.level)
        _nest(tree, row).setdefault(row.method, []).append([level, *_numbers(row)])
    return tree


def build_page(results: Path, path: Path) -> Path:
    """Fill the template with the tables from ``results`` and write it to ``path``."""
    data = {
        "methods": [
            {"name": m.name, "label": m.label, "knob": m.knob, "exact": m.exact}
            for m in METHODS.values()
        ],
        "devices": DEVICES,
        "families": FAMILIES,
        "picked": _picked(results),
        "levels": _levels(results),
    }
    template = resources.files(__package__).joinpath("page.html").read_text(encoding="utf-8")
    # "<" is escaped so that no label can close the script element early.
    text = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("__DATA__", text), encoding="utf-8", newline="\n")
    return path
