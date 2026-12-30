"""The whole chain on a small scale: run every experiment, draw every figure, write every table."""

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from qstateprep import __version__
from qstateprep.analysis import all_sizes, paired_gain, selection_quality
from qstateprep.cli import main
from qstateprep.experiments import EXPERIMENTS, run_experiment
from qstateprep.figures import FIGURES
from qstateprep.page import build_page
from qstateprep.report import readme_table, write_tables


def test_full_benchmark_covers_what_the_report_claims():
    tasks = EXPERIMENTS["benchmark"].tasks(False)
    assert len(tasks) == len(set(tasks)) == 4 * 6 * 20
    assert {n for _, n, *_ in tasks} == set(range(3, 9))
    for _, n, _, devices, scales in tasks:
        assert ("manila" in devices) == (n <= 5)
        assert scales == (1.0,)


def test_quick_run_figures_and_tables(tmp_path):
    results, figures, tables = tmp_path / "results", tmp_path / "figures", tmp_path / "report"
    main(["run", "--quick", "--workers", "2", "--results", str(results)])
    for name in EXPERIMENTS:
        assert len(pd.read_csv(results / f"{name}.csv")) > 0
    assert json.loads((results / "versions.json").read_text())["qstateprep"] == __version__

    page = tmp_path / "docs" / "index.html"
    folders = ["--results", results, "--figures", figures, "--tables", tables, "--page", page]
    main(["figures", *map(str, folders)])
    for name in FIGURES:
        assert (figures / f"{name}.png").stat().st_size > 5000
        assert (figures / f"{name}.pdf").stat().st_size > 5000

    assert page.stat().st_size > 20_000

    numbers = (tables / "numbers.tex").read_text()
    names = re.findall(r"\\newcommand\{\\(\w+)\}", numbers)
    assert len(names) == len(set(names)) > 50
    assert all(name.isalpha() for name in names)  # digits are not allowed in LaTeX macro names
    assert "nan" not in numbers


def test_worker_count_does_not_change_the_result():
    one = run_experiment("gate_counts", quick=True, workers=1)
    two = run_experiment("gate_counts", quick=True, workers=2)
    pd.testing.assert_frame_equal(one, two)


def test_failures_name_the_task(monkeypatch):
    from qstateprep import experiments

    broken = experiments.Experiment(int, lambda quick: [("not", "a", "number")])
    monkeypatch.setitem(experiments.EXPERIMENTS, "broken", broken)
    with pytest.raises(RuntimeError, match="broken failed on"):
        run_experiment("broken", workers=2)


def test_compare_prints_a_ranking(capsys):
    main(["compare", "--family", "sparse", "--qubits", "3", "--device", "manila"])
    text = capsys.readouterr().out
    assert "Picked from calibration data alone" in text
    assert "Schmidt" in text


@pytest.mark.parametrize("family", ["haar", "sparse", "ising", "smooth"])
def test_compare_works_for_two_qubits(family, capsys):
    main(["compare", "--family", family, "--qubits", "2"])
    assert "Picked from calibration data alone" in capsys.readouterr().out


def test_quick_runs_never_touch_the_published_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["run", "trainability", "--quick", "--workers", "1"])
    assert (tmp_path / "results-quick" / "trainability.csv").exists()
    assert not (tmp_path / "results").exists()


BAD = [
    ["run", "nonsense"],
    ["compare", "--device", "mars"],
    ["compare", "--qubits", "1"],
    ["compare", "--qubits", "6", "--device", "manila"],
    [],
]


@pytest.mark.parametrize("arguments", BAD)
def test_bad_arguments_are_rejected(arguments, capsys):
    with pytest.raises(SystemExit):
        main(arguments)
    capsys.readouterr()


def test_readme_matches_the_saved_results():
    root = Path(__file__).parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert readme_table(root / "results") in readme
    frame = pd.read_csv(root / "results" / "benchmark.csv")
    large = paired_gain(frame[frame["n"] >= 5])["gain"]
    assert f"{(large > 0).sum()} out of {len(large)}" in readme
    larger = paired_gain(all_sizes(root / "results").query("n > 8"))["gain"]
    assert f"{(larger > 0).sum()} out\n  of {len(larger)} for 9 and 10" in readme
    numbers = (root / "report" / "numbers.tex").read_text(encoding="utf-8")
    quoted = dict(re.findall(r"newcommand\{\\(\w+)\}\{(.*)\}", numbers))
    assert f"{quoted['reachBlocksSix']} CNOTs are enough to be exact" in readme
    assert f"ends up with {quoted['exactHaarSixGates']}\n" in readme
    assert f"wrong by {float(quoted['sherbrookeIsingEightErrorExact']):.0f}%" in readme
    assert f"by {quoted['sherbrookeIsingEightErrorTailored']}% with the best approximate" in readme
    assert f"{selection_quality(frame)['mean_loss']:.3f} on average" in readme


def test_report_numbers_are_up_to_date(tmp_path):
    root = Path(__file__).parents[1]
    for path in write_tables(root / "results", tmp_path):
        assert path.read_text() == (root / "report" / path.name).read_text(), path.name


def test_results_page_is_up_to_date(tmp_path):
    root = Path(__file__).parents[1]
    page = build_page(root / "results", tmp_path / "index.html")
    assert page.read_bytes() == (root / "docs" / "index.html").read_bytes()
