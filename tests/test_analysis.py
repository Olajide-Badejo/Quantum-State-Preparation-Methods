import pandas as pd
import pytest

from qstateprep.analysis import (
    APPROXIMATE,
    EXACT,
    all_sizes,
    answer_error,
    paired_gain,
    per_method,
    pick,
    selection_quality,
    summarize,
)
from qstateprep.methods import METHODS


def row(seed, method, level, estimated, noisy):
    return dict(
        device="manila",
        noise_scale=1.0,
        family="haar",
        n=3,
        seed=seed,
        method=method,
        level=level,
        f_estimated=estimated,
        f_noisy=noisy,
    )


@pytest.fixture
def frame():
    """Two targets. On seed 1 the estimate ranks the two variational depths the wrong way."""
    return pd.DataFrame(
        [
            row(0, "isometry", None, 0.50, 0.55),
            row(0, "schmidt", None, 0.60, 0.65),
            row(0, "variational", 1, 0.70, 0.75),
            row(0, "variational", 2, 0.80, 0.85),
            row(1, "isometry", None, 0.40, 0.45),
            row(1, "schmidt", None, 0.30, 0.35),
            row(1, "variational", 1, 0.62, 0.61),
            row(1, "variational", 2, 0.61, 0.64),
        ]
    )


def test_every_method_is_in_exactly_one_group():
    assert sorted(EXACT + APPROXIMATE) == sorted(METHODS)
    assert EXACT == ("isometry", "multiplexed", "schmidt")


def test_pick_uses_the_estimate_and_not_the_result(frame):
    chosen = pick(frame, APPROXIMATE)
    assert list(chosen["level"]) == [2, 1]
    assert list(pick(frame, APPROXIMATE, by="f_noisy")["level"]) == [2, 2]
    assert list(pick(frame, EXACT)["method"]) == ["schmidt", "isometry"]


def test_per_method_keeps_one_row_per_target_and_method(frame):
    rows = per_method(frame)
    assert len(rows) == 6
    assert not rows.duplicated(["seed", "method"]).any()


def test_paired_gain_compares_the_same_target(frame):
    gain = paired_gain(frame).set_index("seed")["gain"]
    assert gain[0] == pytest.approx(0.85 - 0.65)
    assert gain[1] == pytest.approx(0.61 - 0.45)


def test_selection_quality_measures_what_the_rule_gives_up(frame):
    quality = selection_quality(frame)
    assert quality["mean_loss"] == pytest.approx(0.015)
    assert quality["max_loss"] == pytest.approx(0.03)
    assert quality["share_within_0.01"] == pytest.approx(0.5)


def test_summarize_brackets_the_mean(frame):
    stats = summarize(frame, ["method"]).set_index("method")
    assert stats.loc["isometry", "mean"] == pytest.approx(0.5)
    assert stats.loc["isometry", "count"] == 2
    assert (stats["low"] <= stats["mean"]).all() and (stats["mean"] <= stats["high"]).all()


def test_larger_sizes_are_added_once(tmp_path):
    small, large = row(0, "schmidt", None, 0.5, 0.5), row(0, "schmidt", None, 0.4, 0.4)
    pd.DataFrame([small]).to_csv(tmp_path / "benchmark.csv", index=False)
    del large["noise_scale"]
    pd.DataFrame([large, large | {"n": 9}]).to_csv(tmp_path / "scaling.csv", index=False)
    frame = all_sizes(tmp_path)
    assert list(frame["n"]) == [3, 9]
    assert (frame["noise_scale"] == 1).all()


def test_answer_errors_are_percentages():
    frame = pd.DataFrame(
        {"family": ["ising", "smooth"], "answer": [-9.0, 0.52], "answer_exact": [-10.0, 0.5]}
    )
    assert list(answer_error(frame)) == pytest.approx([10, 2])
