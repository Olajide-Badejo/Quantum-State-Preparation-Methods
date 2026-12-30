import json
import re

import pandas as pd
import pytest

from qstateprep.analysis import per_method
from qstateprep.page import build_page

REPO = "https://github.com/Olajide-Badejo/Quantum-State-Preparation-Methods"


def _row(method, level, n, seed, gates, f_noisy, f_estimated):
    return dict(
        device="manila",
        family="haar",
        n=n,
        seed=seed,
        method=method,
        level=level,
        two_qubit_gates=gates,
        f_ideal=1.0 if level is None else 0.9,
        f_noisy=f_noisy,
        f_estimated=f_estimated,
    )


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    folder = tmp_path_factory.mktemp("results")
    small = [
        _row("schmidt", None, 3, 0, 3, 0.91, 0.90),
        _row("schmidt", None, 3, 1, 4, 0.87, 0.88),
        # The estimate prefers bond 1 for the first target and bond 2 for the second.
        _row("mps", 1, 3, 0, 0, 0.80, 0.85),
        _row("mps", 2, 3, 0, 6, 0.95, 0.70),
        _row("mps", 1, 3, 1, 0, 0.60, 0.65),
        _row("mps", 2, 3, 1, 6, 0.70, 0.75),
    ]
    pd.DataFrame(small).assign(noise_scale=1.0).to_csv(folder / "benchmark.csv", index=False)
    large = [_row("schmidt", None, 4, 0, 11, 0.5, 0.5), _row("mps", 2, 4, 0, 9, 0.6, 0.6)]
    pd.DataFrame(large).to_csv(folder / "scaling.csv", index=False)
    return folder


def _data(page):
    text = page.read_text(encoding="utf-8")
    return json.loads(re.search(r'id="data">(.*?)</script>', text, re.S).group(1))


def test_numbers_match_the_csv_files(results, tmp_path):
    data = _data(build_page(results, tmp_path / "page.html"))
    frame = pd.read_csv(results / "benchmark.csv")

    chosen = per_method(frame)
    mps = chosen[chosen["method"] == "mps"]
    assert data["picked"]["manila"]["haar"]["3"]["mps"] == pytest.approx(
        [mps["f_noisy"].mean(), mps["two_qubit_gates"].mean(), mps["f_ideal"].mean(), 2]
    )
    assert mps["f_noisy"].mean() == pytest.approx(0.75)

    level = frame[(frame["method"] == "mps") & (frame["level"] == 2)]
    assert data["levels"]["manila"]["haar"]["3"]["mps"][1] == pytest.approx(
        [2, level["f_noisy"].mean(), level["two_qubit_gates"].mean(), level["f_ideal"].mean()]
    )
    assert data["levels"]["manila"]["haar"]["3"]["schmidt"][0][0] is None

    # The larger size has picks but no levels.
    assert data["picked"]["manila"]["haar"]["4"]["schmidt"] == [0.5, 11.0, 1.0, 1]
    assert "4" not in data["levels"]["manila"]["haar"]


def test_page_stands_alone_and_is_reproducible(results, tmp_path):
    first = build_page(results, tmp_path / "a.html").read_bytes()
    assert build_page(results, tmp_path / "b" / "c.html").read_bytes() == first
    assert b"\r" not in first and len(first) < 300_000
    text = first.decode("utf-8")
    assert "__DATA__" not in text and REPO in text
    links = set(re.findall(r"https?://[^\s\"'<>)]+", text))
    assert links == {REPO, "http://www.w3.org/2000/svg"}
    assert not re.search("[\u2013\u2014]|&[mn]dash;", text)
