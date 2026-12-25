import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris

from cads import cars, common, iris, sales, unemployment


@pytest.fixture(autouse=True)
def results_folder(tmp_path, monkeypatch):
    """Keeps test runs from overwriting the committed results."""
    monkeypatch.setattr(common, "RESULTS", tmp_path)
    return tmp_path


def committed(study):
    return json.loads((common.ROOT / "results" / study / "metrics.json").read_text(encoding="utf-8"))


def test_iris_data_is_the_original():
    X, y = iris.load()
    reference = load_iris()
    assert np.allclose(X, reference.data)
    assert (y == reference.target_names[reference.target]).all()


def test_advertising_data_is_the_original():
    X, y = sales.load()
    assert X.shape == (200, 3)
    # These two values were wrong in an earlier copy of the file.
    assert y[97] == 15.5
    assert X.loc[104, "Radio"] == 34.3


def test_car_data_matches_the_kaggle_file():
    raw = (common.DATA / "cars.csv").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == CARS_SHA256
    X, y, names = cars.load()
    assert len(X) == len(y) == len(names) == 299  # two exact duplicates removed
    assert X["Age"].min() == 0 and (y > 0).all()


CARS_SHA256 = "7f4f8dd90147fd735e4e5a02d174995b7d2d404837b6f11769f364b7c5f48024"


@pytest.mark.parametrize("study, module", [("iris", iris), ("sales", sales), ("cars", cars)])
def test_study_reproduces_the_committed_results(study, module, results_folder):
    module.run()
    new = pd.json_normalize(json.loads((results_folder / study / "metrics.json").read_text(encoding="utf-8")))
    old = pd.json_normalize(committed(study))
    assert list(new.columns) == list(old.columns)
    for column in new:
        a, b = new[column][0], old[column][0]
        # Tree models differ slightly between scikit-learn versions and platforms.
        assert a == pytest.approx(b, abs=0.1) if isinstance(a, (int, float)) else np.shape(a) == np.shape(b), column
    assert new["chosen"][0] == old["chosen"][0]
    assert (results_folder / study / f"{study}.png").stat().st_size > 10_000


def test_no_vehicle_model_is_in_both_parts(monkeypatch):
    seen = {}

    def spy(models, X, y, cv, scoring, groups=None):
        if groups is not None:
            seen["train"] = set(groups)
            for fit, check in cv.split(X, y, groups):
                assert not set(groups.iloc[fit]) & set(groups.iloc[check])
        return common.compare_models(models, X, y, cv, scoring, groups)

    monkeypatch.setattr(cars, "compare_models", spy)
    result = cars.run()
    _, _, names = cars.load()
    assert (~names.isin(seen["train"])).sum() == result["test"]


def test_slopes_recover_a_known_relation():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 100, (300, 3)), columns=sales.CHANNELS)
    y = 5 + 0.3 * X["TV"] - 0.1 * X["Radio"] + rng.normal(0, 1, 300)
    effect = sales.slopes(X, y, repeats=300)
    assert effect["slope"].to_numpy() == pytest.approx([0.3, -0.1, 0], abs=0.02)
    assert effect.loc["Newspaper", "low"] < 0 < effect.loc["Newspaper", "high"]


def survey(tmp_path):
    path = tmp_path / "survey.csv"
    path.write_text(
        "Region, Date, Frequency, Rate, Employed, Participation,Area\n"
        "Big, 29-02-2020, Monthly,10,900,40,Rural\n"
        "Small, 29-02-2020, Monthly,50,50,40,Rural\n"
        ",,,,,,\n"
        "Big, 30-04-2020, Monthly,20,800,40,Rural\n"
        "Gone, 30-04-2020, Monthly,20,800,40,Rural\n"
    )
    return unemployment.load(path)


def test_pooled_rate_weights_states_by_size(tmp_path):
    data = survey(tmp_path)
    assert len(data) == 4
    # 100 + 50 unemployed among 1,100 people, not the average of 10% and 50%.
    assert unemployment.pooled_rate(data, "month").iloc[0] == pytest.approx(100 * 150 / 1100)


def test_period_comparison_needs_both_periods(tmp_path):
    table = unemployment.compare_periods(survey(tmp_path))
    assert list(table.index) == ["Big"]
    assert table.loc["Big", "change"] == pytest.approx(10)


def test_changed_download_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(unemployment, "DATA", tmp_path)
    (tmp_path / "downloads").mkdir()
    (tmp_path / "downloads" / "unemployment.csv").write_text("something else")
    with pytest.raises(SystemExit, match="not the version"):
        unemployment.fetch()


def test_failed_download_explains_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setattr(unemployment, "DATA", tmp_path)
    monkeypatch.setattr(unemployment, "SOURCE", "http://127.0.0.1:9/none")
    with pytest.raises(SystemExit, match="Could not download"):
        unemployment.fetch()


def test_committed_unemployment_results_are_consistent():
    results = committed("unemployment")
    assert (results["first_month"], results["last_month"]) == ("2019-05", "2020-06")
    changes = [state["change"] for state in results["states"].values()]
    assert len(changes) == results["states_compared"]
    assert sum(change > 0 for change in changes) == results["states_with_increase"]
    assert np.median(changes) == pytest.approx(results["median_change_points"], abs=0.001)
