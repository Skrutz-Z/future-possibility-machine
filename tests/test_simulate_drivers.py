import numpy as np
import pandas as pd
import pytest

from possibility_machine.data import ingest, load_file
from possibility_machine.drivers import assign_regions, fit_driver_model
from possibility_machine.models import Series
from possibility_machine.simulate import (
    distribution_for,
    historical_changes,
    parse_horizon,
)
from tests.conftest import CSV, PROMPT


@pytest.mark.parametrize(
    "text,months,season",
    [
        ("over the next 6 months", 6, None),
        ("in the next two years", 24, None),
        ("next quarter", 3, None),
        ("next summer", 3, [6, 7, 8]),
        ("this winter", 3, [12, 1, 2]),
        ("what if prices rise", 12, None),
    ],
)
def test_parse_horizon(text, months, season):
    h = parse_horizon(text)
    assert (h.months, h.season) == (months, season)


def test_historical_changes_yoy():
    s = Series(
        "x",
        "t",
        [f"2020-{m:02d}-01" for m in range(1, 13)] + [f"2021-{m:02d}-01" for m in range(1, 13)],
        [100.0] * 12 + [110.0] * 12,
        "monthly",
    )
    ch = historical_changes(s, 3)
    assert np.allclose(ch, 0.10)


def test_band_probabilities_sum_to_one_and_are_reproducible():
    s = Series(
        "x",
        "t",
        [str(d.date()) for d in pd.date_range("2018-01-01", periods=72, freq="MS")],
        list(100 + np.random.default_rng(1).normal(0, 10, 72)),
        "monthly",
    )
    a = distribution_for(s, 3, n=5000, seed=3).band_probabilities([-0.2, 0.0, 0.2])
    b = distribution_for(s, 3, n=5000, seed=3).band_probabilities([0.2, -0.2, 0.0])
    assert sum(a) == pytest.approx(1)
    assert a == [b[1], b[2], b[0]]  # order of scenarios does not matter


def test_driver_model_recovers_planted_rain_effect():
    _, series = ingest([load_file(CSV)])
    revenue = next(s for s in series if s.name == "revenue")
    model = fit_driver_model(PROMPT, revenue, series, horizon=3)
    assert model.drivers == ["rainy_days"]
    # The example data was generated with -2.2% revenue per extra rainy day.
    assert -0.035 < model.coef[0] < -0.012 and model.tstats[0] < -3


def test_regions_partition_every_simulated_future():
    rng = np.random.default_rng(0)
    impact, luck = rng.normal(size=5000), rng.normal(size=5000)
    for k in (2, 3, 4, 5):
        masks = [m for _, m in assign_regions(impact, luck, k)]
        total = np.sum(masks, axis=0)
        assert (total == 1).all()  # mutually exclusive and exhaustive
