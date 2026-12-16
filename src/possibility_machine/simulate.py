"""Turn history into probabilities.

The question is "how much will <metric> over the next H periods differ from the
same periods a year earlier?" Every historical window of length H gives one
observed answer. A smoothed bootstrap (resample the observed changes and add
Gaussian kernel noise) turns those answers into a full distribution, and each
scenario's probability is the share of simulated futures that fall in its band.

This is honest about what it knows: it repeats the variability the business has
actually seen. It does not invent new shocks, so the README treats tail
probabilities as lower bounds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .models import Series

PER_YEAR = {"daily": 365, "weekly": 52, "monthly": 12, "quarterly": 4, "yearly": 1}


SEASONS = {
    "summer": [6, 7, 8],
    "autumn": [9, 10, 11],
    "fall": [9, 10, 11],
    "winter": [12, 1, 2],
    "spring": [3, 4, 5],
}
_MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


@dataclass
class Horizon:
    months: int
    text: str
    season: list[int] | None = None  # calendar months, when the question names a season

    def periods(self, frequency: str) -> int:
        per_year = PER_YEAR.get(frequency, 12)
        return max(1, round(self.months * per_year / 12))


_WORDS = {
    "one": 1,
    "a": 1,
    "an": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "nine": 9,
    "twelve": 12,
    "eighteen": 18,
}


def parse_horizon(prompt: str, default_months: int = 12) -> Horizon:
    t = prompt.lower()
    num = r"(\d+|" + "|".join(_WORDS) + r")"
    if m := re.search(
        rf"\b(?:next|coming|over|in|within)\s+(?:the\s+)?(?:next\s+)?{num}\s+"
        r"(months?|quarters?|years?|weeks?)\b",
        t,
    ):
        n = int(m.group(1)) if m.group(1).isdigit() else _WORDS[m.group(1)]
        unit = m.group(2)
        months = n * (
            12
            if unit.startswith("year")
            else 3
            if unit.startswith("quarter")
            else 1
            if unit.startswith("month")
            else 0
        ) or max(1, round(n / 4.3))
        return Horizon(months, f"the next {n} {unit}")
    if re.search(r"\bnext (quarter)\b", t):
        return Horizon(3, "the next quarter")
    if m := re.search(r"\b(next|this|coming|upcoming) (summer|winter|spring|fall|autumn)\b", t):
        months = SEASONS[m.group(2)]
        span = f"{_MONTH_NAMES[months[0] - 1]} to {_MONTH_NAMES[months[-1] - 1]}"
        return Horizon(3, f"next {m.group(2)} ({span}, northern-hemisphere seasons)", months)
    if re.search(r"\b(next|this|coming|upcoming) season\b", t):
        return Horizon(3, "the coming 3-month season")
    if re.search(r"\bnext (year|12 months)\b", t):
        return Horizon(12, "the next 12 months")
    return Horizon(default_months, f"the next {default_months} months")


def historical_changes(series: Series, horizon_periods: int) -> np.ndarray:
    """Observed change of an H-period total versus the same H periods one year earlier
    (or versus the previous H periods when there is no yearly cycle to compare with)."""
    v = np.asarray(series.values, dtype=float)
    h = horizon_periods
    lag = PER_YEAR.get(series.frequency, 0)
    if lag <= 0 or len(v) < lag + h + 2:
        lag = h
    sums = np.convolve(v, np.ones(h), mode="valid")  # sums[i] = v[i:i+h].sum()
    prev, cur = sums[:-lag], sums[lag:]
    ok = np.abs(prev) > 1e-12
    return cur[ok] / prev[ok] - 1


def simulate_changes(changes: np.ndarray, n: int = 10_000, seed: int = 0) -> np.ndarray:
    """Smoothed bootstrap with Silverman's rule-of-thumb bandwidth."""
    if len(changes) == 0:
        raise ValueError("no historical windows to learn from")
    rng = np.random.default_rng(seed)
    sd = float(np.std(changes, ddof=1)) if len(changes) > 1 else 0.05
    bw = 1.06 * max(sd, 1e-3) * len(changes) ** (-1 / 5)
    draws = rng.choice(changes, size=n) + rng.normal(0, bw, size=n)
    return np.clip(draws, -0.99, None)


@dataclass
class Distribution:
    draws: np.ndarray
    windows: int
    lag_periods: int

    def quantile(self, q: float) -> float:
        return float(np.quantile(self.draws, q))

    def band_probabilities(self, shocks: list[float]) -> list[float]:
        """Probability for each scenario: bands split halfway between neighbouring shocks."""
        order = np.argsort(shocks)
        s = np.asarray(shocks, dtype=float)[order]
        edges = np.concatenate([[-np.inf], (s[:-1] + s[1:]) / 2, [np.inf]])
        probs_sorted = [
            float(np.mean((self.draws > lo) & (self.draws <= hi)))
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ]
        out = [0.0] * len(shocks)
        for rank, idx in enumerate(order):
            out[idx] = probs_sorted[rank]
        return out


def distribution_for(
    series: Series, horizon_periods: int, n: int = 10_000, seed: int = 0
) -> Distribution:
    changes = historical_changes(series, horizon_periods)
    lag = PER_YEAR.get(series.frequency, 0)
    if lag <= 0 or len(series.values) < lag + horizon_periods + 2:
        lag = horizon_periods
    return Distribution(simulate_changes(changes, n, seed), len(changes), lag)
