"""Driver model: how much do outside factors (rain, rates, prices...) move the outcome?

For monthly data we fit, over every historical window of H months:

    G = a + b . X + e

G  change of the outcome's H-month total versus the same months a year earlier
X  average deviation of each driver over the window: for weather-type drivers the
   deviation from that calendar month's normal (e.g. rainy days above the usual for
   June), for economic drivers the change versus a year earlier (e.g. +1.5 rate points)
e  everything else (residual luck)

Simulating X (resampled jointly, so drivers keep their real co-movement) and e
gives thousands of futures. A scenario is a region of that space, e.g.
"drivers in their worst 20% and luck in its worst third", so its probability is
simply the share of futures that land there, and its impact is their median.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import Series
from .topics import tag_text

_ECON = re.compile(r"rate|price|index|inflation|cpi|fx|fedfunds|unemploy|yield|oil|fuel", re.I)
_OUTCOME = re.compile(r"revenue|sales|cost|expense|profit|cash|booking|order|margin|income", re.I)


@dataclass
class DriverModel:
    metric: str
    drivers: list[str]
    kinds: list[str]  # "climate" (deviation from monthly normal) or "yoy" (change vs year ago)
    intercept: float
    coef: np.ndarray
    tstats: np.ndarray
    r2: float
    X: np.ndarray  # windows x drivers
    resid: np.ndarray
    horizon: int

    @property
    def windows(self) -> int:
        return len(self.resid)

    def simulate(self, n: int = 10_000, seed: int = 0):
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(self.X), size=n)
        sd = float(np.std(self.resid, ddof=1)) if len(self.resid) > 1 else 0.05
        bw = 1.06 * max(sd, 1e-3) * len(self.resid) ** (-1 / 5)
        e = rng.choice(self.resid, size=n) + rng.normal(0, bw, size=n)
        X = self.X[idx] + rng.normal(0, 1e-6, size=(n, self.X.shape[1]))
        impact = X @ self.coef
        G = np.clip(self.intercept + impact + e, -0.99, None)
        return G, impact, e, X

    def describe_driver(self, i: int) -> str:
        unit = (
            "above its normal for the month"
            if self.kinds[i] == "climate"
            else "higher than a year earlier"
        )
        return (
            f"Each +1 in average {self.drivers[i]} ({unit}) over the horizon changes "
            f"{self.metric} by {self.coef[i] * 100:+.1f} percentage points versus the "
            f"comparable period (t = {self.tstats[i]:.1f}, fitted on {self.windows} windows, "
            f"R squared = {self.r2:.2f})."
        )


def _monthly(s: Series) -> pd.Series | None:
    if s.frequency != "monthly":
        return None
    idx = pd.PeriodIndex(pd.to_datetime(s.dates), freq="M")
    out = pd.Series(s.values, index=idx, dtype=float)
    return out[~out.index.duplicated()].sort_index()


def candidate_drivers(primary: Series, series: list[Series]) -> list[Series]:
    out = []
    for s in series:
        if s is primary or s.frequency != "monthly":
            continue
        env = "environment" in tag_text(s.name)
        if env or (_ECON.search(s.name) and not _OUTCOME.search(s.name)):
            out.append(s)
    return out


def mentioned(prompt: str, s: Series) -> bool:
    words = set(re.findall(r"[a-z]+", prompt.lower()))
    tokens = set(re.findall(r"[a-z]+", s.name.lower())) - {"days", "day", "c", "mm", "max", "min"}
    return bool(tokens & words) or bool(set(tag_text(prompt)) & set(tag_text(s.name)))


def fit_driver_model(
    prompt: str, primary: Series, series: list[Series], horizon: int, min_windows: int = 12
) -> DriverModel | None:
    y = _monthly(primary)
    if y is None or horizon > 12:
        return None
    cands = candidate_drivers(primary, series)
    if not cands:
        return None
    sums = y.rolling(horizon).sum()
    G = (sums / sums.shift(12) - 1).rename("G")
    cols, kinds, names = {}, [], []
    for s in cands:
        d = _monthly(s)
        if d is None:
            continue
        if "environment" in tag_text(s.name):
            dev = d - d.groupby(d.index.month).transform("mean")
            kind = "climate"
        else:
            dev = d - d.shift(12)
            kind = "yoy"
        cols[s.name] = dev.rolling(horizon).mean()
        kinds.append(kind)
        names.append(s.name)
    if not cols:
        return None
    frame = pd.concat([G, pd.DataFrame(cols)], axis=1, join="inner").dropna()
    if len(frame) < min_windows:
        return None

    def ols(use: list[str]):
        Xm = frame[use].to_numpy()
        A = np.column_stack([np.ones(len(Xm)), Xm])
        beta, *_ = np.linalg.lstsq(A, frame["G"].to_numpy(), rcond=None)
        resid = frame["G"].to_numpy() - A @ beta
        dof = max(len(Xm) - A.shape[1], 1)
        sigma2 = resid @ resid / dof
        cov = sigma2 * np.linalg.pinv(A.T @ A)
        t = beta / np.sqrt(np.maximum(np.diag(cov), 1e-18))
        ss_tot = ((frame["G"] - frame["G"].mean()) ** 2).sum()
        r2 = 1 - (resid @ resid) / ss_tot if ss_tot > 0 else 0.0
        return beta, t, resid, float(r2), Xm

    beta, t, _, _, _ = ols(names)
    # Keep drivers the user asked about, plus any with a clear effect (|t| >= 2).
    keep = [
        n
        for i, n in enumerate(names)
        if abs(t[i + 1]) >= 2 or mentioned(prompt, next(s for s in cands if s.name == n))
    ]
    if not keep:
        return None
    beta, t, resid, r2, Xm = ols(keep)
    return DriverModel(
        primary.name,
        keep,
        [kinds[names.index(n)] for n in keep],
        float(beta[0]),
        beta[1:],
        t[1:],
        r2,
        Xm,
        resid,
        horizon,
    )


# ---------------------------------------------------------------- scenario regions


def regions(k: int) -> list[dict]:
    """Scenario regions over (driver impact quantile, luck quantile). Mutually exclusive."""
    k = min(max(k, 2), 5)
    adverse, favourable = 0.2, 0.8
    if k == 2:
        return [{"key": "adverse", "impact": (0, 0.5)}, {"key": "favourable", "impact": (0.5, 1)}]
    if k == 3:
        return [
            {"key": "adverse", "impact": (0, adverse)},
            {"key": "base", "impact": (adverse, favourable)},
            {"key": "favourable", "impact": (favourable, 1)},
        ]
    out = [
        {"key": "severe", "impact": (0, adverse), "luck": (0, 1 / 3)},
        {"key": "adverse", "impact": (0, adverse), "luck": (1 / 3, 1)},
        {"key": "base", "impact": (adverse, favourable)},
    ]
    if k == 4:
        return out + [{"key": "favourable", "impact": (favourable, 1)}]
    return out + [
        {"key": "favourable", "impact": (favourable, 1), "luck": (0, 2 / 3)},
        {"key": "strong", "impact": (favourable, 1), "luck": (2 / 3, 1)},
    ]


def assign_regions(impact: np.ndarray, luck: np.ndarray, k: int) -> list[tuple[dict, np.ndarray]]:
    qi = np.argsort(np.argsort(impact)) / max(len(impact) - 1, 1)  # rank in [0, 1]
    out = []
    for r in regions(k):
        lo, hi = r["impact"]
        m = (qi >= lo) & ((qi < hi) if hi < 1 else (qi <= hi))
        if "luck" in r:
            sub = luck[m]
            ql = np.zeros_like(qi)
            ql[m] = np.argsort(np.argsort(sub)) / max(len(sub) - 1, 1)
            llo, lhi = r["luck"]
            m = m & (ql >= llo) & ((ql < lhi) if lhi < 1 else (ql <= lhi))
        out.append((r, m))
    return out
