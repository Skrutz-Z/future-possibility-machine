"""Load user files and turn them into evidence and time series.

Supported: CSV, TSV, Excel (.xlsx), JSON (list of records or dict of columns),
and plain text or Markdown. Tables are profiled into short factual statements:
latest values, growth, volatility, seasonality and correlations. Every statement
spells out its numbers, so agents can quote them and the grounding check can
verify them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .models import Evidence, Series
from .topics import tag_text

_DATE_NAME = re.compile(r"date|month|period|time|year|week|day|quarter", re.I)
_PERIOD = {
    "daily": "day",
    "weekly": "week",
    "monthly": "month",
    "quarterly": "quarter",
    "yearly": "year",
}
_ID_NAME = re.compile(r"(^id$|_id$|^index$|zip|phone)", re.I)


@dataclass
class LoadedData:
    name: str
    frame: pd.DataFrame | None = None
    text: str | None = None


def load_file(path: str | Path, name: str | None = None) -> LoadedData:
    path = Path(path)
    name = name or path.name
    ext = path.suffix.lower()
    if ext in (".csv", ".tsv"):
        return LoadedData(name, frame=pd.read_csv(path, sep="\t" if ext == ".tsv" else ","))
    if ext in (".xlsx", ".xls"):
        return LoadedData(name, frame=pd.read_excel(path))
    if ext == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and all(isinstance(v, list) for v in raw.values()):
            return LoadedData(name, frame=pd.DataFrame(raw))
        if isinstance(raw, list) and raw and isinstance(raw[0], dict):
            return LoadedData(name, frame=pd.DataFrame(raw))
        return LoadedData(name, text=json.dumps(raw, indent=1))
    if ext in (".txt", ".md", ".markdown", ".text"):
        return LoadedData(name, text=path.read_text(encoding="utf-8", errors="replace"))
    raise ValueError(f"unsupported file type: {ext} (use csv, tsv, xlsx, json, txt or md)")


def fmt(x: float) -> str:
    """Format a number the same way everywhere so evidence and claims match."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    ax = abs(x)
    if ax >= 100:
        return f"{x:,.0f}"
    if ax >= 1:
        return f"{x:,.2f}".rstrip("0").rstrip(".")
    return f"{x:.3f}".rstrip("0").rstrip(".") or "0"


def pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def _date_column(df: pd.DataFrame) -> str | None:
    candidates = [c for c in df.columns if _DATE_NAME.search(str(c))] + list(df.columns)
    for c in dict.fromkeys(candidates):
        col = df[c]
        if pd.api.types.is_numeric_dtype(col) and not _DATE_NAME.search(str(c)):
            continue
        parsed = pd.to_datetime(col.astype(str), errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.8:
            return c
    return None


def _frequency(dates: pd.Series) -> tuple[str, int]:
    """Name of the sampling frequency and the number of periods in a year."""
    d = dates.sort_values().diff().dt.days.dropna()
    if d.empty:
        return "unknown", 1
    med = float(d.median())
    for name, days, per_year in (
        ("daily", 1, 365),
        ("weekly", 7, 52),
        ("monthly", 30, 12),
        ("quarterly", 91, 4),
        ("yearly", 365, 1),
    ):
        if abs(med - days) <= days * 0.25 + 1:
            return name, per_year
    return "unknown", 1


def profile_frame(
    df: pd.DataFrame, source: str, prefix: str
) -> tuple[list[Evidence], list[Series]]:
    df = df.copy()
    evidence: list[Evidence] = []
    series: list[Series] = []
    date_col = _date_column(df)
    numeric = [
        c
        for c in df.columns
        if c != date_col
        and pd.api.types.is_numeric_dtype(df[c])
        and not _ID_NAME.search(str(c))
        and df[c].notna().sum() >= 2
    ]
    freq, per_year = "unknown", 1
    if date_col is not None:
        df["_date"] = pd.to_datetime(df[date_col].astype(str), errors="coerce", format="mixed")
        df = df.dropna(subset=["_date"]).sort_values("_date")
        freq, per_year = _frequency(df["_date"])
        span = f"{df['_date'].iloc[0].date()} to {df['_date'].iloc[-1].date()}"
        evidence.append(
            Evidence(
                f"{prefix}.overview",
                source,
                "metric",
                f"{source} has {len(df)} {freq} rows from {span} with columns "
                f"{', '.join(map(str, numeric))}.",
                tag_text(" ".join(map(str, numeric))),
            )
        )
    else:
        evidence.append(
            Evidence(
                f"{prefix}.overview",
                source,
                "metric",
                f"{source} has {len(df)} rows with numeric columns {', '.join(map(str, numeric))}.",
                tag_text(" ".join(map(str, numeric))),
            )
        )

    for c in numeric:
        col = df[c].astype(float)
        vals = col.dropna()
        tags = tag_text(str(c))
        cid = f"{prefix}.{re.sub(r'[^a-z0-9]+', '_', str(c).lower()).strip('_')}"
        stats = (
            f"{c}: latest {fmt(vals.iloc[-1])}, mean {fmt(vals.mean())}, "
            f"min {fmt(vals.min())}, max {fmt(vals.max())} over {len(vals)} rows."
        )
        evidence.append(Evidence(f"{cid}.stats", source, "metric", stats, tags))
        if date_col is None:
            continue
        dates = df.loc[vals.index, "_date"]
        series.append(
            Series(str(c), source, [d.date().isoformat() for d in dates], vals.tolist(), freq)
        )
        changes = vals.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        if len(vals) > per_year and vals.iloc[-1 - per_year] != 0:
            yoy = vals.iloc[-1] / vals.iloc[-1 - per_year] - 1
            evidence.append(
                Evidence(
                    f"{cid}.yoy",
                    source,
                    "trend",
                    f"{c} changed {pct(yoy)} year over year "
                    f"({fmt(vals.iloc[-1 - per_year])} to {fmt(vals.iloc[-1])}).",
                    tags,
                )
            )
        if len(changes) >= 3:
            vol = float(changes.std())
            worst = float(changes.min())
            evidence.append(
                Evidence(
                    f"{cid}.volatility",
                    source,
                    "trend",
                    f"{c} moves {fmt(vol * 100)}% per {_PERIOD.get(freq, 'period')} on average "
                    f"(standard deviation); the worst single-period drop was {pct(worst)}.",
                    tags,
                )
            )
        if freq == "monthly" and len(vals) >= 24:
            by_month = vals.groupby(dates.dt.month).mean()
            names = {m: pd.Timestamp(2000, m, 1).strftime("%B") for m in range(1, 13)}
            hi, lo = int(by_month.idxmax()), int(by_month.idxmin())
            evidence.append(
                Evidence(
                    f"{cid}.seasonality",
                    source,
                    "trend",
                    f"{c} is seasonal: highest in {names[hi]} (average {fmt(by_month[hi])}) "
                    f"and lowest in {names[lo]} (average {fmt(by_month[lo])}).",
                    tuple(set(tags) | {"market"}),
                )
            )

    if len(numeric) >= 2:
        corr = df[numeric].astype(float).corr()
        seen = set()
        for a in numeric:
            for b in numeric:
                if a == b or (b, a) in seen:
                    continue
                seen.add((a, b))
                r = corr.loc[a, b]
                if np.isfinite(r) and abs(r) >= 0.5:
                    direction = "rise and fall together" if r > 0 else "move in opposite directions"
                    evidence.append(
                        Evidence(
                            f"{prefix}.corr.{_slug(a)}.{_slug(b)}",
                            source,
                            "trend",
                            f"{a} and {b} {direction} (correlation r = {r:.2f}).",
                            tuple(set(tag_text(str(a))) | set(tag_text(str(b)))),
                        )
                    )
    return evidence, series


def profile_text(text: str, source: str, prefix: str, max_chars: int = 600) -> list[Evidence]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > max_chars:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n{p}".strip()
    if cur:
        chunks.append(cur)
    return [
        Evidence(f"{prefix}.p{i + 1}", source, "text", c, tag_text(c)) for i, c in enumerate(chunks)
    ]


def _slug(s) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def ingest(items: list[LoadedData], prefix: str = "D") -> tuple[list[Evidence], list[Series]]:
    evidence, series = [], []
    for i, item in enumerate(items, start=1):
        p = f"{prefix}{i}"
        if item.frame is not None:
            ev, se = profile_frame(item.frame, item.name, p)
            evidence += ev
            series += se
        if item.text:
            evidence += profile_text(item.text, item.name, p)
    return evidence, series
