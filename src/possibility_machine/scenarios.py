"""Generate scenarios, give them probabilities, and compute their consequences.

Scenarios are generated once, centrally. The model (or the offline generator)
proposes the stories; the numbers come from the data:

1. Probability: if the primary metric has history, each scenario's probability is
   the share of simulated futures that land in its band. Otherwise the
   generator's judgment is used and labelled as such.
2. Consequences: a deterministic calculator turns each scenario's shock into
   concrete figures (shortfall, profit impact, cash cover). Agents cite these
   ``K`` evidence items instead of doing arithmetic themselves.
"""

from __future__ import annotations

import re

import numpy as np

from .data import fmt, pct
from .drivers import DriverModel, assign_regions, fit_driver_model
from .llm import Provider
from .models import Evidence, Scenario, Series
from .simulate import Distribution, Horizon, distribution_for
from .topics import TOPICS, tag_text

# Adverse and favourable drivers per topic, used by the offline generator.
DRIVERS = {
    "environment": (
        "an unusually wet or extreme-weather season disrupts activity",
        "a mild, settled season with few weather disruptions",
    ),
    "finance": (
        "higher interest rates and input costs squeeze margins",
        "easing rates and stable costs free up spending",
    ),
    "market": ("customer demand softens and bookings slow", "strong demand and early bookings"),
    "operations": (
        "supplier, staffing or capacity problems limit delivery",
        "smooth operations with spare capacity",
    ),
    "compliance": (
        "new rules or contract terms add cost or restrict activity",
        "a stable regulatory environment",
    ),
}
QUANTILES = {
    2: [0.2, 0.7],
    3: [0.15, 0.5, 0.85],
    4: [0.05, 0.3, 0.6, 0.9],
    5: [0.03, 0.2, 0.5, 0.75, 0.95],
    6: [0.02, 0.12, 0.35, 0.6, 0.8, 0.96],
}
NAMES = {
    2: ["Downside", "Upside"],
    3: ["Downside", "Base case", "Upside"],
    4: ["Severe downside", "Downside", "Base case", "Upside"],
    5: ["Severe downside", "Downside", "Base case", "Upside", "Strong upside"],
    6: ["Stress case", "Severe downside", "Downside", "Base case", "Upside", "Strong upside"],
}
PREFERRED = ("revenue", "sales", "income", "bookings", "orders", "demand", "profit")


def choose_primary(prompt: str, series: list[Series], requested: str | None = None):
    if not series:
        return None
    by_name = {s.name.lower(): s for s in series}
    if requested:
        if requested.lower() not in by_name:
            raise ValueError(f"metric {requested!r} not found; have {sorted(by_name)}")
        return by_name[requested.lower()]
    # A metric named in the question wins, but business metrics come before drivers such as
    # rainy_days: "a rainy summer" is a cause to explore, not the outcome to forecast.
    words = set(re.findall(r"[a-z]+", prompt.lower())) - {"days", "rate", "day"}
    ordered = sorted(series, key=lambda s: "environment" in tag_text(s.name))
    for s in ordered:
        if set(re.findall(r"[a-z]+", s.name.lower())) & words and "environment" not in tag_text(
            s.name
        ):
            return s
    for pref in PREFERRED:
        for s in series:
            if pref in s.name.lower():
                return s
    return series[0]


def prompt_topics(prompt: str, evidence: list[Evidence]) -> list[str]:
    topics = list(tag_text(prompt))
    if not topics:  # fall back to what the data is about
        counts = {t: sum(t in e.tags for e in evidence) for t in TOPICS}
        topics = [t for t, c in sorted(counts.items(), key=lambda x: -x[1]) if c][:2]
    return topics or ["market", "finance"]


def offline_scenarios(
    prompt: str, metric: str, k: int, dist: Distribution | None, horizon: Horizon, topics: list[str]
) -> list[Scenario]:
    k = min(max(k, 2), 6)
    if dist is not None:
        shocks = [round(dist.quantile(q), 3) for q in QUANTILES[k]]
    else:
        shocks = list(np.round(np.linspace(-0.3, 0.2, k), 3))
    names = NAMES[k]
    adverse = [DRIVERS[t][0] for t in topics if t in DRIVERS]
    favourable = [DRIVERS[t][1] for t in topics if t in DRIVERS]
    out = []
    for i, (name, shock) in enumerate(zip(names, shocks, strict=True)):
        if shock < -0.02:
            drivers = adverse or ["weaker conditions than last year"]
            story = f"Over {horizon.text}, " + " and ".join(drivers) + "."
            signposts = [
                f"{metric} running more than {abs(shock) * 50:.0f}% below the same "
                f"period last year after the first month"
            ] + [f"early evidence that {d}" for d in drivers[:2]]
        elif shock > 0.02:
            drivers = favourable or ["better conditions than last year"]
            story = f"Over {horizon.text}, " + " and ".join(drivers) + "."
            signposts = [f"{metric} running ahead of the same period last year"] + [
                f"signs of {d}" for d in drivers[:2]
            ]
        else:
            drivers = ["conditions broadly similar to last year"]
            story = f"Over {horizon.text}, conditions look much like last year."
            signposts = [f"{metric} within a few percent of the same period last year"]
        out.append(
            Scenario(
                id=f"S{i + 1}",
                title=name,
                narrative=story,
                drivers=drivers,
                shocks={metric: float(shock)},
                assumptions=[
                    f"{metric} changes {pct(shock)} over {horizon.text} versus the same "
                    f"period a year earlier.",
                    f"Question asked: {prompt.strip()}",
                ],
                signposts=signposts,
            )
        )
    return out


GEN_SYSTEM = """You generate distinct, plausible future scenarios for a user's question.
Use only the evidence given. Return JSON:
{"scenarios": [{"title": str, "narrative": str (2-3 sentences), "drivers": [str],
  "shock": number (relative change of METRIC over the horizon, e.g. -0.2),
  "assumptions": [str], "signposts": [str (observable early-warning signs)],
  "probability": number (0-1, your judgment)}]}
Cover a range from adverse to favourable. Shocks must differ from each other."""


def llm_scenarios(
    provider: Provider,
    prompt: str,
    metric: str,
    k: int,
    horizon: Horizon,
    evidence: list[Evidence],
    dist: Distribution | None,
) -> list[Scenario]:
    lines = "\n".join(f"[{e.id}] {e.text}" for e in evidence[:60])
    rng = ""
    if dist is not None:
        rng = (
            f"\nHistory: {metric} over a horizon like this has ranged from "
            f"{pct(dist.quantile(0.02))} to {pct(dist.quantile(0.98))} versus a year earlier."
        )
    user = (
        f"Question: {prompt}\nMETRIC: {metric}\nHorizon: {horizon.text}\n"
        f"Number of scenarios: {k}{rng}\n\nEvidence:\n{lines}"
    )
    raw = provider.complete_json(GEN_SYSTEM, user)["scenarios"]
    out = []
    for i, s in enumerate(raw[:k]):
        shock = float(np.clip(float(s["shock"]), -0.95, 3.0))
        out.append(
            Scenario(
                id=f"S{i + 1}",
                title=str(s["title"])[:80],
                narrative=str(s["narrative"]),
                drivers=[str(d) for d in s.get("drivers", [])][:5],
                shocks={metric: shock},
                assumptions=[
                    f"{metric} changes {pct(shock)} over {horizon.text} versus the same "
                    "period a year earlier."
                ]
                + [str(a) for a in s.get("assumptions", [])][:4],
                signposts=[str(x) for x in s.get("signposts", [])][:4],
                probability=float(np.clip(float(s.get("probability", 0)), 0, 1)),
            )
        )
    if len({round(s.shocks[metric], 3) for s in out}) < len(out):
        raise ValueError("scenario shocks must differ")
    return sorted(out, key=lambda s: s.shocks[metric])


def assign_probabilities(
    scenarios: list[Scenario], metric: str | None, dist: Distribution | None, n_sims: int
) -> None:
    if dist is not None and metric:
        probs = dist.band_probabilities([s.shocks[metric] for s in scenarios])
        for s, p in zip(scenarios, probs, strict=True):
            s.probability, s.probability_method = p, "simulation"
            s.probability_note = (
                f"{fmt(p * 100)}% of {n_sims:,} simulated outcomes, built from "
                f"{dist.windows} historical windows, fall in this scenario's "
                "range."
            )
        return
    total = sum(s.probability for s in scenarios)
    for s in scenarios:
        s.probability = s.probability / total if total > 0 else 1 / len(scenarios)
        s.probability_method = "judgmental"
        s.probability_note = (
            "Judgmental estimate: there is no history of this metric to "
            "simulate from. Treat it as a rough guide."
        )


def _set_outlooks(scenarios: list[Scenario], metric: str) -> None:
    """Adverse/base/favourable relative to the other scenarios, not to zero: a business
    growing 8% a year can still face an adverse scenario with +2%."""
    ordered = sorted(scenarios, key=lambda s: s.shocks.get(metric, 0.0))
    n = len(ordered)
    for i, s in enumerate(ordered):
        s.outlook = (
            "adverse"
            if i < n / 2 - 0.5
            else "favourable"
            if i > n / 2 - 0.5 and i >= n - max(1, n // 3)
            else "base"
        )


def scenario_evidence(s: Scenario) -> list[Evidence]:
    ev = [
        Evidence(
            f"{s.id}.narrative",
            "scenario",
            "assumption",
            f"Scenario {s.id} ({s.title}): {s.narrative}",
            tag_text(s.narrative),
        ),
        Evidence(
            f"{s.id}.probability",
            "scenario",
            "assumption",
            f"Scenario {s.id} has an estimated probability of {fmt(s.probability * 100)}% "
            f"({s.probability_method}). {s.probability_note}",
            ("risk",),
        ),
    ]
    for i, a in enumerate(s.assumptions, start=1):
        ev.append(Evidence(f"{s.id}.assumption{i}", "scenario", "assumption", a, tag_text(a)))
    for i, d in enumerate(s.signposts, start=1):
        ev.append(
            Evidence(
                f"{s.id}.signpost{i}",
                "scenario",
                "assumption",
                f"Early-warning sign for {s.id}: {d}.",
                ("risk",),
            )
        )
    return ev


def _find(series: list[Series], *keys: str) -> Series | None:
    for k in keys:
        for s in series:
            if k in s.name.lower():
                return s
    return None


def _season_start(metric: Series, season: list[int]) -> int | None:
    """Index where the most recent complete run of the season's months starts."""
    months = [int(d[5:7]) for d in metric.dates]
    for i in range(len(months) - len(season), -1, -1):
        if months[i : i + len(season)] == season:
            return i
    return None


def calculations(
    s: Scenario,
    metric: Series | None,
    series: list[Series],
    horizon_periods: int,
    lag: int,
    season: list[int] | None = None,
) -> list[Evidence]:
    """Deterministic consequences of the scenario's shock (``K`` evidence)."""
    if metric is None:
        return []
    shock = s.shocks.get(metric.name, 0.0)
    v = np.asarray(metric.values, dtype=float)
    h = horizon_periods
    if len(v) < lag + h:
        return []
    # Baseline: the comparison window. For a named season, the same months last year;
    # otherwise the H periods one cycle before the horizon.
    start = _season_start(metric, season) if season and metric.frequency == "monthly" else None
    if start is None:
        start = len(v) - lag
    base = float(v[start : start + h].sum()) if start + h <= len(v) else float(v[-h:].sum())
    projected = base * (1 + shock)
    delta = projected - base
    k = f"K{s.id[1:]}"
    ev = [
        Evidence(
            f"{k}.{metric.name}",
            "calculation",
            "calculation",
            f"Under {s.id}, {metric.name} over the horizon is {fmt(projected)} versus "
            f"{fmt(base)} in the comparable period ({pct(shock)}), a change of "
            f"{fmt(delta)}.",
            tag_text(metric.name) + ("risk",),
        )
    ]
    cost = _find(series, "cost", "expense")
    if cost is not None and cost is not metric and metric.name.lower() in ("revenue", "sales"):
        cv = np.asarray(cost.values, dtype=float)
        cost_base = (
            float(cv[start : start + h].sum()) if start + h <= len(cv) else float(cv[-h:].sum())
        )
        profit_base, profit_new = base - cost_base, projected - cost_base
        ev.append(
            Evidence(
                f"{k}.profit",
                "calculation",
                "calculation",
                f"Under {s.id}, if {cost.name} stay at {fmt(cost_base)}, profit over the horizon is "
                f"{fmt(profit_new)} versus {fmt(profit_base)} in the comparable period.",
                ("finance", "risk"),
            )
        )
    cash = _find(series, "cash")
    if cash is not None and delta < 0:
        latest = float(cash.values[-1])
        cover = latest / abs(delta) if delta else float("inf")
        ev.append(
            Evidence(
                f"{k}.cash_cover",
                "calculation",
                "calculation",
                f"Under {s.id}, the latest {cash.name} of {fmt(latest)} covers the {metric.name} "
                f"shortfall of {fmt(abs(delta))} about {fmt(cover)} times over.",
                ("finance", "risk"),
            )
        )
    return ev


# Things a question can mention that a connector could supply.
SUGGEST = [
    (
        r"interest|rates?\b|borrowing|fed\b",
        "interest rates",
        "connect FRED (series FEDFUNDS) to model interest rates",
    ),
    (
        r"inflation|cpi|prices? rise",
        "inflation",
        "connect FRED (series CPIAUCSL) to model inflation",
    ),
    (
        r"rain|weather|storm|heat|snow|temperature|climate",
        "weather",
        "connect Open-Meteo (free) for local weather history",
    ),
    (
        r"stock|share price|equity|market crash",
        "market prices",
        "connect Alpha Vantage for stock prices",
    ),
]


def unmodelled_drivers(prompt: str, model: DriverModel | None) -> list[tuple[str, str]]:
    """Drivers the question mentions that the data cannot quantify, with a suggestion."""
    have = " ".join(model.drivers).lower() if model else ""
    out = []
    for pattern, label, hint in SUGGEST:
        if re.search(pattern, prompt, re.I):
            covered = (
                (label == "weather" and re.search(r"rain|precip|temp|weather|wind|snow", have))
                or (label == "interest rates" and re.search(r"rate|fedfunds", have))
                or (label == "inflation" and re.search(r"cpi|inflation", have))
            )
            if not covered:
                out.append((label, hint))
    return out


_TITLES = {
    "severe": "Severe stress",
    "adverse": "Your what-if happens",
    "base": "Base case",
    "favourable": "Favourable conditions",
    "strong": "Strong upside",
}


def driver_scenarios(
    model: DriverModel,
    k: int,
    prompt: str,
    horizon: Horizon,
    unmodelled: list[tuple[str, str]],
    n: int,
    seed: int,
):
    G, impact, luck, X = model.simulate(n, seed)
    out = []
    for i, (region, mask) in enumerate(assign_regions(impact, luck, k)):
        key = region["key"]
        g = G[mask]
        shock = round(float(np.median(g)), 3)
        lo, hi = float(np.quantile(g, 0.1)), float(np.quantile(g, 0.9))
        dev = X[mask].mean(axis=0)
        phrases = []
        for j, name in enumerate(model.drivers):
            where = (
                "above its monthly normal"
                if model.kinds[j] == "climate"
                else "versus a year earlier"
            )
            phrases.append(f"{name} averages {dev[j]:+.1f} {where}")
        adverse = key in ("severe", "adverse")
        story = (
            f"Over {horizon.text}, {'; '.join(phrases)}. {model.metric} ends {pct(shock)} "
            f"versus the same months a year earlier (median of the simulated futures in this "
            f"scenario; 80% of them fall between {pct(lo)} and {pct(hi)})."
        )
        if key == "severe":
            story += " On top of that, other factors also go badly (the unluckiest third)."
        if adverse and unmodelled:
            labels = ", ".join(lbl for lbl, _ in unmodelled)
            story += (
                f" The question also raises {labels}; there is no data for "
                f"{'it' if len(unmodelled) == 1 else 'them'}, so the effect is NOT included "
                "in these numbers."
            )
        sign = []
        for j, name in enumerate(model.drivers):
            if key != "base" and abs(dev[j]) / 2 >= 0.1:
                ref = "its monthly normal" if model.kinds[j] == "climate" else "a year earlier"
                sign.append(
                    f"{name} running {abs(dev[j]) / 2:.1f} or more "
                    f"{'above' if dev[j] > 0 else 'below'} {ref} in the first month "
                    "of the horizon"
                )
        if shock < 0:
            sign.append(
                f"{model.metric} more than {abs(shock) * 50:.0f}% below the same month last year"
            )
        elif adverse or key == "base":
            sign.append(f"{model.metric} growth versus last year slowing towards {pct(shock)}")
        else:
            sign.append(f"{model.metric} running ahead of the same month last year")
        drivers = [p for p in phrases] + [
            f"{lbl} (not quantified)" for lbl, _ in unmodelled if adverse
        ]
        out.append(
            Scenario(
                id=f"S{i + 1}",
                title=_TITLES[key],
                narrative=story,
                drivers=drivers,
                shocks={model.metric: shock},
                assumptions=[
                    f"{model.metric} changes {pct(shock)} over {horizon.text} versus the "
                    "same period a year earlier.",
                    *[p + "." for p in phrases],
                    f"Question asked: {prompt.strip()}",
                ],
                signposts=sign[:4],
                probability=float(mask.mean()),
                probability_method="simulation",
                probability_note=(
                    f"{fmt(mask.mean() * 100)}% of {n:,} simulated futures fall in this "
                    f"scenario (driver model fitted on {model.windows} historical "
                    "windows)."
                ),
                outlook="adverse" if adverse else "base" if key == "base" else "favourable",
            )
        )
    return out


NARRATE_SYSTEM = """You rewrite scenario descriptions for a planning report. You may change
the wording of the title, narrative and signposts only. Keep every number exactly as given and
add no new numbers or facts. Return JSON: {"scenarios": [{"id": str, "title": str,
"narrative": str, "signposts": [str]}]}"""


def llm_narrate(provider: Provider, scenarios: list[Scenario], prompt: str) -> None:
    from .grounding import ungrounded_numbers

    payload = [
        {"id": s.id, "title": s.title, "narrative": s.narrative, "signposts": s.signposts}
        for s in scenarios
    ]
    raw = provider.complete_json(
        NARRATE_SYSTEM, f"Question: {prompt}\nScenarios: {__import__('json').dumps(payload)}"
    )
    by_id = {s.id: s for s in scenarios}
    for item in raw.get("scenarios", []):
        s = by_id.get(item.get("id"))
        if s is None:
            continue
        source = [Evidence("x", "", "", s.narrative + " " + " ".join(s.signposts))]
        text = " ".join(
            [item.get("title", ""), item.get("narrative", "")] + list(item.get("signposts", []))
        )
        if ungrounded_numbers(text, source):
            continue  # the model changed a number: keep the original wording
        s.title = str(item.get("title") or s.title)[:80]
        s.narrative = str(item.get("narrative") or s.narrative)
        s.signposts = [str(x) for x in item.get("signposts", s.signposts)][:4]


def build_scenarios(
    prompt: str,
    horizon: Horizon,
    evidence: list[Evidence],
    series: list[Series],
    provider: Provider,
    k: int = 4,
    primary_metric: str | None = None,
    n_sims: int = 10_000,
    seed: int = 0,
):
    """Return (scenarios, primary metric series, extra evidence, warnings)."""
    warnings: list[str] = []
    primary = choose_primary(prompt, series, primary_metric)
    metric_name = primary.name if primary else "outcome"
    dist, h, lag = None, 1, 1
    if primary is not None:
        h = horizon.periods(primary.frequency)
        try:
            dist = distribution_for(primary, h, n_sims, seed)
            lag = dist.lag_periods
            if dist.windows < 12:
                warnings.append(
                    f"Only {dist.windows} historical windows for {metric_name}; "
                    "probabilities are rough."
                )
        except ValueError:
            warnings.append(
                f"Not enough history in {metric_name} to simulate; probabilities are judgmental."
            )
    else:
        warnings.append("No time series in the data; scenario probabilities are judgmental.")
    topics = prompt_topics(prompt, evidence)

    model = fit_driver_model(prompt, primary, series, h) if primary is not None else None
    unmodelled = unmodelled_drivers(prompt, model)
    for label, hint in unmodelled:
        warnings.append(f"The question mentions {label}, which is not in your data: {hint}.")
    extra: list[Evidence] = []
    if model is not None:
        scenarios = driver_scenarios(model, k, prompt, horizon, unmodelled, n_sims, seed)
        if not provider.offline:
            try:
                llm_narrate(provider, scenarios, prompt)
            except Exception as e:  # noqa: BLE001
                warnings.append(f"Model narration failed ({e}); kept the generated wording.")
        for i in range(len(model.drivers)):
            extra.append(
                Evidence(
                    f"K0.driver{i + 1}",
                    "calculation",
                    "calculation",
                    model.describe_driver(i),
                    tuple(set(tag_text(model.drivers[i])) | {"risk"}),
                )
            )
        G, *_ = model.simulate(n_sims, seed)
        extra.append(
            Evidence(
                "K0.distribution",
                "calculation",
                "calculation",
                f"Across {n_sims:,} simulated futures, {metric_name} over {horizon.text} changes by "
                f"{pct(float(np.quantile(G, 0.05)))} (5th percentile), {pct(float(np.median(G)))} "
                f"(median) and {pct(float(np.quantile(G, 0.95)))} (95th percentile) versus the "
                "comparable period.",
                ("risk", "finance"),
            )
        )
        for s in scenarios:
            extra += scenario_evidence(s)
            extra += calculations(s, primary, series, h, 12, horizon.season)
        return scenarios, primary, extra, warnings

    scenarios = None
    if not provider.offline:
        try:
            scenarios = llm_scenarios(provider, prompt, metric_name, k, horizon, evidence, dist)
        except Exception as e:  # noqa: BLE001 - fall back, but say so
            warnings.append(
                f"Model scenario generation failed ({e}); used the offline generator instead."
            )
    if scenarios is None:
        scenarios = offline_scenarios(prompt, metric_name, k, dist, horizon, topics)
        if dist is None:
            base = [0.15, 0.3, 0.35, 0.2, 0.1, 0.05][: len(scenarios)]
            for s, p in zip(scenarios, base, strict=True):
                s.probability = p
    assign_probabilities(scenarios, metric_name if dist else None, dist, n_sims)
    _set_outlooks(scenarios, metric_name)

    if dist is not None:
        extra.append(
            Evidence(
                "K0.distribution",
                "calculation",
                "calculation",
                f"Across {n_sims:,} simulated futures, {metric_name} over {horizon.text} changes by "
                f"{pct(dist.quantile(0.05))} (5th percentile), {pct(dist.quantile(0.5))} (median) and "
                f"{pct(dist.quantile(0.95))} (95th percentile) versus the comparable period.",
                ("risk", "finance"),
            )
        )
    for s in scenarios:
        extra += scenario_evidence(s)
        extra += calculations(s, primary, series, h, lag, horizon.season)
    return scenarios, primary, extra, warnings
