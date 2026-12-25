"""Combine agent reports into recommendations and a cross-scenario plan.

This step is deterministic code, not another agent: it merges, de-duplicates and
ranks what the isolated agents said, and it adds nothing they did not say.
"""

from __future__ import annotations

import math
import re

from .data import fmt, pct
from .models import AgentReport, Recommendation, Scenario, ScenarioReport

TYPE_ORDER = {"prevent": 0, "mitigate": 1, "contingency": 2, "monitor": 3}
_STOP = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "to",
    "of",
    "for",
    "in",
    "on",
    "so",
    "this",
    "that",
    "be",
    "is",
    "are",
    "with",
    "as",
    "it",
    "by",
    "before",
    "where",
    "when",
    "now",
}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower())) - _STOP


def _similar(a: str, b: str, threshold: float = 0.6) -> bool:
    ta, tb = _tokens(a), _tokens(b)
    return bool(ta and tb) and len(ta & tb) / len(ta | tb) >= threshold


def merge_actions(reports: list[AgentReport]) -> list[Recommendation]:
    recs: list[Recommendation] = []
    for r in reports:
        for a in r.actions:
            match = next(
                (x for x in recs if x.type == a.type and _similar(x.action, a.action)), None
            )
            if match:
                match.agents = sorted(set(match.agents) | {r.agent})
                match.evidence = sorted(set(match.evidence) | set(a.evidence))
                match.priority = min(match.priority, a.priority)
            else:
                recs.append(
                    Recommendation(a.action, a.type, a.priority, [r.agent], list(a.evidence))
                )
    recs.sort(key=lambda x: (x.priority, TYPE_ORDER.get(x.type, 9), -len(x.agents)))
    return recs


def headline(s: Scenario, reports: list[AgentReport]) -> str:
    """Lead with the most severe quantified finding (one backed by a calculation)."""
    findings = [f for r in reports for f in r.findings]
    quantified = [
        f for f in findings if any(e.startswith("K") and not e.startswith("K0") for e in f.evidence)
    ]
    top = max(quantified or findings, key=lambda f: f.severity, default=None)
    method = "from simulation" if s.probability_method == "simulation" else "judgmental"
    head = f"{s.title}: about {fmt(s.probability * 100)}% likely ({method})."
    if top is None:
        return head
    return f"{head} {'Key figure' if quantified else 'Top finding'}: {top.statement}"


def scenario_report(s: Scenario, reports: list[AgentReport]) -> ScenarioReport:
    reports = sorted(reports, key=lambda r: r.agent)
    return ScenarioReport(s, reports, merge_actions(reports), headline(s, reports))


def cross_scenario_plan(reports: list[ScenarioReport], metric: str | None) -> dict:
    n = len(reports)
    pool: list[dict] = []  # actions clustered across scenarios
    for rep in reports:
        for rec in rep.recommendations:
            if rec.type not in ("prevent", "mitigate"):
                continue
            hit = next((p for p in pool if _similar(p["action"], rec.action)), None)
            if hit:
                hit["scenarios"] = sorted(set(hit["scenarios"]) | {rep.scenario.id})
                hit["probability"] = sum(
                    r.scenario.probability for r in reports if r.scenario.id in hit["scenarios"]
                )
            else:
                pool.append(
                    {
                        "action": rec.action,
                        "type": rec.type,
                        "scenarios": [rep.scenario.id],
                        "probability": rep.scenario.probability,
                    }
                )
    outlook = {r.scenario.id: r.scenario.outlook for r in reports}
    need = max(2, math.ceil(0.75 * n))
    by_prob = lambda items: sorted(items, key=lambda p: -p["probability"])  # noqa: E731
    no_regret = by_prob(p for p in pool if len(p["scenarios"]) >= need)
    rest = [p for p in pool if len(p["scenarios"]) < need]
    hedges = by_prob(p for p in rest if all(outlook[s] == "adverse" for s in p["scenarios"]))
    opportunities = by_prob(p for p in rest if all(outlook[s] != "adverse" for s in p["scenarios"]))
    ranked = sorted(reports, key=lambda r: -r.scenario.probability)
    plan = {
        "most_likely": {
            "id": ranked[0].scenario.id,
            "title": ranked[0].scenario.title,
            "probability": ranked[0].scenario.probability,
        }
        if ranked
        else None,
        "no_regret_moves": no_regret,
        "downside_hedges": hedges,
        "opportunities": opportunities,
        "signposts": [
            {
                "scenario": r.scenario.id,
                "title": r.scenario.title,
                "probability": r.scenario.probability,
                "watch": r.scenario.signposts,
            }
            for r in reports
        ],
        "contingencies": [
            {
                "scenario": r.scenario.id,
                "title": r.scenario.title,
                "actions": [x.action for x in r.recommendations if x.type == "contingency"],
            }
            for r in reports
        ],
    }
    if metric:
        shocks = [(r.scenario.probability, r.scenario.shocks.get(metric)) for r in reports]
        if all(v is not None for _, v in shocks):
            ev = sum(p * v for p, v in shocks)
            worst = min(reports, key=lambda r: r.scenario.shocks[metric])
            plan["expected_change"] = {
                "metric": metric,
                "value": ev,
                "text": f"Probability-weighted change in {metric}: {pct(ev)}.",
            }
            plan["worst_case"] = {
                "id": worst.scenario.id,
                "title": worst.scenario.title,
                "change": worst.scenario.shocks[metric],
                "probability": worst.scenario.probability,
                "text": f"Worst case {worst.scenario.id} ({worst.scenario.title}): {metric} "
                f"{pct(worst.scenario.shocks[metric])}, about "
                f"{fmt(worst.scenario.probability * 100)}% likely.",
            }
    return plan
