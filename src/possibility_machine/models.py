"""Data types that flow through the engine.

Everything an agent says must point back to an ``Evidence`` item by ID. Evidence
comes from three places only: the user's files and connectors (``D`` and ``C``
prefixes), the scenario's own stated assumptions (``S``), and deterministic
calculations the engine performs (``K``). Agents never add facts of their own.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Evidence:
    id: str  # e.g. D1.revenue.trend, C1.precipitation.mean, S2.shock.revenue, K2.revenue_at_risk
    source: str  # file name, connector name, "scenario" or "calculation"
    kind: str  # metric | trend | text | assumption | calculation | series
    text: str  # a human-readable statement that includes every number it asserts
    tags: tuple[str, ...] = ()  # topical tags used to route evidence to agents

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Series:
    """A numeric time series extracted from data, used for simulation."""

    name: str
    source: str
    dates: list[str]
    values: list[float]
    frequency: str = "unknown"  # daily | weekly | monthly | quarterly | yearly | unknown


@dataclass
class Scenario:
    id: str  # S1, S2, ...
    title: str
    narrative: str
    drivers: list[str]
    # Relative change to a metric over the horizon, e.g. {"revenue": -0.2}.
    shocks: dict[str, float]
    assumptions: list[str]
    signposts: list[str]  # early-warning signs that this scenario is unfolding
    probability: float = 0.0
    probability_method: str = "judgmental"  # judgmental | simulation
    probability_note: str = ""
    outlook: str = "base"  # adverse | base | favourable, set when the scenario is defined

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Finding:
    statement: str
    evidence: list[str]
    severity: int = 3  # 1 (minor) .. 5 (critical)


@dataclass
class Action:
    action: str
    type: str  # prevent | mitigate | monitor | contingency
    priority: int = 2  # 1 (do first) .. 3 (later)
    evidence: list[str] = field(default_factory=list)


@dataclass
class AgentReport:
    agent: str
    scenario_id: str
    summary: str
    findings: list[Finding]
    actions: list[Action]
    confidence: float
    input_sha256: str  # fingerprint of exactly what this agent was shown
    context_items: int  # how many evidence items it saw
    dropped: list[dict] = field(default_factory=list)  # claims removed by grounding checks
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Recommendation:
    action: str
    type: str
    priority: int
    agents: list[str]
    evidence: list[str]


@dataclass
class ScenarioReport:
    scenario: Scenario
    agents: list[AgentReport]
    recommendations: list[Recommendation]
    headline: str

    def to_dict(self) -> dict:
        return {
            "scenario": self.scenario.to_dict(),
            "agents": [a.to_dict() for a in self.agents],
            "recommendations": [asdict(r) for r in self.recommendations],
            "headline": self.headline,
        }


@dataclass
class Run:
    prompt: str
    horizon: str
    primary_metric: str | None
    evidence: list[Evidence]
    reports: list[ScenarioReport]
    plan: dict
    provider: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "prompt": self.prompt,
            "horizon": self.horizon,
            "primary_metric": self.primary_metric,
            "provider": self.provider,
            "evidence": [e.to_dict() for e in self.evidence],
            "reports": [r.to_dict() for r in self.reports],
            "plan": self.plan,
            "warnings": self.warnings,
        }


def run_from_dict(d: dict) -> Run:
    """Rebuild a saved run (``Run.to_dict()`` / ``run.json``) so the follow-up bot can use it."""

    def report(r: dict) -> ScenarioReport:
        agents = [
            AgentReport(
                **{
                    **a,
                    "findings": [Finding(**f) for f in a["findings"]],
                    "actions": [Action(**x) for x in a["actions"]],
                }
            )
            for a in r["agents"]
        ]
        return ScenarioReport(
            Scenario(**r["scenario"]),
            agents,
            [Recommendation(**x) for x in r["recommendations"]],
            r["headline"],
        )

    return Run(
        prompt=d["prompt"],
        horizon=d["horizon"],
        primary_metric=d["primary_metric"],
        evidence=[Evidence(**{**e, "tags": tuple(e["tags"])}) for e in d["evidence"]],
        reports=[report(r) for r in d["reports"]],
        plan=d["plan"],
        provider=d["provider"],
        warnings=d.get("warnings", []),
    )


def fingerprint(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()
