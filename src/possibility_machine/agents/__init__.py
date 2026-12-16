"""Specialist agents.

An agent is a pure function of (its spec, one scenario, its evidence pack). It
runs once, in its own process, and returns a structured report. It never sees
another agent's output or another scenario, and it never sees its own earlier
output (there is no retry or self-critique loop). This is the isolation the
engine guarantees, and it is tested.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Evidence, Scenario


@dataclass(frozen=True)
class AgentSpec:
    name: str
    title: str
    focus: str
    topics: tuple[str, ...]  # evidence tags this agent may see
    sees_all_data: bool = False


AGENTS: dict[str, AgentSpec] = {
    a.name: a
    for a in (
        AgentSpec(
            "finance",
            "Finance analyst",
            "revenue, costs, profit, cash and financing consequences",
            ("finance",),
        ),
        AgentSpec(
            "risk",
            "Risk manager",
            "likelihood, severity, volatility, early-warning signs and triggers",
            ("risk", "finance", "market", "operations", "environment", "compliance"),
            sees_all_data=True,
        ),
        AgentSpec(
            "operations",
            "Operations lead",
            "capacity, staffing, suppliers, delivery and day-to-day execution",
            ("operations",),
        ),
        AgentSpec(
            "market",
            "Market and customer analyst",
            "demand, bookings, customers, seasonality and competition",
            ("market",),
        ),
        AgentSpec(
            "compliance",
            "Legal and compliance advisor",
            "contracts, insurance, regulation and obligations",
            ("compliance",),
        ),
        AgentSpec(
            "environment",
            "Weather and environment analyst",
            "weather, climate and other physical conditions",
            ("environment",),
        ),
    )
}


def build_pack(
    spec: AgentSpec, scenario: Scenario, evidence: list[Evidence], max_items: int = 40
) -> list[Evidence]:
    """Need-to-know evidence for one agent in one scenario.

    Includes only this scenario's assumptions (``S<n>.``) and calculations
    (``K<n>.``), never another scenario's, plus the data evidence matching the
    agent's topics.
    """
    sid = scenario.id
    kid = "K" + sid[1:]
    own = [
        e
        for e in evidence
        if e.id.startswith(f"{sid}.") or e.id.startswith(f"{kid}.") or e.id.startswith("K0.")
    ]
    data = [e for e in evidence if e.id[0] in "DC"]
    if spec.sees_all_data:
        picked = [e for e in data if e.kind != "text" or set(e.tags) & set(spec.topics)]
    else:
        picked = [e for e in data if set(e.tags) & set(spec.topics) or e.id.endswith(".overview")]
    kind_rank = {"assumption": 0, "calculation": 1, "trend": 2, "metric": 3, "text": 4}
    picked.sort(key=lambda e: kind_rank.get(e.kind, 5))
    return (own + picked)[:max_items]


def relevant_agents(names: list[str] | None, evidence: list[Evidence], prompt: str) -> list[str]:
    """Default: every agent with at least one relevant data item (risk and finance always)."""
    from ..topics import tag_text

    if names:
        unknown = set(names) - set(AGENTS)
        if unknown:
            raise ValueError(f"unknown agents: {sorted(unknown)}; choose from {sorted(AGENTS)}")
        return list(names)
    prompt_tags = set(tag_text(prompt))
    out = []
    for name, spec in AGENTS.items():
        if name in ("risk", "finance"):
            out.append(name)
        elif set(spec.topics) & prompt_tags or any(
            set(e.tags) & set(spec.topics) for e in evidence if e.id[0] in "DC"
        ):
            out.append(name)
    return out
