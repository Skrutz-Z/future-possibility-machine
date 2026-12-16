"""Run one agent on one scenario. Designed to execute in a fresh process.

``run_agent_task`` takes and returns plain dicts, so the only thing crossing the
process boundary is this agent's own input and its own output.
"""

from __future__ import annotations

import re

from ..grounding import ground
from ..llm import build_provider
from ..models import AgentReport, Evidence, Scenario, fingerprint
from . import AgentSpec

SYSTEM = """You are the {title} on a scenario-planning team. You analyse ONE scenario on
your own; you cannot see other analysts or other scenarios. Focus: {focus}.

Rules:
- Use ONLY the evidence below. Do not bring in outside facts or numbers.
- Every finding and every action must cite evidence IDs exactly as written in [brackets].
- Every number you write must appear in the evidence you cite. Do not compute new numbers.
- If the evidence does not cover something, say so in the summary instead of guessing.
- Action types: "prevent" (reduce exposure before it happens), "mitigate" (limit damage once
  it happens), "monitor" (early-warning signs to watch), "contingency" (what to do if it
  happens). Priority: 1 = do first, 3 = later.

Return one JSON object:
{{"summary": str, "findings": [{{"statement": str, "severity": 1-5, "evidence": [ids]}}],
  "actions": [{{"action": str, "type": str, "priority": 1-3, "evidence": [ids]}}],
  "confidence": number between 0 and 1}}"""


def _user_prompt(scenario: Scenario, pack: list[Evidence]) -> str:
    lines = "\n".join(f"[{e.id}] {e.text}" for e in pack)
    return f"Scenario {scenario.id}: {scenario.title}\n{scenario.narrative}\n\nEvidence:\n{lines}"


# --------------------------------------------------------------------- offline


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")) if s.strip()]


_GAP = re.compile(r"\b(not|no|doesn't|isn't|without|lacks?|only)\b", re.I)
_PRONOUN = re.compile(r"(It|This|That|They|These|Those)\b")


def _sentence_with(pack: list[Evidence], *words: str):
    """Evidence sentence mentioning any of ``words``: (sentence, evidence id).

    A following "It does not..." sentence is joined on, and sentences that state a gap
    or limit are preferred, because gaps are what a scenario plan must act on.
    """
    matches = []
    for e in pack:
        if e.kind != "text":
            continue
        sentences = _sentences(e.text)
        for i, s in enumerate(sentences):
            if s.startswith("#") or not any(re.search(rf"\b{w}", s, re.I) for w in words):
                continue
            if i and _PRONOUN.match(s):
                s = f"{sentences[i - 1]} {s}"  # keep the subject the pronoun refers to
            elif (
                i + 1 < len(sentences)
                and _PRONOUN.match(sentences[i + 1])
                and _GAP.search(sentences[i + 1])
            ):
                s = f"{s} {sentences[i + 1]}"
            matches.append((s, e.id))
    gaps = [m for m in matches if _GAP.search(m[0])]
    return (gaps or matches or [(None, None)])[0]


def _get(pack: list[Evidence], pattern: str) -> list[Evidence]:
    return [e for e in pack if re.search(pattern, e.id)]


def _severity(shock: float) -> int:
    if shock <= -0.25:
        return 5
    if shock <= -0.1:
        return 4
    if shock < -0.02:
        return 3
    return 2 if shock < 0.02 else 1


def offline_agent(spec: AgentSpec, s: Scenario, pack: list[Evidence]) -> dict:
    """Deterministic analysis built only from the pack. Statements quote evidence text,
    so every number is grounded by construction."""
    shock = next(iter(s.shocks.values()), 0.0)
    down = s.outlook == "adverse" or shock < -0.02
    sev = _severity(shock) if shock < -0.02 else (3 if down else 2 if s.outlook == "base" else 1)
    F, A = [], []

    def finding(e: Evidence | None, severity=sev, text=None):
        if e is not None:
            F.append({"statement": text or e.text, "severity": severity, "evidence": [e.id]})

    def action(text, kind, priority, *ids):
        ids = [i for i in ids if i]
        if ids:
            A.append({"action": text, "type": kind, "priority": priority, "evidence": ids})

    sid, k = s.id, "K" + s.id[1:]
    narrative = f"{sid}.narrative"
    calc = _get(pack, rf"^{k}\.")
    metric_calc = next((e for e in calc if not e.id.endswith((".profit", ".cash_cover"))), None)

    if spec.name == "finance":
        for e in calc:
            finding(e)
        for e in _get(pack, r"^[DC]\d+\..*(revenue|sales|cost|profit|cash).*\.yoy$")[:2]:
            finding(e, 2)
        credit, cid = _sentence_with(pack, "credit", "loan", "financing")
        if credit:
            F.append({"statement": credit, "severity": 2, "evidence": [cid]})
        if down:
            action(
                "Before the horizon starts, move fixed costs to variable or cancellable terms "
                "where contracts allow, so costs fall with revenue.",
                "prevent",
                1,
                f"{k}.profit"
                if any(e.id == f"{k}.profit" for e in pack)
                else (metric_calc.id if metric_calc else narrative),
            )
            action(
                "Set aside cash or arrange financing now to cover the shortfall in this "
                "scenario before it is needed.",
                "prevent",
                1,
                f"{k}.cash_cover"
                if any(e.id == f"{k}.cash_cover" for e in pack)
                else (metric_calc.id if metric_calc else None),
                cid,
            )
            action(
                "Freeze discretionary spending and defer capital projects as soon as the "
                "shortfall is confirmed.",
                "contingency",
                2,
                metric_calc.id if metric_calc else narrative,
            )
        else:
            action(
                "Pre-agree how surplus cash will be used (debt reduction, reserves or growth) "
                "so upside is not spent by default.",
                "mitigate",
                3,
                metric_calc.id if metric_calc else narrative,
            )
        action(
            "Compare actual results with the comparable period every month and re-run this "
            "analysis if the gap exceeds half of this scenario's assumed change.",
            "monitor",
            2,
            f"{sid}.assumption1",
        )

    elif spec.name == "risk":
        finding(next(iter(_get(pack, rf"^{sid}\.probability$")), None), max(sev - 1, 1))
        finding(next(iter(_get(pack, r"^K0\.distribution$")), None), 2)
        for e in _get(pack, r"\.volatility$")[:2]:
            finding(e, 3 if down else 2)
        for e in _get(pack, r"\.corr\.")[:2]:
            finding(e, 3)
        for e in _get(pack, rf"^{sid}\.signpost\d+$"):
            sign = e.text.split(": ", 1)[-1].rstrip(".")
            action(f"Watch for: {sign}.", "monitor", 1, e.id)
        if down:
            action(
                f"Name an owner and a trigger date now for switching to the {s.title.lower()} "
                "plan, so the response does not wait for a meeting.",
                "contingency",
                1,
                narrative,
                f"{sid}.probability",
            )
            driver = _get(pack, r"^K0\.driver\d+$")
            if driver:
                action(
                    "Reduce exposure to the driver with the largest measured effect on the "
                    "outcome through contracts, pricing or diversification.",
                    "prevent",
                    2,
                    driver[0].id,
                )

    elif spec.name == "operations":
        for e in _get(pack, r"^[DC]\d+\..*(booking|order|unit|capacity|staff).*\.(yoy|stats)$")[:2]:
            finding(e, 3 if down else 2)
        staff, staff_id = _sentence_with(pack, "staff", "hire", "hiring")
        venue, venue_id = _sentence_with(pack, "venue", "lease", "supplier", "capacity")
        if staff:
            F.append({"statement": staff, "severity": 3 if down else 2, "evidence": [staff_id]})
        if venue:
            F.append({"statement": venue, "severity": 2, "evidence": [venue_id]})
        if down:
            action(
                "Stage seasonal hiring and keep part of the workforce on flexible terms until "
                "demand for the period is confirmed.",
                "prevent",
                1,
                staff_id or narrative,
            )
            action(
                "Prepare a rescheduling playbook (alternative dates, sites or formats) so "
                "disrupted work is moved rather than lost.",
                "mitigate",
                1,
                narrative,
            )
            if venue:
                action(
                    "Review venue and supplier terms for flexibility before commitments renew.",
                    "prevent",
                    2,
                    venue_id,
                )
        else:
            action(
                "Secure extra capacity (staff, suppliers, sites) early enough to serve the "
                "additional demand.",
                "mitigate",
                2,
                staff_id or narrative,
            )

    elif spec.name == "market":
        for e in _get(pack, r"\.seasonality$")[:2]:
            finding(e, 2)
        for e in _get(pack, r"^[DC]\d+\..*(booking|customer|demand|visitor|ticket).*\.yoy$")[:2]:
            finding(e, 3 if down else 2)
        terms, terms_id = _sentence_with(pack, "cancel", "deposit", "refund")
        if terms:
            F.append({"statement": terms, "severity": 3 if down else 2, "evidence": [terms_id]})
        if down:
            action(
                "Pull demand forward with early-booking offers and firmer deposits before the "
                "risky period.",
                "prevent",
                1,
                terms_id or narrative,
            )
            action(
                "Develop offers that are less exposed to this scenario's drivers (other "
                "seasons, formats or customer groups).",
                "prevent",
                2,
                narrative,
            )
        else:
            action(
                "Raise prices or limit discounts where demand runs ahead of last year.",
                "mitigate",
                2,
                narrative,
            )

    elif spec.name == "compliance":
        for words, act, kind in (
            (
                ("insurance", "insured", "policy covers", "cover"),
                "Close insurance gaps that matter in this scenario (for example business "
                "interruption or weather cover) before the season starts.",
                "prevent",
            ),
            (
                ("contract", "guarantee", "refund", "deposit", "lease"),
                "Review cancellation, force-majeure and guarantee clauses so obligations in this "
                "scenario are known in advance.",
                "prevent",
            ),
            (
                ("regulat", "consult", "permit", "licen", "rule", "limit"),
                "Track the regulatory change and prepare a compliant fallback plan.",
                "monitor",
            ),
        ):
            sent, eid = _sentence_with(pack, *words)
            if sent:
                F.append({"statement": sent, "severity": 3 if down else 2, "evidence": [eid]})
                action(act, kind, 1 if down else 2, eid)
        if not F:
            F.append(
                {
                    "statement": "No contract, insurance or regulatory documents were provided, "
                    "so legal exposure in this scenario could not be assessed.",
                    "severity": 2,
                    "evidence": [narrative],
                }
            )

    elif spec.name == "environment":
        for e in _get(
            pack,
            r"^[DC]\d+\..*(rain|precip|temp|weather|wind|snow).*\.(stats|yoy|"
            r"volatility|seasonality)$",
        )[:3]:
            finding(e, 2)
        for e in _get(pack, r"\.corr\..*(rain|precip|temp|weather|wind|snow)")[:2]:
            finding(e, 4 if down else 2)
        ins, ins_id = _sentence_with(pack, "weather", "parametric")
        if ins:
            F.append({"statement": ins, "severity": 3, "evidence": [ins_id]})
        if down:
            action(
                "Prepare weather contingencies (covered or indoor alternatives, flexible "
                "dates) for the most weather-exposed activities.",
                "mitigate",
                1,
                narrative,
            )
            action(
                "Use short-range forecasts to make go/no-go decisions earlier and give "
                "customers notice.",
                "monitor",
                2,
                narrative,
            )
            if ins:
                action(
                    "Revisit weather (parametric) insurance for the riskiest months.",
                    "prevent",
                    1,
                    ins_id,
                )

    seen: set[str] = set()
    F = [f for f in F if not (f["statement"] in seen or seen.add(f["statement"]))]
    summary = (
        f"{spec.title} view of {sid} ({s.title}): {len(F)} findings and {len(A)} actions "
        f"from {len(pack)} evidence items (offline analysis)."
    )
    return {
        "summary": summary,
        "findings": F,
        "actions": A,
        "confidence": 0.6 if any(e.id.startswith("K") for e in pack) else 0.4,
    }


# ------------------------------------------------------------------- entry point


def run_agent_task(task: dict) -> dict:
    """Process entry point: dicts in, dict out. Builds its own provider."""
    spec = AgentSpec(**{**task["spec"], "topics": tuple(task["spec"]["topics"])})
    s = Scenario(**task["scenario"])
    pack = [Evidence(**{**e, "tags": tuple(e["tags"])}) for e in task["pack"]]
    digest = fingerprint({"spec": task["spec"], "scenario": task["scenario"], "pack": task["pack"]})
    provider = build_provider(task["provider"])
    by_id = {e.id: e for e in pack}
    error = None
    try:
        if provider.offline:
            raw = offline_agent(spec, s, pack)
        else:
            raw = provider.complete_json(
                SYSTEM.format(title=spec.title, focus=spec.focus), _user_prompt(s, pack)
            )
    except Exception as e:  # noqa: BLE001 - an agent failure must not sink the run
        raw, error = {"summary": "", "findings": [], "actions": [], "confidence": 0}, str(e)
    findings, actions, dropped = ground(raw, by_id)
    try:
        confidence = min(max(float(raw.get("confidence", 0.5)), 0.0), 1.0)
    except (TypeError, ValueError):
        confidence = 0.5
    report = AgentReport(
        agent=spec.name,
        scenario_id=s.id,
        summary=str(raw.get("summary", ""))[:1000],
        findings=findings,
        actions=actions,
        confidence=confidence,
        input_sha256=digest,
        context_items=len(pack),
        dropped=dropped,
        error=error,
    )
    return report.to_dict()
