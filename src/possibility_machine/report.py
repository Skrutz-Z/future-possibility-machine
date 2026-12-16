"""Render a run as a Markdown report."""

from __future__ import annotations

from .data import fmt, pct
from .models import Run

SECTIONS = [
    ("prevent", "How to avoid it"),
    ("mitigate", "How to handle it if it happens"),
    ("contingency", "Contingency plan"),
    ("monitor", "Early-warning signs to watch"),
]


def _bar(p: float, width: int = 20) -> str:
    n = round(p * width)
    return "█" * n + "░" * (width - n)


def to_markdown(run: Run) -> str:
    m = run.primary_metric
    out = [
        "# Future possibilities report",
        "",
        f"**Question:** {run.prompt}",
        "",
        f"**Horizon:** {run.horizon} · **Outcome measured:** {m or 'n/a'} · "
        f"**Analysis:** {run.provider}",
        "",
    ]
    if run.warnings:
        out += ["> **Notes**"] + [f"> - {w}" for w in run.warnings] + [""]
    out += [
        "## Scenarios at a glance",
        "",
        f"| Scenario | Likelihood | | Change in {m or 'outcome'} | Outlook |",
        "|---|---|---|---|---|",
    ]
    for r in run.reports:
        s = r.scenario
        change = pct(s.shocks[m]) if m and m in s.shocks else "n/a"
        out.append(
            f"| **{s.id}** {s.title} | {fmt(s.probability * 100)}% ({s.probability_method})"
            f" | `{_bar(s.probability)}` | {change} | {s.outlook} |"
        )
    plan = run.plan
    out += ["", "## Plan across all scenarios", ""]
    for key in ("expected_change", "worst_case"):
        if key in plan:
            out.append(f"- {plan[key]['text']}")
    if plan.get("most_likely"):
        ml = plan["most_likely"]
        out.append(
            f"- Most likely: {ml['id']} ({ml['title']}), about {fmt(ml['probability'] * 100)}%."
        )
    for key, title in (
        ("no_regret_moves", "No-regret moves: useful in almost every future, worth doing now"),
        ("downside_hedges", "Hedges: protect against the adverse futures"),
        ("opportunities", "Opportunities: prepare to capture the better futures"),
    ):
        if plan.get(key):
            out += ["", f"**{title}**", ""]
            for p in plan[key]:
                out.append(
                    f"- {p['action']} *(in {', '.join(p['scenarios'])}; together "
                    f"{fmt(p['probability'] * 100)}% likely)*"
                )
    out += [
        "",
        "**Signposts: how to tell which future is arriving**",
        "",
        "| Scenario | Watch for |",
        "|---|---|",
    ]
    for sp in plan.get("signposts", []):
        out.append(f"| {sp['scenario']} {sp['title']} | {'; '.join(sp['watch']) or '-'} |")

    for r in run.reports:
        s = r.scenario
        out += [
            "",
            "---",
            "",
            f"## {s.id}: {s.title} ({fmt(s.probability * 100)}% likely)",
            "",
            s.narrative,
            "",
            f"*{s.probability_note}*",
            "",
        ]
        figures = [e for e in run.evidence if e.id.startswith("K" + s.id[1:] + ".")]
        if figures:
            out += ["**Key figures**", ""] + [f"- {e.text} `[{e.id}]`" for e in figures] + [""]
        out += ["### What if this happens? Recommendations", ""]
        for kind, title in SECTIONS:
            recs = [x for x in r.recommendations if x.type == kind]
            if recs:
                out += [f"**{title}**", ""]
                out += [
                    f"{i}. {x.action} *(priority {x.priority}; {', '.join(x.agents)}; "
                    f"evidence {', '.join(x.evidence)})*"
                    for i, x in enumerate(recs, 1)
                ]
                out.append("")
        out += [
            "### Agent findings",
            "",
            "Each agent worked alone on this scenario and saw only its own evidence.",
            "",
        ]
        for a in r.agents:
            out.append(
                f"**{a.agent.title()}** (saw {a.context_items} evidence items, "
                f"confidence {a.confidence:.2f}, input `{a.input_sha256[:12]}`)"
            )
            if a.error:
                out.append(f"- Error: {a.error}")
            for f in sorted(a.findings, key=lambda f: -f.severity):
                out.append(f"- [severity {f.severity}] {f.statement} `{', '.join(f.evidence)}`")
            if a.dropped:
                out.append(
                    f"- *{len(a.dropped)} claim(s) removed by grounding checks:* "
                    + "; ".join(f'"{d["text"][:80]}" ({d["reason"]})' for d in a.dropped)
                )
            out.append("")
    out += ["---", "", "## Evidence", "", "| ID | Source | Statement |", "|---|---|---|"]
    for e in run.evidence:
        out.append(f"| `{e.id}` | {e.source} | {e.text.replace('|', '/').replace(chr(10), ' ')} |")
    return "\n".join(out) + "\n"
