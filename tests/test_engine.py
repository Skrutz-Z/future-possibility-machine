import json

import pytest

from possibility_machine import Engine
from possibility_machine.models import run_from_dict
from possibility_machine.report import to_markdown


def test_probabilities_sum_to_one_and_scenarios_are_ordered(demo_run):
    probs = [r.scenario.probability for r in demo_run.reports]
    assert sum(probs) == pytest.approx(1, abs=1e-6)
    shocks = [r.scenario.shocks["revenue"] for r in demo_run.reports]
    assert shocks == sorted(shocks)
    assert {r.scenario.outlook for r in demo_run.reports} == {"adverse", "base", "favourable"}


def test_every_claim_cites_real_evidence(demo_run):
    ids = {e.id for e in demo_run.evidence}
    for rep in demo_run.reports:
        for a in rep.agents:
            assert a.error is None
            assert a.dropped == []  # the offline agents only quote evidence
            for f in a.findings:
                assert f.evidence and set(f.evidence) <= ids
        assert rep.recommendations
        assert {r.type for r in rep.recommendations} <= {
            "prevent",
            "mitigate",
            "monitor",
            "contingency",
        }


def test_adverse_scenarios_get_protective_advice(demo_run):
    adverse = [r for r in demo_run.reports if r.scenario.outlook == "adverse"]
    for r in adverse:
        assert any(x.type == "prevent" for x in r.recommendations)
        assert any(e.id == f"K{r.scenario.id[1:]}.revenue" for e in demo_run.evidence)
    assert demo_run.plan["downside_hedges"]


def test_unmodelled_driver_is_flagged_not_invented(demo_run):
    assert any("interest rates" in w and "FRED" in w for w in demo_run.warnings)
    severe = demo_run.reports[0].scenario
    assert "NOT included" in severe.narrative


def test_question_without_data_is_judgmental():
    run = Engine(isolation="thread", scenarios=3).run("What if a competitor opens next door?")
    assert {r.scenario.probability_method for r in run.reports} == {"judgmental"}
    assert sum(r.scenario.probability for r in run.reports) == pytest.approx(1)
    assert any("judgmental" in w for w in run.warnings)


def test_run_roundtrip_and_report(demo_run, tmp_path):
    raw = json.loads(json.dumps(demo_run.to_dict(), default=str))
    again = run_from_dict(raw)
    assert json.loads(json.dumps(again.to_dict(), default=str)) == raw
    md = to_markdown(demo_run)
    for heading in (
        "Scenarios at a glance",
        "No-regret moves",
        "Hedges",
        "How to avoid it",
        "Agent findings",
        "## Evidence",
    ):
        assert heading in md


def test_empty_prompt_rejected():
    with pytest.raises(ValueError):
        Engine(isolation="thread").run("   ")
