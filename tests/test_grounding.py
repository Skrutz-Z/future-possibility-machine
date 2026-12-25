from possibility_machine.grounding import ground, numbers, ungrounded_numbers
from possibility_machine.models import Evidence

PACK = {
    "K1.revenue": Evidence(
        "K1.revenue",
        "calc",
        "calculation",
        "Under S1, revenue is 1,207,927 versus 1,251,738 (-3.5%), a change of -43,811.",
    ),
    "D2.p1": Evidence("D2.p1", "notes", "text", "A credit line of 300,000 is available."),
}


def test_number_parsing():
    assert numbers("$1.2 million and 266k, -17.7% and 3,400") == [1.2e6, 266e3, 17.7, 3400]
    assert numbers("see K2.revenue and S3.signpost1") == []  # IDs are not claims


def test_grounded_claims_survive_and_rounding_is_allowed():
    raw = {
        "findings": [
            {"statement": "Revenue falls 3.5% to about 1.2 million.", "evidence": ["K1.revenue"]},
            {"statement": "A shortfall of roughly 44,000.", "evidence": ["K1.revenue"]},
        ],
        "actions": [
            {
                "action": "Draw on the 300,000 credit line.",
                "type": "mitigate",
                "priority": 1,
                "evidence": ["D2.p1"],
            }
        ],
    }
    f, a, dropped = ground(raw, PACK)
    assert len(f) == 2 and len(a) == 1 and dropped == []


def test_invented_numbers_and_missing_citations_are_dropped():
    raw = {
        "findings": [
            {"statement": "Revenue falls 12% next year.", "evidence": ["K1.revenue"]},
            {"statement": "Costs will rise.", "evidence": ["K9.made_up"]},
            {"statement": "No citation at all."},
        ],
        "actions": [
            {"action": "Hire 45 people.", "type": "mitigate", "evidence": ["K1.revenue"]},
            {"action": "Do something.", "type": "pray", "evidence": ["K1.revenue"]},
        ],
    }
    f, a, dropped = ground(raw, PACK)
    assert f == [] and a == []
    reasons = [d["reason"] for d in dropped]
    assert sum("numbers not found" in r for r in reasons) == 2
    assert sum("cites no evidence" in r for r in reasons) == 2
    assert any("unknown type" in r for r in reasons)


def test_small_counts_are_not_checked():
    assert ungrounded_numbers("Review 3 contracts within 2 months", []) == []
