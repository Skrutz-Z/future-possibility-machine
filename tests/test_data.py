import json

import pandas as pd

from possibility_machine.data import fmt, ingest, load_file, profile_frame, profile_text
from tests.conftest import CSV, NOTES


def test_profile_monthly_csv():
    evidence, series = profile_frame(pd.read_csv(CSV), "events.csv", "D1")
    ids = {e.id for e in evidence}
    assert {
        "D1.overview",
        "D1.revenue.stats",
        "D1.revenue.yoy",
        "D1.revenue.seasonality",
        "D1.rainy_days.stats",
    } <= ids
    rev = next(s for s in series if s.name == "revenue")
    assert rev.frequency == "monthly" and len(rev.values) == 60
    season = next(e for e in evidence if e.id == "D1.revenue.seasonality")
    assert "highest in July" in season.text and "finance" in season.tags


def test_number_formatting_is_stable():
    assert fmt(1234567.4) == "1,234,567"
    assert fmt(12.5) == "12.5" and fmt(3.0) == "3" and fmt(0.0421) == "0.042"


def test_load_json_xlsx_and_text(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(
        json.dumps([{"date": "2024-01-01", "sales": 1}, {"date": "2024-02-01", "sales": 2}])
    )
    assert list(load_file(p).frame.columns) == ["date", "sales"]
    x = tmp_path / "d.xlsx"
    pd.DataFrame({"month": ["2024-01", "2024-02"], "revenue": [5, 6]}).to_excel(x, index=False)
    assert load_file(x).frame["revenue"].tolist() == [5, 6]
    t = load_file(NOTES)
    chunks = profile_text(t.text, "notes", "D2")
    assert chunks and all(len(c.text) <= 900 for c in chunks)
    assert any("compliance" in c.tags for c in chunks)


def test_ingest_prefixes():
    ev, se = ingest([load_file(CSV), load_file(NOTES)], "D")
    assert {e.id.split(".")[0] for e in ev} == {"D1", "D2"}
    assert se
