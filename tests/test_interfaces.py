import json

import pytest

from possibility_machine.cli import main, parse_connector
from tests.conftest import CSV, NOTES, PROMPT


def test_parse_connector():
    assert parse_connector("open_meteo:place=Austin,years=3,latitude=30.5") == (
        "open_meteo",
        {"place": "Austin", "years": 3, "latitude": 30.5},
    )


def test_cli_run_and_ask(tmp_path, capsys):
    out = tmp_path / "out"
    assert (
        main(
            [
                "run",
                PROMPT,
                "--file",
                str(CSV),
                "--file",
                str(NOTES),
                "--isolation",
                "thread",
                "--simulations",
                "2000",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert (out / "report.md").exists()
    run = json.loads((out / "run.json").read_text())
    assert len(run["reports"]) == 4
    capsys.readouterr()
    assert main(["ask", str(out / "run.json"), "S1", "How likely is this?"]) == 0
    assert "likely" in capsys.readouterr().out


def test_http_api():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from possibility_machine.api import create_app

    client = TestClient(create_app(isolation="thread"))
    with open(CSV, "rb") as f1, open(NOTES, "rb") as f2:
        res = client.post(
            "/runs",
            data={"prompt": PROMPT, "options": json.dumps({"scenarios": 3})},
            files=[("files", ("data.csv", f1)), ("files", ("notes.md", f2))],
        )
    assert res.status_code == 200, res.text
    body = res.json()
    assert len(body["scenarios"]) == 3
    rid, sid = body["run_id"], body["scenarios"][0]["id"]
    ans = client.post(f"/runs/{rid}/scenarios/{sid}/ask", json={"question": "How likely?"}).json()
    assert ans["probability"] == body["scenarios"][0]["probability"]
    assert "Scenarios at a glance" in client.get(f"/runs/{rid}/report").text
    assert client.get("/runs/nope").status_code == 404
    assert client.post("/runs", data={"prompt": "x", "options": "{bad"}).status_code == 400
