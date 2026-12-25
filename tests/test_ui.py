from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "src" / "possibility_machine" / "ui_app.py"


def test_web_app_runs_and_answers_follow_ups(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    # Threads inside the test runner; the real app uses processes.
    import possibility_machine.engine as engine

    original = engine.Engine.__init__
    monkeypatch.setattr(
        engine.Engine,
        "__init__",
        lambda self, *a, **k: original(self, *a, **{**k, "isolation": "thread"}),
    )
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert len(at.tabs) == 4 and len(at.metric) == 3
    at.text_input(key="q_S1").input("How likely is this?").run()
    at.button(key="ask_S1").click().run()
    assert not at.exception
    assert "likely" in at.chat_message[1].markdown[0].value
