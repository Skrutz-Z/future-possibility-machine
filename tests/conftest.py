from pathlib import Path

import pytest

from possibility_machine import Engine

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CSV = EXAMPLES / "outdoor_events_monthly.csv"
NOTES = EXAMPLES / "business_notes.md"
PROMPT = (
    "What happens to our outdoor events business next summer if it's a very rainy season "
    "and interest rates rise?"
)


@pytest.fixture(scope="session")
def demo_run():
    """One offline run of the example, shared by read-only tests (threads for speed)."""
    return Engine(isolation="thread", simulations=4000).run(PROMPT, files=[CSV, NOTES])
