# Contributing

Contributions are welcome: new connectors, agents, providers and better offline rules.

## Setup

```bash
git clone https://github.com/Skrutz-Z/future-possibility-machine.git
cd future-possibility-machine
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui]"
```

## Before opening a pull request

```bash
ruff check src tests
ruff format src tests
pytest -q
```

## Ground rules

- **Agents stay isolated.** Don't pass one agent's output to another, add retry loops that show an agent its own output, or share state between workers. `tests/test_isolation.py` must keep passing.
- **Numbers come from data or calculations.** If an agent needs a new figure, add it to the calculator in `scenarios.py` as `K` evidence. Don't ask the model to compute it.
- **Never commit keys.** Use environment variables (see `.env.example`).
- **Connectors need tests against recorded responses.** CI must not call live APIs.
