# future-possibility-machine

[![CI](https://github.com/Skrutz-Z/future-possibility-machine/actions/workflows/ci.yml/badge.svg)](https://github.com/Skrutz-Z/future-possibility-machine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://future-possibility-machine.streamlit.app)

**Live demo: [future-possibility-machine.streamlit.app](https://future-possibility-machine.streamlit.app)**. It runs in offline mode, so no key is needed. Paste your own model API key in the sidebar to use one (it's kept for your session only). If the app has been idle, it may take a few seconds to wake up.

Ask a what-if question and get several possible futures. Each comes with a probability estimated from your own data, an analysis by specialist agents that work **in complete isolation**, recommendations on how to avoid and handle it, and a follow-up chatbot that answers only from that scenario's data.

> *"What happens to our outdoor events business next summer if it's a very rainy season and interest rates rise?"*

| Scenario | Likelihood | Revenue vs last summer | What the agents recommend |
|---|---|---|---|
| S1 Severe stress (rain + bad luck) | 6.7% | **−3.5%** (−43,811) | insure weather revenue, flexible seasonal staffing, cash set aside |
| S2 Your what-if happens (very rainy) | 13.3% | +5.1% | same hedges, weather contingencies, early bookings |
| S3 Base case | 60.0% | +8.9% | prepare capacity, pricing |
| S4 Favourable (dry summer) | 20.0% | +13.6% | capture upside |

*From the bundled example: a **fictional** events company with 60 months of synthetic data. The full output is in [`examples/sample_report.md`](examples/sample_report.md).*

It also flags what the data cannot answer: *"The question mentions interest rates, which is not in your data: connect FRED (series FEDFUNDS) to model interest rates."*

## Why this design

Scenario-planning tools built on LLMs tend to fail in three ways: the numbers are made up, agents talking to each other amplify one another's mistakes, and probabilities are pure vibes. This project fixes each one structurally.

| Problem | How it is handled |
|---|---|
| **Made-up probabilities** | A **driver model** is fitted on your history (for example, revenue against rainy days above normal), then 10,000 futures are simulated. A scenario's probability is the share of futures that land in it, and its impact is their median. Without history, probabilities are labelled *judgmental*. |
| **Made-up numbers** | Agents never calculate. A deterministic calculator produces the figures (shortfall, profit impact, cash cover) as evidence. A **grounding gate** drops any claim that cites no evidence or contains a number missing from the evidence it cites. Dropped claims are listed in the report. |
| **Agents contaminating each other** | Each (scenario × agent) pair runs **once, in its own spawned process**, with only its own scenario and a need-to-know slice of the evidence. There's no shared memory, no agent-to-agent messages and no self-critique loop. The tests check this: each agent makes exactly one model call, its prompt contains no other scenario, and results are identical whether agents run in processes, threads or another order. |
| **Questions the data can't answer** | Drivers in your question that have no data are stated as *not included* and never invented. The run also suggests the connector that would add them. |

## How it works

```mermaid
flowchart LR
    Q([What-if question]) --> E
    F[/Files: CSV, Excel,<br/>JSON, text/] --> E[Evidence<br/>profiled facts]
    C[/Connectors: weather,<br/>FRED, prices, URL/] --> E
    E --> M[Driver model<br/>outcome ~ drivers]
    M --> SIM[10,000 simulated<br/>futures]
    SIM --> S1[S1] & S2[S2] & S3[S3] & S4[S4]
    S1 & S2 & S3 & S4 --> K[Calculator<br/>shortfall, profit,<br/>cash cover]
    K --> ISO
    subgraph ISO [Each box runs alone in its own process]
      direction TB
      A1[Finance] ~~~ A2[Risk] ~~~ A3[Operations]
      A4[Market] ~~~ A5[Compliance] ~~~ A6[Environment]
    end
    ISO --> G{Grounding gate<br/>citations + numbers}
    G --> R[Recommendations<br/>avoid, handle, watch,<br/>contingency]
    R --> P[Plan across scenarios<br/>no-regret moves, hedges,<br/>signposts]
    R --> B[Follow-up bot<br/>per scenario]
```

1. **Evidence.** Files and connector data are profiled into short factual statements with IDs: latest values, year-over-year change, volatility, seasonality, correlations and text passages. For example: `D1.revenue.seasonality: revenue is seasonal: highest in July (average 409,899)…`
2. **Scenarios.** For monthly data with drivers (weather columns, rates, prices), the model `change in outcome ~ driver deviation` is fitted over every historical window. Simulated futures are split into mutually exclusive regions: *severe* (drivers in their worst 20% plus bad luck), *your what-if* (drivers in their worst 20%), *base* and *favourable*. Probabilities therefore sum to 1. If there are no drivers, scenarios come from the outcome's own historical spread. If there's no history, they are judgmental.
3. **Calculations.** Each scenario's change is turned into concrete figures against the comparable period (for "next summer", last June to August).
4. **Isolated agents.** Finance, risk, operations, market, compliance and environment agents each get one scenario and their own evidence slice. Agents with no relevant data are skipped.
5. **Grounding gate.** Every finding and action must cite evidence the agent was given, and every number must appear in that evidence (allowing for rounding, %, $ and k/M).
6. **Recommendations.** For each scenario, deterministic code merges and ranks the agents' actions into *how to avoid it*, *how to handle it*, *contingency plan* and *early-warning signs*. Across scenarios they become **no-regret moves** (useful in almost every future), **hedges** (protect against the adverse futures) and **opportunities**, plus signposts that tell you which future is arriving.
7. **Follow-up bot.** For each scenario: TF-IDF retrieval over that scenario's evidence, figures, findings and recommendations. Every answer states the probability and cites passages. With an LLM attached, numbers in the answer are checked against the passages, and if they don't match, the bot quotes the passages instead. Unrelated questions are refused.

More detail is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Quickstart

```bash
git clone https://github.com/Skrutz-Z/future-possibility-machine.git
cd future-possibility-machine
pip install -e ".[ui]"

fpm ui        # web app: question, file upload, connectors, API keys, chat per scenario
fpm demo      # run the example from the command line -> results/report.md
```

No API key is needed. By default everything runs **offline**: the statistics are the same, and the agents follow deterministic, data-driven rules. Add a model for richer analysis:

| Engine | How |
|---|---|
| Offline (default) | nothing to configure |
| Local open-source model | install [Ollama](https://ollama.com), `ollama pull llama3.1`, then `--provider ollama:llama3.1` |
| OpenAI or any compatible API (Groq, Together, vLLM, LM Studio) | `--provider openai:MODEL` with `OPENAI_API_KEY` (and `OPENAI_BASE_URL`) |
| Anthropic | `--provider anthropic` with `ANTHROPIC_API_KEY` |

## Usage

**Command line**

```bash
fpm run "What if demand drops 20% over the next 6 months?" \
    --file sales.csv --file contracts.md \
    --connector open_meteo:place=Austin,years=5 \
    --connector fred:series_id=FEDFUNDS --key fred=$FRED_API_KEY \
    --provider ollama:llama3.1 --scenarios 4 --out results/

fpm ask  results/run.json S1 "How would we cover the shortfall?"
fpm chat results/run.json S1
```

**Connectors**

| Name | Data | Key |
|---|---|---|
| `open_meteo` | daily weather history (aggregated monthly) or 16-day forecast for a place | free; optional commercial key |
| `openweathermap` | 5-day forecast | `OPENWEATHERMAP_API_KEY` |
| `fred` | US economic series (FEDFUNDS, CPIAUCSL, UNRATE…) | `FRED_API_KEY` (free) |
| `alpha_vantage` | monthly stock prices | `ALPHAVANTAGE_API_KEY` (free tier) |
| `url` | any HTTPS CSV or JSON, optional bearer token | `DATA_URL_API_KEY` |

Keys come from the command line, the web app (kept only in memory for the session) or environment variables (see [`.env.example`](.env.example)). They are scrubbed from error messages and never written to reports.

**Python**

```python
from possibility_machine import Engine
from possibility_machine.followup import FollowUpBot

if __name__ == "__main__":  # required: agents run in spawned processes
    run = Engine(provider="offline", scenarios=4).run(
        "What happens next summer if it's very rainy?", files=["data.csv", "notes.md"])
    for r in run.reports:
        print(r.scenario.id, f"{r.scenario.probability:.0%}", r.headline)
    print(FollowUpBot(run, "S1").ask("How much could we lose?").text)
```

**HTTP API** (`pip install -e ".[api]"`, `fpm serve`)

| Endpoint | Purpose |
|---|---|
| `POST /runs` | multipart `prompt`, `files[]`, `options` JSON (`scenarios`, `provider`, `provider_api_key`, `connectors`, `metric`, `months`) |
| `GET /runs/{id}` · `GET /runs/{id}/report` | full JSON · Markdown report |
| `POST /runs/{id}/scenarios/{sid}/ask` | `{"question": "..."}` |

## Validation

- **The driver model recovers a planted effect.** The example data was generated with −2.2% revenue per extra rainy day. The model estimates **−2.5 percentage points** (t = −4.9, 46 windows) and the test suite asserts this.
- **The grounding gate is tested both ways.** Grounded and rounded claims pass, while invented figures ("falls 12%", "hire 45 people") and uncited claims are dropped.
- **Isolation is tested**, as described above.
- **45 tests** cover data loading, connectors (against recorded responses), providers, simulation, grounding, isolation, the engine, the follow-up bot, the command line, the API and the web app.

## Limitations

- The simulation repeats the variability in your history. Shocks larger than anything you've seen are under-represented, so treat tail probabilities as lower bounds.
- The driver model is linear and assumes a driver's effect is the same across seasons. It needs monthly data with at least 12 comparable windows.
- In offline mode, recommendations are rule-based templates triggered by the evidence. An LLM gives more specific advice, and the same grounding gate applies to it.
- Seasons follow the northern hemisphere.
- The connectors were tested against recorded API responses. Live behaviour depends on each provider's API.

## Project structure

```
src/possibility_machine/
  engine.py        orchestration and process isolation
  data.py          file loading and profiling into evidence
  connectors/      Open-Meteo, OpenWeatherMap, FRED, Alpha Vantage, URL
  drivers.py       driver model and scenario regions
  simulate.py      horizons and historical-spread simulation
  scenarios.py     scenario building, probabilities, calculations
  agents/          agent specs, evidence packs, single-shot runner
  grounding.py     citation and number checks
  synthesis.py     recommendations and cross-scenario plan
  followup.py      follow-up bot per scenario
  llm.py           offline, Ollama, OpenAI-compatible and Anthropic providers
  report.py, cli.py, api.py, ui_app.py
examples/          synthetic data, notes, sample report
tests/             45 tests
```

## License

[MIT](LICENSE)
