# Architecture

## Evidence IDs

Every claim in a report traces back to an evidence ID. The prefix says where it came from.

| Prefix | Source | Example |
|---|---|---|
| `D<n>.` | the n-th uploaded file | `D1.revenue.yoy`, `D2.p3` (text passage) |
| `C<n>.` | the n-th connector | `C1.precipitation_mm.seasonality` |
| `S<n>.` | scenario n's own assumptions, probability and signposts | `S2.assumption1`, `S2.signpost1` |
| `K<n>.` | deterministic calculations for scenario n | `K2.revenue`, `K2.profit`, `K2.cash_cover` |
| `K0.` | calculations that apply to all scenarios | `K0.driver1`, `K0.distribution` |

Agents can only cite IDs in their own pack, and an agent's pack only ever holds `S` and `K` items for its own scenario.

## The driver model

For monthly data and a horizon of H months (3 for "next summer"):

- **G**: change in the outcome's H-month total versus the same months a year earlier.
- **X**: the average deviation of each driver over the window. Weather-type drivers use the deviation from that calendar month's normal (rainy days above the usual for June). Economic drivers use the change versus a year earlier.
- `G = a + b·X + e` is fitted by least squares over every window. The model keeps drivers the question mentions, plus any with |t| ≥ 2.

Simulation resamples whole rows of X, so drivers keep their historical co-movement. It also draws the residual *e* from a smoothed bootstrap. Each future is then ranked by its driver impact `b·X` and by its luck `e`:

| Scenario | Region |
|---|---|
| Severe stress | driver impact in the worst 20%, luck in the worst third of those |
| Your what-if | driver impact in the worst 20%, the rest of the luck |
| Base | driver impact in the middle 60% |
| Favourable (and strong upside with 5 scenarios) | driver impact in the best 20% |

The regions are mutually exclusive and exhaustive (this is tested), so the probabilities sum to 1. With no drivers, scenarios are quantile bands of the outcome's historical spread. With no history at all, they are judgmental and labelled that way.

## Isolation

`Engine._execute` sends one task per (scenario, agent) pair to a `ProcessPoolExecutor` using the **spawn** start method, so each worker is a fresh interpreter. A task is a plain dict holding the agent spec, one scenario and that agent's evidence pack, with the provider configuration rebuilt inside the worker. Nothing else crosses the process boundary. The worker makes one model call (`complete_json` deliberately never retries) and returns a dict. `input_sha256` in each report fingerprints exactly what the agent saw.

Synthesis afterwards is plain code: it merges and ranks, and never asks a model to reconcile agents.

## Grounding

`grounding.ground()` runs on every agent's output:

1. Each finding and action needs at least one cited ID that exists in the agent's pack.
2. Every number in the text (parsed with `$`, `%`, `k`/`M`/`million`, thousands separators) must match a number in the cited evidence within rounding (0.5%, or 5% for figures written roughly). Plain counts of 12 or less are not checked, but anything with a unit always is.
3. The action type must be one of prevent, mitigate, monitor or contingency.

Failures are kept in `AgentReport.dropped` with a reason and shown in the report.

## Follow-up bot

The bot's corpus is the scenario's `S` and `K` evidence, the `K0` model facts, the user's data, the scenario's agent findings and its recommendations. It never includes other scenarios. Retrieval is TF-IDF, with everyday words mapped onto the report's vocabulary and a boost for the scenario's own figures. Strong matches are answered, weak matches are labelled "closest passages", and anything else is refused. With a model attached, numbers in the answer are checked against the passages, and if the check fails the bot falls back to quoting them.

## Adding things

| To add… | Do this |
|---|---|
| an agent | add an `AgentSpec` to `agents/__init__.py`; optionally add offline rules in `runner.offline_agent` |
| a connector | subclass `Connector` in `connectors/`, use `self.get_json` (https-only, key-scrubbing) and register it in `CONNECTORS` |
| a provider | subclass `Provider`, implement `complete()` and register it in `PROVIDERS` |
| a topic | add keywords to `topics.TOPICS`; evidence tagged with it reaches agents whose `topics` include it |
