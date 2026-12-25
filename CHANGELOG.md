# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-16

### Added
- Evidence pipeline for CSV, TSV, Excel, JSON, text and Markdown files: trends, volatility, seasonality, correlations and text passages.
- Connectors: Open-Meteo, OpenWeatherMap, FRED, Alpha Vantage and generic HTTPS CSV/JSON, with key scrubbing.
- Driver model and simulation of 10,000 futures, giving data-backed scenario probabilities; judgmental fallback when there's no history.
- Deterministic scenario calculations (shortfall, profit, cash cover) and season-aware comparison windows.
- Six specialist agents (finance, risk, operations, market, compliance, environment), each single-shot in its own spawned process.
- Grounding gate for citations and numbers, with dropped claims reported.
- Recommendations per scenario and a cross-scenario plan (no-regret moves, hedges, opportunities, signposts).
- Follow-up bot for each scenario with retrieval, refusals and number-checked model answers.
- Providers: offline, Ollama, OpenAI-compatible and Anthropic.
- Command line, FastAPI service, Streamlit web app, a synthetic example dataset and 45 tests.
