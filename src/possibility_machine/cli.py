"""Command line.

fpm run "What if ..." --file data.csv --connector open_meteo:place=Austin
fpm ask results/run.json S2 "How would we cover the shortfall?"
fpm chat results/run.json S2
fpm demo                      run the bundled example
fpm ui                        web app (pip install -e ".[ui]")
fpm serve                     HTTP API (pip install -e ".[api]")
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
DEMO_PROMPT = (
    "What happens to our outdoor events business next summer if it's a very rainy "
    "season and interest rates rise?"
)


def parse_connector(spec: str) -> tuple[str, dict]:
    """``open_meteo:place=Austin,years=3`` -> ("open_meteo", {"place": "Austin", "years": 3})."""
    name, _, rest = spec.partition(":")
    params = {}
    for part in filter(None, rest.split(",")):
        k, _, v = part.partition("=")
        try:
            params[k.strip()] = int(v) if v.strip().lstrip("-").isdigit() else float(v)
        except ValueError:
            params[k.strip()] = v.strip()
    return name.strip(), params


def _keys(pairs: list[str]) -> dict[str, str]:
    out = {}
    for p in pairs or []:
        name, _, key = p.partition("=")
        out[name] = key
    return out


def cmd_run(a) -> int:
    from .connectors import build_connector
    from .engine import Engine
    from .report import to_markdown

    keys = _keys(a.key)
    conn_data = []
    for spec in a.connector or []:
        name, params = parse_connector(spec)
        conn = build_connector(name, api_key=keys.get(name))
        print(f"fetching {conn.describe(**params)} ...", file=sys.stderr)
        conn_data.append(conn.fetch(**params))
    engine = Engine(
        provider=a.provider,
        scenarios=a.scenarios,
        agents=a.agents.split(",") if a.agents else None,
        simulations=a.simulations,
        seed=a.seed,
        isolation=a.isolation,
    )
    run = engine.run(
        a.prompt,
        files=a.file or [],
        connector_data=conn_data,
        primary_metric=a.metric,
        horizon_months=a.months,
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(to_markdown(run), encoding="utf-8")
    (out / "run.json").write_text(
        json.dumps(run.to_dict(), indent=1, default=str), encoding="utf-8"
    )
    for r in run.reports:
        print(f"{r.scenario.id}  {r.scenario.probability:6.1%}  {r.headline}")
    for w in run.warnings:
        print(f"note: {w}", file=sys.stderr)
    print(f"\nwrote {out / 'report.md'} and {out / 'run.json'}", file=sys.stderr)
    return 0


def _bot(a):
    from .followup import FollowUpBot
    from .models import run_from_dict

    run = run_from_dict(json.loads(Path(a.run).read_text(encoding="utf-8")))
    return FollowUpBot(run, a.scenario, provider=a.provider)


def cmd_ask(a) -> int:
    print(_bot(a).ask(a.question).text)
    return 0


def cmd_chat(a) -> int:
    bot = _bot(a)
    print(f"{bot.intro}. Ask anything about this scenario (empty line to quit).\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        print(bot.ask(q).text, "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="fpm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="explore the futures of a question")
    r.add_argument("prompt")
    r.add_argument("--file", action="append", help="data file (csv, xlsx, json, txt, md); repeat")
    r.add_argument(
        "--connector",
        action="append",
        help="name:param=value,... e.g. open_meteo:place=Austin; repeat",
    )
    r.add_argument("--key", action="append", help="connector=API_KEY (or use env vars)")
    r.add_argument(
        "--provider",
        default="offline",
        help="offline | ollama:MODEL | openai:MODEL | anthropic[:MODEL]",
    )
    r.add_argument("--scenarios", type=int, default=4)
    r.add_argument("--agents", help="comma list (default: all relevant)")
    r.add_argument("--metric", help="outcome column to forecast (default: auto)")
    r.add_argument("--months", type=int, help="horizon in months (default: from the question)")
    r.add_argument("--simulations", type=int, default=10_000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--isolation", choices=["process", "thread"], default="process")
    r.add_argument("--out", default="results")

    for name, help_ in (("ask", "ask one follow-up question"), ("chat", "chat about a scenario")):
        q = sub.add_parser(name, help=help_)
        q.add_argument("run", help="path to run.json")
        q.add_argument("scenario", help="scenario id, e.g. S2")
        if name == "ask":
            q.add_argument("question")
        q.add_argument("--provider", default="offline")

    d = sub.add_parser("demo", help="run the bundled example")
    d.add_argument("--provider", default="offline")
    d.add_argument("--out", default="results")
    sub.add_parser("ui", help="start the web app")
    s = sub.add_parser("serve", help="start the HTTP API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)

    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "ask":
        return cmd_ask(a)
    if a.cmd == "chat":
        return cmd_chat(a)
    if a.cmd == "demo":
        files = [str(EXAMPLES / "outdoor_events_monthly.csv"), str(EXAMPLES / "business_notes.md")]
        return main(
            [
                "run",
                DEMO_PROMPT,
                *sum((["--file", f] for f in files), []),
                "--provider",
                a.provider,
                "--out",
                a.out,
            ]
        )
    if a.cmd == "ui":
        import subprocess

        app = Path(__file__).with_name("ui_app.py")
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)])
    if a.cmd == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(), host=a.host, port=a.port)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
