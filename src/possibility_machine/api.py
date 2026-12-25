"""HTTP API (FastAPI). Install with ``pip install -e ".[api]"`` and run ``fpm serve``.

    POST /runs                                 multipart: prompt, files[], options (JSON)
    GET  /runs/{id}                            full result
    GET  /runs/{id}/report                     Markdown report
    POST /runs/{id}/scenarios/{sid}/ask        {"question": ...}

API keys sent in ``options`` are used for that request only and never stored.
"""

from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from .connectors import ConnectorError, build_connector
from .engine import Engine
from .followup import FollowUpBot
from .llm import build_provider
from .report import to_markdown


class AskIn(BaseModel):
    question: str
    provider: str | None = None
    provider_api_key: str | None = None


def _summary(run_id: str, run) -> dict:
    return {
        "run_id": run_id,
        "horizon": run.horizon,
        "primary_metric": run.primary_metric,
        "warnings": run.warnings,
        "plan": run.plan,
        "scenarios": [
            {
                "id": r.scenario.id,
                "title": r.scenario.title,
                "probability": r.scenario.probability,
                "method": r.scenario.probability_method,
                "shocks": r.scenario.shocks,
                "headline": r.headline,
            }
            for r in run.reports
        ],
    }


def create_app(isolation: str = "process") -> FastAPI:
    app = FastAPI(title="future-possibility-machine", version="0.1.0")
    runs: dict[str, object] = {}
    providers: dict[str, dict] = {}  # provider spec per run, WITHOUT keys

    @app.post("/runs")
    def create_run(
        prompt: str = Form(...),
        options: str = Form("{}"),
        files: list[UploadFile] = File(default=[]),
    ) -> dict:
        try:
            opts = json.loads(options)
        except json.JSONDecodeError as e:
            raise HTTPException(400, "options must be JSON") from e
        provider = build_provider(
            opts.get("provider", "offline"),
            **({"api_key": opts["provider_api_key"]} if opts.get("provider_api_key") else {}),
        )
        conn_data = []
        for c in opts.get("connectors", []):
            try:
                conn = build_connector(c["name"], api_key=c.get("api_key"))
                conn_data.append(conn.fetch(**c.get("params", {})))
            except (ConnectorError, ValueError, KeyError, TypeError) as e:
                raise HTTPException(400, f"connector {c.get('name')}: {e}") from e
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for f in files:
                path = Path(tmp) / Path(f.filename or "upload").name
                path.write_bytes(f.file.read())
                paths.append(path)
            engine = Engine(
                provider=provider,
                scenarios=int(opts.get("scenarios", 4)),
                agents=opts.get("agents"),
                isolation=opts.get("isolation", isolation),
            )
            try:
                run = engine.run(
                    prompt,
                    files=paths,
                    connector_data=conn_data,
                    primary_metric=opts.get("metric"),
                    horizon_months=opts.get("months"),
                )
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
        run_id = uuid.uuid4().hex[:12]
        runs[run_id] = run
        providers[run_id] = {"spec": opts.get("provider", "offline")}
        return _summary(run_id, run)

    def _get(run_id: str):
        if run_id not in runs:
            raise HTTPException(404, "run not found")
        return runs[run_id]

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        return _get(run_id).to_dict()

    @app.get("/runs/{run_id}/report", response_class=PlainTextResponse)
    def get_report(run_id: str) -> str:
        return to_markdown(_get(run_id))

    @app.post("/runs/{run_id}/scenarios/{scenario_id}/ask")
    def ask(run_id: str, scenario_id: str, body: AskIn) -> dict:
        run = _get(run_id)
        spec = body.provider or providers[run_id]["spec"]
        provider = build_provider(
            spec, **({"api_key": body.provider_api_key} if body.provider_api_key else {})
        )
        try:
            bot = FollowUpBot(run, scenario_id, provider=provider)
        except ValueError as e:
            raise HTTPException(404, str(e)) from e
        a = bot.ask(body.question)
        return {
            "answer": a.text,
            "citations": a.citations,
            "probability": a.probability,
            "mode": a.mode,
        }

    return app
