"""The engine: one prompt (plus optional files and connectors) in, a planned future out.

data + connectors -> evidence -> scenarios with probabilities -> calculations
  -> every (scenario x agent) pair runs alone in its own process
  -> grounding checks -> recommendations per scenario -> plan across scenarios
"""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .agents import AGENTS, build_pack, relevant_agents
from .agents.runner import run_agent_task
from .data import LoadedData, ingest, load_file
from .llm import Provider, build_provider
from .models import Action, AgentReport, Finding, Run
from .scenarios import build_scenarios
from .simulate import parse_horizon
from .synthesis import cross_scenario_plan, scenario_report


def _report_from_dict(d: dict) -> AgentReport:
    return AgentReport(
        **{
            **d,
            "findings": [Finding(**f) for f in d["findings"]],
            "actions": [Action(**a) for a in d["actions"]],
        }
    )


class Engine:
    def __init__(
        self,
        provider: str | Provider | None = None,
        scenarios: int = 4,
        agents: list[str] | None = None,
        simulations: int = 10_000,
        seed: int = 0,
        isolation: str = "process",
        max_workers: int | None = None,
    ):
        """``isolation``: "process" (default; each agent in a fresh process), or "thread" for
        environments that cannot spawn processes. Agents get copies of their inputs either way."""
        if isolation not in ("process", "thread"):
            raise ValueError("isolation must be 'process' or 'thread'")
        self.provider = build_provider(provider)
        self.n_scenarios, self.agent_names = scenarios, agents
        self.simulations, self.seed = simulations, seed
        self.isolation, self.max_workers = isolation, max_workers

    def run(
        self,
        prompt: str,
        files: list[str | Path | LoadedData] = (),
        connector_data: list[LoadedData] = (),
        primary_metric: str | None = None,
        horizon_months: int | None = None,
    ) -> Run:
        if not prompt.strip():
            raise ValueError("describe a scenario to explore")
        uploads = [f if isinstance(f, LoadedData) else load_file(f) for f in files]
        ev_files, se_files = ingest(uploads, "D")
        ev_conn, se_conn = ingest(list(connector_data), "C")
        evidence, series = ev_files + ev_conn, se_files + se_conn

        horizon = parse_horizon(prompt, horizon_months or 12)
        if horizon_months:
            horizon.months, horizon.text = horizon_months, f"the next {horizon_months} months"
        scenarios, primary, extra, warnings = build_scenarios(
            prompt,
            horizon,
            evidence,
            series,
            self.provider,
            self.n_scenarios,
            primary_metric,
            self.simulations,
            self.seed,
        )
        evidence = evidence + extra
        agent_names = relevant_agents(self.agent_names, evidence, prompt)

        tasks = []
        for s in scenarios:
            for name in agent_names:
                spec = AGENTS[name]
                pack = build_pack(spec, s, evidence)
                tasks.append(
                    {
                        "spec": {**asdict(spec), "topics": list(spec.topics)},
                        "scenario": s.to_dict(),
                        "pack": [e.to_dict() for e in pack],
                        "provider": self.provider.config(),
                    }
                )
        results = self._execute(tasks)

        reports = []
        for s in scenarios:
            mine = [_report_from_dict(r) for r in results if r["scenario_id"] == s.id]
            reports.append(scenario_report(s, mine))
        for r in results:
            if r.get("error"):
                warnings.append(f"Agent {r['agent']} failed on {r['scenario_id']}: {r['error']}")
        plan = cross_scenario_plan(reports, primary.name if primary else None)
        return Run(
            prompt=prompt,
            horizon=horizon.text,
            primary_metric=primary.name if primary else None,
            evidence=evidence,
            reports=reports,
            plan=plan,
            provider=self.provider.label,
            warnings=warnings,
        )

    def _execute(self, tasks: list[dict]) -> list[dict]:
        if self.isolation == "thread":
            with ThreadPoolExecutor(self.max_workers) as pool:
                return list(pool.map(run_agent_task, tasks))
        ctx = mp.get_context("spawn")  # fresh interpreter: no inherited state
        with ProcessPoolExecutor(self.max_workers, mp_context=ctx) as pool:
            return list(pool.map(run_agent_task, tasks))
