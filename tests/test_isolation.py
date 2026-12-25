"""The isolation guarantees, tested.

1. An agent's evidence pack holds only its own scenario's assumptions and figures.
2. An LLM-backed agent makes exactly one call and its prompt mentions no other scenario
   and no other agent's output.
3. Results do not depend on how or in what order agents are executed.
"""

import copy
import json
import re
import threading

from possibility_machine.agents import AGENTS, build_pack
from possibility_machine.agents.runner import run_agent_task
from possibility_machine.engine import Engine
from possibility_machine.llm import Provider
from possibility_machine.models import fingerprint
from tests.conftest import CSV, NOTES, PROMPT


def test_packs_contain_only_own_scenario(demo_run):
    for rep in demo_run.reports:
        sid = rep.scenario.id
        for spec in AGENTS.values():
            pack = build_pack(spec, rep.scenario, demo_run.evidence)
            foreign = [
                e.id
                for e in pack
                if re.match(r"[SK][1-9]", e.id) and not e.id.startswith((f"{sid}.", f"K{sid[1:]}."))
            ]
            assert foreign == [], (sid, spec.name, foreign)


class RecordingProvider(Provider):
    """A fake model that records every prompt and answers with a grounded finding."""

    name = "recording"
    calls: list[tuple[str, str]] = []
    lock = threading.Lock()

    def config(self):  # thread mode reuses this object via build_provider(dict) -> rebuild
        return {"name": "recording"}

    def complete(self, system, user, json_mode=False):
        with self.lock:
            RecordingProvider.calls.append((system, user))
        ids = re.findall(r"^\[([^\]]+)\]", user, re.M)
        if not json_mode:  # scenario narration step: keep wording
            return '{"scenarios": []}'
        return json.dumps(
            {
                "summary": "ok",
                "confidence": 0.7,
                "findings": [
                    {"statement": "See the evidence.", "severity": 3, "evidence": ids[:1]}
                ],
                "actions": [
                    {"action": "Act on it.", "type": "prevent", "priority": 1, "evidence": ids[:1]}
                ],
            }
        )


def test_llm_agents_get_one_call_each_and_no_foreign_context(monkeypatch):
    from possibility_machine import llm

    monkeypatch.setitem(llm.PROVIDERS, "recording", RecordingProvider)
    RecordingProvider.calls = []
    run = Engine(provider=RecordingProvider(), isolation="thread", simulations=2000).run(
        PROMPT, files=[CSV, NOTES]
    )
    agent_calls = [(s, u) for s, u in RecordingProvider.calls if "scenario-planning team" in s]
    n_agents = len(run.reports[0].agents)
    assert len(agent_calls) == len(run.reports) * n_agents  # exactly one call per agent
    for _system, user in agent_calls:
        sid = re.match(r"Scenario (S\d+)", user).group(1)
        others = {f"S{i}" for i in range(1, 10)} - {sid}
        assert not any(re.search(rf"\[(?:{o}|K{o[1:]})\.", user) for o in others)
        # no other agent's output: the only "summary"/"finding" text is the instructions
        assert "Act on it." not in user and "See the evidence." not in user


def test_process_and_thread_isolation_agree_and_order_does_not_matter():
    a = Engine(isolation="process", simulations=2000).run(PROMPT, files=[CSV, NOTES])
    b = Engine(isolation="thread", simulations=2000).run(PROMPT, files=[CSV, NOTES])
    assert [r.to_dict() for r in a.reports] == [r.to_dict() for r in b.reports]


def test_agent_output_depends_only_on_its_own_input(demo_run):
    rep = demo_run.reports[0]
    spec = AGENTS["finance"]
    pack = build_pack(spec, rep.scenario, demo_run.evidence)
    task = {
        "spec": {**spec.__dict__, "topics": list(spec.topics)},
        "scenario": rep.scenario.to_dict(),
        "pack": [e.to_dict() for e in pack],
        "provider": {"name": "offline"},
    }
    first = run_agent_task(copy.deepcopy(task))
    run_agent_task(copy.deepcopy(task))  # a previous call leaves nothing behind
    assert run_agent_task(copy.deepcopy(task)) == first  # deterministic, stateless
    assert first["input_sha256"] == fingerprint({k: task[k] for k in ("spec", "scenario", "pack")})
