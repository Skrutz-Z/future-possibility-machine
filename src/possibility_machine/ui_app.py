"""Streamlit web app: ``fpm ui`` (needs ``pip install -e ".[ui]"``).

All UI code lives in ``main()`` behind a ``__main__`` guard: agents run in spawned
processes, and a spawned process must not re-run the app. API keys stay in this
browser session's memory and are never written to disk or into reports.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
DEMO_PROMPT = (
    "What happens to our outdoor events business next summer if it's a very rainy "
    "season and interest rates rise?"
)
SECTIONS = [
    ("prevent", "How to avoid it"),
    ("mitigate", "How to handle it"),
    ("contingency", "If it happens"),
    ("monitor", "What to watch"),
]


def sidebar(st):
    st.sidebar.header("Model")
    kind = st.sidebar.selectbox(
        "Analysis engine",
        ["Offline (no model, no key)", "Ollama (local)", "OpenAI-compatible", "Anthropic"],
    )
    provider, kwargs = "offline", {}
    if kind.startswith("Ollama"):
        model = st.sidebar.text_input("Model", "llama3.1")
        provider = f"ollama:{model}"
        kwargs["base_url"] = st.sidebar.text_input("Ollama URL", "http://localhost:11434")
    elif kind.startswith("OpenAI"):
        model = st.sidebar.text_input("Model", "gpt-4o-mini")
        provider = f"openai:{model}"
        kwargs["base_url"] = st.sidebar.text_input("Base URL", "https://api.openai.com/v1")
        kwargs["api_key"] = st.sidebar.text_input("API key", type="password") or None
    elif kind == "Anthropic":
        model = st.sidebar.text_input("Model", "claude-sonnet-5-5")
        provider = f"anthropic:{model}"
        kwargs["api_key"] = st.sidebar.text_input("API key", type="password") or None

    st.sidebar.header("Live data connectors")
    connectors = []
    with st.sidebar.expander("Weather: Open-Meteo (free)"):
        if st.checkbox("Use Open-Meteo"):
            place = st.text_input("Place", "Austin")
            mode = st.radio("Data", ["history", "forecast"], horizontal=True)
            years = st.slider("Years of history", 1, 10, 3)
            key = st.text_input("Commercial API key (optional)", type="password", key="om")
            params = {"place": place, "mode": mode}
            if mode == "history":
                params["years"] = years
            connectors.append(("open_meteo", params, key or None))
    with st.sidebar.expander("Weather: OpenWeatherMap"):
        if st.checkbox("Use OpenWeatherMap"):
            connectors.append(
                (
                    "openweathermap",
                    {"place": st.text_input("City", "London")},
                    st.text_input("API key", type="password", key="owm") or None,
                )
            )
    with st.sidebar.expander("Economy: FRED"):
        if st.checkbox("Use FRED"):
            connectors.append(
                (
                    "fred",
                    {"series_id": st.text_input("Series", "FEDFUNDS")},
                    st.text_input("API key", type="password", key="fred") or None,
                )
            )
    with st.sidebar.expander("Markets: Alpha Vantage"):
        if st.checkbox("Use Alpha Vantage"):
            connectors.append(
                (
                    "alpha_vantage",
                    {"symbol": st.text_input("Symbol", "IBM")},
                    st.text_input("API key", type="password", key="av") or None,
                )
            )
    with st.sidebar.expander("Any CSV or JSON URL"):
        if st.checkbox("Use a URL"):
            connectors.append(
                (
                    "url",
                    {"url": st.text_input("HTTPS URL", "")},
                    st.text_input("Bearer token (optional)", type="password", key="url") or None,
                )
            )

    st.sidebar.header("Settings")
    settings = {
        "scenarios": st.sidebar.slider("Number of scenarios", 2, 5, 4),
        "metric": st.sidebar.text_input("Outcome column (optional)", "") or None,
        "months": st.sidebar.number_input("Horizon in months (0 = from question)", 0, 36, 0)
        or None,
    }
    return provider, kwargs, connectors, settings


def show_run(st, run, provider, kwargs):
    from possibility_machine.data import fmt, pct
    from possibility_machine.followup import FollowUpBot
    from possibility_machine.llm import build_provider
    from possibility_machine.report import to_markdown

    m = run.primary_metric
    st.subheader("Scenarios at a glance")
    for w in run.warnings:
        st.info(w)
    cols = st.columns(3)
    plan = run.plan
    if "expected_change" in plan:
        cols[0].metric("Probability-weighted change", pct(plan["expected_change"]["value"]))
    if "worst_case" in plan:
        wc = plan["worst_case"]
        cols[1].metric(
            f"Worst case ({wc['id']})",
            pct(wc["change"]),
            f"{fmt(wc['probability'] * 100)}% likely",
            delta_color="off",
        )
    if plan.get("most_likely"):
        ml = plan["most_likely"]
        cols[2].metric(
            "Most likely", ml["title"], f"{fmt(ml['probability'] * 100)}%", delta_color="off"
        )
    rows = [
        {
            "Scenario": f"{r.scenario.id} {r.scenario.title}",
            "Likelihood %": round(r.scenario.probability * 100, 1),
            f"Change in {m}": pct(r.scenario.shocks[m]) if m in r.scenario.shocks else "",
            "Method": r.scenario.probability_method,
        }
        for r in run.reports
    ]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.bar_chart(
        {r["Scenario"]: r["Likelihood %"] for r in rows},
        horizontal=True,
        y_label="",
        x_label="Likelihood (%)",
    )
    for key, title in (
        ("no_regret_moves", "No-regret moves (worth doing now)"),
        ("downside_hedges", "Hedges against the adverse futures"),
        ("opportunities", "Opportunities in the better futures"),
    ):
        if plan.get(key):
            st.markdown(f"**{title}**")
            for p in plan[key]:
                st.markdown(
                    f"- {p['action']} *(in {', '.join(p['scenarios'])}; together "
                    f"{fmt(p['probability'] * 100)}% likely)*"
                )
    st.download_button("Download report (Markdown)", to_markdown(run), "report.md")
    st.download_button("Download run (JSON)", json.dumps(run.to_dict(), default=str), "run.json")

    tabs = st.tabs([f"{r.scenario.id} · {r.scenario.title}" for r in run.reports])
    for tab, rep in zip(tabs, run.reports, strict=True):
        s = rep.scenario
        with tab:
            st.markdown(f"### {s.title}: {fmt(s.probability * 100)}% likely")
            st.write(s.narrative)
            st.caption(s.probability_note)
            for e in run.evidence:
                if e.id.startswith("K" + s.id[1:] + "."):
                    st.markdown(f"- {e.text} `{e.id}`")
            st.markdown("#### What if this happens?")
            for kind, title in SECTIONS:
                recs = [x for x in rep.recommendations if x.type == kind]
                if recs:
                    st.markdown(f"**{title}**")
                    for x in recs:
                        st.markdown(
                            f"- {x.action} *(priority {x.priority}; {', '.join(x.agents)})*"
                        )
            st.markdown("#### Agents (each worked alone)")
            for a in rep.agents:
                with st.expander(
                    f"{a.agent.title()} · {len(a.findings)} findings · "
                    f"{len(a.dropped)} claims removed"
                ):
                    for f in a.findings:
                        st.markdown(
                            f"- [severity {f.severity}] {f.statement} `{', '.join(f.evidence)}`"
                        )
                    for d in a.dropped:
                        st.markdown(f"- ~~{d['text']}~~ *({d['reason']})*")
                    if a.error:
                        st.error(a.error)
            st.markdown("#### Ask about this scenario")
            key = f"chat_{s.id}"
            if key not in st.session_state:
                st.session_state[key] = []
                st.session_state[key + "_bot"] = FollowUpBot(
                    run,
                    s.id,
                    provider=build_provider(provider, **{k: v for k, v in kwargs.items() if v}),
                )
            for role, text in st.session_state[key]:
                st.chat_message(role).markdown(text)
            q = st.text_input(
                "Your question", key=f"q_{s.id}", placeholder="How would we cover the shortfall?"
            )
            if st.button("Ask", key=f"ask_{s.id}") and q:
                ans = st.session_state[key + "_bot"].ask(q)
                st.session_state[key] += [("user", q), ("assistant", ans.text)]
                st.rerun()


def main():
    import streamlit as st

    from possibility_machine.connectors import ConnectorError, build_connector
    from possibility_machine.data import load_file
    from possibility_machine.engine import Engine
    from possibility_machine.llm import build_provider

    st.set_page_config(page_title="Future possibility machine", layout="wide")
    st.title("Future possibility machine")
    st.caption(
        "Ask a what-if question. Get probability-weighted scenarios, each analysed by "
        "specialist agents working in isolation, with grounded recommendations."
    )
    provider, kwargs, connectors, settings = sidebar(st)
    prompt = st.text_area("Your scenario question", DEMO_PROMPT, height=80)
    uploads = st.file_uploader(
        "Your data (optional)",
        accept_multiple_files=True,
        type=["csv", "tsv", "xlsx", "json", "txt", "md"],
    )
    use_example = st.checkbox(
        "Use the example dataset (fictional events company)", value=not uploads
    )
    if st.button("Explore the futures", type="primary"):
        with (
            st.spinner("Simulating futures and running isolated agents..."),
            tempfile.TemporaryDirectory() as tmp,
        ):
            files = []
            for f in uploads or []:
                path = Path(tmp) / Path(f.name).name
                path.write_bytes(f.getvalue())
                files.append(load_file(path, f.name))
            if use_example:
                files += [
                    load_file(EXAMPLES / "outdoor_events_monthly.csv"),
                    load_file(EXAMPLES / "business_notes.md"),
                ]
            conn_data = []
            for name, params, key in connectors:
                try:
                    conn_data.append(build_connector(name, api_key=key).fetch(**params))
                except (ConnectorError, ValueError, TypeError) as e:
                    st.warning(f"{name}: {e}")
            try:
                engine = Engine(
                    provider=build_provider(provider, **{k: v for k, v in kwargs.items() if v}),
                    scenarios=settings["scenarios"],
                )
                st.session_state["run"] = engine.run(
                    prompt,
                    files=files,
                    connector_data=conn_data,
                    primary_metric=settings["metric"],
                    horizon_months=settings["months"],
                )
                for k in [k for k in st.session_state if k.startswith("chat_")]:
                    del st.session_state[k]
            except ValueError as e:
                st.error(str(e))
    if "run" in st.session_state:
        show_run(st, st.session_state["run"], provider, kwargs)


if __name__ == "__main__":
    main()
