import json

import pytest

from possibility_machine.connectors import ConnectorError, build_connector
from possibility_machine.connectors.weather import to_monthly
from possibility_machine.llm import ProviderError, build_provider, parse_json

KEY = "sk-secret-123"


def fake_http(routes):
    seen = []

    def http(url, headers):
        seen.append((url, headers))
        for frag, body in routes.items():
            if frag in url:
                if isinstance(body, Exception):
                    raise body
                return body if isinstance(body, str) else json.dumps(body)
        raise AssertionError(f"unexpected url {url}")

    http.seen = seen
    return http


def test_open_meteo_history_monthly():
    days = [f"2024-06-{d:02d}" for d in range(1, 31)] + [f"2024-07-{d:02d}" for d in range(1, 32)]
    http = fake_http(
        {
            "geocoding-api": {
                "results": [
                    {
                        "latitude": 30.27,
                        "longitude": -97.74,
                        "name": "Austin",
                        "country": "United States",
                    }
                ]
            },
            "archive-api": {
                "daily": {
                    "time": days,
                    "temperature_2m_max": [30.0] * 61,
                    "temperature_2m_min": [20.0] * 61,
                    "precipitation_sum": [2.0, 0.0] * 30 + [5.0],
                    "wind_speed_10m_max": [10.0] * 61,
                }
            },
        }
    )
    data = build_connector("open_meteo", http=http).fetch(place="Austin", years=1)
    assert list(data.frame["month"]) == ["2024-06", "2024-07"]
    assert data.frame["rainy_days"].tolist() == [15, 16]
    assert "Austin" in data.name and not any("apikey" in u for u, _ in http.seen)


def test_keys_required_and_scrubbed():
    with pytest.raises(ConnectorError, match="FRED_API_KEY"):
        build_connector("fred")
    http = fake_http({"stlouisfed": RuntimeError(f"HTTP 500 for ...&api_key={KEY}")})
    with pytest.raises(ConnectorError) as e:
        build_connector("fred", api_key=KEY, http=http).fetch("FEDFUNDS")
    assert KEY not in str(e.value) and "***" in str(e.value)
    assert KEY not in repr(build_connector("fred", api_key=KEY))


def test_fred_and_alpha_vantage_parse():
    fred = build_connector(
        "fred",
        api_key=KEY,
        http=fake_http(
            {
                "stlouisfed": {
                    "observations": [
                        {"date": "2024-01-01", "value": "5.33"},
                        {"date": "2024-02-01", "value": "."},
                    ]
                }
            }
        ),
    )
    assert fred.fetch("FEDFUNDS").frame["fedfunds"].tolist() == [5.33]
    av = build_connector(
        "alpha_vantage",
        api_key=KEY,
        http=fake_http(
            {
                "alphavantage": {
                    "Monthly Adjusted Time Series": {
                        "2024-02-29": {"5. adjusted close": "10", "6. volume": "5"},
                        "2024-01-31": {"5. adjusted close": "9", "6. volume": "4"},
                    }
                }
            }
        ),
    )
    assert av.fetch("ABC").frame["abc_close"].tolist() == [9.0, 10.0]


def test_url_connector_csv_json_and_https_only():
    http = fake_http({"a.csv": "date,x\n2024-01-01,1\n", "b.json": {"data": [{"x": 1}]}})
    conn = build_connector("url", api_key=KEY, http=http)
    assert conn.fetch("https://h/a.csv").frame["x"].tolist() == [1]
    assert conn.fetch("https://h/b.json", records_path="data").frame["x"].tolist() == [1]
    assert http.seen[0][1]["Authorization"] == f"Bearer {KEY}"
    with pytest.raises(ConnectorError, match="https"):
        conn.fetch("http://insecure/a.csv")


def test_to_monthly_aggregation():
    import pandas as pd

    d = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02"],
            "precipitation_mm": [3.0, 0.5],
            "temp_max_c": [10.0, 12.0],
            "temp_min_c": [1.0, 3.0],
        }
    )
    m = to_monthly(d)
    assert m.loc[0, "rainy_days"] == 1 and m.loc[0, "precipitation_mm"] == 3.5


def test_provider_specs_and_requests():
    assert build_provider(None).offline and build_provider("offline").offline
    assert build_provider("ollama:qwen2.5").model == "qwen2.5"
    with pytest.raises(ValueError):
        build_provider("nope")
    sent = {}

    def post(url, headers, body):
        sent.update(url=url, headers=headers, body=body)
        return {"choices": [{"message": {"content": '```json\n{"a": 1}\n```'}}]}

    p = build_provider("openai:gpt-x", api_key=KEY, post=post)
    assert p.complete_json("sys", "user") == {"a": 1}
    assert sent["body"]["response_format"] == {"type": "json_object"}
    assert sent["headers"]["Authorization"] == f"Bearer {KEY}"
    assert KEY not in repr(p)

    def post_anthropic(url, headers, body):
        assert url.endswith("/v1/messages") and headers["x-api-key"] == KEY
        return {"content": [{"type": "text", "text": '{"ok": true}'}]}

    assert build_provider("anthropic", api_key=KEY, post=post_anthropic).complete_json(
        "s", "u"
    ) == {"ok": True}

    def boom(url, headers, body):
        raise RuntimeError(f"401 bad key {KEY}")

    with pytest.raises(ProviderError) as e:
        build_provider("openai:gpt-x", api_key=KEY, post=boom).complete("s", "u")
    assert KEY not in str(e.value)


def test_parse_json_tolerates_chatter():
    assert parse_json('Sure! Here it is: {"x": [1, 2]} hope that helps') == {"x": [1, 2]}
