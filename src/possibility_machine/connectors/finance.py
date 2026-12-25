from __future__ import annotations

import pandas as pd

from ..data import LoadedData
from .base import Connector, ConnectorError


class Fred(Connector):
    """Federal Reserve Economic Data, e.g. FEDFUNDS (interest rate), CPIAUCSL (inflation)."""

    name = "fred"
    label = "FRED economic data"
    key_env = "FRED_API_KEY"
    key_required = True

    def fetch(self, series_id: str, start: str = "2018-01-01") -> LoadedData:
        res = self.get_json(
            "https://api.stlouisfed.org/fred/series/observations",
            {
                "series_id": series_id,
                "api_key": self._key,
                "file_type": "json",
                "observation_start": start,
            },
        )
        obs = [o for o in res.get("observations", []) if o["value"] not in (".", "")]
        if not obs:
            raise ConnectorError(f"no observations for {series_id}")
        frame = pd.DataFrame(
            {"date": [o["date"] for o in obs], series_id.lower(): [float(o["value"]) for o in obs]}
        )
        return LoadedData(f"FRED {series_id}", frame=frame)


class AlphaVantage(Connector):
    name = "alpha_vantage"
    label = "Alpha Vantage prices"
    key_env = "ALPHAVANTAGE_API_KEY"
    key_required = True

    def fetch(self, symbol: str) -> LoadedData:
        res = self.get_json(
            "https://www.alphavantage.co/query",
            {"function": "TIME_SERIES_MONTHLY_ADJUSTED", "symbol": symbol, "apikey": self._key},
        )
        key = next((k for k in res if "Time Series" in k), None)
        if key is None:
            note = res.get("Note") or res.get("Information") or res.get("Error Message") or ""
            raise ConnectorError(self._scrub(f"Alpha Vantage returned no data. {note}".strip()))
        rows = sorted(res[key].items())
        frame = pd.DataFrame(
            {
                "date": [d for d, _ in rows],
                f"{symbol.lower()}_close": [float(v["5. adjusted close"]) for _, v in rows],
                f"{symbol.lower()}_volume": [float(v["6. volume"]) for _, v in rows],
            }
        )
        return LoadedData(f"Alpha Vantage {symbol} monthly", frame=frame)
