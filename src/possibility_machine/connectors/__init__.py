"""Live and historical data connectors.

Each connector returns a ``LoadedData`` table that goes through the same
profiling as an uploaded file. API keys come from the caller or an environment
variable, and they are scrubbed from every error message. Reports never include
them.

    open_meteo        weather history and 16-day forecast (free, no key needed)
    openweathermap    5-day forecast (key: OPENWEATHERMAP_API_KEY)
    fred              US economic series such as rates and CPI (key: FRED_API_KEY)
    alpha_vantage     stock prices (key: ALPHAVANTAGE_API_KEY)
    url               any CSV or JSON URL, optional bearer token
"""

from __future__ import annotations

from .base import Connector, ConnectorError, http_get
from .finance import AlphaVantage, Fred
from .generic import UrlConnector
from .weather import OpenMeteo, OpenWeatherMap

CONNECTORS: dict[str, type[Connector]] = {
    c.name: c for c in (OpenMeteo, OpenWeatherMap, Fred, AlphaVantage, UrlConnector)
}


def build_connector(name: str, api_key: str | None = None, http=None) -> Connector:
    if name not in CONNECTORS:
        raise ValueError(f"unknown connector {name!r}; choose from {sorted(CONNECTORS)}")
    return CONNECTORS[name](api_key=api_key, http=http)


__all__ = ["CONNECTORS", "Connector", "ConnectorError", "build_connector", "http_get"]
