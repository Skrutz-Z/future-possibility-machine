from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from ..data import LoadedData
from .base import Connector, ConnectorError

DAILY = "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max"


def to_monthly(daily: pd.DataFrame) -> pd.DataFrame:
    """Monthly weather that joins cleanly with monthly business data."""
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    g = d.groupby(d["date"].dt.to_period("M"))
    out = pd.DataFrame(
        {
            "month": [str(p) for p in g.size().index],
            "precipitation_mm": g["precipitation_mm"].sum().round(1).values,
            "rainy_days": g["precipitation_mm"].apply(lambda s: int((s >= 1.0).sum())).values,
            "temp_max_c": g["temp_max_c"].mean().round(1).values,
            "temp_min_c": g["temp_min_c"].mean().round(1).values,
        }
    )
    if "wind_max_kmh" in d:
        out["wind_max_kmh"] = g["wind_max_kmh"].max().round(1).values
    return out


class OpenMeteo(Connector):
    """Open-Meteo (https://open-meteo.com): free for non-commercial use with no key.
    A commercial key, if given, switches to the customer endpoints."""

    name = "open_meteo"
    label = "Open-Meteo weather"
    key_env = "OPEN_METEO_API_KEY"

    def _host(self, kind: str) -> str:
        prefix = "customer-" if self._key else ""
        return {
            "archive": f"https://{prefix}archive-api.open-meteo.com/v1/archive",
            "forecast": f"https://{prefix}api.open-meteo.com/v1/forecast",
        }[kind]

    def geocode(self, place: str) -> tuple[float, float, str]:
        res = self.get_json(
            "https://geocoding-api.open-meteo.com/v1/search", {"name": place, "count": 1}
        )
        if not res.get("results"):
            raise ConnectorError(f"place not found: {place}")
        r = res["results"][0]
        return r["latitude"], r["longitude"], f"{r['name']}, {r.get('country', '')}".strip(", ")

    def fetch(
        self,
        place: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        mode: str = "history",
        years: int = 3,
        monthly: bool = True,
        today: date | None = None,
    ) -> LoadedData:
        if place:
            latitude, longitude, label = self.geocode(place)
        elif latitude is None or longitude is None:
            raise ConnectorError("give a place name or latitude and longitude")
        else:
            label = f"{latitude:.2f},{longitude:.2f}"
        today = today or date.today()
        params = {"latitude": latitude, "longitude": longitude, "daily": DAILY, "timezone": "auto"}
        if mode == "history":
            params |= {
                "start_date": (today - timedelta(days=365 * years)).isoformat(),
                "end_date": (today - timedelta(days=5)).isoformat(),
            }
            url = self._host("archive")
        elif mode == "forecast":
            params |= {"forecast_days": 16}
            url = self._host("forecast")
        else:
            raise ConnectorError("mode must be 'history' or 'forecast'")
        if self._key:
            params["apikey"] = self._key
        d = self.get_json(url, params)["daily"]
        frame = pd.DataFrame(
            {
                "date": d["time"],
                "temp_max_c": d["temperature_2m_max"],
                "temp_min_c": d["temperature_2m_min"],
                "precipitation_mm": d["precipitation_sum"],
                "wind_max_kmh": d["wind_speed_10m_max"],
            }
        )
        if monthly and mode == "history":
            frame = to_monthly(frame)
        return LoadedData(f"Open-Meteo {mode} for {label}", frame=frame)


class OpenWeatherMap(Connector):
    name = "openweathermap"
    label = "OpenWeatherMap forecast"
    key_env = "OPENWEATHERMAP_API_KEY"
    key_required = True

    def fetch(self, place: str, units: str = "metric") -> LoadedData:
        res = self.get_json(
            "https://api.openweathermap.org/data/2.5/forecast",
            {"q": place, "appid": self._key, "units": units},
        )
        rows = [
            {
                "time": i["dt_txt"],
                "temp": i["main"]["temp"],
                "rain_mm": i.get("rain", {}).get("3h", 0.0),
                "wind": i["wind"]["speed"],
            }
            for i in res["list"]
        ]
        f = pd.DataFrame(rows)
        f["date"] = pd.to_datetime(f["time"]).dt.date.astype(str)
        daily = (
            f.groupby("date")
            .agg(
                temp_max_c=("temp", "max"),
                temp_min_c=("temp", "min"),
                precipitation_mm=("rain_mm", "sum"),
                wind_max=("wind", "max"),
            )
            .reset_index()
        )
        return LoadedData(f"OpenWeatherMap 5-day forecast for {place}", frame=daily)
