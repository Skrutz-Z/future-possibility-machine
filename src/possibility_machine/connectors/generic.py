from __future__ import annotations

import io
import json

import pandas as pd

from ..data import LoadedData
from .base import Connector, ConnectorError


class UrlConnector(Connector):
    """Any HTTPS endpoint returning CSV or JSON. With a key, it is sent as a bearer token
    (or in the header named by ``key_header``)."""

    name = "url"
    label = "URL data"
    key_env = "DATA_URL_API_KEY"

    def fetch(
        self, url: str, key_header: str = "Authorization", records_path: str | None = None
    ) -> LoadedData:
        headers = {}
        if self._key:
            headers[key_header] = (
                f"Bearer {self._key}" if key_header == "Authorization" else self._key
            )
        body = self.get(url, headers=headers)
        name = url.split("?")[0].rstrip("/").rsplit("/", 1)[-1] or "url data"
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            try:
                return LoadedData(name, frame=pd.read_csv(io.StringIO(body)))
            except Exception as e:  # noqa: BLE001
                raise ConnectorError("response is neither JSON nor CSV") from e
        for part in (records_path or "").split(".") if records_path else []:
            data = data[part]
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return LoadedData(name, frame=pd.DataFrame(data))
        if isinstance(data, dict) and all(isinstance(v, list) for v in data.values()):
            return LoadedData(name, frame=pd.DataFrame(data))
        return LoadedData(name, text=json.dumps(data, indent=1)[:20000])
