from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from collections.abc import Callable

from ..data import LoadedData

# http(url, headers) -> response body as text. Injected so tests never hit the network.
Http = Callable[[str, dict], str]


class ConnectorError(RuntimeError):
    pass


def http_get(url: str, headers: dict | None = None, timeout: float = 30) -> str:
    req = urllib.request.Request(
        url, headers={"User-Agent": "future-possibility-machine/0.1", **(headers or {})}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - https URLs only
        return resp.read().decode("utf-8")


class Connector:
    name = "base"
    label = "Base connector"
    key_env: str | None = None  # environment variable holding the API key
    key_required = False

    def __init__(self, api_key: str | None = None, http: Http | None = None):
        self._key = api_key or (os.environ.get(self.key_env) if self.key_env else None)
        self._http = http or (lambda url, headers: http_get(url, headers))
        if self.key_required and not self._key:
            raise ConnectorError(
                f"{self.label} needs an API key: pass api_key or set {self.key_env}."
            )

    def __repr__(self) -> str:  # never show the key
        return f"{type(self).__name__}(key={'set' if self._key else 'none'})"

    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "***") if self._key else text

    def get(self, base: str, params: dict | None = None, headers: dict | None = None) -> str:
        url = base + ("?" + urllib.parse.urlencode(params) if params else "")
        if not url.startswith("https://"):
            raise ConnectorError("only https URLs are allowed")
        try:
            return self._http(url, headers or {})
        except Exception as e:  # noqa: BLE001 - re-raised without the key
            raise ConnectorError(self._scrub(f"{self.label} request failed: {e}")) from None

    def get_json(self, base: str, params: dict | None = None, headers: dict | None = None):
        body = self.get(base, params, headers)
        try:
            return json.loads(body)
        except json.JSONDecodeError as e:
            raise ConnectorError(f"{self.label} returned invalid JSON") from e

    def fetch(self, **params) -> LoadedData:
        raise NotImplementedError

    def describe(self, **params) -> str:
        """A short, key-free description used as the data source name."""
        shown = ", ".join(f"{k}={v}" for k, v in params.items() if "key" not in k.lower())
        return f"{self.label} ({shown})" if shown else self.label
