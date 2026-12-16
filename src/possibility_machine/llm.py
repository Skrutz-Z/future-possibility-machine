"""LLM providers. All optional: the engine runs fully offline without one.

    offline              deterministic, data-driven heuristics (no model, no key)
    ollama:<model>       a local open-source model through Ollama
    openai:<model>       OpenAI or any OpenAI-compatible server (Groq, Together, vLLM,
                         LM Studio...) via base_url
    anthropic:<model>    Anthropic's Messages API

Providers are rebuilt from a plain config dict inside each agent's process, so
no client, connection or conversation state is shared between agents.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Callable

# post(url, headers, body_dict) -> response dict. Injected in tests.
Post = Callable[[str, dict, dict], dict]


class ProviderError(RuntimeError):
    pass


def http_post(url: str, headers: dict, body: dict, timeout: float = 120) -> dict:
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read())


def parse_json(text: str) -> dict:
    """Parse a JSON object from model output, tolerating code fences and chatter."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


class Provider:
    name = "base"
    offline = False

    def __init__(
        self,
        model: str = "",
        api_key: str | None = None,
        base_url: str | None = None,
        post: Post | None = None,
        temperature: float = 0.0,
    ):
        self.model, self._key, self.base_url = model, api_key, base_url
        self._post = post or http_post
        self.temperature = temperature

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r}, key={'set' if self._key else 'none'})"

    @property
    def label(self) -> str:
        return f"{self.name}:{self.model}" if self.model else self.name

    def config(self) -> dict:
        """Everything needed to rebuild this provider in another process."""
        return {
            "name": self.name,
            "model": self.model,
            "api_key": self._key,
            "base_url": self.base_url,
            "temperature": self.temperature,
        }

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        raise NotImplementedError

    def complete_json(self, system: str, user: str) -> dict:
        """ONE call. No retry, so an agent never sees its own earlier output."""
        text = self.complete(system, user, json_mode=True)
        try:
            return parse_json(text)
        except (json.JSONDecodeError, ValueError) as e:
            raise ProviderError(f"{self.label} did not return valid JSON") from e

    def _call(self, url: str, headers: dict, body: dict) -> dict:
        try:
            return self._post(url, headers, body)
        except Exception as e:  # noqa: BLE001
            msg = str(e).replace(self._key, "***") if self._key else str(e)
            raise ProviderError(f"{self.label} request failed: {msg}") from None


class OfflineProvider(Provider):
    name = "offline"
    offline = True

    def complete(self, system, user, json_mode=False):
        raise ProviderError("the offline provider has no language model")


class OllamaProvider(Provider):
    name = "ollama"

    def __init__(self, model: str = "llama3.1", **kw):
        kw.setdefault("base_url", os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
        super().__init__(model, **kw)

    def complete(self, system, user, json_mode=False):
        body = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": self.temperature},
        }
        if json_mode:
            body["format"] = "json"
        return self._call(f"{self.base_url.rstrip('/')}/api/chat", {}, body)["message"]["content"]


class OpenAICompatibleProvider(Provider):
    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini", **kw):
        kw.setdefault("api_key", os.environ.get("OPENAI_API_KEY"))
        kw.setdefault("base_url", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
        super().__init__(model, **kw)

    def complete(self, system, user, json_mode=False):
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        res = self._call(f"{self.base_url.rstrip('/')}/chat/completions", headers, body)
        return res["choices"][0]["message"]["content"]


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(self, model: str | None = None, **kw):
        kw.setdefault("api_key", os.environ.get("ANTHROPIC_API_KEY"))
        kw.setdefault("base_url", "https://api.anthropic.com")
        super().__init__(model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"), **kw)

    def complete(self, system, user, json_mode=False):
        if not self._key:
            raise ProviderError("set ANTHROPIC_API_KEY or pass api_key")
        body = {
            "model": self.model,
            "max_tokens": 2500,
            "temperature": self.temperature,
            "system": system + ("\nRespond with one JSON object only." if json_mode else ""),
            "messages": [{"role": "user", "content": user}],
        }
        headers = {"x-api-key": self._key, "anthropic-version": "2023-06-01"}
        res = self._call(f"{self.base_url.rstrip('/')}/v1/messages", headers, body)
        return "".join(b.get("text", "") for b in res["content"] if b.get("type") == "text")


PROVIDERS: dict[str, type[Provider]] = {
    p.name: p
    for p in (OfflineProvider, OllamaProvider, OpenAICompatibleProvider, AnthropicProvider)
}


def build_provider(spec: str | dict | Provider | None = None, **kw) -> Provider:
    """``"offline"``, ``"ollama:llama3.1"``, ``"openai:gpt-4o-mini"``, a config dict, or None."""
    if isinstance(spec, Provider):
        return spec
    if spec is None:
        return OfflineProvider()
    if isinstance(spec, dict):
        cfg = dict(spec)
        name = cfg.pop("name")
        return PROVIDERS[name](**{k: v for k, v in cfg.items() if v is not None and v != ""})
    name, _, model = spec.partition(":")
    if name not in PROVIDERS:
        raise ValueError(f"unknown provider {name!r}; choose from {sorted(PROVIDERS)}")
    if name == "offline":
        return OfflineProvider()
    return (
        PROVIDERS[name](model or None, **kw)
        if name == "anthropic"
        else PROVIDERS[name](model, **kw)
        if model
        else PROVIDERS[name](**kw)
    )
