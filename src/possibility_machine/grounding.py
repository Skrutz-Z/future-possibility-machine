"""Grounding checks: the anti-hallucination gate between an agent and the report.

A finding or action survives only if
1. it cites at least one evidence ID that the agent was actually shown, and
2. every significant number in its text appears in the evidence it cites
   (allowing rounding, sign, %, $, k/M suffixes and thousands separators).

Anything else is removed and listed under ``dropped`` with the reason, so a
reader can see what the model tried to say and why it was not trusted.
"""

from __future__ import annotations

import re

from .models import Action, Evidence, Finding

_NUM = re.compile(
    r"(?<![\w.])[-+−]?\$?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(%|percent|k\b|m\b|bn\b|"
    r"million|billion|thousand)?",
    re.IGNORECASE,
)
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "bn": 1e9, "billion": 1e9}
_IDS = re.compile(r"\b[SDCK]\d+(?:\.[\w-]+)+\b|\b[SDCK]\d+\b")
TYPES = ("prevent", "mitigate", "monitor", "contingency")


def _numbers(text: str) -> list[tuple[float, bool]]:
    """(value, has_unit) pairs; has_unit means %, $ or a scale word was attached."""
    text = _IDS.sub(" ", text)  # evidence IDs like K2.revenue are not claims
    out = []
    for m in _NUM.finditer(text):
        whole, frac, unit = m.group(1), m.group(2), (m.group(3) or "").lower()
        value = float(whole.replace(",", "") + (f".{frac}" if frac else ""))
        value *= _SCALE.get(unit, 1)
        out.append((value, bool(unit) or "$" in m.group(0)))
    return out


def numbers(text: str) -> list[float]:
    return [v for v, _ in _numbers(text)]


def _significant(x: float, has_unit: bool) -> bool:
    """Plain small whole numbers (counts, months, priorities) are not checked;
    anything with %, $ or a scale ("12%", "$5", "3 million") always is."""
    return has_unit or not (x == int(x) and abs(x) <= 12)


def _matches(x: float, allowed: list[float]) -> bool:
    for a in allowed:
        a = abs(a)
        if abs(x - a) <= max(0.051, 0.006 * a):  # rounding to 1 decimal or ~0.5%
            return True
        if a >= 1000 and abs(x - a) / a <= 0.05 and len(str(int(x)).rstrip("0")) <= 2:
            return True  # "about 270,000" for 266,000: coarse rounding of a large figure
    return False


def ungrounded_numbers(text: str, cited: list[Evidence]) -> list[float]:
    allowed = [abs(n) for e in cited for n in numbers(e.text)]
    return [
        n for n, unit in _numbers(text) if _significant(n, unit) and not _matches(abs(n), allowed)
    ]


def _check(text: str, ids, pack: dict[str, Evidence]):
    ids = [str(i) for i in (ids or [])]
    valid = [i for i in ids if i in pack]
    if not valid:
        return None, "cites no evidence the agent was given"
    bad = ungrounded_numbers(text, [pack[i] for i in valid])
    if bad:
        return None, f"numbers not found in cited evidence: {', '.join(map(str, bad))}"
    return valid, None


def ground(raw: dict, pack: dict[str, Evidence]) -> tuple[list[Finding], list[Action], list[dict]]:
    findings, actions, dropped = [], [], []
    for f in raw.get("findings", []) or []:
        text = str(f.get("statement", "")).strip()
        valid, why = _check(text, f.get("evidence"), pack)
        if why:
            dropped.append({"kind": "finding", "text": text, "reason": why})
            continue
        sev = int(f.get("severity", 3)) if str(f.get("severity", "3")).isdigit() else 3
        findings.append(Finding(text, valid, min(max(sev, 1), 5)))
    for a in raw.get("actions", []) or []:
        text = str(a.get("action", "")).strip()
        kind = str(a.get("type", "")).lower()
        if kind not in TYPES:
            dropped.append({"kind": "action", "text": text, "reason": f"unknown type {kind!r}"})
            continue
        valid, why = _check(text, a.get("evidence"), pack)
        if why:
            dropped.append({"kind": "action", "text": text, "reason": why})
            continue
        pr = int(a.get("priority", 2)) if str(a.get("priority", "2")).isdigit() else 2
        actions.append(Action(text, kind, min(max(pr, 1), 3), valid))
    return findings, actions, dropped
