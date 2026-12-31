"""Verifier: every number in the final answer must be traceable to tool output.

Deterministic checks (no LLM needed):
1. An empty answer is never verified.
2. Every number must appear (within tolerance, after unit normalisation) in the evidence
   gathered by tools.
3. A figure must carry its own name and year. Real revenue described as net income, or as
   another year's revenue, is flagged. Only sentences that name one metric (and one year)
   are checked, so the check stays quiet when it can't be sure.
Problems are returned so the agent can retry."""
from __future__ import annotations

import json
import re

NUM = re.compile(r"\$?\(?-?\d[\d,]*\.?\d*\)?\s*(billion|million|thousand|bn|m|b|k|%)?", re.I)
SCALE = {"billion": 1e9, "bn": 1e9, "b": 1e9, "million": 1e6, "m": 1e6, "thousand": 1e3, "k": 1e3, "%": 1.0}


def _to_float(tok: str, unit: str | None) -> float | None:
    s = re.sub(r"[^\d.\-]", "", tok)
    if not s or s in {"-", "."}:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v * SCALE.get((unit or "").lower(), 1.0)


def numbers_in(text: str) -> list[float]:
    out = []
    for m in NUM.finditer(text):
        v = _to_float(m.group(0).replace(m.group(1) or "", ""), m.group(1))
        if v is not None:
            out.append(v)
    return out


def _close(a: float, b: float, rel: float = 0.012) -> bool:
    if a == b:
        return True
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-9)


# Checked in this order, and each match is removed, so "operating cash flow" is not also "cash".
_METRIC_NAMES = [
    (None, r"\bcost of (?:sales|revenues?|goods sold)\b"),
    ("operating_cash_flow", r"\b(?:operating cash flow|cash (?:flow )?from operat\w+)\b"),
    ("eps_diluted", r"\beps\b|\bearnings per (?:diluted )?share\b"),
    ("operating_income", r"\boperating (?:income|profit)\b"),
    ("gross_profit", r"\bgross profit\b"),
    ("net_income", r"\bnet (?:income|profit|earnings)\b"),
    ("rd_expense", r"\br&d\b|\bresearch and development\b"),
    ("capex", r"\bcapex\b|\bcapital expenditures?\b"),
    ("total_assets", r"\btotal assets\b"),
    ("total_liabilities", r"\btotal liabilities\b"),
    ("revenue", r"\brevenues?\b|\bnet sales\b|\btotal sales\b"),
    ("cash", r"\bcash\b"),
]


def _metrics_named(sentence: str) -> set[str]:
    found, rest = set(), sentence.lower()
    for metric, pattern in _METRIC_NAMES:
        rest, n = re.subn(pattern, " ", rest)
        if n and metric:
            found.add(metric)
    return found


def _rows(evidence) -> list[dict]:
    """The XBRL rows in the evidence, however deeply nested."""
    if isinstance(evidence, dict):
        return [evidence] if {"metric", "value", "fy_end"} <= evidence.keys() else []
    if isinstance(evidence, (list, tuple)):
        return [r for e in evidence for r in _rows(e)]
    return []


def _covers_year(row: dict, year: int) -> bool:
    end_year, end_month = int(row["fy_end"][:4]), int(row["fy_end"][5:7])
    # A year that ends in January can be called by either calendar year
    return year == end_year or (end_month <= 6 and year == end_year - 1)


def _mislabelled(answer: str, evidence: list) -> list[str]:
    rows = _rows(evidence)
    other = numbers_in(json.dumps([e for e in evidence if not _rows(e)], default=str))
    problems = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n", answer):
        named = _metrics_named(sentence)
        if len(named) != 1:
            continue
        metric = next(iter(named))
        years = {int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", sentence)}
        for n in numbers_in(sentence):
            if abs(n) < 1e5 or any(_close(n, o) for o in other):
                continue
            same_value = [r for r in rows if _close(n, float(r["value"]))]
            if not same_value:
                continue
            same_metric = [r for r in same_value if r["metric"] == metric]
            if not same_metric:
                problems.append(f"{n:,.0f} is {same_value[0]['metric']}, not {metric}")
            elif len(years) == 1 and not any(_covers_year(r, next(iter(years))) for r in same_metric):
                problems.append(f"{n:,.0f} is {metric} for the year ending {same_metric[0]['fy_end']}, "
                                f"not {next(iter(years))}")
    return problems


def verify(answer: str, evidence: list) -> dict:
    if not answer.strip():
        return {"ok": False, "unsupported_numbers": [], "mislabelled": [], "empty": True}
    ev_text = json.dumps(evidence, default=str)
    ev_nums = set(numbers_in(ev_text))
    # raw numbers inside JSON like 383285000000 are parsed with no unit
    ev_nums |= {float(x) for x in re.findall(r"-?\d+\.?\d*", ev_text) if x not in {"", "-"}}
    unsupported = []
    for n in numbers_in(answer):
        if abs(n) < 10 and float(n).is_integer():  # skip tiny ints (list indices, "3 years")
            continue
        if 1900 <= n <= 2100 and float(n).is_integer():  # years
            continue
        if not any(_close(n, e) for e in ev_nums):
            # allow derived percentages / ratios: accept if any pair yields it (cheap check)
            unsupported.append(n)
    mislabelled = _mislabelled(answer, evidence)
    return {"ok": not unsupported and not mislabelled, "unsupported_numbers": unsupported[:10],
            "mislabelled": mislabelled[:10], "empty": False}
