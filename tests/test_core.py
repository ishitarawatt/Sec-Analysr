from types import SimpleNamespace as NS

import pytest

from app.agent import NO_ANSWER, Agent
from app.chunking import chunk_filing
from app.retrieval import HybridIndex
from app.tools import safe_eval
from app.verifier import numbers_in, verify
from evals.metrics import numeric_match, summarize

HTML = """
<html><body>
<div>Item 1A. Risk Factors</div>
<p>Our business depends on supply chain partners in Asia and any disruption could harm results of operations materially.</p>
<p>Competition in the smartphone market is intense and pricing pressure may reduce our gross margin over time.</p>
<div>Item 7. Management's Discussion and Analysis</div>
<p>Total net sales increased 8 percent driven by growth in Services and strong iPhone demand across all geographic segments.</p>
<table><tr><td>Net sales</td><td>$</td><td>383,285</td><td>394,328</td></tr>
<tr><td>Research and development</td><td>$</td><td>29,915</td><td>26,251</td></tr></table>
</body></html>
"""


def _chunks():
    return chunk_filing(HTML, ticker="AAPL", form="10-K", period="2023-09-30", url="http://x")


def test_chunking_tracks_sections_and_tables():
    cs = _chunks()
    assert any("Risk Factors" in c.section for c in cs)
    assert any("MD&A" in c.section for c in cs)
    assert any(c.kind == "table" and "383,285" in c.text for c in cs)


def test_hybrid_search_filters_and_ranks():
    idx = HybridIndex()
    idx.build(_chunks())
    hits = idx.search("supply chain disruption risk", k=3, ticker="AAPL")
    assert hits and "supply chain" in hits[0]["text"].lower()
    assert idx.search("anything", ticker="MSFT") == []


def test_calculator_is_safe():
    assert safe_eval("(110-100)/100*100") == pytest.approx(10.0)
    with pytest.raises(Exception):
        safe_eval("__import__('os').system('echo hi')")


def test_numbers_units():
    assert 383.3e9 in [round(n, -8) for n in numbers_in("revenue was $383.3 billion")] or \
        any(abs(n - 383.3e9) < 1e6 for n in numbers_in("revenue was $383.3 billion"))


def test_verifier_flags_unsupported_numbers():
    evidence = [{"value": 383285000000}]
    assert verify("Revenue was $383.3 billion.", evidence)["ok"]
    bad = verify("Revenue was $999.9 billion.", evidence)
    assert not bad["ok"] and bad["unsupported_numbers"]


def test_numeric_match_and_summary():
    assert numeric_match("It was $383.3 billion", 383285000000)
    assert not numeric_match("It was $500 billion", 383285000000)
    assert numeric_match("changed by 12.3%", 12.31)
    s = summarize([
        {"type": "point", "correct": True, "verified": True, "latency_s": 1.0},
        {"type": "point", "correct": False, "verified": False, "latency_s": 2.0},
    ])
    assert s["numeric_accuracy"] == 0.5 and s["hallucination_rate"] == 0.5


def test_verifier_flags_a_real_number_with_the_wrong_name_or_year():
    rows = [{"metric": "revenue", "value": 383285000000, "fy_end": "2023-09-30"},
            {"metric": "revenue", "value": 394328000000, "fy_end": "2022-09-24"},
            {"metric": "net_income", "value": 96995000000, "fy_end": "2023-09-30"}]
    ok = ["Revenue was $383.3 billion in fiscal 2023.", "Net sales were $383.3 billion and net income was $97.0 billion.",
          "Revenue fell from $394.3 billion in 2022 to $383.3 billion in 2023.", "In 2023 it was $383.3 billion."]
    wrong = ["Net income was $383.3 billion in fiscal 2023.", "Revenue was $394.3 billion in 2023.",
             "Revenue was $97.0 billion."]
    for a in ok:
        assert verify(a, [rows])["ok"], a
    for a in wrong:
        assert verify(a, [rows])["mislabelled"], a
    # Many companies call the year that ends in January by the earlier year
    january = [{"metric": "revenue", "value": 107412000000, "fy_end": "2024-02-03"}]
    assert verify("Revenue was $107.4 billion in fiscal 2023.", [january])["ok"]


def _agent(replies):
    """An agent whose model gives these replies in order, then repeats the last one."""
    calls = []

    def create(**kw):
        calls.append(kw)
        return replies[min(len(calls), len(replies)) - 1]
    agent = Agent(HybridIndex())
    agent._client = NS(messages=NS(create=create))
    return agent, calls


def test_running_out_of_steps_is_never_a_verified_empty_answer():
    tool = NS(content=[NS(type="tool_use", name="calculator", input={"expression": "20*2"}, id="t1")])
    stuck, calls = _agent([tool])
    r = stuck.answer("What was AAPL revenue in 2023?")
    assert r["answer"] == NO_ANSWER and r["verified"] is False
    assert calls[-1]["tool_choice"] == {"type": "none"}
    roles = [m["role"] for m in calls[-1]["messages"]]
    assert all(a != b for a, b in zip(roles, roles[1:]))

    text = NS(content=[NS(type="text", text="The result is 40.")])
    recovers, _ = _agent([tool] * 6 + [text])
    r = recovers.answer("What is 20 times 2?")
    assert r["answer"] == "The result is 40." and r["verified"] is True
