"""Tests with a fake model, so they run without Ollama.

They check the parts that matter most in a multi-agent system:
the rule checks, the parallel fan-out, and that failures are handled
(fallbacks, retries, never crashing the whole run).
"""
import itertools
import json

import pytest

import agents.graph as graph
from agents.checks import check_listing, normalize_listing
from agents.llm import LLMError

PRODUCT = {"name": "Silver Crescent Ring", "material": "sterling silver (925)", "price": 45}

GOOD = {
    "title": "Hammered Sterling Silver Crescent Moon Ring, Handmade Celestial Ring",
    "description": " ".join(["Handmade sterling silver crescent ring."] * 15),
    "tags": [f"tag {i}" for i in range(13)],
}


def fake_llm(responses):
    """Return a fake chat_json that answers by prompt type."""
    def _fake(prompt, system="", temperature=0.7):
        if "You plan" in prompt:
            return responses["plan"]()
        if "Write an Etsy listing" in prompt:
            return responses["writer"]()
        return responses["judge"]()
    return _fake


def test_good_listing_passes_checks():
    assert check_listing(normalize_listing(GOOD), PRODUCT) == []


def test_checks_catch_common_mistakes():
    bad = normalize_listing({"title": "x" * 150, "description": "Only $99 today",
                             "tags": "a, a, b"})
    problems = " | ".join(check_listing(bad, PRODUCT))
    for expected in ["140", "words", "exactly 13", "duplicate", "$99", "material"]:
        assert expected in problems


def test_happy_path_parallel_writers(monkeypatch):
    monkeypatch.setattr(graph, "chat_json", fake_llm({
        "plan": lambda: {"audience": "gift buyers", "angles": ["a", "b", "c"], "keywords": []},
        "writer": lambda: GOOD,
        "judge": lambda: {"score": 9, "reason": "great"},
    }))
    result = graph.build_graph().invoke({"product": PRODUCT})["result"]
    assert result["status"] == "approved"
    assert result["rounds"] == 1
    assert result["failures"] == []


def test_planner_failure_uses_fallback_plan(monkeypatch):
    def broken_plan():
        raise LLMError("bad json")
    monkeypatch.setattr(graph, "chat_json", fake_llm({
        "plan": broken_plan,
        "writer": lambda: GOOD,
        "judge": lambda: {"score": 9, "reason": "ok"},
    }))
    result = graph.build_graph().invoke({"product": PRODUCT})["result"]
    assert result["status"] == "approved"
    assert any(f["node"] == "planner" for f in result["failures"])


def test_writer_retries_then_succeeds(monkeypatch):
    calls = itertools.count()

    def flaky_writer():
        if next(calls) % 2 == 0:
            raise LLMError("timeout")
        return GOOD
    monkeypatch.setattr(graph, "chat_json", fake_llm({
        "plan": lambda: {"angles": ["a", "b", "c"]},
        "writer": flaky_writer,
        "judge": lambda: {"score": 8, "reason": "ok"},
    }))
    result = graph.build_graph().invoke({"product": PRODUCT})["result"]
    assert result["status"] == "approved"
    assert result["best"]["attempts"] >= 1


def test_everything_fails_but_run_finishes(monkeypatch):
    def always_fail():
        raise LLMError("model down")
    monkeypatch.setattr(graph, "chat_json", fake_llm({
        "plan": always_fail, "writer": always_fail, "judge": always_fail,
    }))
    result = graph.build_graph().invoke({"product": PRODUCT})["result"]
    assert result["status"] == "failed"
    assert result["rounds"] == graph.MAX_ROUNDS
    json.dumps(result)  # result must stay serializable for logging


def test_rule_breaking_draft_triggers_revision(monkeypatch):
    bad = {**GOOD, "tags": ["only", "three", "tags"]}
    monkeypatch.setattr(graph, "chat_json", fake_llm({
        "plan": lambda: {"angles": ["a", "b", "c"]},
        "writer": lambda: bad,
        "judge": lambda: {"score": 10, "reason": "sounds nice"},
    }))
    result = graph.build_graph().invoke({"product": PRODUCT})["result"]
    assert result["status"] == "needs_human_review"
    assert result["rounds"] == graph.MAX_ROUNDS


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
