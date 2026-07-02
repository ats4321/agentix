import numpy as np
import pytest

import agentix.agent as agent_mod
from agentix.agent import Agent, extract_json
from agentix.memory import LongTermMemory


def test_extract_json_plain():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_fenced():
    text = 'Sure!\n```json\n{"action": "shell", "args": {"command": "ls"}}\n```'
    assert extract_json(text)["action"] == "shell"


def test_extract_json_embedded():
    text = 'Here is my answer: {"thought": "ok", "final_answer": "done"} hope that helps'
    assert extract_json(text)["final_answer"] == "done"


def test_extract_json_nested_braces():
    text = '{"thought": "t", "args": {"code": "print({1:2})"}}'
    assert extract_json(text)["args"]["code"] == "print({1:2})"


def test_extract_json_malformed():
    assert extract_json("not json at all") is None


def _agent(tmp_path, monkeypatch, responses):
    """Build an Agent whose LLM returns the queued responses in order."""
    queue = iter(responses)

    def fake_stream(messages, model=None):
        return iter([next(queue)])

    monkeypatch.setattr(agent_mod, "stream_response", fake_stream)
    monkeypatch.setattr(agent_mod, "get_embedding", lambda text, model=None: np.zeros(3, dtype=np.float32))
    ltm = LongTermMemory(tmp_path / "m.db")
    return Agent(model="test", long_term=ltm)


def test_tool_dispatch(tmp_path, monkeypatch):
    agent = _agent(
        tmp_path,
        monkeypatch,
        [
            '{"thought": "compute", "action": "run_python", "args": {"code": "print(2+2)"}}',
            '{"thought": "done", "final_answer": "The answer is 4"}',
        ],
    )
    answer = agent.run("what is 2+2?")
    assert answer == "The answer is 4"
    # observation from the tool made it into short-term memory
    assert any("4" in m["content"] for m in agent.short.get())


def test_unknown_tool(tmp_path, monkeypatch):
    agent = _agent(
        tmp_path,
        monkeypatch,
        [
            '{"thought": "t", "action": "nope", "args": {}}',
            '{"thought": "done", "final_answer": "handled"}',
        ],
    )
    assert agent.run("x") == "handled"
    assert any("unknown tool" in m["content"] for m in agent.short.get())


def test_malformed_retry_then_recover(tmp_path, monkeypatch):
    agent = _agent(
        tmp_path,
        monkeypatch,
        [
            "garbage response",
            '{"thought": "ok now", "final_answer": "recovered"}',
        ],
    )
    assert agent.run("x") == "recovered"


def test_two_malformed_surfaces_raw(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch, ["garbage 1", "garbage 2"])
    assert agent.run("x") == "garbage 2"
