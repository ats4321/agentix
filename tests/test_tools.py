import types

import pytest

from agentix.tools import TOOL_REGISTRY
from agentix.tools.base import ToolError
from agentix.tools.files import list_dir, read_file, write_file
from agentix.tools.python import run_python
from agentix.tools.shell import run_shell
from agentix.tools import web


def test_registry_has_all_tools():
    assert {"shell", "web_search", "read_file", "write_file", "list_dir", "run_python"} <= set(
        TOOL_REGISTRY
    )


def test_shell_runs_command():
    assert "hello" in run_shell("echo hello")


def test_shell_blocks_dangerous():
    for cmd in ["rm -rf /", "sudo reboot", "mkfs.ext4 /dev/sda"]:
        with pytest.raises(ToolError):
            run_shell(cmd)


def test_shell_truncates(monkeypatch):
    def fake_run(*a, **k):
        return types.SimpleNamespace(stdout="x" * 5000, stderr="")

    monkeypatch.setattr("agentix.tools.shell.subprocess.run", fake_run)
    out = run_shell("whatever")
    assert out.endswith("[truncated]")
    assert len(out) < 5000


def test_read_write_file(tmp_path):
    f = tmp_path / "sub" / "a.txt"
    msg = write_file(str(f), "content here")
    assert f.read_text() == "content here"
    assert "12 chars" in msg
    assert read_file(str(f)) == "content here"


def test_read_file_too_large(tmp_path):
    f = tmp_path / "big.txt"
    f.write_text("x" * (51 * 1024))
    with pytest.raises(ToolError, match="too large"):
        read_file(str(f))


def test_list_dir(tmp_path):
    (tmp_path / "d1").mkdir()
    (tmp_path / "d1" / "f.txt").write_text("hi")
    tree = list_dir(str(tmp_path))
    assert "d1/" in tree
    assert "f.txt" in tree


def test_run_python():
    assert "4" in run_python("print(2 + 2)")


def test_web_search_api(monkeypatch):
    class FakeResp:
        def json(self):
            return {
                "RelatedTopics": [
                    {"Text": "Python programming", "FirstURL": "https://python.org"}
                ]
            }

    monkeypatch.setattr(web.httpx, "get", lambda *a, **k: FakeResp())
    out = web.web_search("python")
    assert "python.org" in out
    assert "Python programming" in out


def test_web_search_html_fallback(monkeypatch):
    html = """
    <div class="result">
      <a class="result__a" href="https://example.com">Example</a>
      <div class="result__snippet">a snippet</div>
    </div>
    """

    class FakeResp:
        def __init__(self, text="", data=None):
            self.text = text
            self._data = data or {}

        def json(self):
            return self._data

    calls = {"n": 0}

    def fake_get(url, *a, **k):
        calls["n"] += 1
        if "api.duckduckgo" in url:
            return FakeResp(data={"RelatedTopics": []})
        return FakeResp(text=html)

    monkeypatch.setattr(web.httpx, "get", fake_get)
    out = web.web_search("example")
    assert "example.com" in out
    assert "a snippet" in out
