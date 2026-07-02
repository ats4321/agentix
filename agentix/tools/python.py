"""Execute Python snippets.

NOTE: This is NOT sandboxed beyond a 15s timeout. Code runs with the same
privileges as agentix itself. Only use with models/tasks you trust.
"""
import subprocess

from .base import Tool, register


def run_python(code: str) -> str:
    result = subprocess.run(
        ["python3", "-c", code], capture_output=True, text=True, timeout=15
    )
    out = (result.stdout or "") + (result.stderr or "")
    return out or "(no output)"


register(
    Tool(
        name="run_python",
        description="Execute Python code and return the output. Use for calculations, data processing, analysis.",
        args_schema={"code": {"type": "string", "description": "Python code to execute"}},
        fn=run_python,
    )
)
