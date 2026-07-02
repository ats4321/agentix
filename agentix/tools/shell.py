"""Run shell commands (with a small blocklist for the obviously catastrophic)."""
import subprocess

from .base import Tool, ToolError, register

BLOCKED = ["rm -rf /", "sudo", "mkfs"]
MAX_LEN = 4000


def run_shell(command: str) -> str:
    for pattern in BLOCKED:
        if pattern in command:
            raise ToolError(f"Blocked command: contains '{pattern}'")
    result = subprocess.run(
        command, shell=True, capture_output=True, text=True, timeout=30
    )
    out = (result.stdout or "") + (result.stderr or "")
    if len(out) > MAX_LEN:
        out = out[:MAX_LEN] + "\n...[truncated]"
    return out or "(no output)"


register(
    Tool(
        name="shell",
        description="Run a shell command and return stdout+stderr. Use for file operations, git, system info.",
        args_schema={"command": {"type": "string", "description": "The shell command to run"}},
        fn=run_shell,
    )
)
