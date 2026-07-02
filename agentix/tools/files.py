"""Read, write, and list files."""
from pathlib import Path

from .base import Tool, ToolError, register

MAX_READ = 50 * 1024  # 50 KB
MAX_DEPTH = 2


def read_file(path: str) -> str:
    p = Path(path).expanduser()
    if not p.exists():
        raise ToolError(f"File not found: {path}")
    if p.stat().st_size > MAX_READ:
        raise ToolError("file too large, use shell with head/tail")
    return p.read_text()


def write_file(path: str, content: str) -> str:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"Wrote {len(content)} chars to {p}"


def list_dir(path: str) -> str:
    p = Path(path).expanduser()
    if not p.exists():
        raise ToolError(f"Path not found: {path}")
    lines = [f"{p}/"]

    def walk(d: Path, depth: int, prefix: str) -> None:
        if depth > MAX_DEPTH:
            return
        try:
            entries = sorted(d.iterdir())
        except (PermissionError, NotADirectoryError):
            return
        for e in entries:
            lines.append(f"{prefix}{e.name}{'/' if e.is_dir() else ''}")
            if e.is_dir():
                walk(e, depth + 1, prefix + "  ")

    walk(p, 1, "  ")
    return "\n".join(lines)


register(
    Tool(
        name="read_file",
        description="Read a file and return its contents. Fails on files over 50KB.",
        args_schema={"path": {"type": "string", "description": "Path to the file"}},
        fn=read_file,
    )
)
register(
    Tool(
        name="write_file",
        description="Write content to a file, creating parent directories as needed.",
        args_schema={
            "path": {"type": "string", "description": "Path to write to"},
            "content": {"type": "string", "description": "Content to write"},
        },
        fn=write_file,
    )
)
register(
    Tool(
        name="list_dir",
        description="List a directory as a tree (depth 2 max).",
        args_schema={"path": {"type": "string", "description": "Directory path"}},
        fn=list_dir,
    )
)
