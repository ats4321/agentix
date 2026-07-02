"""Tool base type and global registry."""
from dataclasses import dataclass
from typing import Callable


class ToolError(Exception):
    """Raised by a tool when it cannot complete safely; surfaced to the agent as an observation."""


@dataclass
class Tool:
    name: str
    description: str
    args_schema: dict  # JSON-Schema-ish: {arg_name: {"type": ..., "description": ...}}
    fn: Callable


TOOL_REGISTRY: dict[str, Tool] = {}


def register(tool: Tool) -> Tool:
    TOOL_REGISTRY[tool.name] = tool
    return tool
