"""Core ReAct loop: Thought -> Action -> Observation -> ... -> Final answer."""
import json
import re
import uuid

from .llm import detect_available_model, get_embedding, stream_response
from .memory import LongTermMemory, ShortTermMemory
from .tools import TOOL_REGISTRY, ToolError

SYSTEM_PROMPT = """You are a helpful AI assistant with access to tools. You run locally using Ollama.

Available tools:
{tool_schemas}

You have access to memories from past sessions:
{memory_context}

To use a tool, respond with a JSON object:
{{"thought": "your reasoning", "action": "tool_name", "args": {{"arg": "value"}}}}

When you have the final answer, respond with:
{{"thought": "your reasoning", "final_answer": "your complete answer"}}

Rules:
- Always think before acting
- Use tools when you need external information or to perform actions
- Be concise in your thoughts
- If a tool fails, try an alternative approach
- Never make up information — use tools to verify facts"""


def tool_schemas_text() -> str:
    lines = []
    for tool in TOOL_REGISTRY.values():
        args = ", ".join(f"{k}: {v.get('type', 'any')}" for k, v in tool.args_schema.items())
        lines.append(f"- {tool.name}({args}): {tool.description}")
    return "\n".join(lines)


def extract_json(text: str) -> dict | None:
    """Best-effort extraction of a single JSON object from LLM output.

    Tries: whole string, a ```json fenced block, then the first balanced {...}.
    Returns None if nothing parses.
    """
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    candidate = _first_balanced(text)
    if candidate:
        try:
            return json.loads(candidate)
        except Exception:
            pass
    return None


def _first_balanced(text: str) -> str | None:
    """Return the first brace-balanced {...} substring, respecting string literals."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


class Agent:
    def __init__(self, model=None, context_window=20, long_term=None, verbose_cb=None):
        self.model = model or detect_available_model()
        self.short = ShortTermMemory(window=context_window)
        self.long = long_term if long_term is not None else LongTermMemory()
        self.session_id = str(uuid.uuid4())
        self.max_iterations = 10
        self.verbose_cb = verbose_cb

    def _emit(self, kind: str, data) -> None:
        if self.verbose_cb:
            self.verbose_cb(kind, data)

    def _memory_context(self, query: str) -> str:
        try:
            mems = self.long.retrieve(get_embedding(query), top_k=3)
        except Exception:
            mems = []
        return "\n".join(f"- {m}" for m in mems) if mems else "(none)"

    def run(self, task: str) -> str:
        system = SYSTEM_PROMPT.format(
            tool_schemas=tool_schemas_text(),
            memory_context=self._memory_context(task),
        )
        self.short.add("user", task)
        malformed = 0
        for _ in range(self.max_iterations):
            messages = [{"role": "system", "content": system}] + self.short.get()
            raw = "".join(stream_response(messages, model=self.model))
            parsed = extract_json(raw)

            if parsed is None:
                malformed += 1
                if malformed >= 2:
                    self._emit("raw", raw)
                    return raw
                self.short.add("assistant", raw)
                self.short.add(
                    "user",
                    "Your response was not valid JSON. Respond with ONLY a single JSON object as instructed.",
                )
                continue

            malformed = 0
            self.short.add("assistant", json.dumps(parsed))
            self._emit("thought", parsed.get("thought", ""))

            if "final_answer" in parsed:
                self._emit("final", parsed["final_answer"])
                return parsed["final_answer"]

            action = parsed.get("action")
            args = parsed.get("args", {}) or {}
            self._emit("action", {"tool": action, "args": args})
            observation = self._run_tool(action, args)
            self._emit("observation", observation)
            self.short.add("user", f"Observation: {observation}")

        return "Reached maximum iterations without a final answer."

    def _run_tool(self, action, args: dict) -> str:
        tool = TOOL_REGISTRY.get(action)
        if tool is None:
            return f"Error: unknown tool '{action}'. Available: {', '.join(TOOL_REGISTRY)}"
        try:
            return str(tool.fn(**args))
        except ToolError as e:
            return f"ToolError: {e}"
        except TypeError as e:
            return f"Error: invalid arguments for {action}: {e}"
        except Exception as e:  # tools shell out / hit the network; keep the loop alive
            return f"Error running {action}: {e}"

    def extract_and_store_memories(self) -> str:
        """Ask the LLM for key facts, embed them, and persist to long-term memory."""
        convo = "\n".join(f"{m['role']}: {m['content']}" for m in self.short.get())
        prompt = [
            {
                "role": "user",
                "content": "Summarize the key facts from this conversation in 3-5 bullet points:\n\n"
                + convo,
            }
        ]
        summary = "".join(stream_response(prompt, model=self.model)).strip()
        if summary:
            emb = get_embedding(summary)
            self.long.store(summary, emb, session_id=self.session_id)
        return summary
