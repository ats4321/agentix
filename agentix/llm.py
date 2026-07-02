"""Thin wrapper around Ollama for chat streaming and embeddings."""
import numpy as np
import ollama

DEFAULT_MODEL = "llama3.2"
DEFAULT_EMBED_MODEL = "nomic-embed-text"


def list_models() -> list[str]:
    """Return names of locally available Ollama models (empty if Ollama is down)."""
    try:
        resp = ollama.list()
    except Exception:
        return []
    names = []
    for m in resp.get("models", []):
        name = m.get("model") or m.get("name")
        if name:
            names.append(name)
    return names


def detect_available_model(preferred: tuple[str, ...] = (DEFAULT_MODEL,)) -> str:
    """Pick the first preferred model that is installed, else the first available, else the top preference.

    Matches by exact name or by base name before a ':tag' so 'llama3.2' finds 'llama3.2:latest'.
    """
    available = list_models()
    if not available:
        return preferred[0]
    for pref in preferred:
        for name in available:
            if name == pref or name.split(":")[0] == pref:
                return name
    return available[0]


def stream_response(messages: list[dict], model: str | None = None):
    """Yield content chunks from an Ollama chat completion."""
    model = model or detect_available_model()
    for chunk in ollama.chat(model=model, messages=messages, stream=True):
        content = chunk.get("message", {}).get("content", "")
        if content:
            yield content


def get_embedding(text: str, model: str | None = None) -> np.ndarray:
    """Return an embedding vector for ``text`` via Ollama (nomic-embed-text by default)."""
    model = model or DEFAULT_EMBED_MODEL
    resp = ollama.embeddings(model=model, prompt=text)
    return np.array(resp["embedding"], dtype=np.float32)
