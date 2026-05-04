"""Call a local Ollama server for chat completions (no extra pip deps)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


def ollama_chat(
    messages: list[dict[str, str]],
    *,
    model: str = "llama3.2",    
    base_url: str = "http://127.0.0.1:11434",
    timeout_s: float = 120.0,
) -> str:
    """
    POST /api/chat with stream=false. `base_url` is the server root (no trailing path).

    Raises urllib.error.URLError on connection failures and RuntimeError for API errors.
    """
    url = base_url.rstrip("/") + "/api/chat"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {e.code}: {detail}") from e

    if "error" in payload and payload["error"]:
        raise RuntimeError(str(payload["error"]))
    msg = payload.get("message") or {}
    content = msg.get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"Unexpected Ollama response: {payload!r}")
    return content.strip()


def rag_ollama_messages(query: str, context: str) -> list[dict[str, str]]:
    """OpenAI-style messages: grounded answer instructions + user block."""
    system = (
        "You answer questions using ONLY the context below. "
        "If the context does not contain enough information, say you do not know. "
        "Do not invent facts beyond the context."
    )
    user = f"Question:\n{query}\n\nContext:\n{context}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
