"""Small Ollama client that asks for JSON and validates it.

Small local models often return broken JSON. Every call here either
returns a dict or raises LLMError, so the graph can decide what to do
(retry, fall back, or record the failure) instead of crashing.
"""
import json
import os
import random

import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("CHAT_MODEL", "gemma3:1b")

# Chaos mode: randomly fail a share of calls to demonstrate failure handling.
CHAOS_RATE = float(os.getenv("CHAOS_RATE", "0"))


class LLMError(RuntimeError):
    pass


def chat_json(prompt: str, system: str = "", temperature: float = 0.7) -> dict:
    if CHAOS_RATE and random.random() < CHAOS_RATE:
        raise LLMError("chaos mode: simulated model failure")

    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": MODEL,
                "messages": messages,
                "stream": False,
                "format": "json",  # ask Ollama to constrain output to JSON
                "options": {"temperature": temperature},
            },
            timeout=180,
        )
    except requests.RequestException as e:
        raise LLMError(f"cannot reach Ollama at {OLLAMA_URL}: {e}") from e
    if r.status_code != 200:
        raise LLMError(f"Ollama error {r.status_code}: {r.text[:200]}")

    content = r.json()["message"]["content"]
    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        raise LLMError(f"model returned invalid JSON: {content[:200]}") from e
    if not isinstance(data, dict):
        raise LLMError("model returned JSON that is not an object")
    return data
