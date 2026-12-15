from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Protocol


class ChatLLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


def extract_json(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("LLM did not return JSON")
    return json.loads(match.group(0))


class LocalQwen:
    """Small local chat model used for routing and SQL drafting."""

    def __init__(self, model_dir: str = "models") -> None:
        from huggingface_hub import hf_hub_download
        from llama_cpp import Llama

        path = hf_hub_download(
            repo_id="bartowski/Qwen2.5-0.5B-Instruct-GGUF",
            filename="Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            local_dir=model_dir,
            token=os.environ.get("HF_TOKEN"),
        )
        self._llm = Llama(model_path=path, n_ctx=4096, n_threads=max(1, os.cpu_count() or 1), verbose=False)

    def complete(self, system: str, user: str) -> str:
        response = self._llm.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0,
            max_tokens=512,
        )
        return str(response["choices"][0]["message"]["content"])


class OpenAICompatible:
    """Optional provider adapter; works with OpenAI-compatible endpoints."""

    def __init__(self) -> None:
        import httpx

        self._client = httpx.Client(timeout=60)
        self._url = os.environ["AGENT_MODEL_URL"].rstrip("/") + "/chat/completions"
        self._model = os.environ["AGENT_MODEL"]
        self._key = os.environ.get("AGENT_MODEL_API_KEY") or os.environ.get("HF_TOKEN")

    def complete(self, system: str, user: str) -> str:
        response = self._client.post(
            self._url,
            headers={"Authorization": f"Bearer {self._key}"} if self._key else {},
            json={
                "model": self._model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": 0,
            },
        )
        response.raise_for_status()
        return str(response.json()["choices"][0]["message"]["content"])


def default_llm() -> ChatLLM | None:
    if os.environ.get("AGENT_MODEL_URL") and os.environ.get("AGENT_MODEL"):
        return OpenAICompatible()
    try:
        return LocalQwen(Path("models").as_posix())
    except Exception:  # noqa: BLE001
        return None
