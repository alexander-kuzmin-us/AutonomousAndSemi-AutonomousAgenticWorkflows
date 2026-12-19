"""LLM client and backend checks.

The agent talks to the model through the OpenAI Chat Completions API with tool
calling. By default the server is a local Ollama instance running Gemma 4, which
serves the same API at ``/v1``; a hosted OpenAI model is an optional second
backend. Switching backend changes only ``config.json``.

API keys are read from environment variables only and are never printed or
written to traces.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass

from openai import OpenAI

from .config import Config


class BackendError(RuntimeError):
    """The LLM backend is unreachable or not set up as the config expects."""


def make_client(cfg: Config) -> OpenAI:
    b = cfg.backend
    if b.api_key_env:
        key = os.environ.get(b.api_key_env)
        if not key:
            raise BackendError(
                f"Backend {b.name!r} needs the environment variable {b.api_key_env}. "
                "Set it in your shell; never put keys in files."
            )
    else:
        key = "ollama"  # Ollama ignores the key but the SDK requires one
    return OpenAI(base_url=b.base_url, api_key=key, timeout=cfg.request_timeout_s, max_retries=1)


@dataclass(frozen=True)
class OllamaInfo:
    version: str
    model: str
    digest: str
    parameter_size: str
    quantization: str
    capabilities: list[str]
    num_ctx: int | None = None


def _ollama_root(cfg: Config) -> str:
    return cfg.backend.base_url.rstrip("/").removesuffix("/v1")


def _get_json(url: str, payload: dict | None = None, timeout: float = 10) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def ollama_info(cfg: Config) -> OllamaInfo:
    """Return the Ollama version and the installed model's identity.

    Raises BackendError if the server is down, the model is missing, or its
    digest does not match the pinned one (results would not be reproducible).
    """
    root = _ollama_root(cfg)
    try:
        version = _get_json(f"{root}/api/version")["version"]
        tags = _get_json(f"{root}/api/tags")["models"]
    except (urllib.error.URLError, TimeoutError, KeyError) as exc:
        raise BackendError(f"Ollama is not reachable at {root} ({exc}). Start it with `ollama serve`.") from exc

    entry = next((m for m in tags if m["name"] == cfg.backend.model), None)
    if entry is None:
        raise BackendError(f"Model {cfg.backend.model!r} is not installed. Run `ollama pull {cfg.backend.model}`.")

    digest = entry["digest"]
    pinned = cfg.backend.model_digest_prefix
    if pinned and not digest.startswith(pinned):
        raise BackendError(
            f"Model {cfg.backend.model!r} has digest {digest[:12]}, but config.json pins {pinned}. "
            "Results would not match the committed runs."
        )

    show = _get_json(f"{root}/api/show", {"model": cfg.backend.model})
    details = show.get("details", {})
    return OllamaInfo(
        version=version,
        model=cfg.backend.model,
        digest=digest,
        parameter_size=details.get("parameter_size", "?"),
        quantization=details.get("quantization_level", "?"),
        capabilities=show.get("capabilities", []),
        num_ctx=_num_ctx(show.get("parameters", "")),
    )


def _num_ctx(params: str) -> int | None:
    """The context window set in the Modelfile (Ollama's default is 4096 tokens)."""
    for line in params.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "num_ctx":
            return int(parts[1])
    return None
