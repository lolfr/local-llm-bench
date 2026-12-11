"""Minimal OpenAI-compatible chat-completions client (stdlib only).

Works with llama.cpp `llama-server --jinja`, `mlx_lm.server`, Ollama (`/v1`),
LM Studio, vLLM, or any hosted OpenAI-compatible endpoint.

Environment variables (they override models.toml, see README "Running it"):

  LLM_BASE_URL   e.g. http://localhost:8080/v1   (if set, every selected model points here;
                 with no models.toml at all, a single model is created from the env)
  LLM_MODEL      model id sent in the request body
  LLM_NAME       label used in result files (default: LLM_MODEL or "env-model")
  LLM_API_KEY    sent as "Authorization: Bearer ..." when set
  LLM_EXTRA      JSON object merged into the request body, e.g.
                 '{"chat_template_kwargs": {"enable_thinking": false}}'
  LLM_TIMEOUT    seconds (default 120)
"""
from __future__ import annotations

import json
import os
import time
import urllib.request


def models_from_env(models: list[dict], env: dict | None = None) -> list[dict]:
    """Apply LLM_* overrides to the model list (or create one model from env)."""
    env = os.environ if env is None else env
    base = env.get("LLM_BASE_URL")
    if not base:
        return models
    extra = json.loads(env["LLM_EXTRA"]) if env.get("LLM_EXTRA") else None
    if not models:
        models = [{"name": env.get("LLM_NAME") or env.get("LLM_MODEL") or "env-model",
                   "model": env.get("LLM_MODEL", "")}]
    out = []
    for m in models:
        m = dict(m, base_url=base)
        if env.get("LLM_MODEL"):
            m["model"] = env["LLM_MODEL"]
        if env.get("LLM_NAME") and len(models) == 1:
            m["name"] = env["LLM_NAME"]
        if extra is not None:
            m["extra"] = {**m.get("extra", {}), **extra}
        if env.get("LLM_TIMEOUT"):
            m["timeout"] = float(env["LLM_TIMEOUT"])
        out.append(m)
    return out


def build_body(cfg: dict, defaults: dict, system: str, tool: dict, utterance: str) -> dict:
    body = {
        "model": cfg.get("model", ""),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": utterance}],
        "tools": [tool],
        "tool_choice": cfg.get("tool_choice", defaults.get("tool_choice", "auto")),
        "temperature": cfg.get("temperature", defaults.get("temperature", 0.0)),
        "max_tokens": cfg.get("max_tokens", defaults.get("max_tokens", 300)),
    }
    body.update(cfg.get("extra", {}))
    return body


def call_model(cfg: dict, defaults: dict, system: str, tool: dict, utterance: str,
               env: dict | None = None) -> tuple[dict, float, dict]:
    """POST /chat/completions; return (assistant message, wall latency in s, usage)."""
    env = os.environ if env is None else env
    body = build_body(cfg, defaults, system, tool, utterance)
    headers = {"Content-Type": "application/json"}
    key = env.get("LLM_API_KEY") or (env.get(cfg["api_key_env"], "") if cfg.get("api_key_env") else "")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(cfg["base_url"].rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=cfg.get("timeout", defaults.get("timeout", 120))) as r:
        data = json.load(r)
    latency = time.perf_counter() - t0
    return data["choices"][0]["message"], latency, data.get("usage", {})
