#!/usr/bin/env python3
"""Probe how much of a prompt a llama.cpp server re-processes (prefill) when the
prompt changes at different positions.

llama-server keeps the KV cache of previous prompts and only re-prefills from the
FIRST token that differs to the end. This probe makes that visible: it builds a
system prompt out of K "tool blocks", warms the cache with it, then sends
variants that differ (a) nowhere, (b) in the last block, (c) in the first block,
(d) by a reordering of the same blocks, and reads the server's own `timings`
(prompt_n = tokens re-processed, prompt_ms, predicted_ms) instead of wall time.

Method notes (learned the hard way):
  * read `timings`, not wall-clock time alone;
  * interleave an unrelated prompt between measurements (--interleave), otherwise
    a loop on one prompt measures a hot cache production never has;
  * a server without a multi-prompt cache (`--cache-ram` on llama-server) will
    show (a) as cheap but evict the warm prefix as soon as another prompt arrives.

  LLM_BASE_URL=http://localhost:8080/v1 python3 perf/prefix_probe.py --blocks 6

This is a re-implementation for this repository: the original probes were
throw-away scripts. Measured numbers are in docs/FINDINGS.md.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

FILLER = ("Paramètres : zone (texte, optionnel), niveau (entier 0-100, optionnel). "
          "Ne remplir que ce que la phrase justifie. ")


def block(i: int, salt: str = "") -> str:
    return f"### Outil {i}{salt}\n" + FILLER * 6


def system_prompt(order: list[int], salts: dict[int, str] | None = None) -> str:
    salts = salts or {}
    return "Tu es un assistant domestique.\n\n" + "\n".join(block(i, salts.get(i, "")) for i in order)


def post(base_url: str, system: str, user: str, model: str = "", timeout: float = 300) -> dict:
    body = {"model": model, "temperature": 0, "max_tokens": 8, "cache_prompt": True,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    t = data.get("timings") or {}
    return {"wall_s": time.perf_counter() - t0, "prompt_n": t.get("prompt_n"),
            "prompt_ms": t.get("prompt_ms"), "predicted_ms": t.get("predicted_ms")}


def variants(k: int) -> list[tuple[str, str]]:
    base = list(range(k))
    return [
        ("identical", system_prompt(base)),
        ("last block differs", system_prompt(base, {k - 1: " (v2)"})),
        ("first block differs", system_prompt(base, {0: " (v2)"})),
        ("same blocks, reordered", system_prompt(list(reversed(base)))),
    ]


def run(base_url: str, k: int, interleave: bool, model: str = "", send=post) -> list[dict]:
    warm = system_prompt(list(range(k)))
    other = "Tu es un correcteur orthographique.\n" + FILLER * 20
    rows = []
    for name, sysp in variants(k):
        send(base_url, warm, "Mets du jazz", model)          # (re)warm the reference prefix
        if interleave:
            send(base_url, other, "bonjour", model)          # unrelated traffic in between
        r = send(base_url, sysp, "Mets du jazz", model)
        rows.append({"variant": name, **r})
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:8080/v1"))
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", ""))
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--interleave", action="store_true")
    a = ap.parse_args(argv)
    print(f"{'variant':26} {'prompt_n':>9} {'prompt_ms':>10} {'predicted_ms':>13} {'wall_s':>7}")
    for r in run(a.base_url, a.blocks, a.interleave, a.model):
        print(f"{r['variant']:26} {r['prompt_n'] if r['prompt_n'] is not None else '?':>9} "
              f"{r['prompt_ms'] or 0:10.0f} {r['predicted_ms'] or 0:13.0f} {r['wall_s']:7.2f}")


if __name__ == "__main__":
    main()
