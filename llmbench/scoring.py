"""Scoring: compare a model's tool-call arguments to the expected fields of a case.

Rules of the `expect` block (see data/cases.jsonl):
  * a field absent from `expect` is not evaluated;
  * a field set to null must be absent or empty in the output;
  * `query` and `artist` accept a list of values (typo kept or corrected,
    with or without first name) and are compared after normalisation
    (case, accents, punctuation);
  * `zones` is compared as a set.

A case is "exact" when every evaluated field is correct. That is the share of
commands that would reach the music player with the right meaning.
"""
from __future__ import annotations

import json
import re
import unicodedata

FIELDS = ["action", "kind", "query", "artist", "mood", "zones", "volume_direction", "volume_level"]
TEXT_FIELDS = {"query", "artist"}


def norm(s):
    """Case-, accent- and punctuation-insensitive form of a string."""
    if s is None:
        return None
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c)).casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def field_ok(field: str, expected, got) -> bool:
    """expected None -> the field must be absent/empty in the output."""
    if expected is None:
        return got in (None, "", [], 0) if field != "volume_level" else got is None
    if field in TEXT_FIELDS:
        accepted = expected if isinstance(expected, list) else [expected]
        return norm(got) in {norm(a) for a in accepted}
    if field == "zones":
        return isinstance(got, list) and sorted(got) == sorted(expected)
    return got == expected


def score(case: dict, args: dict | None) -> tuple[dict, bool]:
    """Return ({field: ok}, exact). `args` None means "the model made no tool call",
    which is only correct for out-of-scope cases (expected action = none)."""
    exp = case["expect"]
    if args is None:
        ok = {"action": exp.get("action") == "none"}
        return ok, all(ok.values())
    ok = {f: field_ok(f, exp[f], args.get(f)) for f in FIELDS if f in exp}
    return ok, all(ok.values())


def extract_args(message: dict) -> tuple[dict | None, str]:
    """Pull the tool-call arguments out of an OpenAI-style assistant message.

    Returns (args, mode) with mode in {tool_call, text_json, invalid_json, none}.
    `text_json` means the model produced the call as plain text: the runtime or
    its chat template failed to parse it. That is a serving bug, not a model
    property, and must be fixed before comparing models.
    """
    calls = message.get("tool_calls") or []
    if calls:
        raw = calls[0].get("function", {}).get("arguments", "{}")
        try:
            return (json.loads(raw) if isinstance(raw, str) else raw), "tool_call"
        except json.JSONDecodeError:
            return None, "invalid_json"
    content = message.get("content") or ""
    m = re.search(r"\{.*\}", content, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            # some models wrap the call: {"name": ..., "arguments": {...}}
            if "arguments" in obj and isinstance(obj["arguments"], dict):
                obj = obj["arguments"]
            return obj, "text_json"
        except json.JSONDecodeError:
            return None, "invalid_json"
    return None, "none"
