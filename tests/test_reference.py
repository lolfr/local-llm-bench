"""Guard rails on the shipped data: the published numbers must be recomputable."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from llmbench.pipeline import derive
from llmbench.scoring import score
from llmbench.zone_extract import Vocabulary, extract

ROOT = Path(__file__).resolve().parent.parent
REF = sorted((ROOT / "results" / "reference").glob("*/*.jsonl"))
PRODUCTION = ("v4-production", "paraphrases-135", "paraphrases-pilot45")


def records():
    for p in REF:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield p.parent.name, json.loads(line)


def test_reference_files_present():
    assert len(REF) == 11


def test_rescoring_reproduces_every_stored_verdict():
    """Re-score every recorded output with today's scoring code: no drift allowed."""
    n = 0
    for session, r in records():
        fields, ok = score(r, r["got"])
        assert (fields, ok) == (r["fields"], r["ok"]), (session, r["id"])
        n += 1
    assert n == 1431


def test_derivation_is_idempotent_on_recorded_production_outputs():
    v = Vocabulary.load()
    for session, r in records():
        if session in PRODUCTION and r["got"] is not None:
            assert derive(r["got"], extract(r["utterance"], v)) == r["got"], (session, r["id"])


@pytest.mark.parametrize("session, model, ok, total", [
    ("v1-protocol", "bonsai-8b-q2_0-lcpp", 150, 189),            # 79.4 %
    ("v1-protocol", "bonsai-27b-q2_0-lcpp", 177, 189),           # 93.7 %
    ("v2-schema", "bonsai-8b-q2_0-lcpp", 129, 189),              # 68.3 %
    ("v3-schema", "bonsai-8b-q2_0-lcpp", 150, 189),              # 79.4 %
    ("v4-production", "bonsai-8b-q2_0-lcpp", 165, 189),          # 87.3 %
    ("v4-production", "bonsai-27b-q2_0-lcpp", 55, 63),           # 87.3 %
    ("v4-production", "gemma4-26b-a4b-q4km-ollama", 60, 63),     # 95.2 %
    ("paraphrases-135", "bonsai-8b-q2_0-lcpp", 112, 135),        # 83.0 %
    ("paraphrases-135", "gemma4-26b-a4b-q4km-ollama", 125, 135), # 92.6 %
    ("paraphrases-pilot45", "bonsai-8b-q2_0-lcpp", 37, 45),      # 82.2 %
    ("paraphrases-pilot45", "bonsai-27b-q2_0-lcpp", 40, 45),     # 88.9 %
])
def test_headline_numbers(session, model, ok, total):
    rs = [r for s, r in records() if s == session and r["model"] == model]
    assert (sum(r["ok"] for r in rs), len(rs)) == (ok, total)


def test_8b_is_deterministic_at_temperature_zero():
    by_case = {}
    for s, r in records():
        if s == "v4-production" and r["model"] == "bonsai-8b-q2_0-lcpp":
            by_case.setdefault(r["id"], set()).add(r["ok"])
    assert all(len(v) == 1 for v in by_case.values())


def test_case_files():
    cases = [json.loads(l) for l in (ROOT / "data" / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(cases) == 63 and len({c["id"] for c in cases}) == 63
    assert len({c["cat"] for c in cases}) == 15


def test_paraphrase_generator_reproduces_corpus():
    out = subprocess.run([sys.executable, str(ROOT / "tools" / "gen_paraphrases.py")],
                         capture_output=True, text=True, check=True).stdout
    assert out == (ROOT / "data" / "paraphrases.jsonl").read_text(encoding="utf-8")


def test_summary_is_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "build_summary.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
