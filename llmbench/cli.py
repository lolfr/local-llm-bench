"""Command line: run an evaluation, or aggregate result files.

  python3 -m llmbench run    [--models config/models.toml] [--only NAME ...] [--runs N]
                             [--cases data/cases.jsonl] [--schema schema/tool_schema.json]
                             [--system schema/system_prompt.md] [--mode production|raw]
                             [--out results/runs]
  python3 -m llmbench report FILE.jsonl ... [--csv] [--no-failures]

Point it at any OpenAI-compatible server with LLM_BASE_URL (see llmbench/client.py).
Python >= 3.11, standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tomllib
from pathlib import Path

from . import client, report
from .pipeline import derive
from .scoring import extract_args, score
from .zone_extract import Vocabulary, extract

ROOT = Path(__file__).resolve().parent.parent


def load_cases(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.lstrip().startswith("#")]


def evaluate_case(case: dict, mode: str, vocab: Vocabulary, call) -> dict:
    """Run one case through `call(utterance) -> (message, latency, usage)` and score it.

    In `production` mode, zones/volume are extracted deterministically and merged
    with the model output by `derive`. The model always receives the INTACT
    utterance: sending it with the zone words stripped was measured worse
    (73 % vs 79.4 % exact on the 8B, schema v1), the model then mistakes the
    remainder for a title. Set LLM_STRIP_ZONES=1 to reproduce that variant.
    """
    rec = {"id": case["id"], "cat": case["cat"], "utterance": case["utterance"], "expect": case["expect"]}
    zx = extract(case["utterance"], vocab) if mode == "production" else None
    sent = case["utterance"]
    if zx is not None and os.environ.get("LLM_STRIP_ZONES", "0") == "1":
        sent = zx.text or case["utterance"]
    try:
        msg, lat, usage = call(sent)
        args, how = extract_args(msg)
        if zx is not None:
            args = derive(args, zx)
        rec.update(got=args, mode=how, latency=round(lat, 3), usage=usage,
                   raw_content=(msg.get("content") or "")[:500], sent=sent)
        if zx is not None:
            rec["extracted"] = {"zones": zx.zones, "everywhere": zx.everywhere,
                                "level": zx.volume_level, "dir": zx.volume_direction}
    except Exception as e:  # network error, timeout, malformed response: scored as a failure
        rec.update(got=None, mode="error", error=str(e)[:300], latency=None)
        args = None
    per_field, ok = score(case, args)
    rec.update(fields=per_field, ok=ok)
    return rec


def cmd_run(a) -> int:
    conf = tomllib.loads(Path(a.models).read_text()) if a.models and Path(a.models).exists() else {}
    defaults = conf.get("defaults", {"temperature": 0.0, "max_tokens": 300, "tool_choice": "auto", "timeout": 120})
    models = client.models_from_env([m for m in conf.get("models", []) if not a.only or m["name"] in a.only])
    if not models:
        print("No model selected: pass --models with a models.toml, or set LLM_BASE_URL.", file=sys.stderr)
        return 2
    cases = load_cases(a.cases)
    system = Path(a.system).read_text(encoding="utf-8")
    tool = json.loads(Path(a.schema).read_text(encoding="utf-8"))
    vocab = Vocabulary.load(a.zones)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    for m in models:
        out = out_dir / f"{m['name']}-{ts}.jsonl"
        n_ok = 0
        call = lambda u, m=m: client.call_model(m, defaults, system, tool, u)  # noqa: E731
        with out.open("w", encoding="utf-8") as f:
            for case in cases:
                for run in range(a.runs):
                    rec = {"model": m["name"], "run": run, **evaluate_case(case, a.mode, vocab, call)}
                    n_ok += rec["ok"]
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    bad = [k for k, v in rec["fields"].items() if not v]
                    print(f"[{m['name']}] {'ok ' if rec['ok'] else 'KO '}{case['id']:6} {rec.get('mode', '?'):12} "
                          f"{(rec.get('latency') or 0):5.2f}s  {'' if rec['ok'] else 'wrong: ' + ','.join(bad)}")
        print(f"\n{m['name']}: {n_ok}/{len(cases) * a.runs} exact -> {out}\n")
    return 0


def cmd_report(a) -> int:
    by_model = report.load(a.files)
    if a.csv:
        sys.stdout.write(report.to_csv(report.scores_csv_rows(a.session, by_model)))
    else:
        print(report.markdown(by_model, failures=not a.no_failures))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="llmbench", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="evaluate one or more models")
    r.add_argument("--models", default=str(ROOT / "config" / "models.toml"))
    r.add_argument("--only", nargs="*", help="model names to evaluate")
    r.add_argument("--runs", type=int, default=1, help="repetitions per case (3 recommended, even at T=0)")
    r.add_argument("--cases", default=str(ROOT / "data" / "cases.jsonl"))
    r.add_argument("--schema", default=str(ROOT / "schema" / "tool_schema.json"))
    r.add_argument("--system", default=str(ROOT / "schema" / "system_prompt.md"))
    r.add_argument("--zones", default=str(ROOT / "config" / "zones.json"))
    r.add_argument("--mode", choices=["production", "raw"], default="production",
                   help="production = schema v4 + deterministic zone extraction; raw = schemas v1-v3")
    r.add_argument("--out", default=str(ROOT / "results" / "runs"))
    r.set_defaults(fn=cmd_run)
    rp = sub.add_parser("report", help="aggregate .jsonl result files")
    rp.add_argument("files", nargs="+")
    rp.add_argument("--csv", action="store_true", help="one CSV row per model instead of markdown")
    rp.add_argument("--session", default="", help="session label for --csv")
    rp.add_argument("--no-failures", action="store_true")
    rp.set_defaults(fn=cmd_report)
    a = p.parse_args(argv)
    return a.fn(a)
