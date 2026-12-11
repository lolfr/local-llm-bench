"""Aggregate result files (.jsonl, one record per case x repetition) into tables."""
from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from pathlib import Path

from .scoring import FIELDS


def load(files: list[str | Path]) -> dict[str, list[dict]]:
    by_model: dict[str, list[dict]] = defaultdict(list)
    for p in files:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                by_model[r["model"]].append(r)
    return dict(by_model)


def _ratio(n: int, d: int) -> float | None:
    return n / d if d else None


def percentile(xs: list[float], q: float) -> float | None:
    """Nearest-rank on the sorted list, index int(q * (n - 1)) (same as the original harness)."""
    xs = sorted(xs)
    return xs[int(q * (len(xs) - 1))] if xs else None


def metrics(rs: list[dict]) -> dict:
    m = {"records": len(rs), "cases": len({r["id"] for r in rs}),
         "exact": _ratio(sum(r["ok"] for r in rs), len(rs))}
    for f in FIELDS:
        m[f] = _ratio(sum(bool(r["fields"].get(f)) for r in rs if f in r["fields"]),
                      sum(1 for r in rs if f in r["fields"]))
    m["native_tool_call"] = _ratio(sum(r.get("mode") == "tool_call" for r in rs), len(rs))
    m["json_as_text"] = _ratio(sum(r.get("mode") == "text_json" for r in rs), len(rs))
    m["invalid_or_error"] = _ratio(sum(r.get("mode") in ("invalid_json", "error", "none")
                                       and r["expect"].get("action") != "none" for r in rs), len(rs))
    lats = [r["latency"] for r in rs if r.get("latency")]
    m["latency_p50_s"] = percentile(lats, 0.5)
    m["latency_p95_s"] = percentile(lats, 0.95)
    return m


def _pct(x):
    return f"{100 * x:5.1f}%" if x is not None else "  n/a"


def markdown(by_model: dict[str, list[dict]], failures: bool = True) -> str:
    names = sorted(by_model)
    ms = {n: metrics(by_model[n]) for n in names}
    cats = sorted({r["cat"] for rs in by_model.values() for r in rs})

    def row(label, cells):
        return "| " + label + " | " + " | ".join(cells) + " |"

    lines = ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    lines.append(row("records (cases x runs)", [f"{ms[n]['records']} ({ms[n]['cases']})" for n in names]))
    lines.append(row("**exact (all fields)**", [_pct(ms[n]["exact"]) for n in names]))
    for f in FIELDS:
        lines.append(row(f, [_pct(ms[n][f]) for n in names]))
    lines.append(row("native tool call", [_pct(ms[n]["native_tool_call"]) for n in names]))
    lines.append(row("JSON as text (parser failure)", [_pct(ms[n]["json_as_text"]) for n in names]))
    lines.append(row("invalid output / error", [_pct(ms[n]["invalid_or_error"]) for n in names]))
    for k, lab in (("latency_p50_s", "latency p50"), ("latency_p95_s", "latency p95")):
        lines.append(row(lab, [f"{ms[n][k]:.2f}s" if ms[n][k] is not None else "n/a" for n in names]))
    lines += ["", "| category | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for c in cats:
        lines.append(row(c, [_pct(_ratio(sum(r["ok"] for r in by_model[n] if r["cat"] == c),
                                          sum(1 for r in by_model[n] if r["cat"] == c))) for n in names]))
    if failures:
        lines += ["", "### Failures by model (distinct cases; xN = failed N times)"]
        for n in names:
            fails: dict[str, dict] = {}
            for r in by_model[n]:
                if not r["ok"]:
                    bad = {k: (r["got"] or {}).get(k) if r.get("got") else None
                           for k, v in r["fields"].items() if not v}
                    e = fails.setdefault(r["id"], {"r": r, "bad": bad, "count": 0})
                    e["count"] += 1
            lines.append(f"\n**{n}**: {len(fails)} distinct failing case(s)")
            for cid, e in fails.items():
                r = e["r"]
                lines.append(f"- `{cid}` « {r['utterance']} » x{e['count']} -> {r.get('mode')}; "
                             f"wrong: {json.dumps(e['bad'], ensure_ascii=False)}")
    return "\n".join(lines)


def scores_csv_rows(session: str, by_model: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for n in sorted(by_model):
        m = metrics(by_model[n])
        rows.append({"session": session, "model": n,
                     **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}})
    return rows


def per_case_rows(session: str, by_model: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for n in sorted(by_model):
        agg: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        cat = {}
        for r in by_model[n]:
            agg[r["id"]][0] += bool(r["ok"])
            agg[r["id"]][1] += 1
            cat[r["id"]] = r["cat"]
        for cid, (ok, tot) in agg.items():
            rows.append({"session": session, "model": n, "case_id": cid, "category": cat[cid],
                         "passed": ok, "runs": tot})
    return rows


def to_csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()
