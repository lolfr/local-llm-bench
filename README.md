# local-llm-bench

[![tests](https://github.com/lolfr/local-llm-bench/actions/workflows/tests.yml/badge.svg)](https://github.com/lolfr/local-llm-bench/actions/workflows/tests.yml)

A small, dependency-free harness that evaluates local LLMs on one structured
tool-calling task, and the measurements that came out of it: on a 32 GB Mac mini
a dense 27B model scored exactly the same as an 8B once the tool contract was
fixed, speculative decoding did nothing, and the prefix cache turned out to be
the main latency lever.

## Why this exists

A home assistant running on a personal homelab turns spoken French commands
("mets du Miles Davis dans le salon", "c'est trop fort dans la chambre") into a
`music_intent` tool call. The model that does this is resident on a Mac mini M4
(32 GB) and must answer in about a second. The question was the usual one:
*is the small model good enough, or do we need the big one?*

Rather than answering by feel, the question was turned into a protocol: a fixed
set of 63 French sentences with expected tool arguments, a scorer, a runner
that talks to any OpenAI-compatible server, and a rule that **any change of
prompt or schema re-runs every model**. The harness then ran across four
schema versions, three models, and two extra corpora, plus a separate set of
latency benches on the serving stack.

## What it demonstrates

- **Measure before concluding.** The first result (27B 93.7 % vs 8B 79.4 %)
  pointed to a bigger model. Taking the closed-vocabulary fields (rooms, volume)
  out of the model and extracting them deterministically put both models at
  exactly **87.3 %**. The gap was in the contract, not in the parameters.
- **Hardware limits, quantified.** Decode throughput follows
  `tok/s ~= B / (GB read per token)` with B ~= 90 GB/s on this machine (fitted,
  log-log slope -1.04); prefill follows a compute law instead. A script refits
  both from the measurement CSVs.
- **Negative results kept.** Speculative decoding (n-gram and draft model) gave
  no gain on short tool calls; one variant was 3x slower; the draft-model setup
  failed silently. Long schema descriptions made the small model worse.
- **Serving configuration as a first-class variable.** Prefix-cache layout,
  checkpoint spacing for sliding-window attention, and reasoning switches each
  changed latency by seconds, more than any model swap.
- **Evaluation hygiene.** Deterministic scoring with explicit field rules,
  repetitions even at temperature 0, native tool calls distinguished from JSON
  returned as text (a template bug, not a model property), and tests that
  re-score all 1 431 shipped records to guard against scorer drift.

## Architecture

```
 data/cases.jsonl  ──┐                                    ┌─> results/runs/<model>-<ts>.jsonl
 schema/*.json/.md ──┤                                    │        (one record per case x run)
                     v                                    │
           ┌───────────────────┐   utterance   ┌──────────┴─────────┐
           │ llmbench.cli run  │──────────────>│ OpenAI-compatible  │  llama-server, mlx_lm,
           │                   │<──────────────│ /v1/chat/completions│  Ollama, LM Studio, vLLM
           └───────┬───────────┘  tool_calls   └────────────────────┘  (LLM_BASE_URL)
                   │
   mode=production │  zone_extract (closed vocabulary, regex, no model)
                   │        + derive() (what the assistant does around the model)
                   v
           scoring.score()  ──>  llmbench.cli report  ──>  markdown / CSV tables
                                         │
       results/reference/* ──────────────┴──> tools/build_summary.py ──> results/SUMMARY.md
       perf/*.csv ──> perf/fit_laws.py (decode-bandwidth and prefill-compute fits)
```

Two pipelines are supported:

- `--mode raw` (schemas v1-v3): the model fills every field, including rooms and
  volume; its arguments are scored as-is.
- `--mode production` (schema v4, default): rooms, volume level and direction are
  extracted *before* the model by `llmbench/zone_extract.py` (a closed French
  vocabulary anchored on prepositions, with negation and coordination), those
  fields are removed from the tool schema, and `llmbench/pipeline.derive()`
  combines extractor and model output. Scoring is done on the combined result,
  because that is what reaches the player. In the original system the same
  extractor module was imported by both the production assistant and the
  evaluation, with a check that the two copies were byte-identical.

## Results

All numbers below are recomputed from `results/reference/` (raw per-case records:
test sentences, model arguments, latencies; no personal data) or come from the
bench notes written at the time (September 2026). Full tables, per-category
scores and every failing case are in [`results/SUMMARY.md`](results/SUMMARY.md);
machine-readable versions in `results/scores.csv` and `results/per_case.csv`.

Test machine: Apple Mac mini M4 (base chip), 32 GB unified memory, 120 GB/s
nominal bandwidth. Models: PrismML Bonsai 8B and 27B
(2-bit, custom packed format, served by PrismML's llama.cpp fork), gemma4 26B-A4B
(Q4_K_M, mixture of experts, served by Ollama).

### Accuracy: exact match (all fields right)

| Session | Bonsai 8B | Bonsai 27B | gemma4 26B-A4B |
|---|---:|---:|---:|
| Schema v1: model fills every field (63 x 3) | 79.4 % | **93.7 %** | – |
| Schema v2: long field descriptions | 68.3 % | – | – |
| Schema v3: two surgical edits | 79.4 % | – | – |
| **Schema v4: rooms/volume extracted first** | **87.3 %** (165/189) | **87.3 %** (55/63) | **95.2 %** (60/63) |
| Register paraphrases, pilot (45) | 82.2 % | 88.9 % | – |
| Register paraphrases (135) | 83.0 % | – | 92.6 % |

Reading:

- On v4 the 8B and the 27B score the same but fail on *different* cases. Three
  failures are common and out of contract by design (a room that does not exist
  in the vocabulary, "radio jazz" read as a genre, "the latest album of X",
  resolved downstream). The ceiling is set by the contract.
- Long schema descriptions (v2) cost the 8B 11 points; it forgot `kind` and
  invented rooms. Two targeted edits (v3) were net zero.
- Sending the sentence with the room words removed was worse (73 % vs 79.4 %):
  the model then read "Mets Jolene" as a title. The model gets the intact
  sentence; rooms are extracted on the side.
- The 8B was fully deterministic at temperature 0 (every failing case failed
  3/3), which is checked by a test.
- The 63 cases are written in one voice. A synthetic register grid
  (`tools/gen_paraphrases.py`: polite, elliptic, hesitant, child-like, slang...)
  showed the 8B/27B gap to be zero on well-formed sentences and concentrated on
  degraded speech. The mixture-of-experts gemma4 led on both corpora.
- Small-sample follow-ups from the notes (not shipped as result files): adding
  the previous turn to the history fixed 2 of 12 implicit sentences for both
  models (8B 5 -> 7, 27B 8 -> 10); the signal "`action = none` while other
  fields are filled" flagged 4/45 sentences with 4/4 precision, covering half of
  the 8B's errors, a candidate trigger for escalating to a bigger model only
  when needed.

### Throughput: two laws

Decode reads every weight once per token, so it is bound by memory bandwidth
(`perf/decode_bandwidth.csv`):

| Model | GB read / token | decode tok/s | implied GB/s |
|---|---:|---:|---:|
| Bonsai 8B | 2.18 | 40.5 / 42.3 | 88 / 92 |
| qwen3.5 9B (Ollama) | 5.8 | 18.4 | 107 |
| Bonsai 27B | 7.2 | 10.9 / 11.5 | 79 / 83 |

`python3 perf/fit_laws.py` fits `tok/s = B / GB` through the origin:
**B = 90.5 GB/s, R^2 = 0.986, free log-log slope -1.04**. (The working notes
summarised the law as `107 / GB`; 107 GB/s is the best single point, the fit
says ~90.) Consequence: a dense 27B needs ~5 s for a 50-token tool call on this
machine whatever the software settings; `tools/gguf_inspect.py` confirmed both
Bonsai files used the same custom tensor type and kernels, so it was not a
fallback path. A MoE escapes the wall: gemma4 decoded at 29-33 tok/s.

Prefill processes many tokens per weight read and is bound by compute
instead: `prefill tok/s ~= C / (2 x active params)`, with C ~= 3.4 TFLOP/s fitted
on the 8B (208-224 tok/s) and the 27B (57 tok/s). Quantisation does nothing for
prefill, which is why the 27B prefills 4x slower than the 8B.

### Latency: the prefix cache is the lever, not the model

llama-server re-prefills from the first token that differs to the end of the
prompt (8B, block of 6 tool descriptions, ~520 tokens):

| Prompt differs from the previous one... | tokens re-prefilled | wall |
|---|---:|---:|
| nowhere | 1 | 1.00 s |
| on the last tool | 118 | 1.67 s |
| on the first tool | 649 | 3.88 s |
| same 18 tools, reordered by relevance | all | 9.98 s (1.61 s in stable order) |

With `--cache-ram`, 10 frozen per-domain tool bundles stayed warm at once
(0.02-0.03 s prefill each); with a varying sentence a turn cost 1.06-1.13 s.
An append-only conversation history kept the per-turn cost flat (~0.78 s from
turn 1 to 8), while a 4-turn sliding window *added* 0.4-0.55 s per turn because
it rewrites the start of the prompt. For the sliding-window-attention 27B,
`--checkpoint-min-step 0` removed a per-turn drift (turn 8: 6.56 s -> 3.12 s).

With every setting applied: **8B 0.66-0.81 s per turn, 27B 2.76-2.98 s, same
87.3 %**. The 8B stayed resident. When warm, decode is 77 % of a turn; with a
cold, reordered prompt it is 12 %. Optimising decode before fixing the prompt
layout works on the minority term.

### Speculative decoding: no effect here

| 8B, llama.cpp | decode tok/s |
|---|---:|
| no speculation | 42.3 |
| `ngram-simple` / `ngram-mod` | 42.4 / 42.4 |
| `ngram-cache` | 15.3 (9 % of drafts accepted) |

A tool call is ~23 tokens whose useful content comes from the user's sentence:
there is nothing to copy. Draft-model speculation (8B drafting for the 27B)
failed on incompatible vocabularies, and the server **started anyway** and ran
without speculation; only its log said so. Reading the log is part of the
measurement.

### Configuration traps

Three times in one day a model looked slow or wrong because of a setting:
reasoning on by default (27B: empty answers, 67 s under load), sliding-window
attention without checkpoints (latency drift), and reasoning on by default on
gemma4 behind Ollama's `/v1` endpoint, where `reasoning_effort: "none"` made the
token counter report 28 tokens while ~234 were still generated (9-15 s per
call). Only the native `/api/chat` with `think: false` actually turned it off
(28 tokens, 3.2 s). For that reason the gemma4 latencies in the reference files
are flagged as invalid; its scores are not affected. Rule adopted: prove that
reasoning is off *by the latency, not the counter*, and check the cache flags,
before judging a model.

### Shadow evaluation (beyond this task)

The same discipline was applied to about ten other LLM tasks of the system by
running a challenger model in shadow behind the incumbents for four days (148
pairs, outputs logged, never used). Raw agreement was misleading (`""` vs
`null`, currency symbols), so outputs were normalised and every remaining
divergence read by hand. Aggregates: e-mail classification 64 pairs, 70 %
normalised agreement, divergences in the challenger's favour; appointment
extraction 30 pairs, 86 %; order extraction 12 pairs, 16 %, challenger clearly
better. Shadow latencies were discarded: the challenger queued behind live
traffic. Individual examples are not published (they are real personal
messages), and the shadow tooling lives in another part of the system.

## Running it

Python >= 3.11, standard library only (pytest for the tests).

```bash
# Any OpenAI-compatible server with tool calling, e.g. llama.cpp:
#   llama-server -m model.gguf --jinja --port 8080 --cache-ram 2048
export LLM_BASE_URL=http://localhost:8080/v1
export LLM_MODEL=model.gguf            # sent as "model" in the request
export LLM_NAME=my-model               # label in result files (optional)
# export LLM_API_KEY=...               # hosted endpoints
# export LLM_EXTRA='{"chat_template_kwargs": {"enable_thinking": false}}'

python3 -m llmbench run --runs 3                          # 63 cases, production pipeline (v4)
python3 -m llmbench run --cases data/paraphrases.jsonl    # register robustness, 135 cases
python3 -m llmbench run --mode raw --schema schema/history/v1_tool_schema.json   # original protocol

python3 -m llmbench report results/runs/*.jsonl           # markdown tables + every failure
python3 -m llmbench report --csv results/runs/*.jsonl

python3 tools/build_summary.py      # rebuild results/SUMMARY.md and CSVs from results/reference/
python3 perf/fit_laws.py            # refit the decode and prefill laws from perf/*.csv
python3 perf/prefix_probe.py --interleave   # see what your server re-prefills
python3 tools/gguf_inspect.py model.gguf    # tensor types actually in a GGUF

python3 -m pytest -q                # 63 tests, no server needed
```

Several models: copy `config/models.example.toml` to `config/models.toml`.
`LLM_BASE_URL` overrides the endpoint of every selected model. Before comparing
models, do a dry run and check that the `mode` column says `tool_call`, not
`text_json`: the latter means the runtime or chat template did not parse the
call and you are measuring your serving stack.

Reading the results: *exact* is the share of commands that would reach the
player correctly; `action` and `kind` are the classification part; `query` and
`artist` are compared after normalisation against a list of accepted variants.
Indicative thresholds used for a resident model: exact >= 90 %, `action` and
`kind` >= 95 %, out-of-scope 100 %, p95 < 2 s. Case files, categories (`base`,
`song`, `controle`, `hors_perimetre`...) and the system prompt are in French,
which is the task; the code and documentation are in English.

## Repository layout

| Path | Content |
|---|---|
| `llmbench/` | runner (`cli.py`), OpenAI-compatible client, scoring, room/volume extractor, production pipeline, report |
| `data/` | 63 reference cases; 135 register paraphrases (+ the 45-case pilot) |
| `schema/` | production tool schema (v4) and system prompt; `history/` holds v1-v3 |
| `config/` | room vocabulary (`zones.json`), example model list |
| `results/reference/` | the raw result files behind every number above |
| `results/SUMMARY.md` | generated tables, per category, with every failing case |
| `perf/` | throughput measurements (CSV), law fitting, prefix-cache probe |
| `tools/` | summary builder, paraphrase generator, GGUF header inspector |
| `tests/` | scoring, extractor, pipeline, end-to-end runner against a fake server, re-scoring of all reference records, law fits |

## Status and limitations

- Extracted from a personal homelab. This is the evaluation side; the assistant,
  the music bridge and the routing layer that consumed these results are not
  included. The bench ran on one machine, one language, one task.
- The 63 cases were written by one person and the paraphrase grid is synthetic;
  neither represents the diversity of real speakers. Real utterances from other
  people were planned (`EXTRA_REAL` in the generator) and never collected.
- Several comparisons rest on single runs (27B and gemma4 on v4: 1 x 63) or on
  small samples (history effect n = 12, escalation signal n = 45). They are
  reported as such.
- The throughput laws are fitted on 3 distinct dense models (5 points). The
  "GB read per token" is approximated by the weight file size (KV-cache reads
  ignored). The MoE row is a consistency check, not a fit point.
- The prefix-cache, speculative-decoding and conversation benches were run with
  throw-away scripts that were not kept; their numbers come from the notes
  written that night. `perf/prefix_probe.py` is a re-implementation of the
  method for this repository and has only been tested against a fake server.
- The Bonsai 27B is no longer served; that row cannot be re-run as is.
- Latencies in `results/reference/` depend on the serving state at the time
  (cache warmth, concurrent load). The 27B's 5.7 s median in the v4 run is not
  comparable to its 2.8 s per-turn figure, which was measured separately with a
  warm prefix and a compact output.

## License

Copyright (C) 2026 Laurent.

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU Affero General Public License as published by the Free
Software Foundation, either version 3 of the License, or (at your option) any
later version. See [`LICENSE`](LICENSE).
