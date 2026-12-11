"""End to end: run the CLI against a fake OpenAI-compatible server selected by LLM_BASE_URL."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llmbench import cli, client

ANSWERS = {   # utterance -> tool-call arguments the fake model returns
    "Joue moi Jolene dans le salon": {"action": "play", "kind": "song", "query": "Jolene"},
    "Monte un peu le son dans le salon": {"action": "volume"},
    "Mets du Radiohead": {"action": "play", "kind": "artist", "query": "du Radiohead"},
    "Passe cette chanson, je n'aime pas": {"action": "pause"},   # a real failure mode of the 8B
}


class FakeServer(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeServer.seen.append((self.path, self.headers.get("Authorization"), body))
        utt = body["messages"][-1]["content"]
        if utt == "Quelle heure est-il ?":
            msg = {"role": "assistant", "content": "Je ne peux pas."}
        elif utt == "BOOM":
            self.send_response(500)
            self.end_headers()
            return
        else:
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"type": "function", "function": {"name": "music_intent",
                                                  "arguments": json.dumps(ANSWERS[utt])}}]}
        data = json.dumps({"choices": [{"message": msg}], "usage": {"completion_tokens": 20}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), FakeServer)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    FakeServer.seen.clear()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


CASES = [
    {"id": "B01", "cat": "base", "utterance": "Joue moi Jolene dans le salon",
     "expect": {"action": "play", "kind": "song", "query": ["jolene"], "artist": None, "zones": ["salon"]}},
    {"id": "V02", "cat": "volume", "utterance": "Monte un peu le son dans le salon",
     "expect": {"action": "volume", "volume_direction": "up", "zones": ["salon"]}},
    {"id": "A01", "cat": "artist", "utterance": "Mets du Radiohead",
     "expect": {"action": "play", "kind": "artist", "query": ["radiohead"], "artist": None, "zones": None}},
    {"id": "C04", "cat": "controle", "utterance": "Passe cette chanson, je n'aime pas", "expect": {"action": "next"}},
    {"id": "H01", "cat": "hors_perimetre", "utterance": "Quelle heure est-il ?", "expect": {"action": "none"}},
    {"id": "E01", "cat": "error", "utterance": "BOOM", "expect": {"action": "play"}},
]


def test_run_end_to_end_with_env_base_url(server, tmp_path, monkeypatch):
    cases = tmp_path / "cases.jsonl"
    cases.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in CASES), encoding="utf-8")
    monkeypatch.setenv("LLM_BASE_URL", server)
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setenv("LLM_NAME", "fake")
    monkeypatch.setenv("LLM_API_KEY", "test-token")
    monkeypatch.setenv("LLM_EXTRA", '{"chat_template_kwargs": {"enable_thinking": false}}')
    out = tmp_path / "runs"
    rc = cli.main(["run", "--models", str(tmp_path / "absent.toml"), "--cases", str(cases),
                   "--out", str(out), "--runs", "2"])
    assert rc == 0
    files = list(out.glob("fake-*.jsonl"))
    assert len(files) == 1
    recs = [json.loads(l) for l in files[0].read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 12
    verdict = {r["id"]: r["ok"] for r in recs}
    assert verdict == {"B01": True, "V02": True, "A01": True, "C04": False, "H01": True, "E01": False}
    assert {r["mode"] for r in recs if r["id"] == "E01"} == {"error"}
    path, auth, body = FakeServer.seen[0]
    assert path == "/v1/chat/completions" and auth == "Bearer test-token"
    assert body["model"] == "fake-model" and body["temperature"] == 0.0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["tools"][0]["function"]["name"] == "music_intent"


def test_raw_mode_scores_model_output_as_is(server, tmp_path, monkeypatch):
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps(CASES[1], ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("LLM_BASE_URL", server)
    out = tmp_path / "runs"
    cli.main(["run", "--models", str(tmp_path / "absent.toml"), "--cases", str(cases),
              "--out", str(out), "--mode", "raw"])
    rec = json.loads(next(out.glob("*.jsonl")).read_text(encoding="utf-8"))
    assert rec["ok"] is False and rec["fields"]["zones"] is False    # the model forgot the zone


def test_no_model_selected_is_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    assert cli.main(["run", "--models", str(tmp_path / "absent.toml")]) == 2


def test_env_overrides_every_configured_model():
    models = [{"name": "a", "base_url": "http://x/v1", "model": "m1"},
              {"name": "b", "base_url": "http://y/v1", "model": "m2", "extra": {"k": 1}}]
    out = client.models_from_env(models, {"LLM_BASE_URL": "http://z/v1", "LLM_EXTRA": '{"j": 2}'})
    assert [m["base_url"] for m in out] == ["http://z/v1"] * 2
    assert [m["name"] for m in out] == ["a", "b"] and out[1]["extra"] == {"k": 1, "j": 2}
    assert client.models_from_env(models, {}) is models


def test_report_cli(tmp_path, capsys):
    from pathlib import Path
    ref = Path(__file__).resolve().parent.parent / "results" / "reference" / "v4-production"
    assert cli.main(["report", "--csv", "--session", "v4", *map(str, sorted(ref.glob("*.jsonl")))]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("session,model,records,cases,exact") and len(out) == 4
