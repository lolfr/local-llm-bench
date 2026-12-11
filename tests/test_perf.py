from pathlib import Path

import pytest

from perf import fit_laws, prefix_probe

PERF = Path(__file__).resolve().parent.parent / "perf"


def test_fit_through_origin_recovers_exact_law():
    xs = [1 / g for g in (2.0, 5.0, 8.0)]
    k, r2 = fit_laws.fit_through_origin(xs, [100 * x for x in xs])
    assert k == pytest.approx(100) and r2 == pytest.approx(1)


def test_loglog_slope_of_inverse_law_is_minus_one():
    gb = [1.0, 2.0, 4.0, 8.0]
    assert fit_laws.loglog_slope(gb, [90 / g for g in gb]) == pytest.approx(-1)


def test_decode_fit_on_shipped_measurements():
    d = fit_laws.decode_fit(fit_laws.read(PERF / "decode_bandwidth.csv"))
    assert d["n"] == 5
    assert 85 < d["B_gb_s"] < 95           # effective bandwidth of the test machine (120 GB/s nominal)
    assert d["loglog_slope"] == pytest.approx(-1, abs=0.1)
    assert d["r2"] > 0.95


def test_prefill_fit_on_shipped_measurements():
    p = fit_laws.prefill_fit(fit_laws.read(PERF / "prefill_compute.csv"))
    assert 3.0e12 < p["C_flops"] < 3.7e12


def test_fit_laws_cli_runs(capsys):
    fit_laws.main([])
    out = capsys.readouterr().out
    assert "B = " in out and "TFLOP/s" in out


def test_prefix_probe_sequence_with_fake_server():
    calls = []

    def fake_send(base_url, system, user, model=""):
        calls.append(system)
        return {"wall_s": 0.1, "prompt_n": len(system), "prompt_ms": 1.0, "predicted_ms": 2.0}

    rows = prefix_probe.run("http://unused", k=4, interleave=True, send=fake_send)
    assert [r["variant"] for r in rows] == ["identical", "last block differs",
                                            "first block differs", "same blocks, reordered"]
    assert len(calls) == 12                       # warm + interleave + measured, per variant
    assert calls[1].startswith("Tu es un correcteur")   # unrelated prompt interleaved
    v = dict(prefix_probe.variants(4))
    assert v["identical"] == prefix_probe.system_prompt([0, 1, 2, 3])
    assert v["same blocks, reordered"] != v["identical"]
    assert sorted(v["same blocks, reordered"]) == sorted(v["identical"])  # same content, other order
