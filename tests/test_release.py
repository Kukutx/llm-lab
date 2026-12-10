"""Eval evidence and release gating, against a fake server and a fabricated finished run.

Each test maps to a failure mode found in the V6 audits: scores not matching outputs (C04), a run loosening its
own gate (C01), the served file changing after approval (C02), too few items (C09), tool calls in text mode (C06).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llmlab import evals, lms, release
from llmlab.client import LMStudio
from llmlab.pipeline import workspace_id
from llmlab.util import digest, read_json, sha256_file, write_json


def make_suite(path: Path, n: int) -> evals.Suite:
    rows = [{"id": f"q{i}", "messages": [{"role": "user", "content": f"what is {i}+1?"}], "expected": i + 1, "scorer": "number"} for i in range(n)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return evals.load_suite(path)


def fabricate_run(s, client, suite: evals.Suite, run_id="r1", gguf_bytes=b"GGUF-candidate"):
    """Lay out a completed run the way Pipeline would, with real eval reports from the fake server."""
    ws = workspace_id(s)
    run = s.runs / run_id
    run.mkdir(parents=True)
    cfg = {"id": run_id, "base": {"path": "x"}, "data": {}, "eval": {"suites": [str(suite.path)], "decoding": {}}}
    write_json(run / "experiment.json", cfg)
    gguf = run / f"{run_id}-tuned-q8_0.gguf"
    gguf.write_bytes(gguf_bytes)
    models = s.workspace / "lms-models"
    lms_path = f"llmlab-{ws}/{run_id}/{gguf.name}"
    (models / lms_path).parent.mkdir(parents=True, exist_ok=True)
    (models / lms_path).write_bytes(gguf_bytes)
    base_dir = run / "baseline-evals" / suite.name
    evals.run_suite(client, "base", suite, base_dir, evals.Decoding(), {"gguf_sha256": "b" * 64})
    cand_dir = run / "evals" / suite.name
    evals.run_suite(client, f"llmlab-{run_id}", suite, cand_dir, evals.Decoding(), {"gguf_sha256": sha256_file(gguf)})
    st = {
        "run_id": run_id, "state": "completed", "config_digest": digest(cfg),
        "stages": {
            "quantize": {"state": "done", "outputs": {gguf.name: sha256_file(gguf)}},
            "baseline": {"state": "done", "gguf_sha256": "b" * 64, "reports": {suite.name: f"baseline-evals/{suite.name}"}},
            "deploy": {"state": "done", "lms_model_key": f"{run_id}-key", "lms_path": lms_path, "gguf_sha256": sha256_file(gguf)},
            "evaluate": {"state": "done", "reports": {suite.name: f"evals/{suite.name}"}},
        },
    }
    write_json(run / "status.json", st)
    return run, models, lms_path


@pytest.fixture
def setup(fake_server, lab, monkeypatch):
    def base_wrong_every_third(model, messages):
        i = int(messages[-1]["content"].split()[2].split("+")[0])
        if model.startswith("llmlab-"):
            return str(i + 1)
        return str(i + 1) if i % 3 else "0"

    srv, s = fake_server(base_wrong_every_third)
    (lab / "configs" / "release-policy.toml").write_text(
        "min_items = 50\n[suites.target]\nmin_accuracy = 0.9\nmin_gain = 0.1\n", encoding="utf-8"
    )
    suite = make_suite(lab / "target.jsonl", 60)
    client = LMStudio(s)
    run, models, lms_path = fabricate_run(s, client, suite)
    monkeypatch.setattr(lms, "models_dir", lambda _s: models)
    monkeypatch.setattr(lms, "list_models", lambda _s: [{"modelKey": "r1-key", "path": lms_path}])
    return s, suite, run, models, lms_path


def test_approved_run_activates_and_records_policy(setup):
    s, suite, run, *_ = setup
    a = release.assess(s, "r1")
    assert a["approved"], a["checks"]
    assert a["comparisons"]["target"]["acc_b"] == 1.0
    ptr = release.activate(s, "r1")
    assert ptr["policy_digest"] == a["policy_digest"]
    assert release.active(s)["run_id"] == "r1"


def test_tampered_score_is_rejected(setup):
    s, suite, run, *_ = setup
    res = run / "evals" / "target" / "results.jsonl"
    rows = [json.loads(line) for line in res.read_text().splitlines()]
    rows[0]["output"] = "wrong"  # output changed but stored score still says correct
    res.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rep = read_json(run / "evals" / "target" / "report.json")
    rep["results_sha256"] = sha256_file(res)  # attacker also fixes the hash
    write_json(run / "evals" / "target" / "report.json", rep)
    a = release.assess(s, "r1")
    assert not a["approved"]
    assert any("disagrees" in c["detail"] for c in a["checks"] if not c["ok"])


def test_policy_lives_outside_the_run(setup, lab):
    s, *_ = setup
    assert release.assess(s, "r1")["approved"]
    (lab / "configs" / "release-policy.toml").write_text("min_items = 50\n[suites.target]\nmin_accuracy = 1.01\n", encoding="utf-8")
    assert not release.assess(s, "r1")["approved"]


def test_served_file_swapped_after_eval_is_rejected(setup):
    s, suite, run, models, lms_path = setup
    (models / lms_path).write_bytes(b"something else")
    a = release.assess(s, "r1")
    assert not a["approved"]
    with pytest.raises(PermissionError, match="LM Studio serves the same file"):
        release.activate(s, "r1")


def test_active_pointer_detects_later_swap(setup):
    s, suite, run, models, lms_path = setup
    release.activate(s, "r1")
    (models / lms_path).write_bytes(b"swapped later")
    with pytest.raises(RuntimeError, match="no longer matches"):
        release.active(s)


def test_too_few_items_is_rejected(fake_server, lab, monkeypatch):
    srv, s = fake_server(lambda m, msgs: str(int(msgs[-1]["content"].split()[2].split("+")[0]) + 1) if m.startswith("llmlab-") else "0")
    (lab / "configs" / "release-policy.toml").write_text("min_items = 50\n", encoding="utf-8")
    suite = make_suite(lab / "tiny.jsonl", 3)
    run, models, lms_path = fabricate_run(s, LMStudio(s), suite)
    monkeypatch.setattr(lms, "models_dir", lambda _s: models)
    a = release.assess(s, "r1")
    assert not a["approved"]
    assert any(c["check"] == "tiny: enough items" and not c["ok"] for c in a["checks"])


def test_guard_suite_blocks_regression(fake_server, lab, monkeypatch):
    srv, s = fake_server(lambda m, msgs: "0" if m.startswith("llmlab-") else str(int(msgs[-1]["content"].split()[2].split("+")[0]) + 1))
    (lab / "configs" / "release-policy.toml").write_text("min_items = 30\n[suites.guard]\nmax_drop = 0.1\n", encoding="utf-8")
    suite = make_suite(lab / "guard.jsonl", 40)
    run, models, lms_path = fabricate_run(s, LMStudio(s), suite)
    monkeypatch.setattr(lms, "models_dir", lambda _s: models)
    a = release.assess(s, "r1")
    assert not a["approved"]
    assert any(c["check"] == "guard: no regression" and not c["ok"] for c in a["checks"])


def test_tool_call_in_text_eval_counts_as_wrong(fake_server, lab):
    srv, s = fake_server(lambda m, msgs: {"content": "1", "tool_calls": [{"id": "t", "type": "function", "function": {"name": "noop", "arguments": "{}"}}]})
    suite = make_suite(lab / "s.jsonl", 1)
    rep = evals.run_suite(LMStudio(s), "m", suite, lab / "out", evals.Decoding())
    assert rep["summary"]["correct"] == 0


def test_eval_request_cannot_be_mutated_by_caller(fake_server, lab):
    srv, s = fake_server(lambda m, msgs: "ok")
    msgs = [{"role": "user", "content": "hi"}]
    client = LMStudio(s)
    client.chat("m", msgs)
    msgs[0]["role"] = "evil"
    assert srv.requests[-1]["body"]["messages"][0]["role"] == "user"


def test_answer_from_a_different_model_is_an_error(fake_server, lab):
    srv, s = fake_server(lambda m, msgs: "1")
    import llmlab.client as client_mod

    real = client_mod.LMStudio._request

    def swap(self, method, path, body=None, timeout=None):
        r = real(self, method, path, body, timeout)
        if path.endswith("chat/completions"):
            r["model"] = "some-other-model"
        return r

    client_mod.LMStudio._request = swap
    try:
        suite = make_suite(lab / "s.jsonl", 1)
        rep = evals.run_suite(LMStudio(s), "m", suite, lab / "out", evals.Decoding())
    finally:
        client_mod.LMStudio._request = real
    assert rep["summary"]["errors"] == 1 and rep["summary"]["correct"] == 0


def test_decoding_rejects_unbounded_budget():
    with pytest.raises(ValueError):
        evals.Decoding.from_config({"max_tokens": 10**9})
    with pytest.raises(ValueError):
        evals.Decoding.from_config({"surprise": 1})
