from __future__ import annotations

import json
import multiprocessing

import pytest

from llmlab import data, evals, rag, stats
from llmlab.client import normalize_messages
from llmlab.util import LockBusy, file_lock


def item(scorer, expected, **kw):
    return {"id": "x", "messages": [{"role": "user", "content": "q"}], "scorer": scorer, "expected": expected, **kw}


@pytest.mark.parametrize(
    "scorer,expected,output,ok",
    [
        ("number", 37, "17 + 20 = **37**.", True),
        ("number", 37, "37 or maybe 38", False),
        ("number", 2.5, "2,5", True),
        ("json", {"a": 1}, '{"a": 1}', True),
        ("json", {"a": 1}, '```json\n{"a": 1}\n```', False),
        ("json", {"a": 1}, '{"a": 1, "b": 2}', False),
        ("contains", "Paris", "The capital is paris.", True),
        ("contains", "北京", "首都是北京。", True),
        ("exact", "banana", " banana ", True),
        ("exact", "banana", "Banana!", False),
        ("choice", "C", "C", True),
        ("choice", "C", "The answer is B.", False),
        ("regex", r"^\d{4}-\d{2}$", "2026-12", True),
        ("json", {"ok": True}, '{"ok": 1}', False),
        ("json", {"n": 1}, '{"n": true}', False),
        ("json", {"p": 2}, '{"p": 2.0}', True),
        ("json", {"a": 1}, '{"a": 2, "a": 1}', False),
    ],
)
def test_scorers(scorer, expected, output, ok):
    assert evals.score(item(scorer, expected), output) is ok


def test_json_fences_only_when_allowed():
    assert evals.score(item("json", {"a": 1}, allow_fences=True), '```json\n{"a": 1}\n```')


def test_judge_rejects_truncation_tool_calls_and_errors():
    it = item("exact", "ok")
    assert evals.judge(it, {"output": "ok", "finish_reason": "stop"})
    assert not evals.judge(it, {"output": "ok", "finish_reason": "length"})
    assert not evals.judge(it, {"output": "ok", "finish_reason": "stop", "tool_calls": [{"id": "1"}]})
    assert not evals.judge(it, {"output": "ok", "finish_reason": "stop", "error": "boom"})


def test_wilson_small_sample_is_wide():
    lo, hi = stats.wilson(1, 1)
    assert lo < 0.25 and hi == 1.0
    lo, hi = stats.wilson(90, 100)
    assert 0.82 < lo < 0.9 < hi < 0.95


def test_mcnemar():
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.mcnemar_exact(0, 10) < 0.01
    assert stats.mcnemar_exact(5, 5) == 1.0


def test_normalize_messages_is_a_deep_copy():
    src = [{"role": "user", "content": "hi"}]
    out = normalize_messages(src)
    src[0]["role"] = "evil"
    assert out[0]["role"] == "user"
    with pytest.raises(ValueError):
        normalize_messages([{"role": "evil", "content": "x"}])


def _hold(path, started, release):
    with file_lock(path):
        started.set()
        release.wait(10)


def test_file_lock_excludes_other_processes(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    started, release = ctx.Event(), ctx.Event()
    p = ctx.Process(target=_hold, args=(str(tmp_path / "l"), started, release))
    p.start()
    try:
        assert started.wait(30)
        with pytest.raises(LockBusy), file_lock(tmp_path / "l"):
            pass
    finally:
        release.set()
        p.join(30)
    with file_lock(tmp_path / "l"):
        pass


def test_lock_released_when_holder_dies(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    started, release = ctx.Event(), ctx.Event()
    p = ctx.Process(target=_hold, args=(str(tmp_path / "l"), started, release))
    p.start()
    assert started.wait(30)
    p.kill()
    p.join(30)
    with file_lock(tmp_path / "l"):
        pass


def test_dataset_rejects_leakage_into_eval(tmp_path):
    made = data.make_extract_task(tmp_path, n_train=20, n_val=5, n_eval=10)
    suite = tmp_path / "suite.jsonl"
    suite.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in made["suite"]), encoding="utf-8")
    assert data.check_dataset(tmp_path / "train.jsonl", tmp_path / "validation.jsonl", [suite]) == {"train": 20, "validation": 5}
    leaked = dict(made["suite"][0])
    leaked["messages"] = made["train"][3]["messages"][:-1]
    suite.write_text(json.dumps(leaked, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="also appears in training"):
        data.check_dataset(tmp_path / "train.jsonl", tmp_path / "validation.jsonl", [suite])


def test_dataset_rejects_duplicates_across_splits(tmp_path):
    made = data.make_extract_task(tmp_path, n_train=10, n_val=3, n_eval=4)
    val = made["validation"]
    val[0] = dict(made["train"][0], id="dup")
    (tmp_path / "validation.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate prompt"):
        data.check_dataset(tmp_path / "train.jsonl", tmp_path / "validation.jsonl", [])


def test_chunker_keeps_headings_and_size():
    text = "# Title\n\nintro\n\n## Part A\n\n" + ("word " * 400) + "\n\n## Part B\n\nshort"
    chunks = rag.chunk_text(text, max_chars=600, overlap=50)
    assert all(len(c.text) <= 700 for c in chunks)
    assert chunks[-1].heading == "Title > Part B"
    assert any(c.heading == "Title > Part A" for c in chunks)


def test_answer_parses_grouped_citations(fake_server, lab):
    from llmlab.client import LMStudio

    srv, s = fake_server(lambda m, msgs: "A [1, 2]. B [3]，C [9]")
    idx = rag.Index(lab / "i.sqlite", LMStudio(s), "emb")
    (lab / "doc.md").write_text("# H\n\none\n\n# I\n\ntwo\n\n# J\n\nthree", encoding="utf-8")
    idx.add_paths([lab / "doc.md"])
    r = rag.answer(idx, LMStudio(s), "m", "question", k=3)
    assert r["cited"] == [1, 2, 3, 9]
    assert not r["citations_valid"]  # [9] points at a source that was not given
    idx.close()


def test_publish_scrubs_local_paths(tmp_path, lab):
    from llmlab.config import load_settings
    from llmlab.publish import _scrub

    s = load_settings(lab)
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"p": str(s.root / "evals" / "x.jsonl"), "h": str(s.root).replace("\\", "/")}), encoding="utf-8")
    _scrub(tmp_path, s)
    text = f.read_text(encoding="utf-8")
    assert str(s.root) not in text and str(s.root).replace("\\", "/") not in text
    assert json.dumps(str(s.root))[1:-1] not in text
    assert "<llm-lab>" in text


def test_fts_terms_cover_cjk_and_latin():
    terms = rag._fts_terms("LoRA 微调的原理是什么")
    assert "lora" in terms and "微调的" in terms
