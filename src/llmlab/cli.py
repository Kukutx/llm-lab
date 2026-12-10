"""Command line: `python -m llmlab <command>` or `llmlab <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, bench, data, doctor, evals, pipeline, rag, release
from .client import LMStudio
from .config import load_settings
from .util import utc_now, write_jsonl


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _model(s, name: str | None) -> str:
    if name in (None, "active"):
        if name == "active":
            ptr = release.active(s)
            if not ptr:
                raise SystemExit("no active model; activate a run first")
            return ptr["identifier"]
        return s.chat_model
    return name


def cmd_doctor(s, a):
    _print(doctor.run_doctor(s))


def cmd_models(s, a):
    for m in LMStudio(s).models():
        loaded = ",".join(i["id"] for i in m.get("loaded_instances", [])) or "-"
        q = (m.get("quantization") or {}).get("name", "")
        print(f"{m.get('type', ''):10} {m.get('key', ''):45} {m.get('params_string') or '':7} {q:8} loaded: {loaded}")


def cmd_chat(s, a):
    c = LMStudio(s)
    model = _model(s, a.model)
    if a.model == "active":
        ptr = release.active(s)
        if ptr["identifier"] not in c.loaded_ids():
            from . import lms

            lms.run(s, "load", ptr["lms_model_key"], "--identifier", ptr["identifier"], "-y")
    msgs = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": a.text}]
    r = c.chat(model, msgs, temperature=a.temperature, max_tokens=a.max_tokens,
               extra={"reasoning_effort": "none"} if a.no_reasoning else None)
    print(r.content)
    if a.reasoning and r.reasoning:
        print("\n--- reasoning ---\n" + r.reasoning)
    tps = r.tokens_per_second
    print(f"\n[{model} | {r.usage.get('completion_tokens')} tok | {tps:.1f} tok/s | ttft {r.ttft:.2f}s]" if tps else f"\n[{model}]", file=sys.stderr)


def cmd_bench(s, a):
    out = s.workspace / "bench" / f"{a.model.replace('/', '_')}-{utc_now().replace(':', '')}.json"
    rep = bench.run_bench(LMStudio(s), a.model, repeats=a.repeats, max_tokens=a.max_tokens, out=out)
    for kind, r in rep["results"].items():
        m = r["median"]
        print(f"{kind:5}  decode {m['tokens_per_second']} tok/s  ttft {m['ttft_s']} s  prefill {m['prefill_tok_s']} tok/s  wall {m['wall_s']} s")
    print(f"saved {out}")


def cmd_eval(s, a):
    c = LMStudio(s)
    model = _model(s, a.model)
    suite = evals.load_suite(a.suite)
    out = Path(a.out) if a.out else s.workspace / "evals" / f"{suite.name}-{model.replace('/', '_')}-{utc_now().replace(':', '')}"
    dec = evals.Decoding(temperature=a.temperature, seed=a.seed, max_tokens=a.max_tokens, system_prefix=a.system_prefix,
                         reasoning="off" if a.no_reasoning else "")

    def tick(n, total, row):
        mark = "." if row["correct"] else ("E" if row.get("error") else "x")
        print(mark, end="" if n < total else "\n", flush=True)

    rep = evals.run_suite(c, model, suite, out, dec, {"lms_model_key": a.model}, progress=tick)
    sm = rep["summary"]
    print(f"{suite.name} on {model}: {sm['correct']}/{sm['n']} = {sm['accuracy']:.1%} (95% CI {sm['wilson95'][0]:.1%}-{sm['wilson95'][1]:.1%}),"
          f" errors {sm['errors']}, truncated {sm['truncated']}")
    for tag, v in sm["by_tag"].items():
        print(f"  {tag:20} {v['correct']}/{v['n']}")
    print(f"saved {out}")


def cmd_compare(s, a):
    suite = evals.load_suite(a.suite)
    ra, rb = evals.verify_report(a.a, suite), evals.verify_report(a.b, suite)
    _print(evals.compare(ra["correct"], rb["correct"]))


def cmd_rag(s, a):
    c = LMStudio(s)
    idx = rag.Index(Path(a.index) if a.index else s.workspace / "rag" / "index.sqlite", c, a.embedding or s.embedding_model)
    try:
        if a.rag_cmd == "add":
            _print(idx.add_paths(a.paths, progress=lambda f, n: print(f"  {f} ({n} chunks)")))
        elif a.rag_cmd == "stats":
            _print(idx.stats())
        elif a.rag_cmd == "search":
            for h in idx.search(a.query, k=a.k, mode=a.mode):
                print(f"{h['score']:.4f}  {Path(h['path']).name} | {h['heading']}\n    {h['text'][:200].replace(chr(10), ' ')}")
        elif a.rag_cmd == "ask":
            r = rag.answer(idx, c, _model(s, a.model), a.question, k=a.k)
            print(r["answer"])
            print("\nsources:")
            for src in r["sources"]:
                print(f"  [{src['n']}] {src['path']}" + (f" — {src['heading']}" if src["heading"] else ""))
            if not r["citations_valid"]:
                print("warning: the answer has no valid citations", file=sys.stderr)
        elif a.rag_cmd == "eval":
            from .util import read_jsonl

            items = read_jsonl(a.items)
            for mode in ("dense", "sparse", "hybrid"):
                r = rag.eval_retrieval(idx, items, k=a.k, mode=mode)
                print(f"{mode:7} recall@{a.k} {r['recall_at_k']:.2f}  MRR {r['mrr']:.2f}  (n={r['n']})")
    finally:
        idx.close()


def cmd_data(s, a):
    if a.data_cmd == "demo":
        out = Path(a.out)
        made = data.make_extract_task(out, n_train=a.train, n_val=a.val, n_eval=a.eval, seed=a.seed)
        suite_path = Path(a.suite)
        write_jsonl(suite_path, made["suite"])
        print(f"wrote {out / 'train.jsonl'} ({len(made['train'])}), {out / 'validation.jsonl'} ({len(made['validation'])}), {suite_path} ({len(made['suite'])})")
    elif a.data_cmd == "check":
        _print(data.check_dataset(Path(a.train), Path(a.validation), [Path(x) for x in a.suites]))


def cmd_run(s, a):
    cfg = pipeline.load_experiment(a.config, s.root)
    st = pipeline.Pipeline(s, cfg).execute(resume=a.resume, until=a.until)
    print(f"run {st['run_id']}: {st['state']}")


def cmd_runs(s, a):
    for r in pipeline.list_runs(s):
        print(f"{r['run_id']:30} {r['state'] or '':10} {r['created'] or '':22} {','.join(r['stages'])}")


def cmd_status(s, a):
    _print(pipeline.Run(s, a.run_id).status)


def cmd_assess(s, a):
    r = release.assess(s, a.run_id)
    for c in r["checks"]:
        print(f"  {'ok ' if c['ok'] else 'NO '} {c['check']}" + (f"  ({c['detail']})" if c["detail"] else ""))
    print("APPROVED" if r["approved"] else "REJECTED")
    sys.exit(0 if r["approved"] else 1)


def cmd_activate(s, a):
    _print(release.activate(s, a.run_id))


def cmd_publish(s, a):
    from . import publish

    if a.dataset:
        print(publish.publish_dataset(s, a.dataset, Path(a.train), Path(a.validation), [Path(x) for x in a.suites], a.private))
    if a.run_id:
        print(publish.publish_run(s, a.run_id, a.repo, a.dataset, a.private))


def cmd_active(s, a):
    _print({"active": release.active(s), "history": release.history(s)})


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llmlab", description="Local LLM lab on LM Studio")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--root", help="project root (default: nearest folder with configs/lab.toml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="probe hardware, LM Studio, training and conversion tools")
    sub.add_parser("models", help="list LM Studio models")

    c = sub.add_parser("chat", help="one message to a model (default: models.chat; 'active' = released fine-tune)")
    c.add_argument("text")
    c.add_argument("--model")
    c.add_argument("--system")
    c.add_argument("--temperature", type=float, default=0.2)
    c.add_argument("--max-tokens", type=int, default=1024)
    c.add_argument("--reasoning", action="store_true", help="also print the reasoning text if the model returns one")
    c.add_argument("--no-reasoning", action="store_true", help="ask the server to disable reasoning")

    b = sub.add_parser("bench", help="measure decode speed, time to first token and prefill speed")
    b.add_argument("model")
    b.add_argument("--repeats", type=int, default=3)
    b.add_argument("--max-tokens", type=int, default=128)

    e = sub.add_parser("eval", help="run an evaluation suite against a model")
    e.add_argument("suite")
    e.add_argument("--model")
    e.add_argument("--out")
    e.add_argument("--temperature", type=float, default=0.0)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--max-tokens", type=int, default=512)
    e.add_argument("--system-prefix", default="")
    e.add_argument("--no-reasoning", action="store_true", help="ask the server to disable reasoning (reasoning_effort=none)")

    cp = sub.add_parser("compare", help="paired comparison of two report folders on the same suite")
    cp.add_argument("suite")
    cp.add_argument("a")
    cp.add_argument("b")

    r = sub.add_parser("rag", help="local retrieval over your files")
    r.add_argument("--index")
    r.add_argument("--embedding")
    rs = r.add_subparsers(dest="rag_cmd", required=True)
    ra = rs.add_parser("add")
    ra.add_argument("paths", nargs="+")
    rs.add_parser("stats")
    rq = rs.add_parser("search")
    rq.add_argument("query")
    rq.add_argument("-k", type=int, default=5)
    rq.add_argument("--mode", choices=["hybrid", "dense", "sparse"], default="hybrid")
    rk = rs.add_parser("ask")
    rk.add_argument("question")
    rk.add_argument("--model")
    rk.add_argument("-k", type=int, default=5)
    re_ = rs.add_parser("eval")
    re_.add_argument("items", help='JSONL of {"q": ..., "source": substring of the expected file path}')
    re_.add_argument("-k", type=int, default=5)

    d = sub.add_parser("data", help="training data tools")
    ds = d.add_subparsers(dest="data_cmd", required=True)
    dd = ds.add_parser("demo", help="generate the multilingual order-extraction task")
    dd.add_argument("--out", default="workspace/datasets/extract")
    dd.add_argument("--suite", default="evals/extract.jsonl")
    dd.add_argument("--train", type=int, default=480)
    dd.add_argument("--val", type=int, default=48)
    dd.add_argument("--eval", type=int, default=120)
    dd.add_argument("--seed", type=int, default=7)
    dc = ds.add_parser("check")
    dc.add_argument("train")
    dc.add_argument("validation")
    dc.add_argument("suites", nargs="*")

    ru = sub.add_parser("run", help="run a fine-tuning experiment end to end")
    ru.add_argument("config")
    ru.add_argument("--resume", action="store_true")
    ru.add_argument("--until", choices=pipeline.STAGES)
    sub.add_parser("runs", help="list runs")
    stt = sub.add_parser("status")
    stt.add_argument("run_id")
    asx = sub.add_parser("assess", help="check a run against the release policy (no changes)")
    asx.add_argument("run_id")
    ac = sub.add_parser("activate", help="make an approved run the active model (also used to roll back)")
    ac.add_argument("run_id")
    sub.add_parser("active", help="show the active model and release history")
    pb = sub.add_parser("publish", help="upload an approved run (GGUF, adapter, evidence, card) and/or the dataset to Hugging Face")
    pb.add_argument("--run-id")
    pb.add_argument("--repo", help="model repo, e.g. user/name")
    pb.add_argument("--dataset", help="dataset repo, e.g. user/name")
    pb.add_argument("--train", default="workspace/datasets/extract/train.jsonl")
    pb.add_argument("--validation", default="workspace/datasets/extract/validation.jsonl")
    pb.add_argument("--suites", nargs="*", default=["evals/extract.jsonl", "evals/general.jsonl"])
    pb.add_argument("--private", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    a = build_parser().parse_args(argv)
    s = load_settings(a.root)
    globals()[f"cmd_{a.cmd}"](s, a)


if __name__ == "__main__":
    main()
