"""Fine-tuning pipeline: data check -> LoRA SFT -> merge -> GGUF -> quantize -> LM Studio -> evaluation.

Every stage writes its outputs into workspace/runs/<run_id>/ and records them (with hashes) in status.json.
A failed or interrupted run can be resumed: a stage whose recorded outputs still hash the same is skipped.
Training and conversion run as child processes that die with this process (see proc.py).

The baseline is the untuned base model converted with the same llama.cpp build and quantization, served by
the same engine with the same decoding, so the comparison isolates the effect of fine-tuning.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import time
import tomllib
import uuid
from pathlib import Path

from . import data, evals, lms
from .client import LMStudio
from .config import Settings
from .proc import run_logged
from .util import (
    check_id,
    digest,
    file_lock,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_tree,
    utc_now,
    write_json,
    write_jsonl,
)

TRAIN_DIR = Path(__file__).parent / "train"
STAGES = ("check", "train", "merge", "convert", "quantize", "baseline", "deploy", "evaluate")
QUANTS = ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16")


def load_experiment(path: str | Path, root: Path) -> dict:
    p = Path(path)
    cfg = tomllib.loads(p.read_text(encoding="utf-8")) if p.suffix == ".toml" else json.loads(p.read_text(encoding="utf-8"))
    allowed = {"id", "description", "base", "data", "train", "export", "eval"}
    if set(cfg) - allowed:
        raise ValueError(f"unknown keys in {p}: {sorted(set(cfg) - allowed)}")
    check_id(cfg.get("id"), "experiment id")
    base = cfg.get("base") or {}
    if not base.get("path"):
        raise ValueError("base.path (local Hugging Face snapshot) is required")
    for k in ("train", "validation"):
        if not (cfg.get("data") or {}).get(k):
            raise ValueError(f"data.{k} is required")
    q = (cfg.get("export") or {}).get("quant", "Q8_0")
    if q not in QUANTS:
        raise ValueError(f"export.quant must be one of {QUANTS}")
    if not (cfg.get("eval") or {}).get("suites"):
        raise ValueError("eval.suites must list at least one suite")
    evals.Decoding.from_config(cfg["eval"].get("decoding"))
    t = cfg.get("train") or {}
    for key, lo, hi in (("rank", 1, 512), ("batch", 1, 256), ("accum", 1, 1024), ("max_length", 64, 65536)):
        if key in t and not (isinstance(t[key], int) and lo <= t[key] <= hi):
            raise ValueError(f"train.{key} must be an integer in {lo}..{hi}")
    if "lr" in t and not (0 < float(t["lr"]) <= 0.1):
        raise ValueError("train.lr must be in (0, 0.1]")

    def abs_(x: str) -> str:
        return str((root / x).resolve()) if not Path(x).is_absolute() else x

    cfg["base"]["path"] = abs_(base["path"])
    cfg["data"] = {k: abs_(v) for k, v in cfg["data"].items()}
    cfg["eval"]["suites"] = [abs_(s) for s in cfg["eval"]["suites"]]
    return cfg


def workspace_id(s: Settings) -> str:
    """Stable per-workspace id, so model names in LM Studio never collide between two workspaces."""
    p = s.workspace / "workspace_id"
    if not p.exists():
        s.workspace.mkdir(parents=True, exist_ok=True)
        p.write_text(uuid.uuid4().hex[:8], encoding="utf-8")
    return p.read_text(encoding="utf-8").strip()


class Run:
    def __init__(self, s: Settings, run_id: str):
        self.s = s
        self.id = check_id(run_id, "run id")
        self.dir = s.runs / self.id
        self.status_path = self.dir / "status.json"

    @property
    def status(self) -> dict:
        return read_json(self.status_path) if self.status_path.exists() else {}

    def save(self, st: dict) -> None:
        write_json(self.status_path, st)

    def outputs_intact(self, stage: str) -> bool:
        rec = self.status.get("stages", {}).get(stage)
        if not rec or rec.get("state") != "done":
            return False
        for rel, h in rec.get("outputs", {}).items():
            p = self.dir / rel
            if not p.exists():
                return False
            if (sha256_file(p) if p.is_file() else digest(sha256_tree(p))) != h:
                return False
        return True


def _record(p: Path) -> str:
    return sha256_file(p) if p.is_file() else digest(sha256_tree(p))


class Pipeline:
    def __init__(self, s: Settings, cfg: dict, progress=print):
        self.s = s
        self.cfg = cfg
        self.run = Run(s, cfg["id"])
        self.client = LMStudio(s)
        self.say = progress
        self.ws = workspace_id(s)

    # ------------------------------------------------------------------ helpers
    def _py(self, which: str) -> str:
        exe = self.s.train_python if which == "train" else self.s.convert_python
        if not exe or not Path(exe).exists():
            raise RuntimeError(f"paths.{which}_python is not set or missing; run scripts/setup.ps1 or edit configs/lab.local.toml")
        return exe

    def _child(self, stage: str, args: list[str]) -> None:
        env = {"USE_HUB_KERNELS": "NO", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        code = run_logged([str(a) for a in args], self.run.dir / "logs" / f"{stage}.log", cwd=self.s.root, env=env)
        if code != 0:
            raise RuntimeError(f"stage {stage} failed with exit code {code}; see {self.run.dir / 'logs' / f'{stage}.log'}")

    @property
    def quant(self) -> str:
        return self.cfg.get("export", {}).get("quant", "Q8_0")

    @property
    def lms_repo(self) -> str:
        return f"llmlab-{self.ws}/{self.run.id}"

    @property
    def identifier(self) -> str:
        return f"llmlab-{self.run.id}"

    def decoding(self) -> evals.Decoding:
        return evals.Decoding.from_config(self.cfg["eval"].get("decoding"))

    def _gguf_name(self, tag: str) -> str:
        return f"{self.run.id}-{tag}-{self.quant.lower()}.gguf"

    def _ensure_loaded(self, model_key: str, identifier: str) -> None:
        if identifier in self.client.loaded_ids():
            return
        ctx = int(self.cfg["eval"].get("context_length", 4096))
        lms.run(self.s, "load", model_key, "--identifier", identifier, "-c", str(ctx), "--parallel", "1", "--ttl", "1800", "-y")

    # ------------------------------------------------------------------ stages
    def stage_check(self) -> dict:
        d = self.cfg["data"]
        counts = data.check_dataset(Path(d["train"]), Path(d["validation"]), [Path(x) for x in self.cfg["eval"]["suites"]])
        snap = self.run.dir / "data"
        snap.mkdir(parents=True, exist_ok=True)
        prefix = self.decoding().system_prefix
        for k in ("train", "validation"):
            # Train on exactly the prompt shape used at evaluation/serving time (same system prefix).
            rows = read_jsonl(d[k])
            if prefix:
                rows = [{**r, "messages": evals._with_prefix(r["messages"][:-1], prefix) + [r["messages"][-1]]} for r in rows]
            write_jsonl(snap / f"{k}.jsonl", rows)
        base = Path(self.cfg["base"]["path"])
        src = base / "source_manifest.json"
        write_json(self.run.dir / "base.json", {
            "path": str(base),
            "repo": self.cfg["base"].get("repo"),
            "revision": self.cfg["base"].get("revision"),
            "source_manifest": read_json(src) if src.exists() else None,
            "files_sha256": digest(sha256_tree(base)),
        })
        return {"counts": counts, "outputs": ["data", "base.json"]}

    def stage_train(self) -> dict:
        t = self.cfg.get("train", {})
        out = self.run.dir / "train"
        if out.exists():
            shutil.rmtree(out)
        args = [self._py("train"), TRAIN_DIR / "sft.py", "--base", self.cfg["base"]["path"],
                "--train", self.run.dir / "data" / "train.jsonl", "--validation", self.run.dir / "data" / "validation.jsonl",
                "--out", out]
        flags = {"rank": "--rank", "alpha": "--alpha", "dropout": "--dropout", "target_modules": "--target-modules", "lr": "--lr",
                 "epochs": "--epochs", "max_steps": "--max-steps", "batch": "--batch", "accum": "--accum", "warmup": "--warmup",
                 "max_length": "--max-length", "seed": "--seed", "device": "--device", "dtype": "--dtype", "eval_every": "--eval-every"}
        for k, flag in flags.items():
            if k in t:
                args += [flag, t[k]]
        if t.get("gradient_checkpointing"):
            args.append("--gradient-checkpointing")
        if "template_kwargs" in t:
            args += ["--template-kwargs", json.dumps(t["template_kwargs"])]
        self._child("train", args)
        summ = read_json(out / "summary.json")
        return {"summary": {k: summ[k] for k in ("device", "accelerator", "steps", "train_seconds", "val_loss_start", "val_loss_end")},
                "outputs": ["train/adapter", "train/summary.json"]}

    def stage_merge(self) -> dict:
        out = self.run.dir / "merged"
        if out.exists():
            shutil.rmtree(out)
        self._child("merge", [self._py("train"), TRAIN_DIR / "merge.py", "--base", self.cfg["base"]["path"],
                              "--adapter", self.run.dir / "train" / "adapter", "--out", out,
                              "--dtype", self.cfg.get("export", {}).get("merge_dtype", "bf16")])
        return {"outputs": ["merged"]}

    def _convert(self, src: Path, dest: Path, stage: str) -> None:
        if dest.exists():
            dest.unlink()
        self._child(stage, [self._py("convert"), self.s.llama_cpp_script("convert_hf_to_gguf.py"), src,
                            "--outtype", "f16", "--outfile", dest])

    def _quantize(self, src: Path, dest: Path, stage: str) -> None:
        if self.quant == "F16":
            shutil.copyfile(src, dest)
        else:
            if dest.exists():
                os.chmod(dest, stat.S_IWRITE | stat.S_IREAD)
                dest.unlink()
            self._child(stage, [self.s.tool("llama-quantize"), src, dest, self.quant])
        os.chmod(dest, stat.S_IREAD)  # read-only: the released file should not change under its hash

    def stage_convert(self) -> dict:
        self._convert(self.run.dir / "merged", self.run.dir / "model-f16.gguf", "convert")
        return {"outputs": ["model-f16.gguf"]}

    def stage_quantize(self) -> dict:
        dest = self.run.dir / self._gguf_name("tuned")
        self._quantize(self.run.dir / "model-f16.gguf", dest, "quantize")
        if self.cfg.get("export", {}).get("keep_f16", False) is False:
            (self.run.dir / "model-f16.gguf").unlink()
        return {"gguf": dest.name, "gguf_sha256": sha256_file(dest), "outputs": [dest.name]}

    def stage_baseline(self) -> dict:
        """Base model through the same converter/quantizer/engine; cached per base snapshot + quant."""
        base = read_json(self.run.dir / "base.json")
        key = f"{base['files_sha256'][:12]}-{self.quant.lower()}"
        cache = self.s.workspace / "baselines" / key
        gguf = cache / f"base-{key}.gguf"
        if not gguf.exists():
            cache.mkdir(parents=True, exist_ok=True)
            f16 = cache / "base-f16.gguf"
            self._convert(Path(self.cfg["base"]["path"]), f16, "baseline-convert")
            self._quantize(f16, gguf, "baseline-quantize")
            if f16 != gguf and f16.exists():
                f16.unlink()
        repo = f"llmlab-{self.ws}/baseline-{key}"
        entry = next((m for m in lms.list_models(self.s) if m.get("path") == f"{repo}/{gguf.name}"), None) or lms.import_gguf(self.s, gguf, repo)
        ident = f"llmlab-baseline-{key}"
        self._ensure_loaded(entry["modelKey"], ident)
        reports = {}
        for suite_path in self.cfg["eval"]["suites"]:
            suite = evals.load_suite(suite_path)
            out = cache / "evals" / f"{suite.name}-{suite.sha256[:12]}-{evals.decoding_digest(self.decoding())[:12]}-s{evals.SCORER_VERSION}"
            if not (out / "report.json").exists():
                self.say(f"  baseline on {suite.name} ({len(suite.items)} items)")
                evals.run_suite(self.client, ident, suite, out, self.decoding(),
                                {"role": "baseline", "gguf_sha256": sha256_file(gguf), "lms_model_key": entry["modelKey"]},
                                progress=self._tick)
            rel = os.path.relpath(out, self.run.dir)
            reports[suite.name] = rel
        self._unload(ident)
        return {"gguf_sha256": sha256_file(gguf), "lms_model_key": entry["modelKey"], "identifier": ident, "reports": reports}

    def stage_deploy(self) -> dict:
        gguf = self.run.dir / self._gguf_name("tuned")
        entry = next((m for m in lms.list_models(self.s) if m.get("path") == f"{self.lms_repo}/{gguf.name}"), None)
        if entry is None:
            entry = lms.import_gguf(self.s, gguf, self.lms_repo)
        installed = lms.models_dir(self.s) / self.lms_repo / gguf.name
        if sha256_file(installed) != sha256_file(gguf):
            raise RuntimeError(f"{installed} does not match the run's GGUF")
        return {"lms_model_key": entry["modelKey"], "lms_path": entry["path"], "gguf_sha256": sha256_file(gguf)}

    def stage_evaluate(self) -> dict:
        dep = self.run.status["stages"]["deploy"]
        self._ensure_loaded(dep["lms_model_key"], self.identifier)
        reports = {}
        for suite_path in self.cfg["eval"]["suites"]:
            suite = evals.load_suite(suite_path)
            out = self.run.dir / "evals" / suite.name
            if out.exists():
                shutil.rmtree(out)
            self.say(f"  candidate on {suite.name} ({len(suite.items)} items)")
            rep = evals.run_suite(self.client, self.identifier, suite, out, self.decoding(),
                                  {"role": "candidate", "run_id": self.run.id, "gguf_sha256": dep["gguf_sha256"], "lms_model_key": dep["lms_model_key"]},
                                  progress=self._tick)
            reports[suite.name] = f"evals/{suite.name}"
            base_dir = self.run.dir / self.run.status["stages"]["baseline"]["reports"][suite.name]
            cmp = evals.compare(evals.verify_report(base_dir, suite)["correct"], evals.verify_report(out, suite)["correct"])
            self.say(f"  {suite.name}: baseline {cmp['acc_a']:.1%} -> tuned {cmp['acc_b']:.1%} "
                     f"(diff {cmp['diff']:+.1%}, 95% CI {cmp['diff_ci95'][0]:+.1%}..{cmp['diff_ci95'][1]:+.1%}, McNemar p={cmp['mcnemar_p']:.3g})")
            write_json(out / "comparison.json", cmp)
            del rep
        self._unload(self.identifier)
        return {"reports": reports, "outputs": [f"evals/{n}" for n in reports]}

    def _unload(self, ident: str) -> None:
        try:
            if ident in self.client.loaded_ids():
                self.client.unload(ident)
        except Exception as e:  # noqa: BLE001 - unloading is best effort
            self.say(f"  (could not unload {ident}: {e})")

    def _tick(self, n: int, total: int, row: dict) -> None:
        if n == total or n % 20 == 0:
            self.say(f"    {n}/{total}")

    # ------------------------------------------------------------------ driver
    def execute(self, resume: bool = False, until: str | None = None) -> dict:
        with file_lock(self.s.workspace / ".lab.lock"):
            st = self.run.status
            if st and not resume:
                raise RuntimeError(f"run {self.run.id} already exists; use --resume to continue it or pick a new id")
            if st and st.get("config_digest") != digest(self.cfg):
                raise RuntimeError("experiment config changed since this run started; use a new run id")
            self.run.dir.mkdir(parents=True, exist_ok=True)
            if not st:
                write_json(self.run.dir / "experiment.json", self.cfg)
                st = {"run_id": self.run.id, "created": utc_now(), "config_digest": digest(self.cfg), "stages": {}}
            st["state"] = "running"
            st["pid"] = os.getpid()
            self.run.save(st)
            try:
                for stage in STAGES:
                    if resume and self.run.outputs_intact(stage) and stage not in ("baseline",):
                        self.say(f"[{stage}] already done, outputs intact - skipped")
                        continue
                    self.say(f"[{stage}] {utc_now()}")
                    t = time.time()
                    st["stages"][stage] = {"state": "running", "started": utc_now()}
                    self.run.save(st)
                    result = getattr(self, f"stage_{stage}")()
                    outs = {rel: _record(self.run.dir / rel) for rel in result.pop("outputs", [])}
                    st["stages"][stage] = {"state": "done", "seconds": round(time.time() - t, 1), "outputs": outs, **result}
                    self.run.save(st)
                    if until == stage:
                        break
                st["state"] = "completed" if until in (None, STAGES[-1]) else "paused"
            except BaseException as e:
                st["state"] = "failed"
                st["error"] = f"{type(e).__name__}: {e}"
                cur = next((k for k, v in st["stages"].items() if v.get("state") == "running"), None)
                if cur:
                    st["stages"][cur]["state"] = "failed"
                self.run.save(st)
                raise
            st.pop("pid", None)
            st["finished"] = utc_now()
            self.run.save(st)
            return st


def list_runs(s: Settings) -> list[dict]:
    out = []
    for p in sorted(s.runs.glob("*/status.json")):
        try:
            st = read_json(p)
        except (ValueError, OSError) as e:
            out.append({"run_id": p.parent.name, "state": f"unreadable: {e}", "created": None, "stages": []})
            continue
        out.append({"run_id": st["run_id"], "state": st.get("state"), "created": st.get("created"),
                    "stages": [k for k, v in st.get("stages", {}).items() if v.get("state") == "done"]})
    return out
