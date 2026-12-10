"""Publish a finished run to the Hugging Face Hub: GGUF, LoRA adapter, evaluation evidence and a model card.

Needs `huggingface_hub` (in the training venv) and a login (`hf auth login`). Only runs that pass the
release policy are published, and the card states the measured numbers, not claims.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from . import release
from .config import Settings
from .pipeline import Run
from .util import read_json


def _hub():
    try:
        import huggingface_hub
    except ImportError as e:
        raise RuntimeError("publishing needs huggingface_hub: use the training venv or `pip install huggingface_hub`") from e
    return huggingface_hub


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def model_card(run_id: str, repo: str, cfg: dict, status: dict, assessment: dict, dataset_repo: str | None) -> str:
    st = status["stages"]
    tr = st["train"]["summary"]
    base_repo = cfg["base"].get("repo") or "unknown"
    gguf = next(iter(st["quantize"]["outputs"]))
    rows = []
    for name, c in assessment["comparisons"].items():
        rows.append(f"| {name} | {c['n']} | {_pct(c['acc_a'])} | {_pct(c['acc_b'])} | {c['diff'] * 100:+.1f} "
                    f"({c['diff_ci95'][0] * 100:+.1f} to {c['diff_ci95'][1] * 100:+.1f}) | {c['mcnemar_p']:.2g} |")
    t = cfg.get("train", {})
    front = ["---", f"base_model: {base_repo}", "library_name: peft", "license: apache-2.0",
             "tags:", "- gguf", "- lora", "- llm-lab", "- structured-output", "language:", "- it", "- en", "- zh"]
    if dataset_repo:
        front += ["datasets:", f"- {dataset_repo}"]
    front.append("---")
    return "\n".join(front) + f"""

# {repo.split('/')[-1]}

LoRA fine-tune of [{base_repo}](https://huggingface.co/{base_repo}) that turns a short order description in
Italian, English or Chinese into one JSON object with `customer`, `city`, `quantity`, `unit_price` and `date`.
It is a demonstration run of [llm-lab](https://github.com/Kukutx/llm-lab), trained on a laptop iGPU, and the
data is synthetic: treat it as a worked example of the pipeline, not a production extractor.

## Files

| File | What |
| --- | --- |
| `{gguf}` | merged model, GGUF {cfg.get('export', {}).get('quant', 'Q8_0')}, ready for LM Studio / llama.cpp |
| `adapter/` | the LoRA adapter (PEFT) to apply on `{base_repo}` |
| `evidence/` | raw outputs and reports of every evaluation below, plus the training summary |

## Results

Base model and fine-tune were converted and quantized with the same llama.cpp build, served by the same
engine (LM Studio, llama.cpp Vulkan) and decoded greedily with reasoning off. Paired comparison on the same items:

| Suite | Items | Base | Fine-tuned | Change, points (95% CI) | McNemar p |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}

`extract` mixes phrasings seen in training with held-out phrasings; `general` is a small multilingual
check of arithmetic, facts, multiple choice and format following, used as a guard against regressions.

## Training

| | |
| --- | --- |
| Method | LoRA r={t.get('rank', 16)}, alpha={t.get('alpha', 32)}, all linear layers, loss on the answer only |
| Steps | {tr['steps']} (batch {t.get('batch', 4)} x accumulation {t.get('accum', 2)}), lr {t.get('lr', 2e-4)}, cosine |
| Hardware | {tr.get('accelerator') or tr['device']} ({tr['device']}), {tr['train_seconds']:.0f} s |
| Validation loss | {tr['val_loss_start']:.4f} -> {tr['val_loss_end']:.5f} |

## Use

```text
lms get {repo}
```

The system prompt used in training (keep it for best results):

```text
{_system_prompt(cfg)}
```

## Limits

Synthetic data with a fixed set of names, cities and templates; dates written with slashes are read as
day/month/year. Not evaluated on real invoices or on other fields. Qwen3 replies with an empty think block
before the JSON when reasoning is not disabled by the server.
"""


def _system_prompt(cfg: dict) -> str:
    try:
        rows = [json.loads(line) for line in Path(cfg["data"]["train"]).read_text(encoding="utf-8").splitlines()[:1]]
        return rows[0]["messages"][0]["content"]
    except (OSError, KeyError, IndexError, ValueError):
        return "(see the dataset)"


def _scrub(stage: Path, s: Settings) -> None:
    """Replace local absolute paths in uploaded text files with neutral placeholders."""
    subs = []
    for real, alias in ((s.root, "<llm-lab>"), (Path.home(), "<home>")):
        for form in {str(real), str(real).replace("\\", "/"), json.dumps(str(real))[1:-1]}:
            subs.append((form, alias))
    subs.sort(key=lambda x: -len(x[0]))
    for f in stage.rglob("*"):
        if f.suffix in (".json", ".jsonl", ".md") and f.is_file():
            text = f.read_text(encoding="utf-8")
            new = text
            for a, b in subs:
                new = new.replace(a, b)
            if new != text:
                f.write_text(new, encoding="utf-8")


def publish_run(s: Settings, run_id: str, repo: str, dataset_repo: str | None = None, private: bool = False) -> str:
    a = release.assess(s, run_id)
    if not a["approved"]:
        raise PermissionError("only runs that pass the release policy are published; run `llmlab assess` for details")
    run = Run(s, run_id)
    st = run.status
    cfg = read_json(run.dir / "experiment.json")
    hub = _hub()
    api = hub.HfApi()
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        ev = stage / "evidence"
        (ev / "candidate").mkdir(parents=True)
        (ev / "baseline").mkdir()
        for name, rel in st["stages"]["evaluate"]["reports"].items():
            shutil.copytree(run.dir / rel, ev / "candidate" / name)
        for name, rel in st["stages"]["baseline"]["reports"].items():
            shutil.copytree((run.dir / rel).resolve(), ev / "baseline" / name)
        shutil.copyfile(run.dir / "train" / "summary.json", ev / "train_summary.json")
        shutil.copyfile(run.dir / "train" / "train_log.jsonl", ev / "train_log.jsonl")
        shutil.copyfile(run.dir / "experiment.json", ev / "experiment.json")
        (ev / "assessment.json").write_text(json.dumps(a, indent=2), encoding="utf-8")
        shutil.copytree(run.dir / "train" / "adapter", stage / "adapter")
        base_repo = cfg["base"].get("repo")
        acfg = stage / "adapter" / "adapter_config.json"
        if base_repo and acfg.exists():
            ac = json.loads(acfg.read_text(encoding="utf-8"))
            ac["base_model_name_or_path"] = base_repo
            acfg.write_text(json.dumps(ac, indent=2), encoding="utf-8")
        (stage / "adapter" / "README.md").write_text(
            f"LoRA adapter for [{base_repo}](https://huggingface.co/{base_repo}). See the model card one level up.\n", encoding="utf-8")
        (stage / "README.md").write_text(model_card(run_id, repo, cfg, st, a, dataset_repo), encoding="utf-8")
        _scrub(stage, s)
        api.upload_folder(repo_id=repo, folder_path=stage, commit_message=f"llm-lab run {run_id}",
                          delete_patterns=["evidence/**", "adapter/**", "README.md"])
    gguf = next(iter(st["stages"]["quantize"]["outputs"]))
    remote = {f.rfilename: f for f in api.model_info(repo, files_metadata=True).siblings}
    if gguf in remote and getattr(remote[gguf].lfs, "sha256", None) == st["stages"]["deploy"]["gguf_sha256"]:
        return f"https://huggingface.co/{repo}"
    api.upload_file(path_or_fileobj=str(run.dir / gguf), path_in_repo=gguf, repo_id=repo, commit_message=f"GGUF for {run_id}")
    return f"https://huggingface.co/{repo}"


def publish_dataset(s: Settings, repo: str, train: Path, validation: Path, suites: list[Path], private: bool = False) -> str:
    hub = _hub()
    api = hub.HfApi()
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        (stage / "data").mkdir()
        shutil.copyfile(train, stage / "data" / "train.jsonl")
        shutil.copyfile(validation, stage / "data" / "validation.jsonl")
        for p in suites:
            shutil.copyfile(p, stage / "data" / f"eval-{p.stem}.jsonl")
        configs = "\n".join(
            ["configs:", "- config_name: sft", "  data_files:", "  - split: train", "    path: data/train.jsonl",
             "  - split: validation", "    path: data/validation.jsonl"]
            + [f"- config_name: eval-{p.stem}\n  data_files:\n  - split: test\n    path: data/eval-{p.stem}.jsonl" for p in suites]
        )
        (stage / "README.md").write_text(f"""---
license: mit
language:
- it
- en
- zh
task_categories:
- text-generation
tags:
- synthetic
- structured-output
- llm-lab
{configs}
---

# {repo.split('/')[-1]}

Synthetic chat data for teaching a small model to extract an order (customer, city, quantity, unit price,
date) from one sentence in Italian, English or Chinese and reply with a single JSON object. Generated by
`llmlab data demo` in [llm-lab](https://github.com/Kukutx/llm-lab) with a fixed seed.

| Config | Rows | Format |
| --- | --- | --- |
| `sft` train / validation | {sum(1 for _ in open(train, encoding='utf-8'))} / {sum(1 for _ in open(validation, encoding='utf-8'))} | `messages`: system, user, assistant (the JSON answer) |
{chr(10).join(f"| `eval-{p.stem}` | {sum(1 for _ in open(p, encoding='utf-8'))} | `messages`, `expected`, `scorer`, `tags` |" for p in suites)}

The evaluation set uses half the training phrasings and half phrasings never seen in training (tag
`heldout-phrasing`); no evaluation prompt occurs in the training or validation data. `eval-general` is a
small hand-written multilingual guard set (arithmetic, facts, multiple choice, format) with deterministic
answers. Names, cities and prices are invented.
""", encoding="utf-8")
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=stage, commit_message="llm-lab demo dataset")
    return f"https://huggingface.co/datasets/{repo}"
