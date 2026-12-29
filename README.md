# llm-lab

**English** · [简体中文](README.zh-CN.md)

Local LLM experiments on one Windows workstation: speed benchmarks, evaluation, retrieval-augmented Q&A, and the full path from LoRA fine-tuning of a small model to deployment. All inference goes through LM Studio; training uses PyTorch (NVIDIA CUDA, Intel XPU, Apple MPS or CPU all work).

Example result: Qwen3-0.6B was fine-tuned for 24 minutes on a laptop's integrated GPU; trilingual order extraction went from 30.0% to 99.2% with no drop in general ability. The model is at [kukutx/qwen3-0.6b-order-extract](https://huggingface.co/kukutx/qwen3-0.6b-order-extract) and the data at [kukutx/order-extract-multilingual](https://huggingface.co/datasets/kukutx/order-extract-multilingual).

This is a rewrite of the ChatGPT-generated LLM Lab V6, not a patch on the original code. For how the problems raised by three rounds of V6 audits are handled here, and which are still open, see [docs/v6-audit-mapping.md](docs/v6-audit-mapping.md) (Chinese); for numbers measured on this machine see [docs/this-machine.md](docs/this-machine.md) (Chinese); for running remotely on another machine with an RTX 4060 Ti (training is about 50 times faster) see [docs/remote-gpu.md](docs/remote-gpu.md) (Chinese).

## What it does

| Command | Purpose |
| --- | --- |
| `llmlab doctor` | Detect CPU/GPU/NPU, memory, models in LM Studio, the training environment and llama.cpp tools; read-only, installs nothing |
| `llmlab models` / `chat` | List models, single-turn chat (`--model active` uses the released fine-tuned model) |
| `llmlab bench <model>` | Measure decoding speed, time to first token and prefill speed (from the statistics LM Studio returns) |
| `llmlab eval <suite>` | Run an evaluation suite, saving every raw output, the model identity and decoding parameters, with a 95% confidence interval |
| `llmlab compare` | Paired comparison of two reports on the same suite (interval of the difference + McNemar test) |
| `llmlab rag add/search/ask/eval` | Local retrieval: LM Studio for embeddings, SQLite for storage, hybrid vector + full-text ranking, answers with citations |
| `llmlab data demo/check` | Generate the example task; check the data for duplicates, group leakage and overlap between training and evaluation sets |
| `llmlab run <experiment>` | LoRA fine-tune → merge → GGUF → quantize → import into LM Studio → evaluate against the base model |
| `llmlab assess/activate/active` | Review, switch and roll back the current model under a separate release policy |
| `llmlab publish` | Upload an approved model (GGUF, LoRA, raw evaluation records, model card) and the dataset to Hugging Face |
| `scripts/npu_check.py` | Run the same evaluation on the Intel NPU with OpenVINO (LM Studio does not support the NPU) |
| `scripts/remote.ps1` | Send the commands above to another machine on the local network with an NVIDIA card (WSL); long jobs run under systemd and survive a disconnect |

## Installation

Requirements: Windows 11, Python 3.11+, [LM Studio](https://lmstudio.ai) 0.4 or later with the local server running (`lms server start`).

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1     # detects cuda / xpu / cpu
```

The script creates two virtual environments (`.venv-train` for training, `.venv-convert` for GGUF conversion), downloads a pinned version of llama.cpp into `tools\`, and writes the configuration of this machine to `configs\lab.local.toml` (not committed). If you only need inference, evaluation and retrieval, the core package has no third-party dependencies and `pip install -e .` is enough.

## Quick start

```powershell
$env:PYTHONUTF8 = "1"
.venv-train\Scripts\python.exe -m llmlab doctor
.venv-train\Scripts\python.exe -m llmlab bench gemma-4-e4b
.venv-train\Scripts\python.exe -m llmlab eval evals\general.jsonl --model gemma-4-e4b

# Retrieval Q&A: index your own notes or documents
.venv-train\Scripts\python.exe -m llmlab rag add D:\notes
.venv-train\Scripts\python.exe -m llmlab rag ask "LoRA 和 QLoRA 的区别是什么？"
```

## Fine-tuning workflow

```powershell
.venv-train\Scripts\python.exe scripts\download_model.py Qwen/Qwen3-0.6B   # pins the commit, records license and file hashes
.venv-train\Scripts\python.exe -m llmlab data demo                       # order extraction task in Italian/English/Chinese
.venv-train\Scripts\python.exe -m llmlab run configs\experiments\qwen3-0.6b-extract.toml
.venv-train\Scripts\python.exe -m llmlab assess qwen3-0.6b-extract-002
.venv-train\Scripts\python.exe -m llmlab activate qwen3-0.6b-extract-002
.venv-train\Scripts\python.exe -m llmlab chat "Ordine del 03/02/2026: cliente Anna Rossi (Milano), 12 pezzi a 4,50 €" --model active --no-reasoning
```

`run` goes through these stages in order; the outputs and hashes of each are recorded in `workspace\runs\<id>\status.json`:

1. `check`: validate the data, rejecting duplicate questions, groups that cross splits and leakage from the evaluation set; record the file hashes of the base model.
2. `train`: LoRA fine-tuning, with the loss computed only on the last assistant reply; before training starts, every item is checked to make sure the mask matches the answer text.
3. `merge`: merge the LoRA back into the base model and save safetensors.
4. `convert` / `quantize`: convert to F16 GGUF with a pinned version of llama.cpp, then quantize (Q8_0 by default).
5. `baseline`: put the untuned base model through the same conversion, quantization and inference engine as a control; results are cached by base model hash.
6. `deploy`: import into LM Studio by hard link (no second copy on disk) and verify the hash of the file actually served.
7. `evaluate`: same evaluation suite, same decoding parameters, before and after fine-tuning.

After an interruption, continue with `--resume`: stages whose output hashes still match are skipped. Training and conversion are child processes that the operating system ends when the main process exits (Job Object on Windows, PDEATHSIG on Linux), so no orphan processes are left writing files.

## Release and rollback

The release policy is in [configs/release-policy.toml](configs/release-policy.toml), separate from the experiment configs, so an experiment cannot change its own gate. Every time, `assess` and `activate` re-score from the raw outputs and recompute hashes and comparisons; they do not read the conclusions stored in reports:

- Target suites: a minimum accuracy, a minimum gain over the base model, and the gain must be significant (paired McNemar test).
- Guard suites (general ability): the lower bound of the 95% interval of the change must not be below `-max_drop`.
- A minimum number of items; no errors or truncation; a tool call in a reply always counts as wrong.
- The GGUF that LM Studio actually loads has the same hash as the file that was evaluated.

To upload, run `hf auth login` first, then

```powershell
.venv-train\Scripts\python.exe -m llmlab publish --run-id qwen3-0.6b-extract-002 --repo <user>/<model> --dataset <user>/<dataset>
```

Only approved runs can be uploaded; the numbers in the model card are generated from the review result.

`activate <older run>` is the rollback, and it is reviewed again under the current policy. `active.json` records the digest of the policy at approval time, and `releases.jsonl` records every switch.

## Evaluation suite format

`evals\*.jsonl`, one question per line:

```json
{"id": "q1", "messages": [{"role": "user", "content": "12*13=? Answer with the number only."}],
 "expected": 156, "scorer": "number", "tags": ["math"], "max_tokens": 64}
```

Scorers: `exact`, `number` (takes the last number), `json` (equal as a whole after parsing), `contains`, `regex`, `choice` (option letter). All are deterministic rules; no model does the scoring.

## Layout

```text
src/llmlab/          core package (inference, evaluation and retrieval use only the standard library)
src/llmlab/train/    sft.py and merge.py, run inside the training environment
configs/             lab.toml (shared defaults), release-policy.toml, experiments/
evals/               evaluation suites
scripts/             setup.ps1, download_model.py, npu_check.py
tests/               pytest; a local fake server simulates LM Studio
workspace/           models, data, run records, indexes (not committed)
tools/               llama.cpp (not committed)
```

## Tests

```powershell
.venv-train\Scripts\python.exe -m pytest -q
.venv-train\Scripts\python.exe -m ruff check src tests
```

## License

MIT. Downloaded models have their own licenses, which `download_model.py` records in `source_manifest.json`.
