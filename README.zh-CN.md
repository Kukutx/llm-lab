# llm-lab

[English](README.md) · **简体中文**

在一台 Windows 工作站上做本地大模型实验：测速、评估、检索问答，以及小模型 LoRA 微调到部署的完整流程。推理统一走 LM Studio，训练用 PyTorch（NVIDIA CUDA、Intel XPU、Apple MPS 或 CPU 都可以）。

示例结果：Qwen3-0.6B 在笔记本核显上微调 24 分钟，三语订单抽取从 30.0% 提到 99.2%，通用能力没有下降。模型在 [kukutx/qwen3-0.6b-order-extract](https://huggingface.co/kukutx/qwen3-0.6b-order-extract)，数据在 [kukutx/order-extract-multilingual](https://huggingface.co/datasets/kukutx/order-extract-multilingual)。

这是对 ChatGPT 生成的 LLM Lab V6 的重写，不是在原代码上修补。V6 三轮审计指出的问题在这里怎么处理、哪些还没做，见 [docs/v6-audit-mapping.md](docs/v6-audit-mapping.md)；本机实测数据见 [docs/this-machine.md](docs/this-machine.md)；在另一台带 RTX 4060 Ti 的机器上远程跑（训练快约 50 倍）见 [docs/remote-gpu.md](docs/remote-gpu.md)。

## 能做什么

| 命令 | 作用 |
| --- | --- |
| `llmlab doctor` | 探测 CPU/GPU/NPU、内存、LM Studio 里的模型、训练环境和 llama.cpp 工具，只读不装 |
| `llmlab models` / `chat` | 列出模型、单轮对话（`--model active` 用已发布的微调模型） |
| `llmlab bench <model>` | 测解码速度、首 token 时间、预填充速度（取 LM Studio 返回的统计） |
| `llmlab eval <suite>` | 跑评估集，保存每条原始输出、模型身份和解码参数，给出 95% 置信区间 |
| `llmlab compare` | 两份报告在同一评估集上的配对比较（差值区间 + McNemar 检验） |
| `llmlab rag add/search/ask/eval` | 本地检索：LM Studio 做向量，SQLite 存储，向量 + 全文混合排序，回答带引用 |
| `llmlab data demo/check` | 生成示例任务；检查数据重复、分组泄漏、训练集与评估集重叠 |
| `llmlab run <experiment>` | LoRA 微调 → 合并 → GGUF → 量化 → 导入 LM Studio → 与基座对照评估 |
| `llmlab assess/activate/active` | 按独立的发布策略审核、切换、回滚当前模型 |
| `llmlab publish` | 把通过审核的模型（GGUF、LoRA、评估原始记录、模型卡）和数据集上传到 Hugging Face |
| `scripts/npu_check.py` | 用 OpenVINO 在 Intel NPU 上跑同一套评估（LM Studio 不支持 NPU） |
| `scripts/remote.ps1` | 把以上命令送到局域网里另一台有 NVIDIA 显卡的机器（WSL）上跑，长任务挂在 systemd 下，断开不影响 |

## 安装

前提：Windows 11，Python 3.11+，[LM Studio](https://lmstudio.ai) 0.4 以上并打开本地服务（`lms server start`）。

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1     # 自动识别 cuda / xpu / cpu
```

脚本会建两个虚拟环境（`.venv-train` 训练、`.venv-convert` GGUF 转换），下载固定版本的 llama.cpp 到 `tools\`，并写出本机配置 `configs\lab.local.toml`（不提交）。只用推理、评估和检索时，核心包没有第三方依赖，`pip install -e .` 即可。

## 快速上手

```powershell
$env:PYTHONUTF8 = "1"
.venv-train\Scripts\python.exe -m llmlab doctor
.venv-train\Scripts\python.exe -m llmlab bench gemma-4-e4b
.venv-train\Scripts\python.exe -m llmlab eval evals\general.jsonl --model gemma-4-e4b

# 检索问答：把自己的笔记或文档建成索引
.venv-train\Scripts\python.exe -m llmlab rag add D:\notes
.venv-train\Scripts\python.exe -m llmlab rag ask "LoRA 和 QLoRA 的区别是什么？"
```

## 微调流程

```powershell
.venv-train\Scripts\python.exe scripts\download_model.py Qwen/Qwen3-0.6B   # 固定 commit，记录许可证和文件哈希
.venv-train\Scripts\python.exe -m llmlab data demo                       # 意/英/中三语订单抽取任务
.venv-train\Scripts\python.exe -m llmlab run configs\experiments\qwen3-0.6b-extract.toml
.venv-train\Scripts\python.exe -m llmlab assess qwen3-0.6b-extract-002
.venv-train\Scripts\python.exe -m llmlab activate qwen3-0.6b-extract-002
.venv-train\Scripts\python.exe -m llmlab chat "Ordine del 03/02/2026: cliente Anna Rossi (Milano), 12 pezzi a 4,50 €" --model active --no-reasoning
```

`run` 依次执行这些阶段，每个阶段的产物和哈希记在 `workspace\runs\<id>\status.json`：

1. `check`：校验数据，拒绝重复问题、跨集合分组和评估集泄漏；记录基座的文件哈希。
2. `train`：LoRA 微调，只对最后一条 assistant 回复计算损失；开训前逐条检查掩码与回答文本一致。
3. `merge`：把 LoRA 合并回基座，保存 safetensors。
4. `convert` / `quantize`：用固定版本的 llama.cpp 转 F16 GGUF，再量化（默认 Q8_0）。
5. `baseline`：未微调的基座走同样的转换、量化和推理引擎，作为对照；结果按基座哈希缓存。
6. `deploy`：硬链接导入 LM Studio（不占第二份磁盘），核对实际服务的文件哈希。
7. `evaluate`：同一评估集、同一解码参数，对比微调前后。

中断后用 `--resume` 继续：产物哈希仍一致的阶段会跳过。训练和转换是子进程，主进程退出时操作系统会结束它们（Windows 用 Job Object，Linux 用 PDEATHSIG），不会留下继续写文件的孤儿进程。

## 发布与回滚

发布策略在 [configs/release-policy.toml](configs/release-policy.toml)，和实验配置分开，实验改不了自己的门槛。`assess` 和 `activate` 每次都从原始输出重新评分、重新计算哈希和对照，不读取报告里存的结论：

- 目标评估集：准确率下限、相对基座的提升下限，以及提升须显著（配对 McNemar 检验）。
- 守护评估集（通用能力）：变化量 95% 区间的下界不能低于 `-max_drop`。
- 样本数下限；不能有报错或截断；回复里出现工具调用一律判错。
- LM Studio 实际加载的 GGUF 与评估时的文件哈希一致。

上传：先 `hf auth login`，再

```powershell
.venv-train\Scripts\python.exe -m llmlab publish --run-id qwen3-0.6b-extract-002 --repo <user>/<model> --dataset <user>/<dataset>
```

只有通过审核的 run 才能上传；模型卡里的数字从审核结果生成。

`activate <旧 run>` 就是回滚，同样按当前策略重新审核。`active.json` 记录批准时的策略摘要，`releases.jsonl` 记录每次切换。

## 评估集格式

`evals\*.jsonl`，每行一题：

```json
{"id": "q1", "messages": [{"role": "user", "content": "12*13=? Answer with the number only."}],
 "expected": 156, "scorer": "number", "tags": ["math"], "max_tokens": 64}
```

评分方式：`exact`、`number`（取最后一个数）、`json`（解析后整体相等）、`contains`、`regex`、`choice`（选项字母）。都是确定性规则，不用模型打分。

## 目录

```text
src/llmlab/          核心包（推理、评估、检索部分只用标准库）
src/llmlab/train/    在训练环境里运行的 sft.py、merge.py
configs/             lab.toml（共享默认）、release-policy.toml、experiments/
evals/               评估集
scripts/             setup.ps1、download_model.py、npu_check.py
tests/               pytest；一个本地假服务模拟 LM Studio
workspace/           模型、数据、运行记录、索引（不提交）
tools/               llama.cpp（不提交）
```

## 测试

```powershell
.venv-train\Scripts\python.exe -m pytest -q
.venv-train\Scripts\python.exe -m ruff check src tests
```

## 许可证

MIT。下载的模型各有自己的许可证，`download_model.py` 会记到 `source_manifest.json`。
