# 本机实测：Intel Core Ultra 7 355 笔记本

2026-12-09 在这台机器上实测的数字。换机器后用 `llmlab doctor` 和 `llmlab bench` 重测。

## 机器

| 项目 | 值 |
| --- | --- |
| 机型 | Lenovo 21X8，Windows 11 Pro |
| CPU | Intel Core Ultra 7 355（Panther Lake，8 核：4P + 4LPE） |
| GPU | 集成 Intel Graphics（4 个 Xe 核），和 CPU 共用内存 |
| NPU | Intel AI Boost，驱动 32.0.100.5540 |
| 内存 | 32 GB（GPU 最多可用约 16 GB） |
| 推理 | LM Studio 0.4.29，llama.cpp Vulkan 运行时 2.86.1 |
| 训练 | PyTorch 2.15.0+xpu，Transformers 5.27，PEFT 0.22 |
| 转换 | llama.cpp b13098（2026-12-09） |

没有 NVIDIA 显卡，所以 CUDA 相关的东西（bitsandbytes 的 CUDA 版、Unsloth 的 CUDA 版、大部分教程里的 QLoRA）用不上。Intel GPU 走 PyTorch 原生 XPU。

## 推理速度（LM Studio）

`llmlab bench`，每次请求带随机前缀避开提示缓存，3 次取中位数。长提示约 1,300 token。

| 模型 | 量化 | 解码 tok/s | 首 token（短） | 预填充 tok/s（长） |
| --- | --- | --- | --- | --- |
| Qwen3-0.6B 微调版 | Q8_0 | 29–33 | 0.07 s | 2,190 |
| Gemma 4 E4B | Q4_K_M | 8.2–8.5 | 0.36 s | 450 |
| Qwen3.5-9B | Q4_K_M | 4.3–5.6 | 1.1 s | 180 |
| Gemma 4 E4B，仅 CPU | Q4_K_M | 0.3–1.0 | 8.4 s | 37 |

- GPU 比纯 CPU 快 10–20 倍，推理一律放 GPU。
- 9B 能跑，但每秒 5 个 token 左右，只适合不着急的批处理。日常对话和工具调用用 4B 级别。
- 解码速度主要受内存带宽限制：模型文件越小越快，所以小模型 + Q8 和大模型 + Q4 要按任务取舍。

## 微调（LoRA，Intel GPU）

`configs/experiments/qwen3-0.6b-extract.toml`：Qwen3-0.6B，LoRA r=16，全部线性层，batch 4 × 累积 2，24 步。

| 阶段 | 用时 |
| --- | --- |
| 训练（XPU，bf16） | 24 分钟（每步 18–70 秒，视内存压力而定） |
| 合并 + 转 GGUF + 量化 | 1.5 分钟 |
| 基座对照评估（161 题） | 6 分钟（按基座哈希缓存，下次复用） |
| 微调模型评估（161 题） | 4 分钟 |

验证集损失 0.248 → 0.0017。

| 评估集 | 题数 | 基座 | 微调后 | 变化（95% 区间） | McNemar p |
| --- | --- | --- | --- | --- | --- |
| extract（订单抽取） | 120 | 30.0% | 99.2% | +69.2（+60.9 ～ +77.4） | 2e-25 |
| 其中训练没见过的句式 | 60 | 46.7% | 98.3% | | |
| general（通用守护集） | 41 | 78.0% | 85.4% | +7.3（−0.7 ～ +15.3） | 0.25 |

基座的错误几乎都在日期：它把 `05/11/2026` 当成美式月/日。微调后 120 题只错了一个人名。通用能力没有下降，区间包含 0，不能说提升了。

注意事项（都是这次实测踩到的）：

- **共享内存要让出来**：GPU 和 CPU 共用 32 GB。训练时把 LM Studio 里的大模型卸载（`lms unload --all`）。WSL/Docker 也会占 7–8 GB，内存紧张时每步会从约 20 秒变成 70 秒以上。
- **Qwen3.5 在 Intel GPU 上训练很慢**：它的线性注意力层没有 XPU 内核，退回 PyTorch 参考实现，0.8B 跑 3 步要 4 分半；HF Hub 上的 XPU 内核在这个版本会报 "PyTorch was compiled without CUDA support"，所以 `sft.py` 关掉了 Hub 内核（`USE_HUB_KERNELS=NO`）。Intel GPU 上微调请选标准注意力的模型（Qwen3、Gemma、Llama 系列）。
- **形状要固定**：XPU 每遇到新的张量形状就编译一次。`sft.py` 把序列长度补齐到 64 的倍数，避免每步重编译。
- **只在答案位置算 logits**：词表 15 万，整段算 logits 既占内存又慢；`sft.py` 只对被监督的 token 过输出层。
- **Qwen3 默认会思考**：LM Studio 0.4.29 里只在系统提示写 `/no_think` 不起作用（12 题里 12 题 content 为空、内容全在 reasoning 里）；请求里带 `reasoning_effort: "none"` 才可靠。实验配置用 `decoding.reasoning = "off"`，训练也用不思考的模板。

## NPU

LM Studio 用不了 NPU，要走 OpenVINO GenAI 2026.5（`scripts/npu_check.py`）。同一个微调模型：

| 导出方式 | 设备 | extract 准确率 | 解码 tok/s | 首 token | 编译 |
| --- | --- | --- | --- | --- | --- |
| INT8 | NPU | 119/120（99.2%） | 12.2 | 0.53 s | 54 s |
| INT8 | GPU（OpenVINO） | 30/30 | 23.9 | 0.11 s | 26 s |
| INT4 对称，组 128 | NPU | 26/30 | 34.7 | 0.31 s | 45 s |
| INT4 对称，组 128 | GPU（OpenVINO） | 25/30 | 33.9 | 0.09 s | 15 s |
| INT4 对称，按通道 | NPU / GPU | 0/30 | 36 / 29 | | |
| 参照：GGUF Q8_0 | GPU（LM Studio） | 119/120 | 29–33 | 0.07 s | |

- NPU 必须用**对称**量化。Hugging Face 上 OpenVINO 官方的 Qwen3 INT4 模型是非对称 u4，在这块 NPU 上编译直接失败（`Unsupported DynamicDequantizeOp ... arch=NPU50XX`）。
- 小模型用 INT4 会明显掉精度（按通道 INT4 完全失效，按组 INT4 掉到约 85%）；INT8 和 GGUF Q8_0 一样准。
- NPU 的意义是省电和让出 GPU：INT8 在 NPU 上是 GPU 速度的一半，但训练或其他 GPU 任务进行时它不抢资源。日常推理仍然是 LM Studio + GPU 最快、最省事。

## 这台机器适合做什么

| 适合 | 说明 |
| --- | --- |
| 本地对话、写作辅助 | Gemma 4 E4B（约 8 tok/s，支持图片和工具调用） |
| 结构化抽取、分类、改写这类窄任务 | 0.6B–2B 小模型微调后放 GPU 或 NPU，30 tok/s 左右，准确率可以超过通用的 4B–9B |
| 本地检索问答 | bge-m3 向量 + 混合检索；265 个片段建索引 90 秒，20 道测试题前 5 条全部命中 |
| LoRA 微调 ≤ 1.7B | Intel GPU，bf16，一次实验半小时到一小时 |
| 评估、对照实验 | 160 题一轮 4–6 分钟 |

| 不适合 | 改用 |
| --- | --- |
| 4B 以上的微调、QLoRA | Kaggle 免费 T4，或 Hugging Face Jobs（按小时计费，不需要 Pro）；训练完把 LoRA 下载回来，本地合并、量化、评估 |
| 9B 级模型日常对话 | 能跑但慢；或者把 9B 换成 4B |
| Qwen3.5 系列微调 | 等 Intel GPU 上有线性注意力内核，或在 NVIDIA GPU 上训练 |

## 复现

```powershell
.venv-train\Scripts\python.exe -m llmlab doctor
.venv-train\Scripts\python.exe -m llmlab bench gemma-4-e4b
.venv-train\Scripts\python.exe -m llmlab data demo
.venv-train\Scripts\python.exe -m llmlab run configs\experiments\qwen3-0.6b-extract.toml
.venv-ov\Scripts\python.exe scripts\npu_check.py workspace\ov\<run>-int8 evals\extract.jsonl --device NPU
```
