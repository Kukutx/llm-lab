# 在另一台有 GPU 的机器上跑

笔记本只负责写代码和下命令；训练、评估、LM Studio 推理放到局域网里另一台有 NVIDIA 显卡的 Windows 机器的 WSL 里。`scripts/remote.ps1` 通过 PowerShell 远程（WinRM）把命令送到那台机器的 WSL 执行，输出回到本地终端。

## 远端一次性准备

前提：能用自己的账号 `Invoke-Command -ComputerName <host>`；WSL2 里的 Ubuntu 开了 systemd（`/etc/wsl.conf` 里 `[boot] systemd=true`），运行用户开了 linger（`loginctl enable-linger <user>`），这样 WSL 用户服务在没人登录时也在；Windows 的 NVIDIA 驱动已装好（WSL 里 `nvidia-smi` 能看到显卡）。

在远端 WSL 里（用户 `dev` 为例）：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                  # 没有 uv 时
LMS_NO_MODIFY_PATH=1 curl -fsSL https://lmstudio.ai/install.sh | bash   # LM Studio 无界面版 llmster，装在 ~/.lmstudio
~/.lmstudio/bin/lms runtime ls                                         # 应该已选中 llama.cpp ... nvidia-cuda
mkdir -p ~/.config/systemd/user && cat > ~/.config/systemd/user/lmstudio.service <<'EOF'
[Unit]
Description=LM Studio headless server (llmster) on 127.0.0.1:1234 for llm-lab
[Service]
Type=oneshot
RemainAfterExit=yes
ExecStartPre=%h/.lmstudio/bin/lms daemon up
ExecStart=%h/.lmstudio/bin/lms server start --port 1234
ExecStop=%h/.lmstudio/bin/lms daemon down
EOF
systemctl --user daemon-reload && systemctl --user start lmstudio      # 只监听 127.0.0.1:1234

git clone https://github.com/Kukutx/llm-lab.git ~/llm-lab && cd ~/llm-lab
uv venv .venv-train --python 3.13
uv pip install --python .venv-train/bin/python torch --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv-train/bin/python -e ".[train,dev]"
# llama.cpp：源码（转换脚本）+ 同版本的 Linux CUDA 二进制（llama-quantize）
mkdir -p tools && curl -sSfL https://github.com/ggml-org/llama.cpp/archive/refs/tags/<tag>.tar.gz | tar xz -C tools
uv venv .venv-convert --python 3.13
uv pip install --python .venv-convert/bin/python -e tools/llama.cpp-<tag>/gguf-py torch \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
uv pip install --python .venv-convert/bin/python "transformers>=5" sentencepiece protobuf numpy safetensors
```

`configs/lab.local.toml` 写四个路径：`train_python`、`convert_python`、`llama_cpp_dir`、`lms`（Linux 下都是 `~/...` 的绝对路径）。

## 从笔记本使用

```powershell
$env:LLMLAB_REMOTE = "<host>"                     # 以后不用每次写 -Computer
scripts\remote.ps1 doctor
scripts\remote.ps1 bench gemma-4-e4b-it
scripts\remote.ps1 -Detach -Name run004 run configs/experiments/<x>.toml   # 长任务：systemd 用户单元，断开不影响
scripts\remote.ps1 -Logs run004
scripts\remote.ps1 -Jobs
scripts\remote.ps1 -Stop run004
scripts\remote.ps1 -Sh "nvidia-smi"
```

- 不带 `-Detach` 的命令随远程会话结束：只用于几分钟内的事。在 WSL 里用 `nohup ... &` 也不行，远程会话一关进程就没了；`-Detach` 用 `systemd-run --user`，日志在远端 `/tmp/llmlab-<名>.log`。
- LM Studio 要由 systemd 用户单元 `lmstudio` 来跑：在远程会话里直接 `lms daemon up`，会话一断它就停了。单元没有设开机自启（没有 `[Install]`），机器重启后 `scripts\remote.ps1 -Sh "systemctl --user start lmstudio"`；要自启就加 `[Install] WantedBy=default.target` 再 `enable`（公司电脑先问 IT）。
- 远端的 LM Studio 只监听它自己的 127.0.0.1，不对局域网开放；评估和推理在远端本机完成，笔记本不直接连它的 1234 端口。
- 大文件（模型）不要经 WinRM 传，慢；在远端用 `lms get <模型>` 或 `scripts/download_model.py` 直接下载。
- 远端 WSL 的内存是那台机器内存的一半（默认），和别的任务共用：跑大任务前 `scripts\remote.ps1 -Sh "free -g; nvidia-smi"` 看一眼。

## 实测（RTX 4060 Ti 16 GB，WSL2，2026-12-17）

同一个实验（`configs/experiments/qwen3-0.6b-extract.toml`），和笔记本核显对比：

| 阶段 | 笔记本 Intel 核显（XPU） | RTX 4060 Ti（CUDA） |
| --- | --- | --- |
| 训练 24 步 | 1,437 s | 29 s |
| 合并 + 转换 + 量化 | 74 s | 22 s |
| 基座评估（161 题） | 347 s | 58 s |
| 微调模型评估（161 题） | 221 s | 38 s |
| extract：基座 → 微调 | 30.0% → 99.2% | 32.5% → 99.2% |
| general：基座 → 微调 | 78.0% → 85.4% | 80.5% → 87.8% |

两边的基座分数差几个点，是 llama.cpp 版本不同（b13098 和 b13335）、GPU 后端不同（Vulkan 和 CUDA）造成的数值差异；微调后的结论一致。

推理（LM Studio，`llmlab bench`，中位数）：

| 模型 | 笔记本核显 | RTX 4060 Ti |
| --- | --- | --- |
| Gemma 4 E4B Q4_K_M 解码 | 8.5 tok/s | 63.6 tok/s |
| Gemma 4 E4B 长提示预填充 | 450 tok/s | 5,550 tok/s |
| Qwen3.5-9B Q4_K_M 解码 | 4.3–5.6 tok/s | 44 tok/s |
| Qwen3.5-9B general 守护集（不推理） | — | 41/41 |

16 GB 显存放得下 9B Q4（约 6.5 GB）加上 16k 上下文，9B 在这台机器上就能日常用；更大的模型（14B–20B 的 Q4）也能放下，可以试。
