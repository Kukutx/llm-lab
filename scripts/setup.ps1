# Sets up llm-lab on Windows: training venv (torch for the detected accelerator), GGUF converter venv,
# pinned llama.cpp release, and configs/lab.local.toml. Safe to re-run.
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 [-Accelerator xpu|cuda|cpu] [-LlamaCpp b13098]
param(
    [ValidateSet("auto", "xpu", "cuda", "cpu")] [string]$Accelerator = "auto",
    [string]$LlamaCpp = "b13098",
    [string]$Python = "3.13"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Invoke-Uv { if (Get-Command uv -ErrorAction SilentlyContinue) { uv @args } else { python -m uv @args }; if ($LASTEXITCODE) { throw "uv $args failed" } }
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { python -m pip install --user --quiet uv }

if ($Accelerator -eq "auto") {
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { $Accelerator = "cuda" }
    elseif ((Get-CimInstance Win32_VideoController).Name -match "Intel\(R\) (Arc|Graphics)") { $Accelerator = "xpu" }
    else { $Accelerator = "cpu" }
}
$index = @{ xpu = "https://download.pytorch.org/whl/xpu"; cuda = "https://download.pytorch.org/whl/cu130"; cpu = "https://download.pytorch.org/whl/cpu" }[$Accelerator]
Write-Host "accelerator: $Accelerator ($index)"

if (-not (Test-Path .venv-train)) { Invoke-Uv venv .venv-train --python $Python }
Invoke-Uv pip install --python .venv-train\Scripts\python.exe torch --index-url $index
Invoke-Uv pip install --python .venv-train\Scripts\python.exe -e ".[train,dev]"

$tools = Join-Path $root "tools"
$llama = Join-Path $tools "llama.cpp-$LlamaCpp"
if (-not (Test-Path (Join-Path $llama "llama-quantize.exe"))) {
    New-Item -ItemType Directory -Force $tools | Out-Null
    $bin = Join-Path $tools "bin.zip"; $src = Join-Path $tools "src.zip"
    curl.exe -sSfL -o $bin "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaCpp/llama-$LlamaCpp-bin-win-vulkan-x64.zip"
    Expand-Archive $bin $llama -Force; Remove-Item $bin
    curl.exe -sSfL -o $src "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$LlamaCpp.zip"
    Expand-Archive $src $tools -Force; Remove-Item $src
}
if (-not (Test-Path .venv-convert)) { Invoke-Uv venv .venv-convert --python $Python }
Invoke-Uv pip install --python .venv-convert\Scripts\python.exe -e "$llama\gguf-py" torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
Invoke-Uv pip install --python .venv-convert\Scripts\python.exe "transformers>=5" sentencepiece protobuf numpy safetensors

$local = Join-Path $root "configs\lab.local.toml"
if (-not (Test-Path $local)) {
    $r = $root -replace '\\', '/'
    $lms = (Get-Command lms -ErrorAction SilentlyContinue).Source
    if (-not $lms) { $lms = "$env:USERPROFILE\.lmstudio\bin\lms.exe" }
    $text = @"
[paths]
train_python = "$r/.venv-train/Scripts/python.exe"
convert_python = "$r/.venv-convert/Scripts/python.exe"
llama_cpp_dir = "$r/tools/llama.cpp-$LlamaCpp"
lms = "$($lms -replace '\\', '/')"
"@
    [IO.File]::WriteAllText($local, $text, (New-Object Text.UTF8Encoding $false))
}
& .venv-train\Scripts\python.exe -m llmlab doctor
