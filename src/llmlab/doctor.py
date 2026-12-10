"""Probe the workstation and the tool chain; never installs anything."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from .client import LMStudio
from .config import Settings

TRAIN_PROBE = r"""
import json, importlib.metadata as md
out = {}
for n in ("torch", "transformers", "peft", "safetensors", "huggingface_hub"):
    try: out[n] = md.version(n)
    except md.PackageNotFoundError: out[n] = None
try:
    import torch
    acc = []
    if torch.cuda.is_available():
        acc.append({"type": "cuda", "name": torch.cuda.get_device_name(0), "bf16": torch.cuda.is_bf16_supported()})
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        p = torch.xpu.get_device_properties(0)
        acc.append({"type": "xpu", "name": torch.xpu.get_device_name(0), "memory_gb": round(p.total_memory / 2**30, 1)})
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        acc.append({"type": "mps", "name": "Apple GPU"})
    out["accelerators"] = acc
except Exception as e:
    out["error"] = repr(e)
print(json.dumps(out))
"""


def _ps(cmd: str) -> str:
    try:
        return subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def hardware() -> dict:
    info: dict = {"os": f"{platform.system()} {platform.release()} ({platform.version()})", "python": sys.version.split()[0]}
    if os.name == "nt":
        raw = _ps(
            "$c=Get-CimInstance Win32_Processor|select -First 1 Name,NumberOfCores,NumberOfLogicalProcessors;"
            "$m=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;"
            "$g=@(Get-CimInstance Win32_VideoController|% Name);"
            "$n=@(Get-CimInstance Win32_PnPEntity|?{$_.Name -match '\\bNPU\\b|AI Boost'}|% Name);"
            "@{cpu=$c.Name;cores=$c.NumberOfCores;threads=$c.NumberOfLogicalProcessors;ram=$m;gpus=$g;npus=$n}|ConvertTo-Json -Compress"
        )
        try:
            d = json.loads(raw)
            info.update(cpu=d["cpu"], cores=d["cores"], threads=d["threads"], ram_gb=round(d["ram"] / 2**30, 1), gpus=d["gpus"] or [], npus=d["npus"] or [])
        except (ValueError, KeyError, TypeError):
            pass
    else:
        info["cpu"] = platform.processor() or platform.machine()
        try:
            pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
            info["ram_gb"] = round(pages * size / 2**30, 1)
        except (ValueError, OSError, AttributeError):
            pass
    if shutil.which("nvidia-smi"):
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True
        ).stdout.strip()
        info["nvidia"] = [line.strip() for line in q.splitlines() if line.strip()]
    return info


def train_env(s: Settings) -> dict:
    if not s.train_python or not Path(s.train_python).exists():
        return {"configured": False}
    p = subprocess.run([s.train_python, "-c", TRAIN_PROBE], capture_output=True, text=True, timeout=180)
    try:
        return {"configured": True, **json.loads(p.stdout.strip().splitlines()[-1])}
    except (ValueError, IndexError):
        return {"configured": True, "error": (p.stderr or p.stdout)[-1000:]}


def tools(s: Settings) -> dict:
    out = {"lms": shutil.which(s.lms) or (s.lms if Path(s.lms).exists() else None)}
    for name in ("llama-quantize", "llama-server"):
        try:
            out[name] = str(s.tool(name))
        except FileNotFoundError:
            out[name] = None
    for script in ("convert_hf_to_gguf.py", "convert_lora_to_gguf.py"):
        try:
            out[script] = str(s.llama_cpp_script(script))
        except FileNotFoundError:
            out[script] = None
    out["convert_python"] = s.convert_python if s.convert_python and Path(s.convert_python).exists() else None
    if out["lms"]:
        try:
            out["lms_runtimes"] = subprocess.run([out["lms"], "runtime", "ls"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    return out


def server(s: Settings) -> dict:
    c = LMStudio(s)
    if not c.ping():
        return {"reachable": False, "base_url": s.base_url}
    models = c.models()
    return {
        "reachable": True,
        "base_url": s.base_url,
        "lmstudio_native_api": c.is_lmstudio(),
        "models": [
            {
                "key": m.get("key"),
                "type": m.get("type"),
                "params": m.get("params_string"),
                "quant": (m.get("quantization") or {}).get("name"),
                "size_gb": round((m.get("size_bytes") or 0) / 1e9, 2),
                "loaded": [i["id"] for i in m.get("loaded_instances", [])],
            }
            for m in models
        ],
    }


def disk(s: Settings) -> dict:
    s.workspace.mkdir(parents=True, exist_ok=True)
    u = shutil.disk_usage(s.workspace)
    return {"workspace": str(s.workspace), "free_gb": round(u.free / 1e9, 1)}


def run_doctor(s: Settings) -> dict:
    return {"hardware": hardware(), "disk": disk(s), "server": server(s), "train_env": train_env(s), "tools": tools(s)}
