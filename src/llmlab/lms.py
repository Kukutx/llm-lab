"""Thin wrapper over the `lms` CLI for what the REST API does not cover (importing GGUF files)."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

from .config import Settings


class LmsError(RuntimeError):
    pass


def _exe(s: Settings) -> str:
    exe = shutil.which(s.lms) or s.lms
    if not Path(exe).exists() and not shutil.which(exe):
        raise LmsError("`lms` CLI not found; install LM Studio and run `lms bootstrap`, or set paths.lms")
    return exe


def run(s: Settings, *args: str, timeout: float = 600) -> str:
    p = subprocess.run(
        [_exe(s), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
    )
    if p.returncode != 0:
        raise LmsError(f"lms {' '.join(args)} failed ({p.returncode}): {(p.stderr or p.stdout).strip()[:2000]}")
    return p.stdout


def list_models(s: Settings) -> list[dict]:
    return json.loads(run(s, "ls", "--json"))


def import_gguf(s: Settings, gguf: Path, user_repo: str) -> dict:
    """Hard-link a GGUF into LM Studio's model folder under `user_repo` and return its `lms ls` entry.

    A hard link keeps one copy on disk and leaves the run folder intact; it needs the same volume.
    """
    gguf = Path(gguf).resolve()
    run(s, "import", str(gguf), "--user-repo", user_repo, "--hard-link", "-y")
    want = f"{user_repo}/{gguf.name}"
    for _ in range(30):  # LM Studio indexes new files asynchronously
        for m in list_models(s):
            if m.get("path") == want:
                return m
        time.sleep(1)
    raise LmsError(f"imported model {want} not listed by `lms ls`")


def models_dir(s: Settings) -> Path:
    settings = Path.home() / ".lmstudio" / "settings.json"
    if settings.is_file():
        folder = json.loads(settings.read_text(encoding="utf-8")).get("downloadsFolder")
        if folder:
            return Path(folder)
    return Path.home() / ".lmstudio" / "models"
