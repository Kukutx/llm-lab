"""Lab settings: configs/lab.toml, overridden by configs/lab.local.toml and LLMLAB_* environment variables."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


def _find_root(start: Path) -> Path:
    for p in (start, *start.parents):
        if (p / "configs" / "lab.toml").is_file():
            return p
    return start


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@dataclass(frozen=True)
class Settings:
    root: Path
    workspace: Path
    base_url: str = "http://127.0.0.1:1234"
    api_key: str = "lm-studio"
    lms: str = "lms"
    request_timeout: float = 600.0
    train_python: str = ""
    convert_python: str = ""
    llama_cpp_dir: str = ""
    embedding_model: str = "text-embedding-bge-m3"
    chat_model: str = "gemma-4-e4b"
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def runs(self) -> Path:
        return self.workspace / "runs"

    def tool(self, name: str) -> Path:
        exe = name + (".exe" if os.name == "nt" else "")
        for p in (Path(self.llama_cpp_dir) / exe, Path(self.llama_cpp_dir) / "build" / "bin" / exe):
            if self.llama_cpp_dir and p.is_file():
                return p
        raise FileNotFoundError(f"{exe} not found under llama_cpp_dir={self.llama_cpp_dir!r}")

    def llama_cpp_script(self, name: str) -> Path:
        p = Path(self.llama_cpp_dir) / name
        if not p.is_file():
            raise FileNotFoundError(f"{name} not found under llama_cpp_dir={self.llama_cpp_dir!r}")
        return p


def load_settings(root: str | Path | None = None) -> Settings:
    base = _find_root(Path(root or os.environ.get("LLMLAB_ROOT") or Path.cwd()).resolve())
    data: dict = {}
    for name in ("lab.toml", "lab.local.toml"):
        p = base / "configs" / name
        if p.is_file():
            data = _merge(data, tomllib.loads(p.read_text(encoding="utf-8")))
    server = data.get("server", {})
    paths = data.get("paths", {})
    models = data.get("models", {})

    def env(key: str, default):
        return os.environ.get("LLMLAB_" + key.upper(), default)

    def resolve(p: str) -> str:
        return str((base / p).resolve()) if p and not Path(p).is_absolute() else p

    return Settings(
        root=base,
        workspace=Path(resolve(env("workspace", paths.get("workspace", "workspace")))),
        base_url=env("base_url", server.get("base_url", Settings.base_url)).rstrip("/"),
        api_key=env("api_key", server.get("api_key", Settings.api_key)),
        lms=env("lms", paths.get("lms", "lms")),
        request_timeout=float(env("request_timeout", server.get("request_timeout", Settings.request_timeout))),
        train_python=resolve(env("train_python", paths.get("train_python", ""))),
        convert_python=resolve(env("convert_python", paths.get("convert_python", ""))),
        llama_cpp_dir=resolve(env("llama_cpp_dir", paths.get("llama_cpp_dir", ""))),
        embedding_model=env("embedding_model", models.get("embedding", Settings.embedding_model)),
        chat_model=env("chat_model", models.get("chat", Settings.chat_model)),
        raw=data,
    )
