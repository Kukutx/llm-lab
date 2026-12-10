"""Download a Hugging Face model snapshot at a pinned revision and record where it came from.

    .venv-train\\Scripts\\python.exe scripts\\download_model.py Qwen/Qwen3-0.6B [--revision <sha>]

Writes workspace/models/<name>/ plus source_manifest.json (repo, resolved commit, licence, file hashes).
Only safetensors weights are fetched; pickle-based .bin/.pt files are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--revision", default=None, help="commit sha; default resolves the current main")
    ap.add_argument("--dest", default="workspace/models")
    a = ap.parse_args()
    info = HfApi().model_info(a.repo, revision=a.revision)
    out = Path(a.dest) / a.repo.split("/")[-1]
    snapshot_download(
        a.repo,
        revision=info.sha,
        local_dir=out,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken", "LICENSE*", "README.md"],
    )
    files = {}
    for f in sorted(out.rglob("*")):
        if f.is_file() and ".cache" not in f.parts and f.name != "source_manifest.json":
            h = hashlib.sha256()
            with f.open("rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
            files[f.relative_to(out).as_posix()] = h.hexdigest()
    card = info.card_data.to_dict() if info.card_data else {}
    manifest = {"repo": a.repo, "revision": info.sha, "license": card.get("license"), "gated": info.gated, "files": files}
    (out / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"path": str(out), "revision": info.sha, "license": manifest["license"]}))


if __name__ == "__main__":
    main()
