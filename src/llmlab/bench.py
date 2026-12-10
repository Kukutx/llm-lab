"""Speed benchmark through LM Studio: time to first token, decode tokens/s, prompt processing, wall time."""

from __future__ import annotations

import statistics
import time
from pathlib import Path

from .client import LMStudio
from .util import utc_now, write_json

SHORT = "Explain in three sentences what a KV cache is in transformer inference."
LONG_BLOCK = (
    "Local inference speed depends on memory bandwidth, quantization, context length and how many layers "
    "fit on the accelerator. "
)


def _prompt(kind: str, i: int) -> str:
    # A run-specific nonce up front defeats LM Studio's prompt cache, which otherwise makes repeated
    # prefill look near-instant.
    nonce = f"[run {i}-{time.time_ns()}]\n"
    if kind == "short":
        return nonce + SHORT
    # ~1.5k tokens of context to expose prompt-processing (prefill) speed.
    return nonce + LONG_BLOCK * 60 + "\nSummarize the text above in one sentence."


def run_bench(client: LMStudio, model: str, repeats: int = 3, max_tokens: int = 128, out: Path | None = None,
              no_reasoning: bool = True) -> dict:
    results = {}
    client.chat(model, [{"role": "user", "content": "hi"}], max_tokens=4)  # warm-up: load + first compile
    for kind in ("short", "long"):
        runs = []
        for i in range(repeats):
            c = client.chat(model, [{"role": "user", "content": _prompt(kind, i)}], max_tokens=max_tokens, seed=i,
                            extra={"reasoning_effort": "none"} if no_reasoning else None)
            prompt_tokens = c.usage.get("prompt_tokens") or 0
            ttft = c.stats.get("time_to_first_token")
            runs.append(
                {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": c.usage.get("completion_tokens"),
                    "tokens_per_second": c.stats.get("tokens_per_second"),
                    "ttft_s": ttft,
                    "prefill_tok_s": (prompt_tokens / ttft) if ttft else None,
                    "wall_s": round(c.wall_seconds, 3),
                    "stop": c.stats.get("stop_reason") or c.finish_reason,
                }
            )
        results[kind] = {"runs": runs, "median": _median(runs)}
    report = {
        "created": utc_now(),
        "model": model,
        "model_info": c.model_info,
        "runtime": c.runtime,
        "max_tokens": max_tokens,
        "repeats": repeats,
        "results": results,
    }
    if out:
        write_json(out, report)
    return report


def _median(runs: list[dict]) -> dict:
    keys = ("tokens_per_second", "ttft_s", "prefill_tok_s", "wall_s")
    return {k: round(statistics.median(v), 3) if (v := [r[k] for r in runs if r[k] is not None]) else None for k in keys}
