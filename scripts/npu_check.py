"""Run an llm-lab evaluation suite through OpenVINO GenAI on the Intel NPU, GPU or CPU.

LM Studio cannot use the NPU, so this is the way to try it. Export a merged checkpoint first (the NPU needs
symmetric weight quantization; INT8 keeps accuracy, INT4 is faster but loses some):

    .venv-ov\\Scripts\\optimum-cli export openvino -m workspace\\runs\\<run>\\merged \\
        --task text-generation-with-past --weight-format int8 workspace\\ov\\<run>-int8

    .venv-ov\\Scripts\\python scripts\\npu_check.py workspace\\ov\\<run>-int8 evals\\extract.jsonl --device NPU

Setup: uv venv .venv-ov; uv pip install openvino openvino-genai "optimum-intel[openvino]" nncf torch (CPU wheel).
Scoring reuses llm-lab's deterministic scorers, so results are comparable with `llmlab eval`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmlab.evals import load_suite, score  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("suite")
    ap.add_argument("--device", default="NPU", choices=["NPU", "GPU", "CPU"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--thinking", action="store_true", help="leave the chat template's thinking mode on")
    a = ap.parse_args()
    import openvino_genai as og

    suite = load_suite(a.suite)
    items = suite.items[: a.limit] if a.limit else suite.items
    t = time.time()
    pipe = og.LLMPipeline(a.model_dir, a.device)
    compile_s = time.time() - t
    g = og.GenerationConfig()
    g.max_new_tokens = a.max_new_tokens
    g.do_sample = False
    ok, tps, ttft = 0, [], []
    for it in items:
        h = og.ChatHistory(it["messages"])
        if not a.thinking:
            h.set_extra_context({"enable_thinking": False})
        r = pipe.generate(h, g)
        text = r.texts[0].split("</think>")[-1].strip()
        ok += score(it, text)
        m = r.perf_metrics
        tps.append(m.get_throughput().mean)
        ttft.append(m.get_ttft().mean / 1000)
    print(json.dumps({
        "device": a.device, "model": a.model_dir, "suite": suite.name, "n": len(items), "correct": ok,
        "accuracy": round(ok / len(items), 4), "compile_s": round(compile_s, 1),
        "median_ttft_s": round(statistics.median(ttft), 3), "median_decode_tok_s": round(statistics.median(tps), 1),
    }, indent=2))


if __name__ == "__main__":
    main()
