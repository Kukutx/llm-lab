"""LoRA supervised fine-tuning that runs on CUDA, Intel XPU, Apple MPS or CPU.

Self-contained on purpose: it runs in the training virtualenv (torch, transformers, peft) as a separate
process, and imports nothing from llmlab. Only the last assistant message of each row is supervised; the
mask is built from the chat template and checked for every row before any training step.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path


def log(fp, **kv):
    kv["t"] = round(time.time(), 2)
    fp.write(json.dumps(kv, ensure_ascii=False) + "\n")
    fp.flush()
    print(json.dumps(kv, ensure_ascii=False), flush=True)


def pick_device(torch, want: str) -> str:
    if want != "auto":
        return want
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(torch, device: str, want: str):
    if want != "auto":
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[want]
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device in ("xpu", "cpu"):
        return torch.bfloat16
    return torch.float16


def encode(tok, row: dict, max_length: int, template_kwargs: dict) -> dict:
    msgs = row["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False, **template_kwargs)
    full = tok.apply_chat_template(msgs, tokenize=False, **template_kwargs)
    if not full.startswith(prompt):
        raise ValueError(f"row {row.get('id')}: chat template does not extend the prompt; cannot mask safely")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if f_ids[: len(p_ids)] != p_ids:
        raise ValueError(f"row {row.get('id')}: tokenisation of prompt and full text diverge at the boundary")
    if len(f_ids) > max_length:
        raise ValueError(f"row {row.get('id')}: {len(f_ids)} tokens > max_length {max_length}; raise it or shorten the row")
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    target = tok.decode(f_ids[len(p_ids):])
    answer = msgs[-1]["content"].strip()
    if answer not in target:
        raise ValueError(f"row {row.get('id')}: supervised tokens do not contain the answer text")
    return {"input_ids": f_ids, "labels": labels, "n_target": len(f_ids) - len(p_ids)}


def batches(rows: list[dict], size: int, rng: random.Random | None):
    idx = list(range(len(rows)))
    if rng:
        rng.shuffle(idx)
    for i in range(0, len(idx), size):
        yield [rows[j] for j in idx[i : i + size]]


def collate(torch, items: list[dict], pad_id: int, device: str, multiple: int = 64):
    # Pad to a few fixed lengths: GPU backends (XPU especially) compile kernels per shape, and free-form
    # lengths would recompile on almost every step.
    n = max(len(x["input_ids"]) for x in items)
    n = -(-n // multiple) * multiple
    ids = torch.full((len(items), n), pad_id, dtype=torch.long)
    lab = torch.full((len(items), n), -100, dtype=torch.long)
    att = torch.zeros((len(items), n), dtype=torch.long)
    for i, x in enumerate(items):
        L = len(x["input_ids"])
        ids[i, :L] = torch.tensor(x["input_ids"])
        lab[i, :L] = torch.tensor(x["labels"])
        att[i, :L] = 1
    return ids.to(device), lab.to(device), att.to(device)


def token_loss(torch, model, ids, lab, att):
    """Sum of next-token cross-entropy over supervised tokens, and the number of those tokens.

    The LM head runs only on positions that predict a supervised token; with a 150k-token vocabulary the
    full logits tensor would dominate memory and time for short answers.
    """
    causal_lm = model.get_base_model()
    body, head = getattr(causal_lm, "model", None), causal_lm.get_output_embeddings()
    tgt = lab[:, 1:]
    keep = tgt != -100
    if body is None or head is None:
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1, :][keep].float()
    else:
        hidden = body(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1, :][keep]
        logits = head(hidden).float()
    loss = torch.nn.functional.cross_entropy(logits, tgt[keep], reduction="sum")
    return loss, int(keep.sum())


def evaluate(torch, model, rows, args, pad_id, device) -> float:
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for b in batches(rows, args.batch, None):
            ids, lab, att = collate(torch, b, pad_id, device)
            loss, n = token_loss(torch, model, ids, lab, att)
            tot += float(loss)
            cnt += n
    model.train()
    return tot / max(cnt, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--validation", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--target-modules", default="all-linear")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--eval-every", type=int, default=0, help="optimizer steps between validation passes (0 = per epoch)")
    ap.add_argument("--template-kwargs", default="{}", help="JSON passed to apply_chat_template")
    a = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    fp = (out / "train_log.jsonl").open("w", encoding="utf-8")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = pick_device(torch, a.device)
    dtype = pick_dtype(torch, device, a.dtype)
    tk = json.loads(a.template_kwargs)

    tok = AutoTokenizer.from_pretrained(a.base)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    data = {}
    for split, path in (("train", a.train), ("validation", a.validation)):
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        data[split] = [encode(tok, r, a.max_length, tk) for r in rows]
        lens = [len(x["input_ids"]) for x in data[split]]
        log(fp, event="data", split=split, rows=len(rows), max_tokens=max(lens), mean_tokens=round(sum(lens) / len(lens), 1),
            supervised_tokens=sum(x["n_target"] for x in data[split]))
    sample = data["train"][0]
    log(fp, event="mask_check", supervised_text=tok.decode([t for t in sample["labels"] if t != -100]))

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=dtype, trust_remote_code=False, use_safetensors=True)
    model.to(device)
    if a.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lcfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=a.target_modules, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(fp, event="model", device=device, dtype=str(dtype), load_s=round(time.time() - t0, 1), trainable=trainable, total=total,
        model_class=type(model.base_model.model).__name__)

    steps_per_epoch = math.ceil(len(data["train"]) / (a.batch * a.accum))
    total_steps = a.max_steps if a.max_steps > 0 else max(1, math.ceil(steps_per_epoch * a.epochs))
    warm = max(1, int(total_steps * a.warmup))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )
    first_b = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n}

    val0 = evaluate(torch, model, data["validation"], a, pad_id, device)
    log(fp, event="eval", step=0, val_loss=round(val0, 5))
    rng = random.Random(a.seed)
    step, best, history = 0, val0, []
    model.train()
    t_train = time.time()
    while step < total_steps:
        micro = list(batches(data["train"], a.batch, rng))
        for i in range(0, len(micro), a.accum):
            group = micro[i : i + a.accum]
            n_tok = sum(sum(1 for t in x["labels"][1:] if t != -100) for b in group for x in b)
            run_loss = 0.0
            for b in group:
                ids, lab, att = collate(torch, b, pad_id, device)
                loss, _ = token_loss(torch, model, ids, lab, att)
                (loss / n_tok).backward()
                run_loss += float(loss)
            if not math.isfinite(run_loss):
                log(fp, event="abort", reason="non-finite loss", step=step)
                return 2
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log(fp, event="step", step=step, of=total_steps, loss=round(run_loss / n_tok, 5), grad_norm=round(gnorm, 4),
                lr=sched.get_last_lr()[0], elapsed_s=round(time.time() - t_train, 1))
            boundary = (a.eval_every and step % a.eval_every == 0) or (not a.eval_every and step % steps_per_epoch == 0)
            if boundary or step == total_steps:
                v = evaluate(torch, model, data["validation"], a, pad_id, device)
                history.append({"step": step, "val_loss": v})
                best = min(best, v)
                log(fp, event="eval", step=step, val_loss=round(v, 5))
            if step >= total_steps:
                break

    moved = max(float((p.detach().float() - first_b[n]).abs().max()) for n, p in model.named_parameters() if n in first_b)
    if moved == 0.0:
        log(fp, event="abort", reason="LoRA weights did not change")
        return 3
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")

    def pkg(n):
        try:
            return md.version(n)
        except md.PackageNotFoundError:
            return None

    acc_name = None
    if device == "cuda":
        acc_name = torch.cuda.get_device_name(0)
    elif device == "xpu":
        acc_name = torch.xpu.get_device_name(0)
    summary = {
        "args": vars(a),
        "device": device,
        "accelerator": acc_name,
        "dtype": str(dtype),
        "trainable_params": trainable,
        "total_params": total,
        "steps": step,
        "train_seconds": round(time.time() - t_train, 1),
        "val_loss_start": val0,
        "val_loss_end": history[-1]["val_loss"] if history else val0,
        "val_loss_best": best,
        "lora_b_max_change": moved,
        "python": platform.python_version(),
        "packages": {n: pkg(n) for n in ("torch", "transformers", "peft", "safetensors", "tokenizers")},
        "chat_template_sha256": hashlib.sha256((tok.chat_template or "").encode()).hexdigest(),
        "template_kwargs": tk,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log(fp, event="done", **{k: summary[k] for k in ("steps", "train_seconds", "val_loss_start", "val_loss_end")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
