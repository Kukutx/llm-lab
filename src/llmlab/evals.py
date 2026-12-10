"""Evaluation suites, deterministic scorers and evidence-bound reports.

A suite is a JSONL file; each line is one item:
    {"id": "q1", "messages": [...], "expected": <any>, "scorer": "exact|number|json|contains|regex|choice",
     "tags": ["..."], "max_tokens": 256, "response_format": {...}}

A report stores every raw model output together with what produced it (suite hash, model identity,
decoding settings, scorer version). Scores are never trusted from the file: `verify_report` recomputes
them from the raw outputs, so a report cannot claim a result its outputs do not support.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import stats
from .client import ClientError, LMStudio
from .util import digest, read_json, read_jsonl, sha256_file, utc_now, write_json, write_jsonl

SCORER_VERSION = 3
SCORERS = ("exact", "number", "json", "contains", "regex", "choice")
NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


@dataclass(frozen=True)
class Suite:
    path: Path
    sha256: str
    items: tuple[dict, ...]

    @property
    def name(self) -> str:
        return self.path.stem


def load_suite(path: str | Path) -> Suite:
    p = Path(path)
    items = read_jsonl(p)
    if not items:
        raise ValueError(f"{p}: empty suite")
    seen = set()
    for i, it in enumerate(items):
        where = f"{p}:{i + 1}"
        if not isinstance(it.get("id"), str) or not it["id"]:
            raise ValueError(f"{where}: missing id")
        if it["id"] in seen:
            raise ValueError(f"{where}: duplicate id {it['id']}")
        seen.add(it["id"])
        msgs = it.get("messages")
        if not isinstance(msgs, list) or not msgs or msgs[-1].get("role") != "user":
            raise ValueError(f"{where}: messages must end with a user turn")
        if it.get("scorer") not in SCORERS:
            raise ValueError(f"{where}: scorer must be one of {SCORERS}")
        if "expected" not in it:
            raise ValueError(f"{where}: missing expected")
    return Suite(p, sha256_file(p), tuple(items))


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s).strip()


def _strip_fences(s: str) -> str:
    m = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", s, re.S)
    return m.group(1) if m else s


def _no_dup_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key in JSON object")
    return dict(pairs)


def strict_equal(a: Any, b: Any) -> bool:
    """JSON equality that does not let Python's bool/int/float coercion through: true != 1, 1 == 1.0."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def score(item: dict, output: str) -> bool:
    """Deterministic scoring of one output. Pure function of (item, output)."""
    kind, exp, out = item["scorer"], item["expected"], _norm(output)
    if kind == "exact":
        return out == _norm(str(exp))
    if kind == "number":
        nums = NUM_RE.findall(out.replace("\u2212", "-"))
        if not nums:
            return False
        got = float(nums[-1].replace(",", "."))
        return math.isclose(got, float(exp), rel_tol=1e-9, abs_tol=float(item.get("tolerance", 1e-9)))
    if kind == "json":
        text = _strip_fences(out) if item.get("allow_fences") else out
        try:
            return strict_equal(json.loads(text, object_pairs_hook=_no_dup_keys), exp)
        except (ValueError, TypeError):
            return False
    if kind == "contains":
        needles = exp if isinstance(exp, list) else [exp]
        low = out.casefold()
        return all(_norm(str(n)).casefold() in low for n in needles)
    if kind == "regex":
        return re.search(exp, out, re.S) is not None
    if kind == "choice":
        m = re.search(r"\b([A-J])\b", out)
        return bool(m) and m.group(1) == str(exp).strip().upper()
    raise ValueError(f"unknown scorer {kind}")


def judge(item: dict, row: dict) -> bool:
    """A result counts as correct only if the call succeeded, stopped normally, made no tool calls and scored."""
    if row.get("error") or row.get("tool_calls"):
        return False
    if row.get("finish_reason") not in ("stop", "eos", "eosFound", "stop_sequence"):
        return False
    return score(item, row.get("output", ""))


@dataclass(frozen=True)
class Decoding:
    temperature: float = 0.0
    seed: int = 0
    max_tokens: int = 512
    system_prefix: str = ""
    reasoning: str = ""  # "" = model default, "off" = ask the server for no reasoning (reasoning_effort=none)

    def as_dict(self) -> dict:
        return {"temperature": self.temperature, "seed": self.seed, "max_tokens": self.max_tokens,
                "system_prefix": self.system_prefix, "reasoning": self.reasoning}

    def request_extra(self) -> dict:
        return {"reasoning_effort": "none"} if self.reasoning == "off" else {}

    @classmethod
    def from_config(cls, d: dict | None) -> Decoding:
        d = d or {}
        unknown = set(d) - {"temperature", "seed", "max_tokens", "system_prefix", "reasoning"}
        if unknown:
            raise ValueError(f"unknown decoding keys: {sorted(unknown)}")
        if not 1 <= int(d.get("max_tokens", 512)) <= 32768:
            raise ValueError("decoding.max_tokens must be in 1..32768")
        if not 0 <= float(d.get("temperature", 0.0)) <= 2:
            raise ValueError("decoding.temperature must be in 0..2")
        if d.get("reasoning", "") not in ("", "off"):
            raise ValueError('decoding.reasoning must be "" or "off"')
        return cls(temperature=float(d.get("temperature", 0.0)), seed=int(d.get("seed", 0)),
                   max_tokens=int(d.get("max_tokens", 512)), system_prefix=d.get("system_prefix", ""),
                   reasoning=d.get("reasoning", ""))


def _with_prefix(messages: list[dict], prefix: str) -> list[dict]:
    if not prefix:
        return messages
    msgs = [dict(m) for m in messages]
    if msgs[0]["role"] == "system":
        msgs[0]["content"] = f"{prefix}\n{msgs[0]['content']}"
    else:
        msgs.insert(0, {"role": "system", "content": prefix})
    return msgs


def run_suite(
    client: LMStudio,
    model: str,
    suite: Suite,
    out_dir: str | Path,
    decoding: Decoding = Decoding(),
    model_identity: dict | None = None,
    progress=None,
) -> dict:
    """Run every item against `model`, write results.jsonl + report.json into out_dir, return the report."""
    out = Path(out_dir)
    rows = []
    for n, item in enumerate(suite.items, 1):
        msgs = _with_prefix(item["messages"], decoding.system_prefix)
        row: dict[str, Any] = {"id": item["id"], "messages": msgs}
        try:
            c = client.chat(
                model,
                msgs,
                temperature=decoding.temperature,
                seed=decoding.seed,
                max_tokens=int(item.get("max_tokens", decoding.max_tokens)),
                response_format=item.get("response_format"),
                extra=decoding.request_extra(),
            )
            row.update(
                output=c.content,
                reasoning=c.reasoning,
                finish_reason=c.finish_reason,
                tool_calls=list(c.tool_calls),
                usage=c.usage,
                stats=c.stats,
            )
            runtime = {"model_info": c.model_info, "runtime": c.runtime}
            served = c.raw.get("model")
            if served and served != model:
                row["error"] = f"server answered with model {served!r}, asked for {model!r}"
        except ClientError as e:
            row.update(output="", error=str(e)[:500], finish_reason="error")
            runtime = {}
        row["correct"] = judge(item, row)
        rows.append(row)
        if progress:
            progress(n, len(suite.items), row)
    write_jsonl(out / "results.jsonl", rows)
    k = sum(r["correct"] for r in rows)
    lo, hi = stats.wilson(k, len(rows))
    report = {
        "schema": 1,
        "created": utc_now(),
        "suite": {"name": suite.name, "path": str(suite.path), "sha256": suite.sha256, "n": len(suite.items)},
        "model": {"id": model, **(model_identity or {}), **runtime},
        "decoding": decoding.as_dict(),
        "scorer_version": SCORER_VERSION,
        "results_sha256": sha256_file(out / "results.jsonl"),
        "summary": {
            "correct": k,
            "n": len(rows),
            "accuracy": k / len(rows),
            "wilson95": [lo, hi],
            "errors": sum(1 for r in rows if r.get("error")),
            "truncated": sum(1 for r in rows if r.get("finish_reason") == "length"),
            "by_tag": _by_tag(suite, rows),
        },
    }
    write_json(out / "report.json", report)
    return report


def _by_tag(suite: Suite, rows: list[dict]) -> dict:
    acc: dict[str, list[int]] = {}
    for item, row in zip(suite.items, rows, strict=True):
        for t in item.get("tags", []) or ["untagged"]:
            a = acc.setdefault(t, [0, 0])
            a[0] += row["correct"]
            a[1] += 1
    return {t: {"correct": c, "n": n} for t, (c, n) in sorted(acc.items())}


class EvidenceError(ValueError):
    pass


def verify_report(report_dir: str | Path, suite: Suite, expect_model: str | None = None, expect_decoding: dict | None = None) -> dict:
    """Recompute a report from its raw outputs and check it was produced by the stated suite/model/settings.

    Returns {"correct": [bool per item in suite order], "summary": ...}; raises EvidenceError on any mismatch.
    """
    d = Path(report_dir)
    rep = read_json(d / "report.json")
    if rep.get("scorer_version") != SCORER_VERSION:
        raise EvidenceError(f"{d}: scorer version {rep.get('scorer_version')} != {SCORER_VERSION}")
    if rep["suite"]["sha256"] != suite.sha256:
        raise EvidenceError(f"{d}: produced on a different version of suite {suite.name}")
    if sha256_file(d / "results.jsonl") != rep["results_sha256"]:
        raise EvidenceError(f"{d}: results.jsonl changed after the report was written")
    if expect_model is not None and rep["model"]["id"] != expect_model:
        raise EvidenceError(f"{d}: model {rep['model']['id']} != {expect_model}")
    if expect_decoding is not None and rep["decoding"] != expect_decoding:
        raise EvidenceError(f"{d}: decoding settings differ from the policy")
    rows = read_jsonl(d / "results.jsonl")
    if [r["id"] for r in rows] != [it["id"] for it in suite.items]:
        raise EvidenceError(f"{d}: result ids/order do not match the suite")
    correct = []
    for item, row in zip(suite.items, rows, strict=True):
        if row.get("messages") != _with_prefix(item["messages"], rep["decoding"].get("system_prefix", "")):
            raise EvidenceError(f"{d}: item {item['id']} was asked with different messages")
        ok = judge(item, row)
        if row.get("correct") is not ok:
            raise EvidenceError(f"{d}: stored score for {item['id']} disagrees with its output")
        correct.append(ok)
    if sum(correct) != rep["summary"]["correct"]:
        raise EvidenceError(f"{d}: summary does not match recomputed scores")
    return {"correct": correct, "summary": rep["summary"], "report": rep}


def compare(a: list[bool], b: list[bool]) -> dict:
    """Paired comparison of two result vectors over the same items (A = reference, B = candidate)."""
    if len(a) != len(b) or not a:
        raise ValueError("paired comparison needs two equal, non-empty result lists")
    only_a = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    only_b = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    d, lo, hi = stats.paired_diff_ci(only_a, only_b, len(a))
    return {
        "n": len(a),
        "acc_a": sum(a) / len(a),
        "acc_b": sum(b) / len(b),
        "diff": d,
        "diff_ci95": [lo, hi],
        "only_a": only_a,
        "only_b": only_b,
        "mcnemar_p": stats.mcnemar_exact(only_a, only_b),
    }


def decoding_digest(dec: Decoding) -> str:
    return digest(dec.as_dict())
