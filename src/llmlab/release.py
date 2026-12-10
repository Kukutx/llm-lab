"""Release registry: decide whether a run's model may become the active model, and switch atomically.

The policy is a separate file (configs/release-policy.toml), not part of the experiment, so a training
run cannot loosen its own gate. At activation everything is recomputed from raw evidence: the reports are
re-scored from their outputs, the GGUF served by LM Studio is hashed, and the comparison against the
baseline is redone. The active pointer records the policy digest it was approved under.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

from . import evals, lms
from .config import Settings
from .pipeline import Run
from .util import digest, file_lock, read_json, sha256_file, utc_now, write_json

DEFAULT_POLICY = {
    "min_items": 50,
    "min_accuracy": 0.0,
    "min_gain": 0.0,
    "require_significant_gain": True,
    "alpha": 0.05,
    "max_regression": {},
}


def load_policy(s: Settings) -> dict:
    p = s.root / "configs" / "release-policy.toml"
    pol = dict(DEFAULT_POLICY)
    if p.exists():
        pol.update(tomllib.loads(p.read_text(encoding="utf-8")))
    unknown = set(pol) - set(DEFAULT_POLICY) - {"suites"}
    if unknown:
        raise ValueError(f"unknown policy keys: {sorted(unknown)}")
    return pol


def assess(s: Settings, run_id: str, policy: dict | None = None) -> dict:
    """Recompute every check for run_id. Returns {"approved": bool, "checks": [...], ...}; never trusts stored verdicts."""
    pol = policy or load_policy(s)
    run = Run(s, run_id)
    st = run.status
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str = "") -> bool:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        return ok

    if not check("run completed", st.get("state") == "completed", st.get("state", "missing")):
        return {"approved": False, "checks": checks, "policy_digest": digest(pol)}
    cfg = read_json(run.dir / "experiment.json")
    check("experiment unchanged", digest(cfg) == st["config_digest"])
    dep = st["stages"]["deploy"]
    gguf = run.dir / next(iter(st["stages"]["quantize"]["outputs"]))
    check("GGUF matches recorded hash", gguf.exists() and sha256_file(gguf) == dep["gguf_sha256"])
    served = lms.models_dir(s) / dep["lms_path"]
    check("LM Studio serves the same file", served.exists() and sha256_file(served) == dep["gguf_sha256"], str(served))
    dec = evals.Decoding.from_config(cfg["eval"].get("decoding")).as_dict()
    results = {}
    for suite_path in cfg["eval"]["suites"]:
        suite = evals.load_suite(suite_path)
        name = suite.name
        try:
            cand = evals.verify_report(run.dir / st["stages"]["evaluate"]["reports"][name], suite, f"llmlab-{run_id}", dec)
            if cand["report"]["model"].get("gguf_sha256") != dep["gguf_sha256"]:
                raise evals.EvidenceError("candidate report was produced by a different GGUF")
            base = evals.verify_report(run.dir / st["stages"]["baseline"]["reports"][name], suite, None, dec)
            if base["report"]["model"].get("gguf_sha256") != st["stages"]["baseline"]["gguf_sha256"]:
                raise evals.EvidenceError("baseline report was produced by a different GGUF")
        except (evals.EvidenceError, KeyError, FileNotFoundError) as e:
            check(f"{name}: evidence", False, str(e))
            continue
        check(f"{name}: evidence", True)
        cmp = evals.compare(base["correct"], cand["correct"])
        results[name] = cmp
        rules = {**{k: pol[k] for k in ("min_items", "min_accuracy", "min_gain", "require_significant_gain", "alpha")},
                 **pol.get("suites", {}).get(name, {})}
        check(f"{name}: enough items", cmp["n"] >= rules["min_items"], f"{cmp['n']} >= {rules['min_items']}")
        check(f"{name}: no errors or truncation", cand["summary"]["errors"] == 0 and cand["summary"]["truncated"] == 0,
              f"errors={cand['summary']['errors']} truncated={cand['summary']['truncated']}")
        check(f"{name}: accuracy", cmp["acc_b"] >= rules["min_accuracy"], f"{cmp['acc_b']:.3f} >= {rules['min_accuracy']}")
        if "max_drop" in rules:
            # Guard suites (general ability): the lower CI bound of the change must stay above -max_drop.
            check(f"{name}: no regression", cmp["diff_ci95"][0] >= -rules["max_drop"],
                  f"diff {cmp['diff']:+.3f}, CI low {cmp['diff_ci95'][0]:+.3f} >= -{rules['max_drop']}")
        else:
            check(f"{name}: gain", cmp["diff"] >= rules["min_gain"], f"{cmp['diff']:+.3f} >= {rules['min_gain']}")
            if rules["require_significant_gain"]:
                check(f"{name}: gain is significant", cmp["diff"] > 0 and cmp["mcnemar_p"] < rules["alpha"],
                      f"McNemar p={cmp['mcnemar_p']:.3g} < {rules['alpha']}")
    return {"approved": all(c["ok"] for c in checks), "checks": checks, "comparisons": results,
            "policy_digest": digest(pol), "gguf_sha256": dep["gguf_sha256"], "lms_model_key": dep["lms_model_key"]}


def activate(s: Settings, run_id: str) -> dict:
    """Re-assess under the lock and, only if approved, atomically point active.json at this run."""
    with file_lock(s.workspace / ".lab.lock"):
        a = assess(s, run_id)
        if not a["approved"]:
            failed = [f"{c['check']} ({c['detail']})" for c in a["checks"] if not c["ok"]]
            raise PermissionError("release rejected: " + "; ".join(failed))
        ptr = {"run_id": run_id, "lms_model_key": a["lms_model_key"], "identifier": f"llmlab-{run_id}",
               "gguf_sha256": a["gguf_sha256"], "policy_digest": a["policy_digest"], "activated": utc_now()}
        hist = s.workspace / "releases.jsonl"
        prev = active(s, verify=False)
        write_json(s.workspace / "active.json", ptr)
        with hist.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**ptr, "previous": prev and prev["run_id"]}) + "\n")
        return ptr


def active(s: Settings, verify: bool = True) -> dict | None:
    p = s.workspace / "active.json"
    if not p.exists():
        return None
    ptr = read_json(p)
    if verify:
        entry = next((m for m in lms.list_models(s) if m.get("modelKey") == ptr["lms_model_key"]), None)
        if entry is None:
            raise RuntimeError(f"active model {ptr['lms_model_key']} is no longer installed in LM Studio")
        served = lms.models_dir(s) / entry["path"]
        if sha256_file(served) != ptr["gguf_sha256"]:
            raise RuntimeError(f"active model file {served} no longer matches the approved hash")
    return ptr


def history(s: Settings) -> list[dict]:
    p = s.workspace / "releases.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip()]
