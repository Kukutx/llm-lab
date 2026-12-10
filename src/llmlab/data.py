"""Training data: validation, de-duplication, leakage checks and a synthetic demo task.

Training rows are chat transcripts: {"messages": [..., {"role": "assistant", "content": "..."}], "id": "...", "group": "..."}.
Only the last assistant message is supervised; everything before it is context.
"""

from __future__ import annotations

import json
import random
import unicodedata
from pathlib import Path

from .util import digest, read_jsonl, write_jsonl


def _key(messages: list[dict]) -> str:
    """Identity of a prompt: everything before the supervised answer, Unicode- and whitespace-normalised."""
    norm = [{"role": m["role"], "content": " ".join(unicodedata.normalize("NFKC", m["content"]).split()).casefold()} for m in messages]
    return digest(norm)


def validate_rows(rows: list[dict], where: str) -> None:
    if not rows:
        raise ValueError(f"{where}: no rows")
    for i, r in enumerate(rows, 1):
        msgs = r.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            raise ValueError(f"{where}:{i}: needs at least one prompt message and one assistant answer")
        for m in msgs:
            if m.get("role") not in ("system", "user", "assistant") or not isinstance(m.get("content"), str) or not m["content"].strip():
                raise ValueError(f"{where}:{i}: invalid message {m!r}")
        if msgs[-1]["role"] != "assistant" or msgs[-2]["role"] != "user":
            raise ValueError(f"{where}:{i}: must end with a user turn followed by the assistant answer")


def check_dataset(train: Path, validation: Path, eval_suites: list[Path]) -> dict:
    """Validate splits; reject duplicate prompts within/between splits and any overlap with evaluation suites."""
    seen: dict[str, str] = {}
    groups: dict[str, str] = {}
    counts = {}
    for split, path in (("train", train), ("validation", validation)):
        rows = read_jsonl(path)
        validate_rows(rows, str(path))
        counts[split] = len(rows)
        for i, r in enumerate(rows, 1):
            k = _key(r["messages"][:-1])
            if k in seen:
                raise ValueError(f"{path}:{i}: duplicate prompt (also in {seen[k]})")
            seen[k] = f"{split}:{i}"
            g = r.get("group")
            if g is not None:
                if groups.setdefault(g, split) != split:
                    raise ValueError(f"{path}:{i}: group {g!r} appears in more than one split")
    for suite in eval_suites:
        for i, item in enumerate(read_jsonl(suite), 1):
            k = _key(item["messages"])
            if k in seen:
                raise ValueError(f"evaluation item {suite}:{i} also appears in training data ({seen[k]})")
    return counts


# ---------------------------------------------------------------- synthetic demo task: multilingual extraction

FIRST = ["Marco", "Giulia", "Luca", "Sofia", "Andrea", "Chiara", "Matteo", "Elena", "Anna", "Paolo", "Francesca", "Davide",
         "Martina", "Sara", "Tommaso", "Emma", "Noah", "Olivia"]
LAST = ["Rossi", "Bianchi", "Ferrari", "Esposito", "Romano", "Colombo", "Ricci", "Marino", "Greco", "Bruno", "Gallo", "Conti"]
PINYIN = ["Wang Wei", "Li Na", "Zhang Hao", "Chen Jing", "Liu Yang", "Wang Fang", "Zhao Lei", "Huang Min"]
HANZI = ["王伟", "李娜", "张敏", "刘洋", "陈静", "杨磊", "赵强"]
CITIES = {"it": ["Milano", "Roma", "Torino", "Bologna", "Napoli", "Firenze", "Bergamo"],
          "en": ["London", "Dublin", "Manchester", "Boston", "Toronto", "Sydney"],
          "zh": ["上海", "北京", "杭州", "深圳", "温州", "成都", "南京"]}
SYSTEM = ("Extract the order from the text. Reply with one JSON object only, no Markdown, with exactly these keys: "
          '"customer" (string), "city" (string, as written), "quantity" (integer), "unit_price" (number), '
          '"date" (YYYY-MM-DD). Dates written with slashes or dots are day/month/year.')
TEMPLATES = {
    "it": ["{name} di {city} ha ordinato {q} pezzi a {p} euro l'uno il {d}/{m}/{y}.",
           "Ordine del {d}/{m}/{y}: cliente {name} ({city}), quantità {q}, prezzo unitario {p} €.",
           "Il {d}/{m}/{y} è arrivato un ordine da {city}: {q} unità per {name}, {p} euro ciascuna.",
           "Cliente: {name}. Sede: {city}. Data: {d}.{m}.{y}. Pezzi: {q}. Prezzo cad.: {p} EUR."],
    "en": ["{name} from {city} ordered {q} items at {p} EUR each on {y}-{m}-{d}.",
           "Order dated {d}/{m}/{y}: customer {name} ({city}), qty {q}, unit price €{p}.",
           "On {y}-{m}-{d} we received {q} units for {name} in {city}, priced at {p} euros apiece."],
    "zh": ["{y}年{m}月{d}日，{city}的{name}订购了{q}件商品，单价{p}欧元。",
           "订单日期：{y}-{m}-{d}；客户：{name}（{city}）；数量：{q}；单价：{p}欧元。",
           "{city}客户{name}于{y}年{m}月{d}日下单，共{q}件，每件{p}欧元。"],
}
# Held-out phrasings used only by the evaluation suite, to measure generalisation rather than memorisation.
HELDOUT = {
    "it": ["Per {name} ({city}) registriamo {q} articoli, {p} euro al pezzo, data {d}/{m}/{y}."],
    "en": ["Invoice {y}-{m}-{d}. Buyer: {name}, {city}. {q} pcs x €{p}."],
    "zh": ["客户{name}来自{city}，{y}年{m}月{d}日购买{q}件，每件价格为{p}欧元。"],
}


def _sample(rng: random.Random, lang: str, templates: dict) -> tuple[str, dict]:
    r = rng.random()
    if lang == "zh":
        name = rng.choice(HANZI) if r < 0.6 else rng.choice(PINYIN) if r < 0.8 else f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    else:
        name = rng.choice(PINYIN) if r < 0.15 else f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    city = rng.choice(CITIES[lang])
    q = rng.randint(1, 500)
    p = rng.choice([round(rng.uniform(0.5, 300), 2), rng.randint(1, 300)])
    y, m, d = rng.randint(2023, 2027), rng.randint(1, 12), rng.randint(1, 28)
    text = rng.choice(templates[lang]).format(name=name, city=city, q=q, p=p, d=f"{d:02d}", m=f"{m:02d}", y=y)
    target = {"customer": name, "city": city, "quantity": q, "unit_price": p, "date": f"{y}-{m:02d}-{d:02d}"}
    return text, target


def make_extract_task(out_dir: Path, n_train: int = 480, n_val: int = 48, n_eval: int = 120, seed: int = 7) -> dict:
    """Write train/validation JSONL and an evaluation suite (half seen phrasings, half held-out phrasings)."""
    rng = random.Random(seed)
    used: set[str] = set()

    def rows(n: int, templates: dict, split: str) -> list[tuple[str, dict, str]]:
        out = []
        while len(out) < n:
            lang = rng.choice(list(templates))
            text, target = _sample(rng, lang, templates)
            if text in used:
                continue
            used.add(text)
            out.append((text, target, lang))
        return out

    def train_row(text, target, lang, i, split):
        return {"id": f"{split}-{i}", "lang": lang, "messages": [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": text},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}]}

    train = [train_row(*r, i, "train") for i, r in enumerate(rows(n_train, TEMPLATES, "train"))]
    val = [train_row(*r, i, "val") for i, r in enumerate(rows(n_val, TEMPLATES, "val"))]
    suite = []
    for i, (text, target, lang) in enumerate(rows(n_eval // 2, TEMPLATES, "eval") + rows(n_eval - n_eval // 2, HELDOUT, "eval")):
        suite.append({"id": f"extract-{i:03d}", "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
                      "expected": target, "scorer": "json", "max_tokens": 160,
                      "tags": [lang, "seen-phrasing" if i < n_eval // 2 else "heldout-phrasing"]})
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "validation.jsonl", val)
    return {"train": train, "validation": val, "suite": suite}
