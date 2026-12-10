"""Local retrieval: chunk files, embed them through LM Studio, store in SQLite, search hybrid, answer with citations.

Search combines dense vectors (cosine) and SQLite FTS5 full text (trigram tokenizer, so Chinese, Italian and
English all work without a word segmenter) with reciprocal rank fusion. Everything stays in one .sqlite file.
"""

from __future__ import annotations

import array
import math
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .client import LMStudio
from .util import sha256_file

TEXT_EXT = {".md", ".txt", ".rst", ".py", ".ts", ".js", ".json", ".toml", ".yaml", ".yml", ".html", ".csv", ".cs", ".dart"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS docs (id INTEGER PRIMARY KEY, path TEXT UNIQUE, sha256 TEXT);
CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, doc_id INTEGER REFERENCES docs(id) ON DELETE CASCADE,
    ord INTEGER, heading TEXT, text TEXT, vec BLOB);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, heading, content='chunks', content_rowid='id', tokenize='trigram');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, text, heading) VALUES (new.id, new.text, new.heading); END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text, heading) VALUES ('delete', old.id, old.text, old.heading); END;
"""


@dataclass
class Chunk:
    heading: str
    text: str


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise RuntimeError("PDF support needs `pip install pypdf`") from e
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[Chunk]:
    """Split on blank lines, keep the current Markdown heading path, pack paragraphs up to max_chars."""
    chunks: list[Chunk] = []
    heads: list[str] = []
    buf: list[str] = []

    def flush():
        body = "\n\n".join(buf).strip()
        if body:
            chunks.append(Chunk(" > ".join(heads), body))
        buf.clear()

    for para in re.split(r"\n\s*\n", text):
        p = para.strip()
        if not p:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)", p)
        if m and "\n" not in p:
            flush()
            level = len(m.group(1))
            heads[:] = heads[: level - 1] + [m.group(2).strip()]
            continue
        while len(p) > max_chars:
            cut = max(p.rfind("\n", 0, max_chars), p.rfind("。", 0, max_chars), p.rfind(". ", 0, max_chars))
            cut = cut + 1 if cut > max_chars // 2 else max_chars
            buf.append(p[:cut])
            flush()
            p = p[max(0, cut - overlap) :].strip()
        if sum(len(b) for b in buf) + len(p) > max_chars:
            tail = buf[-1][-overlap:] if buf else ""
            flush()
            if tail:
                buf.append(tail)
        buf.append(p)
    flush()
    return chunks


def _pack(vec: list[float]) -> bytes:
    n = math.sqrt(sum(x * x for x in vec)) or 1.0
    return array.array("f", (x / n for x in vec)).tobytes()


def _unpack(blob: bytes) -> array.array:
    a = array.array("f")
    a.frombytes(blob)
    return a


class Index:
    def __init__(self, path: str | Path, client: LMStudio, embedding_model: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        self.client = client
        self.model = embedding_model
        stored = self.db.execute("SELECT value FROM meta WHERE key='embedding_model'").fetchone()
        if stored and stored[0] != embedding_model:
            raise ValueError(f"index was built with {stored[0]}; rebuild it to switch to {embedding_model}")
        self.db.execute("INSERT OR REPLACE INTO meta VALUES ('embedding_model', ?)", (embedding_model,))
        self.db.commit()

    def close(self):
        self.db.close()

    def add_paths(self, paths: list[str | Path], batch: int = 32, progress=None) -> dict:
        files = []
        for p in map(Path, paths):
            if p.is_dir():
                files += [f for f in sorted(p.rglob("*")) if f.is_file() and f.suffix.lower() in TEXT_EXT | {".pdf"}]
            elif p.is_file():
                files.append(p)
        added = skipped = removed_chunks = 0
        for f in files:
            key, h = str(f.resolve()), sha256_file(f)
            row = self.db.execute("SELECT id, sha256 FROM docs WHERE path=?", (key,)).fetchone()
            if row and row[1] == h:
                skipped += 1
                continue
            if row:
                removed_chunks += self.db.execute("DELETE FROM chunks WHERE doc_id=?", (row[0],)).rowcount
                self.db.execute("DELETE FROM docs WHERE id=?", (row[0],))
            chunks = chunk_text(read_text(f))
            if not chunks:
                continue
            doc_id = self.db.execute("INSERT INTO docs(path, sha256) VALUES (?,?)", (key, h)).lastrowid
            for i in range(0, len(chunks), batch):
                part = chunks[i : i + batch]
                vecs = self.client.embed(self.model, [_embed_text(c) for c in part])
                self.db.executemany(
                    "INSERT INTO chunks(doc_id, ord, heading, text, vec) VALUES (?,?,?,?,?)",
                    [(doc_id, i + j, c.heading, c.text, _pack(v)) for j, (c, v) in enumerate(zip(part, vecs, strict=True))],
                )
            self.db.commit()
            added += 1
            if progress:
                progress(f, len(chunks))
        return {"files": len(files), "indexed": added, "unchanged": skipped, "replaced_chunks": removed_chunks}

    def stats(self) -> dict:
        docs = self.db.execute("SELECT count(*) FROM docs").fetchone()[0]
        chunks = self.db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        return {"docs": docs, "chunks": chunks, "embedding_model": self.model, "path": str(self.path)}

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
        dense = self._dense(query, 50) if mode in ("hybrid", "dense") else []
        sparse = self._sparse(query, 50) if mode in ("hybrid", "sparse") else []
        fused: dict[int, float] = {}
        for ranked in (dense, sparse):
            for rank, cid in enumerate(ranked):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + rank)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        out = []
        for cid in top:
            path, heading, text = self.db.execute(
                "SELECT d.path, c.heading, c.text FROM chunks c JOIN docs d ON d.id=c.doc_id WHERE c.id=?", (cid,)
            ).fetchone()
            out.append({"chunk_id": cid, "path": path, "heading": heading, "text": text, "score": round(fused[cid], 5)})
        return out

    def _dense(self, query: str, n: int) -> list[int]:
        q = _unpack(_pack(self.client.embed(self.model, [query])[0]))
        rows = self.db.execute("SELECT id, vec FROM chunks").fetchall()
        try:
            import numpy as np

            if not rows:
                return []
            mat = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), -1)
            sims = mat @ np.frombuffer(q.tobytes(), dtype=np.float32)
            order = np.argsort(-sims)[:n]
            return [rows[i][0] for i in order]
        except ImportError:
            scored = [(sum(a * b for a, b in zip(q, _unpack(v), strict=True)), cid) for cid, v in rows]
            return [cid for _, cid in sorted(scored, reverse=True)[:n]]

    def _sparse(self, query: str, n: int) -> list[int]:
        terms = _fts_terms(query)
        if not terms:
            return []
        expr = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)
        try:
            return [r[0] for r in self.db.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?", (expr, n)
            )]
        except sqlite3.OperationalError:
            return []


def _embed_text(c: Chunk) -> str:
    return f"{c.heading}\n{c.text}" if c.heading else c.text


def _fts_terms(query: str) -> list[str]:
    """Trigram FTS matches substrings of length >= 3: keep Latin words of 3+ chars, split CJK runs into trigrams."""
    terms: list[str] = []
    for tok in re.findall(r"[\u3040-\u30ff\u3400-\u9fff]+|[^\W_]{3,}", query.lower()):
        if re.match(r"[\u3040-\u30ff\u3400-\u9fff]", tok):
            terms += [tok[i : i + 3] for i in range(max(1, len(tok) - 2))] if len(tok) >= 3 else []
        else:
            terms.append(tok)
    return list(dict.fromkeys(terms))


ANSWER_SYSTEM = (
    "Answer only from the numbered sources. Cite every claim with its source number in square brackets, like [2]. "
    "If the sources do not contain the answer, say so plainly. Answer in the language of the question."
)


def answer(index: Index, client: LMStudio, model: str, question: str, k: int = 5, max_tokens: int = 700) -> dict:
    hits = index.search(question, k=k)
    if not hits:
        return {"answer": "", "sources": [], "citations_valid": False, "note": "index is empty"}
    context = "\n\n".join(
        f"[{i}] {Path(h['path']).name}{' — ' + h['heading'] if h['heading'] else ''}\n{h['text']}" for i, h in enumerate(hits, 1)
    )
    c = client.chat(
        model,
        [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {question}"}],
        max_tokens=max_tokens,
    )
    cited = sorted({int(n) for group in re.findall(r"\[(\d+(?:\s*[,，]\s*\d+)*)\]", c.content) for n in re.findall(r"\d+", group)})
    return {
        "answer": c.content,
        "sources": [{"n": i, "path": h["path"], "heading": h["heading"]} for i, h in enumerate(hits, 1)],
        "cited": cited,
        "citations_valid": bool(cited) and all(1 <= n <= len(hits) for n in cited),
        "stats": c.stats,
    }


def eval_retrieval(index: Index, items: list[dict], k: int = 5, mode: str = "hybrid") -> dict:
    """items: {"q": question, "source": substring expected in the path of a relevant hit}. Reports recall@k and MRR."""
    hits_at_k = 0
    rr = 0.0
    rows = []
    for it in items:
        res = index.search(it["q"], k=k, mode=mode)
        rank = next((i for i, h in enumerate(res, 1) if it["source"].lower() in h["path"].lower()), None)
        hits_at_k += rank is not None
        rr += 1 / rank if rank else 0
        rows.append({"q": it["q"], "rank": rank})
    n = len(items) or 1
    return {"mode": mode, "k": k, "n": len(items), "recall_at_k": hits_at_k / n, "mrr": rr / n, "rows": rows}
