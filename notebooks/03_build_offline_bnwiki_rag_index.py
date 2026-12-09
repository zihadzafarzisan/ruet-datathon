# ==============================================================================
# NOTEBOOK 3: Phase 3A — Build 100% Offline Bangla Wikipedia Option-RAG Index
# Purpose:
#   1. Programmatically downloads public CC-BY-SA Bangla Wikipedia (`wikimedia/wikipedia`,
#      `20231101.bn`) — zero hand-curation, fully cited, Section 4 compliant.
#   2. Builds a compact, dependency-free SQLite FTS5 (BM25 + exact title) database
#      `bnwiki_rag.sqlite` (~200-350 MB) usable with Python's built-in `sqlite3`.
#   3. Benchmarks Option-Grounded Retrieval coverage & latency on `train.jsonl`.
#
# Kaggle Settings:
#   - Accelerator: None (CPU is plenty; finishes in ~2-4 minutes!)
#   - Internet: ON (to download wikimedia/wikipedia once)
#   - Input: Attach the Bangla VQA competition dataset (optional, for retrieval audit)
#   - After running: Click "Save Version" -> "New Dataset" on Output `bnwiki_rag.sqlite`
#     (e.g., name it `bangla-vqa-bnwiki-rag`) and attach it to Notebooks 4, 5, and 7!
# ==============================================================================


# %% === CELL 1: Install Datasets Library ===
import os
import subprocess
import sys

os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets>=2.20.0"], check=True)
print("Ready.")


# %% === CELL 2: Download Official Bangla Wikipedia & Build SQLite FTS5 Index ===
import json
import re
import sqlite3
import time
import unicodedata
from pathlib import Path
from datasets import load_dataset

OUTPUT = Path("/kaggle/working")
DB_PATH = OUTPUT / "bnwiki_rag.sqlite"
if DB_PATH.exists():
    DB_PATH.unlink()

t0 = time.monotonic()
print("Downloading wikimedia/wikipedia (20231101.bn)...", flush=True)
ds = load_dataset("wikimedia/wikipedia", "20231101.bn", split="train")
print(f"Loaded {len(ds):,} Bangla Wikipedia articles in {time.monotonic()-t0:.1f}s.", flush=True)


def normalize_bn(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"\([^)]*\)", " ", text)  # strip parenthetical disambiguators for matching
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def extract_lead(text: str, max_chars: int = 420) -> str:
    # Keep first informative paragraphs, collapse whitespace
    paras = [p.strip() for p in (text or "").split("\n") if len(p.strip()) > 25]
    lead = " ".join(paras[:2]) if paras else (text or "").strip()
    lead = re.sub(r"\s+", " ", lead).strip()
    if len(lead) > max_chars:
        cut = lead[:max_chars].rsplit(" ", 1)[0]
        lead = cut + "..."
    return lead


conn = sqlite3.connect(str(DB_PATH))
cur = conn.cursor()
cur.execute("PRAGMA journal_mode=OFF;")
cur.execute("PRAGMA synchronous=OFF;")
cur.execute("PRAGMA temp_store=MEMORY;")

cur.execute("""
CREATE TABLE articles (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    norm_title TEXT NOT NULL,
    lead TEXT NOT NULL,
    body_prefix TEXT NOT NULL
);
""")
cur.execute("CREATE INDEX idx_norm_title ON articles(norm_title);")
cur.execute("""
CREATE VIRTUAL TABLE articles_fts USING fts5(
    title,
    lead,
    content='articles',
    content_rowid='id',
    tokenize='unicode61'
);
""")

batch = []
inserted = 0
for row in ds:
    title = (row.get("title") or "").strip()
    text = (row.get("text") or "").strip()
    if not title or len(text) < 40:
        continue
    # Skip list/disambiguation boilerplate where possible
    if title.startswith(("তালিকা:", "বিষয়শ্রেণী:", "উইকিপিডিয়া:")):
        continue
    norm_title = normalize_bn(title)
    lead = extract_lead(text, max_chars=420)
    body_prefix = re.sub(r"\s+", " ", text[:1200]).strip()
    batch.append((title, norm_title, lead, body_prefix))
    if len(batch) >= 5000:
        cur.executemany(
            "INSERT INTO articles(title, norm_title, lead, body_prefix) VALUES (?, ?, ?, ?);",
            batch,
        )
        inserted += len(batch)
        batch.clear()
        if inserted % 30000 == 0:
            print(f"  Indexed {inserted:,} articles ({time.monotonic()-t0:.1f}s)", flush=True)

if batch:
    cur.executemany(
        "INSERT INTO articles(title, norm_title, lead, body_prefix) VALUES (?, ?, ?, ?);",
        batch,
    )
    inserted += len(batch)

print("Building FTS5 BM25 inverted index...", flush=True)
cur.execute("INSERT INTO articles_fts(articles_fts) VALUES('rebuild');")
cur.execute("ANALYZE;")
conn.commit()
conn.close()

size_mb = DB_PATH.stat().st_size / (1024 ** 2)
print(f"DONE! Indexed {inserted:,} Bangla Wikipedia articles into {DB_PATH} ({size_mb:.1f} MB) in {time.monotonic()-t0:.1f}s.")


# %% === CELL 3: Option-Grounded Offline Retriever Module + Benchmark on train.jsonl ===
# Save reusable retriever module alongside the DB so other notebooks can import or inline it cleanly.
retriever_code = r'''
import re
import sqlite3
import unicodedata
from pathlib import Path

# Skip trivial colors, yes/no, pure short numbers, or long full-sentence action descriptions
TRIVIAL_OPTIONS = {
    "লাল", "নীল", "সবুজ", "হলুদ", "কালো", "সাদা", "কমলা", "বেগুনি", "গোলাপি", "ধূসর", "বাদামি", "সোনালি", "রুপালি",
    "হ্যাঁ", "না", "উপরে", "নিচে", "বামে", "ডানে", "সামনে", "পেছনে", "মাঝখানে",
    "উপরের সবগুলো", "কোনটিই নয়", "কোনোটিই নয়", "একটি", "দুইটি", "তিনটি", "চারটি", "পাঁচটি",
}
BN_STOPWORDS = {
    "এই", "এটি", "এগুলো", "কোন", "কী", "কি", "কে", "কোথায়", "কোথায়", "কত", "কবে", "কোনটি",
    "ছবিতে", "ছবির", "দৃশ্যটি", "ব্যক্তিটি", "লোকটি", "নারীটি", "সাথে", "হয়", "হয়", "আছে", "করা",
    "করে", "থেকে", "জন্য", "এবং", "বা", "ও", "এর", "একটি", "দেখা", "যাচ্ছে", "নামে", "পরিচিত",
    "সাল", "সালে", "হয়েছিল", "হয়েছিল", "রয়েছে", "রয়েছে", "মধ্যে", "উপর", "নিচে",
}


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[^\w\s\u0980-\u09FF-]", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def _is_entity_like_option(opt: str) -> bool:
    s = _norm(opt)
    if not s or s in TRIVIAL_OPTIONS:
        return False
    # Pure digits (Bangla or ASCII) like "২০১৬" are not entity titles themselves
    if re.fullmatch(r"[\d\u09E6-\u09EF\s.-]+", s):
        return False
    words = s.split()
    # Entity names / cultural terms / places / flora / people are typically 1-5 words
    return 1 <= len(words) <= 5 and len(s) <= 45


def _fts_query_terms(text: str, max_terms: int = 5) -> str:
    tokens = [t for t in _norm(text).split() if len(t) >= 2 and t not in BN_STOPWORDS]
    if not tokens:
        return ""
    tokens = tokens[:max_terms]
    return " AND ".join(f'"{t}"' for t in tokens)


class OfflineBnWikiRAG:
    def __init__(self, db_path: str | Path):
        self.conn = sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True, check_same_thread=False)
        self.cur = self.conn.cursor()

    def close(self):
        self.conn.close()

    def lookup_option(self, option_bn: str, max_chars: int = 165):
        if not _is_entity_like_option(option_bn):
            return None
        norm_opt = _norm(option_bn)

        # 1. Exact normalized title match (O(1) via B-tree index, highest precision!)
        row = self.cur.execute(
            "SELECT title, lead FROM articles WHERE norm_title = ? LIMIT 1;",
            (norm_opt,),
        ).fetchone()
        if row:
            title, lead = row
            return title, lead[:max_chars].rsplit(" ", 1)[0] if len(lead) > max_chars else lead

        # 2. High-precision FTS5 title match for multi-word entities (e.g., "আসাদুজ্জামান নূর", "মঙ্গল শোভাযাত্রা")
        q = _fts_query_terms(option_bn, max_terms=4)
        if not q:
            return None
        try:
            row = self.cur.execute(
                """
                SELECT a.title, a.lead
                FROM articles_fts f
                JOIN articles a ON a.id = f.rowid
                WHERE articles_fts MATCH ?
                ORDER BY bm25(articles_fts, 10.0, 1.0)
                LIMIT 1;
                """,
                (f"title:({q})",),
            ).fetchone()
        except sqlite3.OperationalError:
            row = None
        if row:
            title, lead = row
            # Require strong token overlap so we never inject irrelevant matches
            opt_tokens = set(norm_opt.split())
            title_tokens = set(_norm(title).split())
            if opt_tokens and len(opt_tokens & title_tokens) / len(opt_tokens) >= 0.65:
                return title, lead[:max_chars].rsplit(" ", 1)[0] if len(lead) > max_chars else lead
        return None

    def retrieve_context(self, question_bn: str, options_bn: list[str], max_total_chars: int = 750) -> str:
        """Option-Grounded Offline Knowledge Retrieval.
        Returns compact Bangla Wikipedia definitions for entity-like options (preserving original order).
        Skips pure action/color/OCR questions where options are not Wikipedia entities.
        """
        # Skip if >= 3 options are long sentences (pure visual action/description questions)
        entity_flags = [_is_entity_like_option(o) for o in options_bn]
        if sum(entity_flags) < 2:
            return ""

        snippets = []
        used_titles = set()
        total_len = 0
        for opt in options_bn:
            hit = self.lookup_option(opt, max_chars=155)
            if not hit:
                continue
            title, lead = hit
            if title in used_titles:
                continue
            used_titles.add(title)
            line = f"- {opt}: {lead}"
            if total_len + len(line) > max_total_chars:
                break
            snippets.append(line)
            total_len += len(line)

        if not snippets:
            return ""
        return "সহায়ক তথ্য (বাংলা উইকিপিডিয়া):\n" + "\n".join(snippets)
'''

Path("/kaggle/working/bnwiki_retriever.py").write_text(retriever_code.strip() + "\n", encoding="utf-8")
print("Saved /kaggle/working/bnwiki_retriever.py")

# Quick benchmark on train.jsonl if attached
from collections import Counter
import importlib.util

spec = importlib.util.spec_from_file_location("bnwiki_retriever", "/kaggle/working/bnwiki_retriever.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

INPUT = Path("/kaggle/input")
roots = [p.parent for p in INPUT.rglob("train.jsonl")]
if roots:
    train_rows = [json.loads(line) for line in (roots[0] / "train.jsonl").open(encoding="utf-8") if line.strip()]
    rag = mod.OfflineBnWikiRAG(DB_PATH)
    t1 = time.monotonic()
    hits = 0
    examples = []
    for r in train_rows:
        ctx = rag.retrieve_context(r["question_bn"], r["options_bn"])
        if ctx:
            hits += 1
            if len(examples) < 5:
                examples.append((r["id"], r["question_bn"], ctx))
    dt = time.monotonic() - t1
    rag.close()
    print(f"\nOption-RAG Coverage on train.jsonl: {hits:,}/{len(train_rows):,} ({100*hits/len(train_rows):.1f}%)")
    print(f"Retrieval speed: {1000*dt/len(train_rows):.2f} ms/question ({dt:.2f}s total for {len(train_rows):,} questions!)")
    for ex_id, q, ctx in examples:
        print(f"\n--- [{ex_id}] {q} ---\n{ctx}")
else:
    print("Competition dataset not attached; skipping coverage audit. DB is ready!")
