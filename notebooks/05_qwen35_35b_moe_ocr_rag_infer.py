# ==============================================================================
# NOTEBOOK 5: Phase 3C — High-Capacity MoE (Qwen3.5-35B-A3B) + Dual-View OCR + Option-RAG
# Purpose:
#   1. Leverages 35B-parameter cultural/world knowledge with only 3B active params (fast MoE!)
#      sharded in 4-bit NF4 across Kaggle's 2 x T4 (32 GB total VRAM).
#   2. Native Multi-Image Dual-View Zoom for OCR questions (full image + overlapping high-res
#      halves so tiny wall/banner Bangla text stays at 100% native pixel sharpness!).
#   3. Injects Offline Bangla Wikipedia Option-RAG (`bnwiki_rag.sqlite` from Notebook 3).
#   4. Evaluates Fold 0 (or ALL 5 folds for complete OOF stacking!) + Test with Cyclic TTA.
#
# Kaggle Settings:
#   - Accelerator: GPU T4 x2 (REQUIRED for 35B-A3B / 27B in 4-bit across 32 GB VRAM)
#   - Internet: ON
#   - Input: Attach (1) Bangla VQA competition dataset, (2) `bnwiki_rag.sqlite` dataset
# ==============================================================================


# %% === CELL 1: Install Required Packages ===
import os
import subprocess
import sys

os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "transformers==5.13.0",
        "bitsandbytes>=0.45.0",
        "accelerate>=1.0.0",
    ],
    check=True,
)
print("Dependencies ready.")


# %% === CELL 2: Configuration, Data Loading & Deterministic 5-Fold Split ===
import csv
import gc
import json
import random
import re
import sqlite3
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

# High-capacity open-weight choices (all ungated, all fit in 4-bit across 2 x T4 32GB):
#   - "Qwen/Qwen3.5-35B-A3B"  (35B MoE, 3B active -> fast + massive Bangla cultural knowledge!)
#   - "Qwen/Qwen3.5-27B"      (27B dense -> slightly slower, super strong reasoning)
MODEL_ID = "Qwen/Qwen3.5-35B-A3B"
EXP_NAME = "qwen35_35b_a3b_ocrzoom_rag_tta2"

USE_OPTION_RAG = True
USE_DUAL_VIEW_OCR = True       # Sends [full_img, crop_1, crop_2] on OCR questions for tiny Bangla text
MAX_IMAGE_SIDE_DEFAULT = 896
MAX_IMAGE_SIDE_OCR_FULL = 896
MAX_IMAGE_SIDE_OCR_CROP = 896
TTA_SHIFTS = [0, 2]

# Set VAL_FOLDS = [0] for fast 596-sample benchmark, or [0,1,2,3,4] for full OOF stacking!
VAL_FOLDS = [0]
RUN_TEST = True

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
LETTERS = "ABCDE"

roots = [
    p.parent
    for p in INPUT.rglob("sample_submission.csv")
    if (p.parent / "train.jsonl").is_file() and (p.parent / "test.jsonl").is_file()
]
if len(roots) != 1:
    raise RuntimeError(f"Expected 1 competition dataset root, found {len(roots)}")
DATA_DIR = roots[0]

rag_candidates = list(INPUT.rglob("bnwiki_rag.sqlite")) + list(OUTPUT.rglob("bnwiki_rag.sqlite"))
RAG_DB_PATH = rag_candidates[0] if (USE_OPTION_RAG and rag_candidates) else None
print(f"Option-RAG DB: {RAG_DB_PATH if RAG_DB_PATH else 'NOT ATTACHED'}")

def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

all_train_rows = load_jsonl(DATA_DIR / "train.jsonl")
test_rows = load_jsonl(DATA_DIR / "test.jsonl")
with (DATA_DIR / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as f:
    submission_ids = [r["id"] for r in csv.DictReader(f)]

TAXONOMY_RULES = [
    ("ocr", r"লেখা|অক্ষরে|শব্দ|ব্যানার|সাইনবোর্ড|ফলক|বইয়ের নাম|শিরোনাম|নাম্বার|নম্বর|কোড|বোর্ডে|দোকানের নাম|অফিসের নাম|পোস্টারে|জার্সি|লোগো|ব্র্যান্ড"),
    ("person", r"ব্যক্তিটি কে|অভিনেতা|অভিনেত্রী|শিল্পী|গায়ক|গায়িকা|নেতা|লেখক|কবি|খেলোয়াড়|ভাস্কর|স্থপতি|পরিচালক|রাজনীতিবিদ|বিজ্ঞানী|মুক্তিযোদ্ধা|কে\?$"),
    ("location", r"স্থাপনা|মসজিদ|মন্দির|ভবন|সেতু|ভাস্কর্য|স্মৃতিসৌধ|জাদুঘর|বিশ্ববিদ্যালয়|জেলা|শহর|দেশ|এলাকা|রাস্তা|নদী|পাহাড়|কোথায় অবস্থিত|কোন দেশে|কোন জেলায়|কোন শহরে"),
    ("flora_fauna", r"ফুল|ফল|পাখি|মাছ|প্রাণী|উদ্ভিদ|গাছ|পাতা|ফসল|জাল|প্রজাতি|কৃষক|খেত|সবজি|পোকা|সাপ"),
    ("culture_history", r"উৎসব|সম্প্রদায়|উপজাতি|ঐতিহ্য|ইতিহাস|সাল|কত সালে|কবে|ইউনেস্কো|ধর্ম|নামাজ|পূজা|খেলা|বাদ্যযন্ত্র|পোশাক|খাবার|পিঠা|মিষ্টি|নৌকা|বাহন|পাত্র|তাৎপর্য|প্রতীক|মুদ্রা|টাকা"),
    ("action_spatial", r"কী করছেন|কী করছে|কোন রঙ|রং|বাম দিকে|ডান দিকে|পেছনে|সামনে|উপরে|নিচে|পাশে|হাতে|মাথায়|ভঙ্গি|কোথায় ঢালা"),
]
OCR_REGEX = re.compile(TAXONOMY_RULES[0][1])

def classify_question(q: str) -> str:
    for cat, pat in TAXONOMY_RULES:
        if re.search(pat, q):
            return cat
    return "other"

def assign_stratified_folds(rows, n_splits: int = 5, seed: int = 42):
    buckets = defaultdict(list)
    for row in rows:
        buckets[(classify_question(row["question_bn"]), row["answer"])].append(row["id"])
    rng = random.Random(seed)
    fold_by_id, cat_by_id = {}, {}
    idx = 0
    for key in sorted(buckets.keys()):
        ids = sorted(buckets[key])
        rng.shuffle(ids)
        for item_id in ids:
            fold_by_id[item_id] = idx % n_splits
            cat_by_id[item_id] = key[0]
            idx += 1
    return fold_by_id, cat_by_id

fold_by_id, cat_by_id = assign_stratified_folds(all_train_rows, n_splits=5, seed=42)
val_rows = [r for r in all_train_rows if fold_by_id[r["id"]] in VAL_FOLDS]
print(f"GPUs: {torch.cuda.device_count()} | Val rows ({VAL_FOLDS}): {len(val_rows):,} | Test rows: {len(test_rows):,}")
if torch.cuda.device_count() < 2 and "35B" in MODEL_ID:
    print("WARNING: 35B-A3B requires 2 x T4 (32GB VRAM). Enable GPU T4 x2 in Kaggle Accelerator!")


# %% === CELL 3: Offline Option-RAG + Native Multi-Image Dual-View OCR Loader ===
TRIVIAL_OPTIONS = {
    "লাল", "নীল", "সবুজ", "হলুদ", "কালো", "সাদা", "কমলা", "বেগুনি", "গোলাপি", "ধূসর", "বাদামি", "সোনালি", "রুপালি",
    "হ্যাঁ", "না", "উপরে", "নিচে", "বামে", "ডানে", "সামনে", "পেছনে", "মাঝখানে",
    "উপরের সবগুলো", "কোনটিই নয়", "কোনোটিই নয়", "একটি", "দুইটি", "তিনটি", "চারটি", "পাঁচটি",
}
BN_STOPWORDS = {"এই", "এটি", "কোন", "কী", "কি", "কে", "ছবিতে", "ছবির", "সাথে", "হয়", "আছে", "করা", "থেকে", "জন্য", "এবং"}

def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[^\w\s\u0980-\u09FF-]", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()

def _is_entity_like(opt: str) -> bool:
    s = _norm(opt)
    return bool(s) and s not in TRIVIAL_OPTIONS and not re.fullmatch(r"[\d\u09E6-\u09EF\s.-]+", s) and 1 <= len(s.split()) <= 5 and len(s) <= 45

class OfflineBnWikiRAG:
    def __init__(self, db_path):
        self.conn = sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True, check_same_thread=False)
        self.cur = self.conn.cursor()

    def lookup(self, opt: str, max_chars: int = 155):
        if not _is_entity_like(opt):
            return None
        norm_opt = _norm(opt)
        row = self.cur.execute("SELECT title, lead FROM articles WHERE norm_title = ? LIMIT 1;", (norm_opt,)).fetchone()
        if row:
            return row[0], (row[1][:max_chars].rsplit(" ", 1)[0] if len(row[1]) > max_chars else row[1])
        tokens = [t for t in norm_opt.split() if len(t) >= 2 and t not in BN_STOPWORDS][:4]
        if not tokens:
            return None
        q = " AND ".join(f'"{t}"' for t in tokens)
        try:
            row = self.cur.execute(
                "SELECT a.title, a.lead FROM articles_fts f JOIN articles a ON a.id = f.rowid WHERE articles_fts MATCH ? ORDER BY bm25(articles_fts, 10.0, 1.0) LIMIT 1;",
                (f"title:({q})",),
            ).fetchone()
        except sqlite3.OperationalError:
            row = None
        if row:
            ot, tt = set(norm_opt.split()), set(_norm(row[0]).split())
            if ot and len(ot & tt) / len(ot) >= 0.65:
                return row[0], (row[1][:max_chars].rsplit(" ", 1)[0] if len(row[1]) > max_chars else row[1])
        return None

    def retrieve(self, question_bn: str, options_5: list[str], max_total_chars: int = 720) -> str:
        if sum(_is_entity_like(o) for o in options_5) < 2:
            return ""
        snippets, used, total = [], set(), 0
        for opt in options_5:
            hit = self.lookup(opt)
            if not hit or hit[0] in used:
                continue
            used.add(hit[0])
            line = f"- {opt}: {hit[1]}"
            if total + len(line) > max_total_chars:
                break
            snippets.append(line)
            total += len(line)
        return ("সহায়ক তথ্য (বাংলা উইকিপিডিয়া):\n" + "\n".join(snippets) + "\n") if snippets else ""

RAG = OfflineBnWikiRAG(RAG_DB_PATH) if RAG_DB_PATH else None


def load_views(row: dict, use_dual_ocr: bool = USE_DUAL_VIEW_OCR) -> list[Image.Image]:
    """Returns 1 image for general scenes, or [full, crop_1, crop_2] for OCR questions on large images."""
    is_ocr = bool(OCR_REGEX.search(row["question_bn"]))
    with Image.open(DATA_DIR / row["image"]) as f:
        orig = ImageOps.exif_transpose(f).convert("RGB")
        w, h = orig.size

        if use_dual_ocr and is_ocr and max(w, h) >= 900:
            full = orig.copy()
            full.thumbnail((MAX_IMAGE_SIDE_OCR_FULL, MAX_IMAGE_SIDE_OCR_FULL), Image.Resampling.LANCZOS)
            # Split along the longer axis with 15% overlap so no banner text gets cut in half!
            if w >= h:
                c1 = orig.crop((0, 0, int(w * 0.58), h))
                c2 = orig.crop((int(w * 0.42), 0, w, h))
            else:
                c1 = orig.crop((0, 0, w, int(h * 0.58)))
                c2 = orig.crop((0, int(h * 0.42), w, h))
            c1.thumbnail((MAX_IMAGE_SIDE_OCR_CROP, MAX_IMAGE_SIDE_OCR_CROP), Image.Resampling.LANCZOS)
            c2.thumbnail((MAX_IMAGE_SIDE_OCR_CROP, MAX_IMAGE_SIDE_OCR_CROP), Image.Resampling.LANCZOS)
            return [full, c1, c2]

        img = orig.copy()
        img.thumbnail((MAX_IMAGE_SIDE_DEFAULT, MAX_IMAGE_SIDE_DEFAULT), Image.Resampling.LANCZOS)
        return [img]


# %% === CELL 4: Load Qwen3.5-35B-A3B Sharded Across 2 x T4 in 4-bit NF4 ===
import os
import huggingface_hub.constants as _hf_const
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"
_hf_const.HF_HUB_OFFLINE = False

dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
processor = AutoProcessor.from_pretrained(MODEL_ID)
processor.tokenizer.padding_side = "left"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=dtype,
    llm_int8_skip_modules=["visual", "lm_head"],
)

max_memory = {i: "14.2GiB" for i in range(torch.cuda.device_count())}
max_memory["cpu"] = "20GiB"

t_load = time.monotonic()
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    dtype=dtype,
    device_map="auto",
    max_memory=max_memory,
    attn_implementation="sdpa",
).eval()
print(f"Loaded {MODEL_ID} across {torch.cuda.device_count()} GPUs in {time.monotonic()-t_load:.1f}s")
for i in range(torch.cuda.device_count()):
    print(f"  GPU {i} allocated: {torch.cuda.memory_allocated(i)/1024**3:.2f} GB")

option_tokens = [processor.tokenizer.encode(l, add_special_tokens=False) for l in LETTERS]
if any(len(t) != 1 for t in option_tokens):
    raise ValueError(f"Unexpected option tokens: {option_tokens}")
FIRST_DEVICE = next(model.parameters()).device
OPTION_TOKEN_IDS = torch.tensor([t[0] for t in option_tokens], device=FIRST_DEVICE)


# %% === CELL 5: Multi-View + Option-RAG + Cyclic TTA Inference Runner ===
def build_prompt(row: dict, num_views: int, shift: int) -> str:
    opts = row["options_bn"]
    shifted_opts = [opts[(j + shift) % 5] for j in range(5)]
    rag_ctx = RAG.retrieve(row["question_bn"], shifted_opts) if RAG is not None else ""
    options_str = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, shifted_opts))
    zoom_note = " (প্রথমটি মূল ছবি, পরের দুটি জুম করা অংশ)" if num_views > 1 else ""
    text = (
        f"ছবিটি মনোযোগ দিয়ে দেখে প্রশ্নটির সঠিক উত্তর বেছে নিন{zoom_note}। "
        "ছবির সূক্ষ্ম বাংলা/ইংরেজি লেখা, ব্যক্তি, বস্তু ও বাংলাদেশের সাংস্কৃতিক প্রেক্ষাপট ভালোভাবে লক্ষ্য করুন। "
        "শুধু সঠিক উত্তরটির ইংরেজি অক্ষর (A, B, C, D বা E) লিখুন।\n"
        f"{rag_ctx}"
        f"প্রশ্ন: {row['question_bn']}\n"
        f"{options_str}\n"
        "উত্তর:"
    )
    content = [{"type": "image"} for _ in range(num_views)] + [{"type": "text", "text": text}]
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


@torch.inference_mode()
def score_single_row(row: dict) -> tuple[list[float], list[float]]:
    views = load_views(row, use_dual_ocr=USE_DUAL_VIEW_OCR)
    agg_lp = torch.zeros(5, dtype=torch.float32)

    for shift in TTA_SHIFTS:
        prompt = build_prompt(row, len(views), shift)
        try:
            inputs = processor(text=[prompt], images=views, return_tensors="pt").to(device=FIRST_DEVICE, dtype=dtype)
            with torch.amp.autocast("cuda", dtype=dtype):
                out = model(**inputs, logits_to_keep=1, use_cache=False)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); gc.collect()
            views_small = load_views(row, use_dual_ocr=False)
            prompt = build_prompt(row, 1, shift)
            inputs = processor(text=[prompt], images=views_small, return_tensors="pt").to(device=FIRST_DEVICE, dtype=dtype)
            with torch.amp.autocast("cuda", dtype=dtype):
                out = model(**inputs, logits_to_keep=1, use_cache=False)

        last_logits = out.logits[0, -1, :].to(OPTION_TOKEN_IDS.device).index_select(0, OPTION_TOKEN_IDS).float()
        lp = F.log_softmax(last_logits, dim=-1).cpu()
        orig_lp = torch.empty_like(lp)
        for j in range(5):
            orig_lp[(j + shift) % 5] = lp[j]
        agg_lp += orig_lp

    agg_lp /= len(TTA_SHIFTS)
    probs = F.softmax(agg_lp, dim=-1).tolist()
    return probs, agg_lp.tolist()


def run_split(rows: list[dict], tag: str):
    t0 = time.monotonic()
    out_rows = []
    for idx, r in enumerate(rows, start=1):
        probs, lps = score_single_row(r)
        pred = LETTERS[max(range(5), key=lambda k: probs[k])]
        out_rows.append([r["id"], pred, *probs, *lps])
        if idx == 1 or idx % 100 == 0 or idx == len(rows):
            elapsed = time.monotonic() - t0
            print(f"[{tag}] {idx:,}/{len(rows):,} ({elapsed:.0f}s | {elapsed/idx:.2f}s/sample)", flush=True)

    out_csv = OUTPUT / f"{EXP_NAME}_{tag}_probs.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "pred", "p_A", "p_B", "p_C", "p_D", "p_E", "lp_A", "lp_B", "lp_C", "lp_D", "lp_E"])
        w.writerows(out_rows)
    elapsed = time.monotonic() - t0
    print(f"[{tag}] Saved {out_csv} ({elapsed/len(rows):.2f}s/sample; 10k projected: {elapsed/len(rows)*10000/3600:.2f}h)")
    return {row[0]: row for row in out_rows}, out_csv


# %% === CELL 6: Run Validation & Test Inference ===
val_preds, val_csv = run_split(val_rows, f"val_f{'_'.join(map(str, VAL_FOLDS))}")
correct = sum(val_preds[r["id"]][1] == r["answer"] for r in val_rows)
print(f"\n================ {EXP_NAME} CV RESULTS ================")
print(f"Overall Accuracy: {100*correct/len(val_rows):.2f}% ({correct}/{len(val_rows)})")
cat_tot, cat_cor = Counter(), Counter()
for r in val_rows:
    c = cat_by_id[r["id"]]
    cat_tot[c] += 1
    cat_cor[c] += int(val_preds[r["id"]][1] == r["answer"])
for c in sorted(cat_tot):
    print(f"  {c:18s}: {100*cat_cor[c]/cat_tot[c]:6.2f}% ({cat_cor[c]:3d}/{cat_tot[c]:3d})")

if RUN_TEST:
    test_by_id = {r["id"]: r for r in test_rows}
    ordered_test = [test_by_id[i] for i in submission_ids]
    test_preds, test_csv = run_split(ordered_test, "test")
    with (OUTPUT / "submission.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "answer"])
        for item_id in submission_ids:
            w.writerow([item_id, test_preds[item_id][1]])
    print(f"Saved submission.csv + {val_csv.name} + {test_csv.name}")
