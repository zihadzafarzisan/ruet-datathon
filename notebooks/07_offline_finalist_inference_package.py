# ==============================================================================
# NOTEBOOK 7: Phase 5 — 100% Offline Finalist Frozen Inference Package (Section 6 & 7A)
# Purpose:
#   - Strictly complies with RUET Datathon Hidden-Test Rules:
#       * Internet: OFF (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`)
#       * Hardware: Kaggle 2 x NVIDIA Tesla T4 (16 GB VRAM each)
#       * Budget: <= 12 hours for <= 10,000 hidden test samples
#       * Zero external API calls, zero hardcoded rules, 100% dynamic offline RAG + Ensemble
#
# TWO-PART USAGE:
#   - PART A (Cell 1 ONLY — run ONCE in a separate Internet-ON helper notebook):
#       Downloads offline pip wheels (`transformers==5.13.0`, `bitsandbytes`, `peft`,
#       `accelerate`) so you can save `/kaggle/working/offline_wheels` as a Kaggle Dataset.
#   - PART B (Cells 2-6 — your FROZEN FINALIST INFERENCE NOTEBOOK with Internet OFF):
#       Attach: (1) Competition/Hidden-Test Data, (2) `offline_wheels` dataset,
#       (3) Frozen Base Model(s) + LoRA Adapter(s), (4) `bnwiki_rag.sqlite` dataset,
#       (5) `ensemble_weights.json` (or paste weights into ENSEMBLE_SPECS).
# ==============================================================================


# %% === CELL 1 (OPTIONAL UTILITY — RUN ONCE WITH INTERNET ON TO BUILD WHEELHOUSE) ===
BUILD_OFFLINE_WHEELHOUSE = False  # Set True ONLY in a one-time Internet-ON helper notebook!

if BUILD_OFFLINE_WHEELHOUSE:
    import subprocess, sys
    from pathlib import Path

    wheel_dir = Path("/kaggle/working/offline_wheels")
    wheel_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable, "-m", "pip", "download",
            "-d", str(wheel_dir),
            "transformers==5.13.0",
            "bitsandbytes>=0.45.0",
            "accelerate>=1.0.0",
            "peft>=0.14.0",
        ],
        check=True,
    )
    print(f"Downloaded {len(list(wheel_dir.glob('*')))} wheel files to {wheel_dir}. Save Output as a Kaggle Dataset!")


# %% === CELL 2: Enforce Strict Offline Mode & Install Packages from Local Wheelhouse ===
import os
import subprocess
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")

wheel_dirs = [p.parent for p in INPUT.rglob("transformers-5.13.0*.whl")]
if wheel_dirs:
    WHEEL_DIR = wheel_dirs[0]
    print(f"Installing packages strictly offline from: {WHEEL_DIR}")
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "--no-index",
            f"--find-links={WHEEL_DIR}",
            "transformers==5.13.0",
            "bitsandbytes",
            "accelerate",
            "peft",
        ],
        check=True,
    )
else:
    print("No local wheelhouse detected under /kaggle/input (assuming preinstalled environment).")


# %% === CELL 3: Configure Frozen Ensemble Specs & Validate Competition/Hidden Test Input ===
import csv
import json
import time
import numpy as np
import torch
from scipy.special import log_softmax, softmax

LETTERS = "ABCDE"
SESSION_START = time.monotonic()

# Auto-locate competition / hidden test root containing test.jsonl & sample_submission.csv
roots = [
    p.parent
    for p in INPUT.rglob("sample_submission.csv")
    if (p.parent / "test.jsonl").is_file()
]
if len(roots) != 1:
    raise RuntimeError(f"Expected 1 test dataset root with sample_submission.csv + test.jsonl, found {len(roots)}: {roots}")
DATA_DIR = roots[0]

test_rows = [json.loads(line) for line in (DATA_DIR / "test.jsonl").open(encoding="utf-8") if line.strip()]
with (DATA_DIR / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    if reader.fieldnames != ["id", "answer"]:
        raise ValueError(f"Unexpected sample_submission columns: {reader.fieldnames}")
    submission_ids = [r["id"] for r in reader]

test_by_id = {r["id"]: r for r in test_rows}
if set(submission_ids) != set(test_by_id.keys()) or len(submission_ids) != len(test_rows):
    raise ValueError("Test JSONL IDs and sample_submission.csv IDs do not match!")
ordered_test = [test_by_id[i] for i in submission_ids]

rag_candidates = list(INPUT.rglob("bnwiki_rag.sqlite"))
RAG_DB_PATH = str(rag_candidates[0]) if rag_candidates else ""

print(f"Offline Finalist Package Ready | Samples={len(ordered_test):,} | GPUs={torch.cuda.device_count()}")
print(f"Data dir: {DATA_DIR} | Offline RAG DB: {RAG_DB_PATH or 'NONE'}")

# ------------------------------------------------------------------------------
# EDIT THIS LIST BEFORE FREEZING YOUR FINAL SUBMISSION!
# Fill each entry with the exact local `/kaggle/input/...` paths to your cached
# base model, optional frozen LoRA adapter, and temperature/weight from Notebook 6.
#
# Supported modes:
#   - mode="parallel_1gpu": 4B-12B 4-bit models (runs 2 workers in parallel across 2xT4!)
#   - mode="sharded_2gpu" : 27B/35B-A3B 4-bit models (shards 1 model across both T4s!)
# ------------------------------------------------------------------------------
ENSEMBLE_STRATEGY = "calibrated_weighted_log_linear"  # or "calibrated_weighted_linear_prob"

ENSEMBLE_SPECS = [
    {
        "name": "qwen35_9b_qlora_f0",
        "mode": "parallel_1gpu",
        "base_model_dir": "/kaggle/input/qwen35-9b-weights",
        "adapter_dir": "/kaggle/input/bangla-vqa-adapters/qwen35_9b_qlora_f0_best_adapter",
        "use_rag": False,
        "use_dual_ocr": False,
        "tta_shifts": [0, 2],
        "batch_size": 2,
        "max_side_default": 896,
        "max_side_ocr": 1024,
        "temperature": 1.0,
        "weight": 0.35,
    },
    {
        "name": "gemma4_e4b_rag_qlora_f0",
        "mode": "parallel_1gpu",
        "base_model_dir": "/kaggle/input/gemma4-e4b-weights",
        "adapter_dir": "/kaggle/input/bangla-vqa-adapters/gemma4_e4b_rag_qlora_f0_best_adapter",
        "use_rag": True,
        "use_dual_ocr": False,
        "tta_shifts": [0, 2],
        "batch_size": 2,
        "max_side_default": 896,
        "max_side_ocr": 1024,
        "temperature": 1.0,
        "weight": 0.30,
    },
    {
        "name": "qwen35_35b_a3b_ocrzoom_rag",
        "mode": "sharded_2gpu",
        "base_model_dir": "/kaggle/input/qwen35-35b-a3b-weights",
        "adapter_dir": "",
        "use_rag": True,
        "use_dual_ocr": True,
        "tta_shifts": [0, 2],
        "batch_size": 1,
        "max_side_default": 896,
        "max_side_ocr": 896,
        "temperature": 1.0,
        "weight": 0.35,
    },
]

# Verify every configured path exists BEFORE starting multi-hour inference!
for spec in ENSEMBLE_SPECS:
    if not Path(spec["base_model_dir"]).exists():
        raise FileNotFoundError(f"Missing frozen base_model_dir for {spec['name']}: {spec['base_model_dir']}")
    if spec["adapter_dir"] and not Path(spec["adapter_dir"]).exists():
        raise FileNotFoundError(f"Missing frozen adapter_dir for {spec['name']}: {spec['adapter_dir']}")
print(f"Verified all {len(ENSEMBLE_SPECS)} frozen model asset paths locally!")


# %% === CELL 4: Write Unified 100% Offline Inference Worker ===
offline_worker_code = r'''
import argparse
import csv
import gc
import json
import os
import re
import sqlite3
import time
import unicodedata
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

LETTERS = "ABCDE"
OCR_REGEX = re.compile(
    r"লেখা|অক্ষরে|শব্দ|ব্যানার|সাইনবোর্ড|ফলক|বইয়ের নাম|শিরোনাম|নাম্বার|নম্বর|কোড|বোর্ডে|দোকানের নাম|অফিসের নাম|পোস্টারে|জার্সি|লোগো|ব্র্যান্ড"
)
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

def load_views(data_dir: Path, row: dict, d_side: int, o_side: int, dual_ocr: bool) -> list[Image.Image]:
    is_ocr = bool(OCR_REGEX.search(row["question_bn"]))
    with Image.open(data_dir / row["image"]) as f:
        orig = ImageOps.exif_transpose(f).convert("RGB")
        w, h = orig.size
        if dual_ocr and is_ocr and max(w, h) >= 900:
            full = orig.copy()
            full.thumbnail((o_side, o_side), Image.Resampling.LANCZOS)
            if w >= h:
                c1, c2 = orig.crop((0, 0, int(w * 0.58), h)), orig.crop((int(w * 0.42), 0, w, h))
            else:
                c1, c2 = orig.crop((0, 0, w, int(h * 0.58))), orig.crop((0, int(h * 0.42), w, h))
            c1.thumbnail((o_side, o_side), Image.Resampling.LANCZOS)
            c2.thumbnail((o_side, o_side), Image.Resampling.LANCZOS)
            return [full, c1, c2]
        ms = o_side if is_ocr else d_side
        img = orig.copy()
        img.thumbnail((ms, ms), Image.Resampling.LANCZOS)
        return [img]

def apply_template(proc, messages):
    try:
        return proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--mode", choices=["parallel_1gpu", "sharded_2gpu"], required=True)
    p.add_argument("--base-model-dir", required=True)
    p.add_argument("--adapter-dir", default="")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--rag-db", default="")
    p.add_argument("--rows-json", required=True)
    p.add_argument("--out-csv", required=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-side-default", type=int, default=896)
    p.add_argument("--max-side-ocr", type=int, default=1024)
    p.add_argument("--dual-ocr", type=int, default=0)
    p.add_argument("--tta-shifts", type=str, default="0,2")
    args = p.parse_args()

    rag = OfflineBnWikiRAG(args.rag_db) if args.rag_db else None
    all_rows = json.loads(Path(args.rows_json).read_text(encoding="utf-8"))
    rows = all_rows[args.shard_id :: args.num_shards]
    shifts = [int(x) for x in args.tta_shifts.split(",") if x.strip()]
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16

    proc_dir = args.adapter_dir if args.adapter_dir else args.base_model_dir
    processor = AutoProcessor.from_pretrained(proc_dir, local_files_only=True)
    processor.tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
        llm_int8_skip_modules=["vision_tower", "visual", "multi_modal_projector", "embed_vision", "lm_head"],
    )
    load_kwargs = dict(
        quantization_config=bnb_config, dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa", local_files_only=True,
    )
    if args.mode == "parallel_1gpu":
        load_kwargs["device_map"] = {"": 0}
    else:
        load_kwargs["device_map"] = "auto"
        load_kwargs["max_memory"] = {i: "14.2GiB" for i in range(torch.cuda.device_count())}

    model = AutoModelForImageTextToText.from_pretrained(args.base_model_dir, **load_kwargs)
    if args.adapter_dir:
        model = PeftModel.from_pretrained(model, args.adapter_dir, local_files_only=True)
    model.eval()

    first_dev = next(model.parameters()).device
    opt_ids = torch.tensor([processor.tokenizer.encode(l, add_special_tokens=False)[0] for l in LETTERS], device=first_dev)

    @torch.inference_mode()
    def score_one(row, views, shift):
        s_opts = [row["options_bn"][(j + shift) % 5] for j in range(5)]
        ctx = rag.retrieve(row["question_bn"], s_opts) if rag else ""
        opts_str = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, s_opts))
        zoom_note = " (প্রথমটি মূল ছবি, পরের দুটি জুম করা অংশ)" if len(views) > 1 else ""
        txt = (
            f"ছবিটি মনোযোগ দিয়ে দেখে প্রশ্নটির সঠিক উত্তর বেছে নিন{zoom_note}। "
            "ছবির লেখা, বস্তু ও প্রেক্ষাপট ভালোভাবে লক্ষ্য করুন। "
            "শুধু সঠিক উত্তরটির ইংরেজি অক্ষর (A, B, C, D বা E) লিখুন।\n"
            f"{ctx}প্রশ্ন: {row['question_bn']}\n{opts_str}\nউত্তর:"
        )
        content = [{"type": "image"} for _ in range(len(views))] + [{"type": "text", "text": txt}]
        prompt = apply_template(processor, [{"role": "user", "content": content}])
        inputs = processor(text=[prompt], images=views, return_tensors="pt").to(device=first_dev, dtype=dtype)
        with torch.amp.autocast("cuda", dtype=dtype):
            try:
                out = model(**inputs, logits_to_keep=1, use_cache=False)
            except TypeError:
                out = model(**inputs, use_cache=False)
        logits = out.logits[0, -1, :].to(opt_ids.device).index_select(0, opt_ids).float()
        lp = F.log_softmax(logits, dim=-1).cpu()
        orig_lp = torch.empty_like(lp)
        for j in range(5):
            orig_lp[(j + shift) % 5] = lp[j]
        return orig_lp

    @torch.inference_mode()
    def score_batch_singleview(b_rows, b_imgs, shift):
        prompts = []
        for row in b_rows:
            s_opts = [row["options_bn"][(j + shift) % 5] for j in range(5)]
            ctx = rag.retrieve(row["question_bn"], s_opts) if rag else ""
            opts_str = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, s_opts))
            txt = (
                "ছবিটি মনোযোগ দিয়ে দেখে প্রশ্নটির সঠিক উত্তর বেছে নিন। "
                "ছবির লেখা, বস্তু ও প্রেক্ষাপট ভালোভাবে লক্ষ্য করুন। "
                "শুধু সঠিক উত্তরটির ইংরেজি অক্ষর (A, B, C, D বা E) লিখুন।\n"
                f"{ctx}প্রশ্ন: {row['question_bn']}\n{opts_str}\nউত্তর:"
            )
            prompts.append(apply_template(processor, [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": txt}]}]))
        inputs = processor(text=prompts, images=b_imgs, padding=True, return_tensors="pt").to(device=first_dev, dtype=dtype)
        with torch.amp.autocast("cuda", dtype=dtype):
            try:
                out = model(**inputs, logits_to_keep=1, use_cache=False)
            except TypeError:
                out = model(**inputs, use_cache=False)
        logits = out.logits[:, -1, :].to(opt_ids.device).index_select(1, opt_ids).float()
        lp = F.log_softmax(logits, dim=-1).cpu()
        orig_lp = torch.empty_like(lp)
        for j in range(5):
            orig_lp[:, (j + shift) % 5] = lp[:, j]
        return orig_lp

    data_dir = Path(args.data_dir)
    results, t0 = [], time.monotonic()

    if args.dual_ocr or args.batch_size <= 1:
        for idx, r in enumerate(rows, start=1):
            views = load_views(data_dir, r, args.max_side_default, args.max_side_ocr, bool(args.dual_ocr))
            try:
                agg_lp = sum(score_one(r, views, s) for s in shifts) / len(shifts)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); gc.collect()
                v_small = load_views(data_dir, r, 672, 768, False)
                agg_lp = sum(score_one(r, v_small, s) for s in shifts) / len(shifts)
            probs = F.softmax(agg_lp, dim=-1).tolist()
            results.append([r["id"], LETTERS[max(range(5), key=lambda k: probs[k])], *probs, *agg_lp.tolist()])
            if idx == 1 or idx % 150 == 0 or idx == len(rows):
                print(f"[{args.name}:s{args.shard_id}] {idx:,}/{len(rows):,} ({time.monotonic()-t0:.0f}s)", flush=True)
    else:
        for start in range(0, len(rows), args.batch_size):
            b_rows = rows[start : start + args.batch_size]
            b_imgs = [load_views(data_dir, r, args.max_side_default, args.max_side_ocr, False)[0] for r in b_rows]
            try:
                agg_lp = sum(score_batch_singleview(b_rows, b_imgs, s) for s in shifts) / len(shifts)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); gc.collect()
                agg_lp = torch.stack([
                    sum(score_one(r, load_views(data_dir, r, 672, 768, False), s) for s in shifts) / len(shifts)
                    for r in b_rows
                ], dim=0)
            probs = F.softmax(agg_lp, dim=-1).tolist()
            for r, pr, lp in zip(b_rows, probs, agg_lp.tolist()):
                results.append([r["id"], LETTERS[max(range(5), key=lambda k: pr[k])], *pr, *lp])
            done = len(results)
            if start == 0 or done % 200 < args.batch_size or done == len(rows):
                print(f"[{args.name}:s{args.shard_id}] {done:,}/{len(rows):,} ({time.monotonic()-t0:.0f}s)", flush=True)

    with Path(args.out_csv).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "pred", "p_A", "p_B", "p_C", "p_D", "p_E", "lp_A", "lp_B", "lp_C", "lp_D", "lp_E"])
        w.writerows(results)

if __name__ == "__main__":
    main()
'''

Path("/kaggle/working/offline_infer_worker.py").write_text(offline_worker_code.strip() + "\n", encoding="utf-8")
print("Wrote /kaggle/working/offline_infer_worker.py")


# %% === CELL 5: Execute All Frozen Models Sequentially (Isolated Subprocesses) ===
rows_json = OUTPUT / "_offline_test_rows.json"
rows_json.write_text(json.dumps(ordered_test, ensure_ascii=False), encoding="utf-8")

model_log_probs = []
for spec in ENSEMBLE_SPECS:
    t_m = time.monotonic()
    name = spec["name"]
    mode = spec["mode"]
    print(f"\n>>> Running frozen model `{name}` (mode={mode})...", flush=True)

    if mode == "parallel_1gpu":
        n_shards = max(1, torch.cuda.device_count())
        procs, shard_csvs = [], []
        for sid in range(n_shards):
            oc = OUTPUT / f"_tmp_{name}_s{sid}.csv"
            shard_csvs.append(oc)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(sid)
            procs.append(subprocess.Popen([
                sys.executable, "/kaggle/working/offline_infer_worker.py",
                "--name", name, "--mode", mode,
                "--base-model-dir", spec["base_model_dir"],
                "--adapter-dir", spec["adapter_dir"],
                "--data-dir", str(DATA_DIR),
                "--rag-db", RAG_DB_PATH if spec["use_rag"] else "",
                "--rows-json", str(rows_json),
                "--out-csv", str(oc),
                "--shard-id", str(sid), "--num-shards", str(n_shards),
                "--batch-size", str(spec["batch_size"]),
                "--max-side-default", str(spec["max_side_default"]),
                "--max-side-ocr", str(spec["max_side_ocr"]),
                "--dual-ocr", "1" if spec["use_dual_ocr"] else "0",
                "--tta-shifts", ",".join(map(str, spec["tta_shifts"])),
            ], env=env))
            if sid + 1 < n_shards:
                time.sleep(30)
        for sid, pr in enumerate(procs):
            if pr.wait() != 0:
                raise RuntimeError(f"Offline worker `{name}` shard {sid} failed!")
    else:
        oc = OUTPUT / f"_tmp_{name}_s0.csv"
        shard_csvs = [oc]
        subprocess.run([
            sys.executable, "/kaggle/working/offline_infer_worker.py",
            "--name", name, "--mode", mode,
            "--base-model-dir", spec["base_model_dir"],
            "--adapter-dir", spec["adapter_dir"],
            "--data-dir", str(DATA_DIR),
            "--rag-db", RAG_DB_PATH if spec["use_rag"] else "",
            "--rows-json", str(rows_json),
            "--out-csv", str(oc),
            "--shard-id", "0", "--num-shards", "1",
            "--batch-size", "1",
            "--max-side-default", str(spec["max_side_default"]),
            "--max-side-ocr", str(spec["max_side_ocr"]),
            "--dual-ocr", "1" if spec["use_dual_ocr"] else "0",
            "--tta-shifts", ",".join(map(str, spec["tta_shifts"])),
        ], check=True)

    # Load and temperature-calibrate log-probabilities in exact submission_ids order
    by_id = {}
    for sc in shard_csvs:
        with sc.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                by_id[row["id"]] = np.array([float(row[f"lp_{l}"]) for l in LETTERS], dtype=np.float64)

    lp_mat = np.stack([by_id[i] for i in submission_ids], axis=0)
    lp_cal = log_softmax(lp_mat / float(spec["temperature"]), axis=-1)
    model_log_probs.append((float(spec["weight"]), lp_cal))
    print(f"<<< Finished `{name}` in {(time.monotonic()-t_m)/60:.1f} min.", flush=True)


# %% === CELL 6: Combine Calibrated Ensemble & Write Verified Final submission.csv ===
total_w = sum(w for w, _ in model_log_probs)
weights = [w / total_w for w, _ in model_log_probs]

if ENSEMBLE_STRATEGY == "calibrated_weighted_linear_prob":
    final_scores = sum(w * softmax(lp, axis=-1) for w, (_, lp) in zip(weights, model_log_probs))
else:
    final_scores = sum(w * lp for w, (_, lp) in zip(weights, model_log_probs))

final_answers = [LETTERS[int(idx)] for idx in np.argmax(final_scores, axis=-1)]
if len(final_answers) != len(submission_ids) or any(a not in LETTERS for a in final_answers):
    raise RuntimeError("Final submission integrity verification failed!")

sub_path = OUTPUT / "submission.csv"
with sub_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "answer"])
    for item_id, ans in zip(submission_ids, final_answers):
        w.writerow([item_id, ans])

total_min = (time.monotonic() - SESSION_START) / 60.0
from collections import Counter
print(f"\n================ OFFLINE FINALIST RUN COMPLETE ================")
print(f"Submission file: {sub_path} ({len(final_answers):,} rows)")
print(f"Answer distribution: {dict(sorted(Counter(final_answers).items()))}")
print(f"Total offline runtime: {total_min:.1f} min ({total_min/60:.2f} hours)")
