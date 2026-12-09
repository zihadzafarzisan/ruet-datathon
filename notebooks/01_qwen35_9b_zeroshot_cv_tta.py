# ==============================================================================
# NOTEBOOK 1: Phase 1 — Qwen3.5-9B (4-bit) High-Res + Cyclic TTA + Dual-T4
# Purpose:
#   1. Establish exact Fold-0 & per-category CV baseline (596 val samples)
#   2. Produce a strong high-res + TTA test submission & saved test probabilities
#   3. Measure exact sec/sample speed to verify 10,000-sample hidden-test budget
#
# Kaggle Settings:
#   - Accelerator: GPU T4 x2 (also auto-works on 1x T4)
#   - Internet: ON (to download packages & Qwen/Qwen3.5-9B weights)
#   - Input: Attach the Bangla VQA competition dataset
# ==============================================================================


# %% === CELL 1: Install Required Packages ===
import os
import subprocess
import sys

# Clear offline flags in case Kaggle or a previous cell set them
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
print("Dependencies installed successfully.")


# %% === CELL 2: Configuration & Competition Data Check ===
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
import torch

MODEL_ID = "Qwen/Qwen3.5-9B"
EXP_NAME = "qwen35_9b_4bit_hires_tta2"

# Resolution settings: starter used 448px which blurs small Bangla wall/banner text
MAX_IMAGE_SIDE_DEFAULT = 896
MAX_IMAGE_SIDE_OCR = 1024

# Cyclic option-permutation TTA shifts:
#   [0] = no TTA (1x speed)
#   [0, 2] = 2x cyclic TTA (great accuracy/speed tradeoff)
#   [0, 1, 2, 3, 4] = full 5x cyclic debiasing
TTA_SHIFTS = [0, 2]

BATCH_SIZE = 2          # Safe for 16GB T4 with 896-1024px images
VAL_FOLD = 0            # Evaluate Fold 0 (596 samples) for fast, exact CV comparison
RUN_VAL = True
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
    raise RuntimeError(f"Expected 1 competition dataset root, found {len(roots)}: {roots}")
DATA_DIR = roots[0]

def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

train_rows = load_jsonl(DATA_DIR / "train.jsonl")
test_rows = load_jsonl(DATA_DIR / "test.jsonl")

with (DATA_DIR / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as f:
    submission_ids = [r["id"] for r in csv.DictReader(f)]

# Deterministic Stratified 5-Fold CV (identical across all notebooks & local EDA)
TAXONOMY_RULES = [
    ("ocr", r"লেখা|অক্ষরে|শব্দ|ব্যানার|সাইনবোর্ড|ফলক|বইয়ের নাম|শিরোনাম|নাম্বার|নম্বর|কোড|বোর্ডে|দোকানের নাম|অফিসের নাম|পোস্টারে|জার্সি|লোগো|ব্র্যান্ড"),
    ("person", r"ব্যক্তিটি কে|অভিনেতা|অভিনেত্রী|শিল্পী|গায়ক|গায়িকা|নেতা|লেখক|কবি|খেলোয়াড়|ভাস্কর|স্থপতি|পরিচালক|রাজনীতিবিদ|বিজ্ঞানী|মুক্তিযোদ্ধা|কে\?$"),
    ("location", r"স্থাপনা|মসজিদ|মন্দির|ভবন|সেতু|ভাস্কর্য|স্মৃতিসৌধ|জাদুঘর|বিশ্ববিদ্যালয়|জেলা|শহর|দেশ|এলাকা|রাস্তা|নদী|পাহাড়|কোথায় অবস্থিত|কোন দেশে|কোন জেলায়|কোন শহরে"),
    ("flora_fauna", r"ফুল|ফল|পাখি|মাছ|প্রাণী|উদ্ভিদ|গাছ|পাতা|ফসল|জাল|প্রজাতি|কৃষক|খেত|সবজি|পোকা|সাপ"),
    ("culture_history", r"উৎসব|সম্প্রদায়|উপজাতি|ঐতিহ্য|ইতিহাস|সাল|কত সালে|কবে|ইউনেস্কো|ধর্ম|নামাজ|পূজা|খেলা|বাদ্যযন্ত্র|পোশাক|খাবার|পিঠা|মিষ্টি|নৌকা|বাহন|পাত্র|তাৎপর্য|প্রতীক|মুদ্রা|টাকা"),
    ("action_spatial", r"কী করছেন|কী করছে|কোন রঙ|রং|বাম দিকে|ডান দিকে|পেছনে|সামনে|উপরে|নিচে|পাশে|হাতে|মাথায়|ভঙ্গি|কোথায় ঢালা"),
]

def classify_question(question_bn: str) -> str:
    for cat, pat in TAXONOMY_RULES:
        if re.search(pat, question_bn):
            return cat
    return "other"

def assign_stratified_folds(rows, n_splits: int = 5, seed: int = 42):
    buckets = defaultdict(list)
    for row in rows:
        cat = classify_question(row["question_bn"])
        buckets[(cat, row["answer"])].append(row["id"])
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

fold_by_id, cat_by_id = assign_stratified_folds(train_rows, n_splits=5, seed=42)
val_rows = [r for r in train_rows if fold_by_id[r["id"]] == VAL_FOLD]

n_gpus = torch.cuda.device_count()
print(f"Data dir: {DATA_DIR}")
print(f"Train: {len(train_rows):,} | Fold {VAL_FOLD} Val: {len(val_rows):,} | Test: {len(test_rows):,}")
print(f"Detected GPUs: {n_gpus} ({[torch.cuda.get_device_name(i) for i in range(n_gpus)]})")


# %% === CELL 3: Pre-Download Model Once (Prevents Parallel Download Races) ===
import huggingface_hub.constants as _hf_const
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"
_hf_const.HF_HUB_OFFLINE = False
from huggingface_hub import snapshot_download

LOCAL_MODEL_DIR = snapshot_download(repo_id=MODEL_ID, local_files_only=False)
print(f"Model cached locally at: {LOCAL_MODEL_DIR}")


# %% === CELL 4: Write Dual-GPU Worker Script ===
worker_code = r'''
import argparse
import csv
import gc
import json
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

LETTERS = "ABCDE"
OCR_REGEX = re.compile(
    r"লেখা|অক্ষরে|শব্দ|ব্যানার|সাইনবোর্ড|ফলক|বইয়ের নাম|শিরোনাম|নাম্বার|নম্বর|কোড|বোর্ডে|দোকানের নাম|অফিসের নাম|পোস্টারে|জার্সি|লোগো|ব্র্যান্ড"
)


def load_image(data_dir: Path, row: dict, max_side_default: int, max_side_ocr: int) -> Image.Image:
    max_side = max_side_ocr if OCR_REGEX.search(row["question_bn"]) else max_side_default
    with Image.open(data_dir / row["image"]) as f:
        img = ImageOps.exif_transpose(f).convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


def build_prompt(processor, row: dict, shift: int) -> str:
    # Cyclic shift: displayed position j shows original option (j + shift) % 5
    opts = row["options_bn"]
    shifted_opts = [opts[(j + shift) % 5] for j in range(5)]
    options_str = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, shifted_opts))
    text = (
        "ছবিটি মনোযোগ দিয়ে দেখে প্রশ্নটির সঠিক উত্তর বেছে নিন। "
        "ছবির লেখা, বস্তু ও প্রেক্ষাপট ভালোভাবে লক্ষ্য করুন। "
        "শুধু সঠিক উত্তরটির ইংরেজি অক্ষর (A, B, C, D বা E) লিখুন।\n"
        f"প্রশ্ন: {row['question_bn']}\n"
        f"{options_str}\n"
        "উত্তর:"
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": text},
        ],
    }]
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--rows-json", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-side-default", type=int, default=896)
    parser.add_argument("--max-side-ocr", type=int, default=1024)
    parser.add_argument("--tta-shifts", type=str, default="0,2")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    all_rows = json.loads(Path(args.rows_json).read_text(encoding="utf-8"))
    rows = all_rows[args.shard_id :: args.num_shards]
    tta_shifts = [int(x) for x in args.tta_shifts.split(",") if x.strip() != ""]

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    print(f"[Shard {args.shard_id}] Starting on {torch.cuda.get_device_name(0)} | n={len(rows)} | dtype={dtype} | shifts={tta_shifts}", flush=True)

    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    # Ensure high-res images are not downscaled internally by the image processor
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_pixels"):
        processor.image_processor.max_pixels = max(
            getattr(processor.image_processor, "max_pixels", 0) or 0,
            args.max_side_ocr * args.max_side_ocr,
        )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
        llm_int8_skip_modules=["visual", "lm_head"],
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir,
        quantization_config=bnb_config,
        dtype=dtype,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    gc.collect()
    torch.cuda.empty_cache()

    option_tokens = [processor.tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(t) != 1 for t in option_tokens) or len({t[0] for t in option_tokens}) != 5:
        raise ValueError(f"Unexpected option tokenization: {option_tokens}")
    option_token_ids = torch.tensor([t[0] for t in option_tokens], device="cuda:0")

    @torch.inference_mode()
    def score_batch(batch_rows, batch_imgs, shift):
        prompts = [build_prompt(processor, r, shift) for r in batch_rows]
        inputs = processor(
            text=prompts,
            images=batch_imgs,
            padding=True,
            return_tensors="pt",
        ).to(device="cuda:0", dtype=dtype)
        with torch.amp.autocast("cuda", dtype=dtype):
            out = model(**inputs, logits_to_keep=1, use_cache=False)
        logits = out.logits[:, -1, :].index_select(1, option_token_ids).float()
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits encountered!")
        log_probs = F.log_softmax(logits, dim=-1)  # (B, 5) in displayed order
        orig_log_probs = torch.empty_like(log_probs)
        for j in range(5):
            orig_log_probs[:, (j + shift) % 5] = log_probs[:, j]
        res = orig_log_probs.cpu()
        del inputs, out, logits, log_probs, orig_log_probs
        return res

    # Auto-resume from existing partial shard CSV if present
    out_path = Path(args.out_csv)
    done_ids = set()
    if out_path.exists() and out_path.stat().st_size > 0:
        with out_path.open(newline="", encoding="utf-8") as f:
            rd = csv.reader(f)
            _hdr = next(rd, None)
            for row in rd:
                if row:
                    done_ids.add(row[0])
        print(f"[Shard {args.shard_id}] Resuming: skipping {len(done_ids):,} already-completed rows.", flush=True)
        out_f = out_path.open("a", newline="", encoding="utf-8")
        writer = csv.writer(out_f)
    else:
        out_f = out_path.open("w", newline="", encoding="utf-8")
        writer = csv.writer(out_f)
        writer.writerow(["id", "pred", "p_A", "p_B", "p_C", "p_D", "p_E", "lp_A", "lp_B", "lp_C", "lp_D", "lp_E"])
        out_f.flush()

    todo_rows = [r for r in rows if r["id"] not in done_ids]
    t0 = time.monotonic()
    completed_now = 0
    for start in range(0, len(todo_rows), args.batch_size):
        batch_rows = todo_rows[start : start + args.batch_size]
        batch_imgs = [load_image(data_dir, r, args.max_side_default, args.max_side_ocr) for r in batch_rows]

        try:
            agg_log_probs = torch.zeros((len(batch_rows), 5), dtype=torch.float32)
            for s in tta_shifts:
                agg_log_probs += score_batch(batch_rows, batch_imgs, s)
            agg_log_probs /= len(tta_shifts)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            gc.collect()
            print(f"[Shard {args.shard_id}] OOM on batch at idx {start}, falling back to bs=1 @ 672px", flush=True)
            agg_list = []
            for r in batch_rows:
                img_small = load_image(data_dir, r, 672, 768)
                lp = torch.zeros((1, 5), dtype=torch.float32)
                for s in tta_shifts:
                    lp += score_batch([r], [img_small], s)
                agg_list.append(lp / len(tta_shifts))
            agg_log_probs = torch.cat(agg_list, dim=0)

        probs = F.softmax(agg_log_probs, dim=-1).tolist()
        raw_lp = agg_log_probs.tolist()
        for r, pr, lp in zip(batch_rows, probs, raw_lp):
            pred = LETTERS[max(range(5), key=lambda k: pr[k])]
            writer.writerow([r["id"], pred, *pr, *lp])
        out_f.flush()
        del batch_imgs, agg_log_probs

        completed_now += len(batch_rows)
        total_done = len(done_ids) + completed_now
        if completed_now % 40 < args.batch_size:
            gc.collect()
            torch.cuda.empty_cache()
        if start == 0 or total_done % 100 < args.batch_size or total_done == len(rows):
            elapsed = time.monotonic() - t0
            rate = elapsed / max(completed_now, 1)
            print(f"[Shard {args.shard_id}] {total_done:,}/{len(rows):,} ({elapsed:.0f}s | {rate:.2f}s/sample)", flush=True)

    out_f.close()
    print(f"[Shard {args.shard_id}] Done in {time.monotonic() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
'''

Path("/kaggle/working/infer_worker.py").write_text(worker_code.strip() + "\n", encoding="utf-8")
print("Wrote /kaggle/working/infer_worker.py")


# %% === CELL 5: Helper to Launch Dual-T4 Parallel Inference & Merge Shards ===
import time

def run_parallel_inference(rows, tag: str):
    rows_json = OUTPUT / f"_tmp_{tag}_rows.json"
    rows_json.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    num_shards = max(1, torch.cuda.device_count())
    procs = []
    shard_csvs = []
    t0 = time.monotonic()

    for shard_id in range(num_shards):
        out_csv = OUTPUT / f"_tmp_{tag}_shard{shard_id}.csv"
        shard_csvs.append(out_csv)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(shard_id)
        cmd = [
            sys.executable, "/kaggle/working/infer_worker.py",
            "--model-dir", str(LOCAL_MODEL_DIR),
            "--data-dir", str(DATA_DIR),
            "--rows-json", str(rows_json),
            "--out-csv", str(out_csv),
            "--shard-id", str(shard_id),
            "--num-shards", str(num_shards),
            "--batch-size", str(BATCH_SIZE),
            "--max-side-default", str(MAX_IMAGE_SIDE_DEFAULT),
            "--max-side-ocr", str(MAX_IMAGE_SIDE_OCR),
            "--tta-shifts", ",".join(map(str, TTA_SHIFTS)),
        ]
        procs.append(subprocess.Popen(cmd, env=env))
        if shard_id + 1 < num_shards:
            # Stagger GPU 1 load by 30s so GPU 0 frees CPU RAM first (halves peak RAM!)
            time.sleep(30)

    for shard_id, p in enumerate(procs):
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Shard {shard_id} failed with return code {rc}")

    elapsed = time.monotonic() - t0
    merged = {}
    header = None
    for sc in shard_csvs:
        with sc.open(newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                merged[row[0]] = row

    final_csv = OUTPUT / f"{EXP_NAME}_{tag}_probs.csv"
    with final_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(merged[r["id"]])

    print(
        f"[{tag}] Merged {len(merged):,} predictions in {elapsed:.1f}s "
        f"({elapsed/len(rows):.2f}s/sample wall-clock; projected 10k hidden test: {elapsed/len(rows)*10000/3600:.2f}h) -> {final_csv}"
    )
    return merged, final_csv, elapsed


# %% === CELL 6: Run Fold-0 Validation & Per-Category CV Breakdown ===
if RUN_VAL:
    val_preds, val_csv, val_sec = run_parallel_inference(val_rows, f"val_fold{VAL_FOLD}")

    correct = 0
    cat_total = Counter()
    cat_correct = Counter()
    pred_dist = Counter()

    for r in val_rows:
        pred = val_preds[r["id"]][1]
        gt = r["answer"]
        cat = cat_by_id[r["id"]]
        cat_total[cat] += 1
        pred_dist[pred] += 1
        if pred == gt:
            correct += 1
            cat_correct[cat] += 1

    overall_acc = correct / len(val_rows)
    print(f"\n================ FOLD {VAL_FOLD} CV RESULTS ({EXP_NAME}) ================")
    print(f"Overall Accuracy: {overall_acc*100:.2f}% ({correct}/{len(val_rows)})")
    print(f"Predicted letter distribution: {dict(sorted(pred_dist.items()))}")
    print("\nPer-Category Accuracy:")
    for cat in sorted(cat_total.keys()):
        acc = cat_correct[cat] / cat_total[cat]
        print(f"  {cat:18s}: {acc*100:6.2f}% ({cat_correct[cat]:3d}/{cat_total[cat]:3d})")


# %% === CELL 7: Run Test Inference & Write submission.csv ===
if RUN_TEST:
    test_by_id = {r["id"]: r for r in test_rows}
    ordered_test = [test_by_id[item_id] for item_id in submission_ids]
    test_preds, test_csv, test_sec = run_parallel_inference(ordered_test, "test")

    sub_path = OUTPUT / "submission.csv"
    test_dist = Counter()
    with sub_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for item_id in submission_ids:
            ans = test_preds[item_id][1]
            test_dist[ans] += 1
            w.writerow([item_id, ans])

    print(f"\nSaved {len(submission_ids):,} test predictions to {sub_path}")
    print(f"Test answer distribution: {dict(sorted(test_dist.items()))}")
    print(f"IMPORTANT: Save `{test_csv.name}` and `{EXP_NAME}_val_fold{VAL_FOLD}_probs.csv` from Output for ensembling!")
