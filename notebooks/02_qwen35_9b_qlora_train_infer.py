# ==============================================================================
# NOTEBOOK 2: Phase 2 — Qwen3.5-9B Discriminative QLoRA Fine-Tuning on Kaggle
# Purpose:
#   1. Fine-tune Qwen3.5-9B strictly inside Kaggle Notebooks (Rule Section 4 compliant)
#   2. Uses exact 5-way Cross-Entropy on A-E logits + Option-Order Shuffling Augmentation
#   3. Saves best Fold-k LoRA adapter, full training provenance log (for Approach Paper),
#      OOF probabilities, test probabilities, and submission.csv
#
# Kaggle Settings:
#   - Accelerator: GPU T4 x2 (trains on GPU 0, runs parallel TTA inference on GPU 0+1)
#   - Internet: ON (for downloading pip packages & base open-weight model)
#   - Input: Attach the Bangla VQA competition dataset
#   - Tip: Run Fold 0 first; then duplicate notebook with FOLD=1, 2, 3, 4 on teammates' accounts!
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
        "peft>=0.14.0",
    ],
    check=True,
)
print("Dependencies installed successfully.")


# %% === CELL 2: Configuration, Data Loading & Deterministic Stratified 5-Fold Split ===
import csv
import gc
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen3.5-9B"
FOLD = 0                       # Change to 0, 1, 2, 3, 4 across runs / teammates
SEED = 42 + FOLD
EXP_NAME = f"qwen35_9b_qlora_f{FOLD}"

# Training hyperparameters (tuned for 16GB T4 VRAM & 2,380 training rows)
EPOCHS = 3
GRAD_ACCUM = 16                # Effective batch size = 16
LR = 1e-4
MIN_LR_RATIO = 0.05
WARMUP_RATIO = 0.08
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.05
MAX_GRAD_NORM = 1.0
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

# Resolution (keep slightly tighter during training for VRAM; higher during eval/test)
TRAIN_MAX_SIDE_DEFAULT = 768
TRAIN_MAX_SIDE_OCR = 896
EVAL_MAX_SIDE_DEFAULT = 896
EVAL_MAX_SIDE_OCR = 1024
TTA_SHIFTS = [0, 2]
EVAL_BATCH_SIZE = 2

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
ADAPTER_DIR = OUTPUT / f"{EXP_NAME}_best_adapter"
LETTERS = "ABCDE"

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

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

def classify_question(question_bn: str) -> str:
    for cat, pat in TAXONOMY_RULES:
        if re.search(pat, question_bn):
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
trn_rows = [r for r in all_train_rows if fold_by_id[r["id"]] != FOLD]
val_rows = [r for r in all_train_rows if fold_by_id[r["id"]] == FOLD]

print(f"EXP={EXP_NAME} | Train={len(trn_rows):,} | Val(Fold {FOLD})={len(val_rows):,} | Test={len(test_rows):,}")
print(f"GPUs available: {torch.cuda.device_count()} -> {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}")


# %% === CELL 3: Download & Load Qwen3.5-9B (4-bit NF4) + Attach LoRA ===
import huggingface_hub.constants as _hf_const
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"
_hf_const.HF_HUB_OFFLINE = False
from huggingface_hub import snapshot_download

LOCAL_MODEL_DIR = snapshot_download(repo_id=MODEL_ID, local_files_only=False)
print(f"Base model cached at: {LOCAL_MODEL_DIR}")

USE_BF16 = torch.cuda.is_bf16_supported(including_emulation=False)
COMPUTE_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
print(f"Compute dtype: {COMPUTE_DTYPE} (bf16_supported={USE_BF16})")

processor = AutoProcessor.from_pretrained(LOCAL_MODEL_DIR)
processor.tokenizer.padding_side = "left"
if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_pixels"):
    processor.image_processor.max_pixels = max(
        getattr(processor.image_processor, "max_pixels", 0) or 0,
        EVAL_MAX_SIDE_OCR * EVAL_MAX_SIDE_OCR,
    )

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=COMPUTE_DTYPE,
    llm_int8_skip_modules=["visual", "lm_head"],
)

model = AutoModelForImageTextToText.from_pretrained(
    LOCAL_MODEL_DIR,
    quantization_config=bnb_config,
    dtype=COMPUTE_DTYPE,
    device_map={"": 0},
    attn_implementation="sdpa",
)

model.config.use_cache = False
model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
)

# Auto-discover ALL 4-bit linear layer names in the LLM (covers hybrid GatedDeltaNet + GatedAttention)
target_leaf_names = set()
for full_name, module in model.named_modules():
    if isinstance(module, bnb.nn.Linear4bit):
        if "visual" in full_name or "lm_head" in full_name:
            continue
        target_leaf_names.add(full_name.split(".")[-1])

target_modules = sorted(target_leaf_names)
print(f"Auto-discovered QLoRA target modules ({len(target_modules)}): {target_modules}")

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=target_modules,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

option_tokens = [processor.tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
if any(len(t) != 1 for t in option_tokens) or len({t[0] for t in option_tokens}) != 5:
    raise ValueError(f"Unexpected option tokenization: {option_tokens}")
OPTION_TOKEN_IDS = torch.tensor([t[0] for t in option_tokens], device="cuda:0")


# %% === CELL 4: Prompting, Image Loader, Sanity Check & Eval Helper ===
def load_image(row: dict, max_side_default: int, max_side_ocr: int) -> Image.Image:
    max_side = max_side_ocr if OCR_REGEX.search(row["question_bn"]) else max_side_default
    with Image.open(DATA_DIR / row["image"]) as f:
        img = ImageOps.exif_transpose(f).convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img

def build_prompt_from_options(question_bn: str, options_5: list[str]) -> str:
    options_str = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, options_5))
    text = (
        "ছবিটি মনোযোগ দিয়ে দেখে প্রশ্নটির সঠিক উত্তর বেছে নিন। "
        "ছবির লেখা, বস্তু ও প্রেক্ষাপট ভালোভাবে লক্ষ্য করুন। "
        "শুধু সঠিক উত্তরটির ইংরেজি অক্ষর (A, B, C, D বা E) লিখুন।\n"
        f"প্রশ্ন: {question_bn}\n"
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

def forward_5way_logits(prompt: str, img: Image.Image) -> torch.Tensor:
    inputs = processor(
        text=[prompt],
        images=[img],
        padding=True,
        return_tensors="pt",
    ).to(device="cuda:0", dtype=COMPUTE_DTYPE)
    with torch.amp.autocast("cuda", dtype=COMPUTE_DTYPE):
        out = model(**inputs, logits_to_keep=1, use_cache=False)
    return out.logits[:, -1, :].index_select(1, OPTION_TOKEN_IDS).float()

@torch.inference_mode()
def evaluate_single_gpu(rows, max_side_default=EVAL_MAX_SIDE_DEFAULT, max_side_ocr=EVAL_MAX_SIDE_OCR):
    model.eval()
    correct = 0
    cat_tot, cat_cor = Counter(), Counter()
    total_loss = 0.0
    for idx, r in enumerate(rows):
        img = load_image(r, max_side_default, max_side_ocr)
        prompt = build_prompt_from_options(r["question_bn"], r["options_bn"])
        logits = forward_5way_logits(prompt, img)
        target = torch.tensor([LETTERS.index(r["answer"])], device="cuda:0")
        total_loss += F.cross_entropy(logits, target).item()
        pred = LETTERS[int(logits.argmax(dim=-1).item())]
        cat = cat_by_id[r["id"]]
        cat_tot[cat] += 1
        if pred == r["answer"]:
            correct += 1
            cat_cor[cat] += 1
        if (idx + 1) % 200 == 0 or (idx + 1) == len(rows):
            print(f"  [Val] {idx+1}/{len(rows)} | acc={100*correct/(idx+1):.2f}%", flush=True)
    acc = correct / len(rows)
    cat_accs = {c: cat_cor[c] / cat_tot[c] for c in sorted(cat_tot.keys())}
    return acc, total_loss / len(rows), cat_accs

# 1-sample forward+backward sanity check (fails fast in <10s if anything is misconfigured)
model.train()
sample = trn_rows[0]
_img = load_image(sample, TRAIN_MAX_SIDE_DEFAULT, TRAIN_MAX_SIDE_OCR)
_prompt = build_prompt_from_options(sample["question_bn"], sample["options_bn"])
_logits = forward_5way_logits(_prompt, _img)
_loss = F.cross_entropy(_logits, torch.tensor([LETTERS.index(sample["answer"])], device="cuda:0"))
assert torch.isfinite(_loss), f"Sanity check loss not finite: {_loss}"
_loss.backward()
model.zero_grad(set_to_none=True)
peak_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
print(f"Sanity check PASSED! loss={_loss.item():.4f} | peak_vram={peak_gb:.2f} GB")
torch.cuda.reset_peak_memory_stats(0)


# %% === CELL 5: Discriminative QLoRA Training Loop (with Option-Order Shuffling) ===
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
scaler = torch.amp.GradScaler("cuda", enabled=(not USE_BF16))

total_opt_steps = math.ceil(len(trn_rows) / GRAD_ACCUM) * EPOCHS
warmup_steps = max(1, int(total_opt_steps * WARMUP_RATIO))

def get_lr(step: int) -> float:
    if step < warmup_steps:
        return LR * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return LR * (MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine)

provenance_log = {
    "exp_name": EXP_NAME,
    "model_id": MODEL_ID,
    "local_model_dir": str(LOCAL_MODEL_DIR),
    "fold": FOLD,
    "seed": SEED,
    "gpu": torch.cuda.get_device_name(0),
    "num_gpus": torch.cuda.device_count(),
    "started_utc": datetime.now(timezone.utc).isoformat(),
    "hparams": {
        "epochs": EPOCHS,
        "grad_accum": GRAD_ACCUM,
        "lr": LR,
        "label_smoothing": LABEL_SMOOTHING,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "target_modules": target_modules,
        "train_max_side": [TRAIN_MAX_SIDE_DEFAULT, TRAIN_MAX_SIDE_OCR],
        "option_shuffling": True,
    },
    "epochs_history": [],
}

best_val_acc = -1.0
opt_step = 0
rng = random.Random(SEED)
train_start = time.monotonic()

for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_rows = list(trn_rows)
    rng.shuffle(epoch_rows)

    ep_loss = 0.0
    ep_correct = 0
    ep_t0 = time.monotonic()
    optimizer.zero_grad(set_to_none=True)

    for step_idx, row in enumerate(epoch_rows, start=1):
        # Dynamic Option-Order Shuffling Augmentation: prevents letter-position memorization
        orig_ans_idx = LETTERS.index(row["answer"])
        perm = list(range(5))
        rng.shuffle(perm)
        shuffled_opts = [row["options_bn"][p] for p in perm]
        new_target_idx = perm.index(orig_ans_idx)

        prompt = build_prompt_from_options(row["question_bn"], shuffled_opts)
        target = torch.tensor([new_target_idx], device="cuda:0")

        try:
            img = load_image(row, TRAIN_MAX_SIDE_DEFAULT, TRAIN_MAX_SIDE_OCR)
            logits = forward_5way_logits(prompt, img)
            loss = F.cross_entropy(logits, target, label_smoothing=LABEL_SMOOTHING) / GRAD_ACCUM
            if not torch.isfinite(loss):
                print(f"  [Ep {epoch} step {step_idx}] Non-finite loss, skipping sample", flush=True)
                continue
            scaler.scale(loss).backward()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            gc.collect()
            print(f"  [Ep {epoch} step {step_idx}] OOM -> retrying at 512px", flush=True)
            img = load_image(row, 512, 576)
            logits = forward_5way_logits(prompt, img)
            loss = F.cross_entropy(logits, target, label_smoothing=LABEL_SMOOTHING) / GRAD_ACCUM
            if not torch.isfinite(loss):
                print(f"  [Ep {epoch} step {step_idx}] Non-finite loss on retry, skipping sample", flush=True)
                continue
            scaler.scale(loss).backward()

        ep_loss += loss.item() * GRAD_ACCUM
        if int(logits.argmax(dim=-1).item()) == new_target_idx:
            ep_correct += 1

        if step_idx % GRAD_ACCUM == 0 or step_idx == len(epoch_rows):
            lr_now = get_lr(opt_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

        if step_idx % 200 == 0 or step_idx == len(epoch_rows):
            elapsed = time.monotonic() - ep_t0
            print(
                f"[Epoch {epoch}/{EPOCHS}] {step_idx:4d}/{len(epoch_rows)} | "
                f"loss={ep_loss/step_idx:.4f} | trn_acc={100*ep_correct/step_idx:.2f}% | "
                f"lr={get_lr(opt_step):.2e} | {elapsed:.0f}s",
                flush=True,
            )

    val_acc, val_loss, cat_accs = evaluate_single_gpu(val_rows)
    ep_record = {
        "epoch": epoch,
        "train_loss": round(ep_loss / len(epoch_rows), 5),
        "train_acc": round(ep_correct / len(epoch_rows), 5),
        "val_loss": round(val_loss, 5),
        "val_acc": round(val_acc, 5),
        "val_cat_accs": {k: round(v, 5) for k, v in cat_accs.items()},
        "elapsed_sec": round(time.monotonic() - ep_t0, 1),
    }
    provenance_log["epochs_history"].append(ep_record)
    print(f"\n>>> Epoch {epoch} DONE | Val Acc (no-TTA): {val_acc*100:.2f}% | Val Loss: {val_loss:.4f}")
    for c, a in cat_accs.items():
        print(f"    {c:18s}: {a*100:6.2f}%")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ADAPTER_DIR)
        processor.save_pretrained(ADAPTER_DIR)
        print(f"    [SAVED NEW BEST ADAPTER] -> {ADAPTER_DIR} (val_acc={best_val_acc*100:.2f}%)\n")

provenance_log["best_val_acc_no_tta"] = round(best_val_acc, 5)
provenance_log["finished_train_utc"] = datetime.now(timezone.utc).isoformat()
provenance_log["total_train_sec"] = round(time.monotonic() - train_start, 1)
(OUTPUT / f"{EXP_NAME}_training_log.json").write_text(
    json.dumps(provenance_log, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(f"Training complete! Best Val Acc (no-TTA): {best_val_acc*100:.2f}%")

# Free training GPU memory before launching Dual-T4 TTA inference
del model, optimizer, scaler, trainable_params
gc.collect()
torch.cuda.empty_cache()


# %% === CELL 6: Dual-T4 Parallel TTA Inference Using Best Saved LoRA Adapter ===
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
from peft import PeftModel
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
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--adapter-dir", required=True)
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
    processor = AutoProcessor.from_pretrained(args.adapter_dir, local_files_only=True)
    processor.tokenizer.padding_side = "left"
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
    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir,
        quantization_config=bnb_config,
        dtype=dtype,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(base_model, args.adapter_dir, local_files_only=True).eval()
    gc.collect()
    torch.cuda.empty_cache()

    option_tokens = [processor.tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    option_token_ids = torch.tensor([t[0] for t in option_tokens], device="cuda:0")

    @torch.inference_mode()
    def score_batch(batch_rows, batch_imgs, shift):
        prompts = [build_prompt(processor, r, shift) for r in batch_rows]
        inputs = processor(
            text=prompts, images=batch_imgs, padding=True, return_tensors="pt"
        ).to(device="cuda:0", dtype=dtype)
        with torch.amp.autocast("cuda", dtype=dtype):
            out = model(**inputs, logits_to_keep=1, use_cache=False)
        logits = out.logits[:, -1, :].index_select(1, option_token_ids).float()
        log_probs = F.log_softmax(logits, dim=-1)
        orig_lp = torch.empty_like(log_probs)
        for j in range(5):
            orig_lp[:, (j + shift) % 5] = log_probs[:, j]
        return orig_lp.cpu()

    t0 = time.monotonic()
    results = []
    for start in range(0, len(rows), args.batch_size):
        batch_rows = rows[start : start + args.batch_size]
        batch_imgs = [load_image(data_dir, r, args.max_side_default, args.max_side_ocr) for r in batch_rows]
        try:
            agg_lp = torch.zeros((len(batch_rows), 5), dtype=torch.float32)
            for s in tta_shifts:
                agg_lp += score_batch(batch_rows, batch_imgs, s)
            agg_lp /= len(tta_shifts)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            gc.collect()
            agg_list = []
            for r in batch_rows:
                img_s = load_image(data_dir, r, 672, 768)
                lp = torch.zeros((1, 5), dtype=torch.float32)
                for s in tta_shifts:
                    lp += score_batch([r], [img_s], s)
                agg_list.append(lp / len(tta_shifts))
            agg_lp = torch.cat(agg_list, dim=0)

        probs = F.softmax(agg_lp, dim=-1).tolist()
        raw_lp = agg_lp.tolist()
        for r, pr, lp in zip(batch_rows, probs, raw_lp):
            pred = LETTERS[max(range(5), key=lambda k: pr[k])]
            results.append([r["id"], pred, *pr, *lp])

        done = len(results)
        if start == 0 or done % 150 < args.batch_size or done == len(rows):
            print(f"[Shard {args.shard_id}] {done:,}/{len(rows):,} ({time.monotonic()-t0:.0f}s)", flush=True)

    with Path(args.out_csv).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "pred", "p_A", "p_B", "p_C", "p_D", "p_E", "lp_A", "lp_B", "lp_C", "lp_D", "lp_E"])
        w.writerows(results)


if __name__ == "__main__":
    main()
'''

Path("/kaggle/working/lora_infer_worker.py").write_text(worker_code.strip() + "\n", encoding="utf-8")

def run_lora_parallel_inference(rows, tag: str):
    rows_json = OUTPUT / f"_tmp_{tag}_rows.json"
    rows_json.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    num_shards = max(1, torch.cuda.device_count())
    procs, shard_csvs = [], []
    t0 = time.monotonic()

    for shard_id in range(num_shards):
        out_csv = OUTPUT / f"_tmp_{tag}_shard{shard_id}.csv"
        shard_csvs.append(out_csv)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(shard_id)
        cmd = [
            sys.executable, "/kaggle/working/lora_infer_worker.py",
            "--model-dir", str(LOCAL_MODEL_DIR),
            "--adapter-dir", str(ADAPTER_DIR),
            "--data-dir", str(DATA_DIR),
            "--rows-json", str(rows_json),
            "--out-csv", str(out_csv),
            "--shard-id", str(shard_id),
            "--num-shards", str(num_shards),
            "--batch-size", str(EVAL_BATCH_SIZE),
            "--max-side-default", str(EVAL_MAX_SIDE_DEFAULT),
            "--max-side-ocr", str(EVAL_MAX_SIDE_OCR),
            "--tta-shifts", ",".join(map(str, TTA_SHIFTS)),
        ]
        procs.append(subprocess.Popen(cmd, env=env))
        if shard_id + 1 < num_shards:
            time.sleep(30)

    for shard_id, p in enumerate(procs):
        if p.wait() != 0:
            raise RuntimeError(f"Inference shard {shard_id} failed!")

    merged, header = {}, None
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
    print(f"[{tag}] Finished {len(rows):,} rows in {time.monotonic()-t0:.1f}s -> {final_csv}")
    return merged, final_csv


# %% === CELL 7: Final Post-TTA OOF Evaluation & Test Submission ===
oof_preds, oof_csv = run_lora_parallel_inference(val_rows, f"oof_f{FOLD}")
oof_correct = sum(oof_preds[r["id"]][1] == r["answer"] for r in val_rows)
print(f"\n================ FINAL POST-TTA FOLD {FOLD} OOF ({EXP_NAME}) ================")
print(f"OOF Accuracy (TTA {TTA_SHIFTS}): {100*oof_correct/len(val_rows):.2f}% ({oof_correct}/{len(val_rows)})")

cat_tot, cat_cor = Counter(), Counter()
for r in val_rows:
    c = cat_by_id[r["id"]]
    cat_tot[c] += 1
    cat_cor[c] += int(oof_preds[r["id"]][1] == r["answer"])
for c in sorted(cat_tot.keys()):
    print(f"  {c:18s}: {100*cat_cor[c]/cat_tot[c]:6.2f}% ({cat_cor[c]:3d}/{cat_tot[c]:3d})")

# Update provenance log with post-TTA OOF accuracy
provenance_log["best_val_acc_tta"] = round(oof_correct / len(val_rows), 5)
(OUTPUT / f"{EXP_NAME}_training_log.json").write_text(
    json.dumps(provenance_log, indent=2, ensure_ascii=False), encoding="utf-8"
)

# Run test inference and write submission.csv
test_by_id = {r["id"]: r for r in test_rows}
ordered_test = [test_by_id[item_id] for item_id in submission_ids]
test_preds, test_csv = run_lora_parallel_inference(ordered_test, "test")

sub_path = OUTPUT / "submission.csv"
with sub_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "answer"])
    for item_id in submission_ids:
        w.writerow([item_id, test_preds[item_id][1]])

print(f"\nSaved {len(submission_ids):,} predictions to {sub_path}")
print(f"KEEP THESE OUTPUTS FOR ENSEMBLING & PAPER: {ADAPTER_DIR.name}, {oof_csv.name}, {test_csv.name}, {EXP_NAME}_training_log.json")
