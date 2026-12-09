# ==============================================================================
# NOTEBOOK 4: Phase 3B — Model Family #2 (Gemma Multimodal + Option-RAG + QLoRA)
# Purpose:
#   1. True cross-family ensemble diversity (Google Gemma vs. Alibaba Qwen3.5)
#      — Gemma's 256k+ multilingual vocab is exceptionally strong on Bangla & Indic culture!
#   2. Integrates Offline Bangla Wikipedia Option-RAG (`bnwiki_rag.sqlite` from Notebook 3)
#   3. Trains discriminative 5-way QLoRA with Option-Order Shuffling strictly on Kaggle
#   4. Runs Dual-T4 parallel Cyclic TTA inference -> saves OOF probs, Test probs, adapter & log
#
# Kaggle Settings:
#   - Accelerator: GPU T4 x2
#   - Internet: ON
#   - Input: Attach (1) Bangla VQA competition dataset, (2) `bnwiki_rag.sqlite` dataset from Notebook 3
#   - Secrets: Add `HF_TOKEN` in Kaggle Add-ons -> Secrets (for gated `google/gemma-*` repos)
#              (Or set MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct" for a 100% ungated alternative!)
# ==============================================================================


# %% === CELL 1: Install Required Packages & Authenticate Hugging Face ===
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

# Read HF_TOKEN from Kaggle Secrets (required for gated google/gemma-* models)
HF_TOKEN = os.environ.get("HF_TOKEN", "")
if not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        HF_TOKEN = ""

if HF_TOKEN:
    from huggingface_hub import login
    login(token=HF_TOKEN, add_to_git_credential=False)
    print("Authenticated with Hugging Face via HF_TOKEN.")
else:
    print("No HF_TOKEN found. Works for ungated models; add Kaggle Secret `HF_TOKEN` for gated Gemma repos.")


# %% === CELL 2: Configuration, Data Loading, Option-RAG Auto-Detect & 5-Fold Split ===
import csv
import gc
import json
import math
import random
import re
import sqlite3
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

# Choose Model Family #2 (all supported seamlessly by this notebook):
#   - "google/gemma-4-E4B-it"    (Fast, strong Bangla, ~5GB VRAM in 4-bit)
#   - "google/gemma-3-12b-it"    (Higher capacity 12B, ~8GB VRAM in 4-bit)
#   - "Qwen/Qwen3-VL-8B-Instruct" (Ungated backup with distinct vision encoder)
MODEL_ID = "google/gemma-4-E4B-it"
FOLD = 0
SEED = 100 + FOLD
USE_OPTION_RAG = True          # Auto-disabled cleanly if `bnwiki_rag.sqlite` is not attached
EXP_NAME = f"gemma4_e4b_rag_qlora_f{FOLD}"

# Training hyperparameters
EPOCHS = 3
GRAD_ACCUM = 16
LR = 1e-4
MIN_LR_RATIO = 0.05
WARMUP_RATIO = 0.08
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.05
MAX_GRAD_NORM = 1.0
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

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
    raise RuntimeError(f"Expected 1 competition dataset root, found {len(roots)}")
DATA_DIR = roots[0]

# Auto-detect Offline Bangla Wikipedia RAG SQLite DB (from Notebook 3)
rag_candidates = list(INPUT.rglob("bnwiki_rag.sqlite")) + list(OUTPUT.rglob("bnwiki_rag.sqlite"))
RAG_DB_PATH = rag_candidates[0] if (USE_OPTION_RAG and rag_candidates) else None
print(f"Option-RAG DB: {RAG_DB_PATH if RAG_DB_PATH else 'NOT ATTACHED (running vision-only)'}")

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
trn_rows = [r for r in all_train_rows if fold_by_id[r["id"]] != FOLD]
val_rows = [r for r in all_train_rows if fold_by_id[r["id"]] == FOLD]
print(f"EXP={EXP_NAME} | Train={len(trn_rows):,} | Val(Fold {FOLD})={len(val_rows):,} | Test={len(test_rows):,}")


# %% === CELL 3: Inline Offline Bangla Wikipedia Option-RAG Helper ===
TRIVIAL_OPTIONS = {
    "লাল", "নীল", "সবুজ", "হলুদ", "কালো", "সাদা", "কমলা", "বেগুনি", "গোলাপি", "ধূসর", "বাদামি", "সোনালি", "রুপালি",
    "হ্যাঁ", "না", "উপরে", "নিচে", "বামে", "ডানে", "সামনে", "পেছনে", "মাঝখানে",
    "উপরের সবগুলো", "কোনটিই নয়", "কোনোটিই নয়", "একটি", "দুইটি", "তিনটি", "চারটি", "পাঁচটি",
}
BN_STOPWORDS = {
    "এই", "এটি", "এগুলো", "কোন", "কী", "কি", "কে", "কোথায়", "কোথায়", "কত", "কবে", "কোনটি",
    "ছবিতে", "ছবির", "দৃশ্যটি", "ব্যক্তিটি", "লোকটি", "নারীটি", "সাথে", "হয়", "হয়", "আছে", "করা",
    "করে", "থেকে", "জন্য", "এবং", "বা", "ও", "এর", "একটি", "দেখা", "যাচ্ছে", "নামে", "পরিচিত",
}

def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[^\w\s\u0980-\u09FF-]", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()

def _is_entity_like_option(opt: str) -> bool:
    s = _norm(opt)
    if not s or s in TRIVIAL_OPTIONS or re.fullmatch(r"[\d\u09E6-\u09EF\s.-]+", s):
        return False
    return 1 <= len(s.split()) <= 5 and len(s) <= 45

class OfflineBnWikiRAG:
    def __init__(self, db_path):
        self.conn = sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True, check_same_thread=False)
        self.cur = self.conn.cursor()

    def lookup_option(self, opt: str, max_chars: int = 155):
        if not _is_entity_like_option(opt):
            return None
        norm_opt = _norm(opt)
        row = self.cur.execute(
            "SELECT title, lead FROM articles WHERE norm_title = ? LIMIT 1;", (norm_opt,)
        ).fetchone()
        if row:
            t, lead = row
            return t, (lead[:max_chars].rsplit(" ", 1)[0] if len(lead) > max_chars else lead)
        tokens = [t for t in norm_opt.split() if len(t) >= 2 and t not in BN_STOPWORDS][:4]
        if not tokens:
            return None
        q = " AND ".join(f'"{t}"' for t in tokens)
        try:
            row = self.cur.execute(
                """
                SELECT a.title, a.lead FROM articles_fts f
                JOIN articles a ON a.id = f.rowid
                WHERE articles_fts MATCH ? ORDER BY bm25(articles_fts, 10.0, 1.0) LIMIT 1;
                """,
                (f"title:({q})",),
            ).fetchone()
        except sqlite3.OperationalError:
            row = None
        if row:
            t, lead = row
            ot, tt = set(norm_opt.split()), set(_norm(t).split())
            if ot and len(ot & tt) / len(ot) >= 0.65:
                return t, (lead[:max_chars].rsplit(" ", 1)[0] if len(lead) > max_chars else lead)
        return None

    def retrieve_context(self, question_bn: str, options_5: list[str], max_total_chars: int = 700) -> str:
        if sum(_is_entity_like_option(o) for o in options_5) < 2:
            return ""
        snippets, used, total = [], set(), 0
        for opt in options_5:
            hit = self.lookup_option(opt, max_chars=150)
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


# %% === CELL 4: Download & Load Gemma Multimodal (4-bit NF4) + Attach QLoRA ===
import huggingface_hub.constants as _hf_const
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"
_hf_const.HF_HUB_OFFLINE = False
from huggingface_hub import snapshot_download

LOCAL_MODEL_DIR = snapshot_download(repo_id=MODEL_ID, token=HF_TOKEN or None, local_files_only=False)
print(f"Model cached at: {LOCAL_MODEL_DIR}")

USE_BF16 = torch.cuda.is_bf16_supported(including_emulation=False)
COMPUTE_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16

processor = AutoProcessor.from_pretrained(LOCAL_MODEL_DIR)
processor.tokenizer.padding_side = "left"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=COMPUTE_DTYPE,
    llm_int8_skip_modules=["vision_tower", "visual", "multi_modal_projector", "embed_vision", "lm_head"],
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

skip_substrings = ("vision_tower", "visual", "multi_modal_projector", "embed_vision", "lm_head", "audio")
target_leaf_names = set()
for full_name, module in model.named_modules():
    if isinstance(module, bnb.nn.Linear4bit):
        if any(s in full_name for s in skip_substrings):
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


# %% === CELL 5: Model-Agnostic Chat Prompt, Sanity Check & Training Loop ===
def load_image(row: dict, max_side_default: int, max_side_ocr: int) -> Image.Image:
    max_side = max_side_ocr if OCR_REGEX.search(row["question_bn"]) else max_side_default
    with Image.open(DATA_DIR / row["image"]) as f:
        img = ImageOps.exif_transpose(f).convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img

def apply_chat_template_safe(proc, messages):
    try:
        return proc.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return proc.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

def build_prompt_from_options(question_bn: str, options_5: list[str]) -> str:
    rag_ctx = RAG.retrieve_context(question_bn, options_5) if RAG is not None else ""
    options_str = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, options_5))
    text = (
        "ছবিটি মনোযোগ দিয়ে দেখে প্রশ্নটির সঠিক উত্তর বেছে নিন। "
        "ছবির লেখা, বস্তু ও প্রেক্ষাপট ভালোভাবে লক্ষ্য করুন। "
        "শুধু সঠিক উত্তরটির ইংরেজি অক্ষর (A, B, C, D বা E) লিখুন।\n"
        f"{rag_ctx}"
        f"প্রশ্ন: {question_bn}\n"
        f"{options_str}\n"
        "উত্তর:"
    )
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    return apply_chat_template_safe(processor, messages)

def forward_5way_logits(prompt: str, img: Image.Image) -> torch.Tensor:
    inputs = processor(
        text=[prompt], images=[img], padding=True, return_tensors="pt"
    ).to(device="cuda:0", dtype=COMPUTE_DTYPE)
    with torch.amp.autocast("cuda", dtype=COMPUTE_DTYPE):
        try:
            out = model(**inputs, logits_to_keep=1, use_cache=False)
        except TypeError:
            out = model(**inputs, use_cache=False)
    return out.logits[:, -1, :].index_select(1, OPTION_TOKEN_IDS).float()

@torch.inference_mode()
def evaluate_single_gpu(rows):
    model.eval()
    correct, total_loss = 0, 0.0
    cat_tot, cat_cor = Counter(), Counter()
    for idx, r in enumerate(rows):
        img = load_image(r, EVAL_MAX_SIDE_DEFAULT, EVAL_MAX_SIDE_OCR)
        logits = forward_5way_logits(build_prompt_from_options(r["question_bn"], r["options_bn"]), img)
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
    return correct / len(rows), total_loss / len(rows), {c: cat_cor[c] / cat_tot[c] for c in sorted(cat_tot)}

# 1-sample fast sanity check
model.train()
s0 = trn_rows[0]
_logits = forward_5way_logits(build_prompt_from_options(s0["question_bn"], s0["options_bn"]), load_image(s0, TRAIN_MAX_SIDE_DEFAULT, TRAIN_MAX_SIDE_OCR))
_loss = F.cross_entropy(_logits, torch.tensor([LETTERS.index(s0["answer"])], device="cuda:0"))
assert torch.isfinite(_loss), f"Non-finite sanity loss: {_loss}"
_loss.backward()
model.zero_grad(set_to_none=True)
print(f"Sanity check PASSED! loss={_loss.item():.4f} | peak_vram={torch.cuda.max_memory_allocated(0)/1024**3:.2f} GB")
torch.cuda.reset_peak_memory_stats(0)

trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
scaler = torch.amp.GradScaler("cuda", enabled=(not USE_BF16))

total_opt_steps = math.ceil(len(trn_rows) / GRAD_ACCUM) * EPOCHS
warmup_steps = max(1, int(total_opt_steps * WARMUP_RATIO))

def get_lr(step: int) -> float:
    if step < warmup_steps:
        return LR * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
    return LR * (MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * 0.5 * (1.0 + math.cos(math.pi * progress)))

provenance_log = {
    "exp_name": EXP_NAME,
    "model_id": MODEL_ID,
    "fold": FOLD,
    "seed": SEED,
    "use_option_rag": RAG is not None,
    "gpu": torch.cuda.get_device_name(0),
    "started_utc": datetime.now(timezone.utc).isoformat(),
    "epochs_history": [],
}

best_val_acc, opt_step = -1.0, 0
rng = random.Random(SEED)
train_start = time.monotonic()

for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_rows = list(trn_rows)
    rng.shuffle(epoch_rows)
    ep_loss, ep_correct, ep_t0 = 0.0, 0, time.monotonic()
    optimizer.zero_grad(set_to_none=True)

    for step_idx, row in enumerate(epoch_rows, start=1):
        orig_ans_idx = LETTERS.index(row["answer"])
        perm = list(range(5))
        rng.shuffle(perm)
        shuffled_opts = [row["options_bn"][p] for p in perm]
        new_target_idx = perm.index(orig_ans_idx)

        prompt = build_prompt_from_options(row["question_bn"], shuffled_opts)
        target = torch.tensor([new_target_idx], device="cuda:0")
        try:
            logits = forward_5way_logits(prompt, load_image(row, TRAIN_MAX_SIDE_DEFAULT, TRAIN_MAX_SIDE_OCR))
            loss = F.cross_entropy(logits, target, label_smoothing=LABEL_SMOOTHING) / GRAD_ACCUM
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); gc.collect()
            logits = forward_5way_logits(prompt, load_image(row, 512, 576))
            loss = F.cross_entropy(logits, target, label_smoothing=LABEL_SMOOTHING) / GRAD_ACCUM
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()

        ep_loss += loss.item() * GRAD_ACCUM
        ep_correct += int(int(logits.argmax(dim=-1).item()) == new_target_idx)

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
            print(
                f"[Ep {epoch}/{EPOCHS}] {step_idx:4d}/{len(epoch_rows)} | loss={ep_loss/step_idx:.4f} | "
                f"trn_acc={100*ep_correct/step_idx:.2f}% | {time.monotonic()-ep_t0:.0f}s",
                flush=True,
            )

    val_acc, val_loss, cat_accs = evaluate_single_gpu(val_rows)
    provenance_log["epochs_history"].append({
        "epoch": epoch, "val_acc": round(val_acc, 5), "val_loss": round(val_loss, 5),
        "val_cat_accs": {k: round(v, 5) for k, v in cat_accs.items()},
    })
    print(f">>> Epoch {epoch} | Val Acc (no-TTA): {val_acc*100:.2f}% | Loss: {val_loss:.4f}")
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ADAPTER_DIR)
        processor.save_pretrained(ADAPTER_DIR)
        print(f"    [SAVED NEW BEST ADAPTER] -> {ADAPTER_DIR}")

provenance_log["best_val_acc_no_tta"] = round(best_val_acc, 5)
provenance_log["total_train_sec"] = round(time.monotonic() - train_start, 1)
(OUTPUT / f"{EXP_NAME}_training_log.json").write_text(json.dumps(provenance_log, indent=2, ensure_ascii=False), encoding="utf-8")

del model, optimizer, scaler, trainable_params
gc.collect()
torch.cuda.empty_cache()


# %% === CELL 6: Dual-T4 Parallel TTA Inference with Best Adapter + Option-RAG ===
worker_code = r'''
import argparse
import csv
import gc
import json
import re
import sqlite3
import time
import unicodedata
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

    def lookup(self, opt: str, max_chars: int = 150):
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

    def retrieve(self, question_bn: str, options_5: list[str], max_total_chars: int = 700) -> str:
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

def load_image(data_dir: Path, row: dict, d_side: int, o_side: int) -> Image.Image:
    ms = o_side if OCR_REGEX.search(row["question_bn"]) else d_side
    with Image.open(data_dir / row["image"]) as f:
        img = ImageOps.exif_transpose(f).convert("RGB")
        img.thumbnail((ms, ms), Image.Resampling.LANCZOS)
    return img

def apply_template(proc, messages):
    try:
        return proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--rag-db", default="")
    p.add_argument("--rows-json", required=True)
    p.add_argument("--out-csv", required=True)
    p.add_argument("--shard-id", type=int, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-side-default", type=int, default=896)
    p.add_argument("--max-side-ocr", type=int, default=1024)
    p.add_argument("--tta-shifts", type=str, default="0,2")
    args = p.parse_args()

    rag = OfflineBnWikiRAG(args.rag_db) if args.rag_db else None
    all_rows = json.loads(Path(args.rows_json).read_text(encoding="utf-8"))
    rows = all_rows[args.shard_id :: args.num_shards]
    shifts = [int(x) for x in args.tta_shifts.split(",") if x.strip()]

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    processor = AutoProcessor.from_pretrained(args.adapter_dir)
    processor.tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
        llm_int8_skip_modules=["vision_tower", "visual", "multi_modal_projector", "embed_vision", "lm_head"],
    )
    base = AutoModelForImageTextToText.from_pretrained(
        args.model_dir, quantization_config=bnb_config, dtype=dtype,
        device_map={"": 0}, low_cpu_mem_usage=True, attn_implementation="sdpa",
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, args.adapter_dir, local_files_only=True).eval()
    gc.collect()
    torch.cuda.empty_cache()
    opt_ids = torch.tensor([processor.tokenizer.encode(l, add_special_tokens=False)[0] for l in LETTERS], device="cuda:0")

    @torch.inference_mode()
    def score_batch(b_rows, b_imgs, shift):
        prompts = []
        for r in b_rows:
            s_opts = [r["options_bn"][(j + shift) % 5] for j in range(5)]
            ctx = rag.retrieve(r["question_bn"], s_opts) if rag else ""
            opts_str = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, s_opts))
            txt = (
                "ছবিটি মনোযোগ দিয়ে দেখে প্রশ্নটির সঠিক উত্তর বেছে নিন। "
                "ছবির লেখা, বস্তু ও প্রেক্ষাপট ভালোভাবে লক্ষ্য করুন। "
                "শুধু সঠিক উত্তরটির ইংরেজি অক্ষর (A, B, C, D বা E) লিখুন।\n"
                f"{ctx}প্রশ্ন: {r['question_bn']}\n{opts_str}\nউত্তর:"
            )
            prompts.append(apply_template(processor, [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": txt}]}]))
        inputs = processor(text=prompts, images=b_imgs, padding=True, return_tensors="pt").to(device="cuda:0", dtype=dtype)
        with torch.amp.autocast("cuda", dtype=dtype):
            try:
                out = model(**inputs, logits_to_keep=1, use_cache=False)
            except TypeError:
                out = model(**inputs, use_cache=False)
        lp = F.log_softmax(out.logits[:, -1, :].index_select(1, opt_ids).float(), dim=-1)
        orig_lp = torch.empty_like(lp)
        for j in range(5):
            orig_lp[:, (j + shift) % 5] = lp[:, j]
        return orig_lp.cpu()

    data_dir = Path(args.data_dir)
    results, t0 = [], time.monotonic()
    for start in range(0, len(rows), args.batch_size):
        b_rows = rows[start : start + args.batch_size]
        b_imgs = [load_image(data_dir, r, args.max_side_default, args.max_side_ocr) for r in b_rows]
        try:
            agg_lp = sum(score_batch(b_rows, b_imgs, s) for s in shifts) / len(shifts)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); gc.collect()
            agg_lp = torch.cat([sum(score_batch([r], [load_image(data_dir, r, 672, 768)], s) for s in shifts) / len(shifts) for r in b_rows], dim=0)
        probs = F.softmax(agg_lp, dim=-1).tolist()
        for r, pr, lp in zip(b_rows, probs, agg_lp.tolist()):
            results.append([r["id"], LETTERS[max(range(5), key=lambda k: pr[k])], *pr, *lp])
        if start == 0 or len(results) % 150 < args.batch_size or len(results) == len(rows):
            print(f"[Shard {args.shard_id}] {len(results):,}/{len(rows):,} ({time.monotonic()-t0:.0f}s)", flush=True)

    with Path(args.out_csv).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "pred", "p_A", "p_B", "p_C", "p_D", "p_E", "lp_A", "lp_B", "lp_C", "lp_D", "lp_E"])
        w.writerows(results)

if __name__ == "__main__":
    main()
'''
Path("/kaggle/working/gemma_infer_worker.py").write_text(worker_code.strip() + "\n", encoding="utf-8")

def run_gemma_parallel(rows, tag: str):
    rows_json = OUTPUT / f"_tmp_{tag}_rows.json"
    rows_json.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    n_shards = max(1, torch.cuda.device_count())
    procs, csvs = [], []
    for sid in range(n_shards):
        oc = OUTPUT / f"_tmp_{tag}_shard{sid}.csv"
        csvs.append(oc)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(sid)
        procs.append(subprocess.Popen([
            sys.executable, "/kaggle/working/gemma_infer_worker.py",
            "--model-dir", str(LOCAL_MODEL_DIR), "--adapter-dir", str(ADAPTER_DIR),
            "--data-dir", str(DATA_DIR), "--rag-db", str(RAG_DB_PATH or ""),
            "--rows-json", str(rows_json), "--out-csv", str(oc),
            "--shard-id", str(sid), "--num-shards", str(n_shards),
            "--batch-size", str(EVAL_BATCH_SIZE),
            "--max-side-default", str(EVAL_MAX_SIDE_DEFAULT),
            "--max-side-ocr", str(EVAL_MAX_SIDE_OCR),
            "--tta-shifts", ",".join(map(str, TTA_SHIFTS)),
        ], env=env))
        if sid + 1 < n_shards:
            time.sleep(30)
    for sid, pr in enumerate(procs):
        if pr.wait() != 0:
            raise RuntimeError(f"Gemma shard {sid} failed")
    merged, header = {}, None
    for oc in csvs:
        with oc.open(newline="", encoding="utf-8") as f:
            rd = csv.reader(f); header = next(rd)
            for row in rd:
                merged[row[0]] = row
    final_csv = OUTPUT / f"{EXP_NAME}_{tag}_probs.csv"
    with final_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header)
        for r in rows:
            w.writerow(merged[r["id"]])
    return merged, final_csv


# %% === CELL 7: Post-TTA OOF Evaluation & Test Submission ===
oof_preds, oof_csv = run_gemma_parallel(val_rows, f"oof_f{FOLD}")
oof_acc = sum(oof_preds[r["id"]][1] == r["answer"] for r in val_rows) / len(val_rows)
print(f"\n=== {EXP_NAME} FINAL POST-TTA FOLD {FOLD} OOF: {oof_acc*100:.2f}% ===")

provenance_log["best_val_acc_tta"] = round(oof_acc, 5)
(OUTPUT / f"{EXP_NAME}_training_log.json").write_text(json.dumps(provenance_log, indent=2, ensure_ascii=False), encoding="utf-8")

test_by_id = {r["id"]: r for r in test_rows}
ordered_test = [test_by_id[i] for i in submission_ids]
test_preds, test_csv = run_gemma_parallel(ordered_test, "test")

with (OUTPUT / "submission.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["id", "answer"])
    for item_id in submission_ids:
        w.writerow([item_id, test_preds[item_id][1]])
print(f"Saved submission.csv + {oof_csv.name} + {test_csv.name} + {ADAPTER_DIR.name}")
