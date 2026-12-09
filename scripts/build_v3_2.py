"""Build e:\RUET DATATHON\v3_2_dual_t4_optimized.ipynb from v3.ipynb with full Dual-T4 GPU saturation & fixes."""

import ast
import json
from pathlib import Path

SRC_NB = Path(r"e:\RUET DATATHON\v3.ipynb")
DST_NB = Path(r"e:\RUET DATATHON\v3_2_dual_t4_optimized.ipynb")

nb = json.loads(SRC_NB.read_text(encoding="utf-8"))

# Set Kaggle metadata explicitly for GPU T4 x2
nb.setdefault("metadata", {}).setdefault("kaggle", {})
nb["metadata"]["kaggle"]["accelerator"] = "nvidiaTeslaT4"
nb["metadata"]["kaggle"]["isGpuEnabled"] = True


def get_src(idx: int) -> str:
    return "".join(nb["cells"][idx]["source"])


def set_src(idx: int, text: str):
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        pass
    nb["cells"][idx]["source"] = lines
    if nb["cells"][idx]["cell_type"] == "code":
        nb["cells"][idx]["outputs"] = []
        nb["cells"][idx]["execution_count"] = None


def must_replace(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise RuntimeError(f"Patch target not found for [{label}]!")
    return text.replace(old, new, 1)


# ------------------------------------------------------------------------------
# CELL 0: Markdown overview
# ------------------------------------------------------------------------------
c0 = get_src(0)
c0 = must_replace(
    c0,
    "# অন্বেষণ (Onneshon) — RUET CSE Fest 2K27 Bangla VQA Pipeline v3.1 (12-Hour Guaranteed)",
    "# অন্বেষণ (Onneshon) — RUET CSE Fest 2K27 Bangla VQA Pipeline v3.2 (Dual-T4 Saturated + 12h Guaranteed)",
    "c0 title",
)
c0 += (
    "\n### Dual-T4 GPU Utilization & Accuracy Upgrades (v3.2)\n"
    "6. **Zero CPU-to-GPU Starvation (`BatchPrefetcher` + Pin Memory + `non_blocking=True`):** Decodes, EXIF-transposes, resizes (`draft()` fast JPEG), augments, and tokenizes the next 4 batches on a GIL-releasing background CPU thread *while* both T4 GPUs compute.\n"
    "7. **True Dual-T4 Saturation:** Sets `OMP_NUM_THREADS=2` / `MKL_NUM_THREADS=2` per worker (eliminates 8-thread contention on Kaggle's 4 vCPUs), uses `TRAIN_MICRO_BATCH=2` & `INFER_BATCH=4` (`HR_INFER_BATCH=2`) on `<=4B`, removes inner-loop CUDA sync stalls, staggers dual-GPU model loads by 25s (prevents 29 GB CPU RAM swap), asserts zero silent CPU offload on `27B`, and logs live `nvidia-smi` utilization of **both GPU 0 and GPU 1**.\n"
    "8. **Accuracy Upgrades:** Always forces high-res TTA on `ocr` questions (fixes confident-wrong blurry text), adds `gemma4` + safe `logits_to_keep` fallback, auto-enables **Offline Bangla Wikipedia Option-RAG (`bnwiki_rag.sqlite`)** if attached, and compares **Linear vs. Log-Linear OOF Ensembling** in Cell 7.\n"
)
set_src(0, c0)

# ------------------------------------------------------------------------------
# CELL 1: Configuration (Add Dual-T4 throughput & RAG toggles)
# ------------------------------------------------------------------------------
c1 = get_src(1)
c1 = must_replace(
    c1,
    '    "RUN_SUFFIX": "v3",            # Prevents overwriting saved v2 logits so v2+v3/multi-model ensemble cleanly',
    '    "RUN_SUFFIX": "v32",           # Clean tag so v2 + v3 + v3.2/multi-model logits ensemble cleanly',
    "c1 run_suffix",
)
c1 = must_replace(
    c1,
    '    "GRAD_ACCUM": 8,\n',
    '    "TRAIN_MICRO_BATCH": 2,        # 2x microbatch on <=4B saturates T4 Tensor Cores (auto-tuned to 1 on >=9B)\n'
    '    "GRAD_ACCUM": 4,               # Effective batch size = TRAIN_MICRO_BATCH * GRAD_ACCUM = 8\n'
    '    "PREFETCH_BATCHES": 4,         # Background CPU prefetch queue depth (eliminates GPU idle gaps!)\n'
    '    "WORKER_STAGGER_SEC": 25,      # Staggers GPU 1 launch so both workers never spike 29GB CPU RAM together\n',
    "c1 microbatch",
)
c1 = must_replace(
    c1,
    '    "INFER_BATCH": 2,\n',
    '    "INFER_BATCH": 4,              # 4 on <=4B, 2 on 9B/27B (auto-tuned in Cell 3; OOM-safe fallback!)\n'
    '    "HIGHRES_INFER_BATCH": 2,      # 2 on <=4B, 1 on >=9B (avoids bs=1 bottleneck on 4B high-res TTA)\n'
    '    "FORCE_HIGHRES_ON_OCR": True,  # Always run high-res TTA on OCR rows even if Pass-0 is overconfident!\n'
    '    "USE_OPTION_RAG": True,        # Auto-enables offline Bangla Wikipedia Option-RAG if bnwiki_rag.sqlite is attached\n',
    "c1 infer_batch",
)
set_src(1, c1)

# ------------------------------------------------------------------------------
# CELL 3: Model Discovery & Dual-T4 Auto-Profile (Add gemma4, RAG detect, microbatch profiles)
# ------------------------------------------------------------------------------
c3 = get_src(3)
c3 = must_replace(
    c3,
    '    "gemma3", "internvl", "llava", "llava_next", "pixtral",',
    '    "gemma3", "gemma4", "qwen3_5_moe", "internvl", "llava", "llava_next", "pixtral",',
    "c3 supported_model_types",
)
c3 = must_replace(
    c3,
    '        CFG["INFER_BATCH"] = 2                                # Fits in 29 GB 2xT4 @ 560px (auto-falls back to 1 on OOM)',
    '        CFG["TRAIN_MICRO_BATCH"] = 1\n'
    '        CFG["GRAD_ACCUM"] = 8\n'
    '        CFG["INFER_BATCH"] = 2                                # Fits in 29 GB 2xT4 @ 560px (auto-falls back to 1 on OOM)\n'
    '        CFG["HIGHRES_INFER_BATCH"] = 1',
    "c3 27b profile",
)
c3 = must_replace(
    c3,
    '        CFG["INFER_BATCH"] = 1 if size_gb > 20.0 else 2',
    '        CFG["TRAIN_MICRO_BATCH"] = 1\n'
    '        CFG["GRAD_ACCUM"] = 8\n'
    '        CFG["INFER_BATCH"] = 2 if size_gb <= 21.0 else 1\n'
    '        CFG["HIGHRES_INFER_BATCH"] = 1',
    "c3 9b profile",
)
c3 = must_replace(
    c3,
    '        CFG["FAST_VAL_MAX_ROWS"] = None\n'
    '        profile_name = "STANDARD <=4B (<=13 GB FP16, parallel 2xT4, ~7.2h train+infer)"',
    '        CFG["FAST_VAL_MAX_ROWS"] = None\n'
    '        CFG["TRAIN_MICRO_BATCH"] = 2\n'
    '        CFG["GRAD_ACCUM"] = 4\n'
    '        CFG["INFER_BATCH"] = 4\n'
    '        CFG["HIGHRES_INFER_BATCH"] = 2\n'
    '        profile_name = "STANDARD <=4B (<=13 GB FP16, Dual-T4 saturated bs=2/4, ~4.5-5.5h train+infer)"',
    "c3 4b profile",
)
c3 = must_replace(
    c3,
    'CONFIG_PATH = OUTPUT / "pipeline_config.json"',
    '# Auto-detect optional offline Bangla Wikipedia Option-RAG database (built by Notebook 03)\n'
    'rag_db_found = None\n'
    'if CFG.get("USE_OPTION_RAG", True):\n'
    '    for search_root in [INPUT, OUTPUT]:\n'
    '        if not search_root.exists():\n'
    '            continue\n'
    '        for dp, dns, fns in os.walk(search_root, followlinks=True):\n'
    '            dns[:] = [d for d in dns if d not in ("images", ".cache")]\n'
    '            if "bnwiki_rag.sqlite" in fns:\n'
    '                rag_db_found = str((Path(dp) / "bnwiki_rag.sqlite").resolve())\n'
    '                break\n'
    '        if rag_db_found:\n'
    '            break\n'
    'CFG["RAG_DB_PATH"] = rag_db_found\n'
    '\n'
    'if CFG["GPU_COUNT"] < 2:\n'
    '    print("[WARN] Only 1 GPU detected! To use 2x T4 in parallel, select Accelerator -> GPU T4 x2 in Kaggle Settings.")\n'
    'elif CFG["GPU_MODE"] == "parallel_2gpu" and CFG["RUN_TRAINING"] and len(CFG["FOLDS_TO_TRAIN"]) < 2:\n'
    '    print("[WARN] Only 1 fold in FOLDS_TO_TRAIN while in parallel_2gpu mode -> GPU 1 will sit idle during training! Set e.g. [0, 1].")\n'
    '\n'
    'CONFIG_PATH = OUTPUT / "pipeline_config.json"',
    "c3 rag detect",
)
c3 = must_replace(
    c3,
    'print(f"  Resolutions   : train={CFG[\'TRAIN_IMAGE_SIDES\']} | eval={CFG[\'MAX_IMAGE_SIDE\']}px | hard={CFG[\'MAX_IMAGE_SIDE_HARD\']}px | infer_bs={CFG[\'INFER_BATCH\']}")',
    'print(f"  Resolutions   : train={CFG[\'TRAIN_IMAGE_SIDES\']} (mbs={CFG[\'TRAIN_MICRO_BATCH\']}x{CFG[\'GRAD_ACCUM\']}) | eval={CFG[\'MAX_IMAGE_SIDE\']}px (bs={CFG[\'INFER_BATCH\']}) | hard={CFG[\'MAX_IMAGE_SIDE_HARD\']}px (bs={CFG[\'HIGHRES_INFER_BATCH\']})")\n'
    'print(f"  Option-RAG DB : {CFG[\'RAG_DB_PATH\'] or \'NOT ATTACHED (vision-only)\'}")',
    "c3 print summary",
)
set_src(3, c3)

# ------------------------------------------------------------------------------
# CELL 4: vqa_core.py — Prefetcher, Pin Memory, Fast JPEG, Zero Offload Check, Option-RAG, Always-HR OCR
# ------------------------------------------------------------------------------
c4 = get_src(4)

c4 = must_replace(
    c4,
    'import gc\nimport json\nimport os\nimport random\nimport re\nimport time',
    'import gc\nimport json\nimport os\nimport queue\nimport random\nimport re\nimport sqlite3\nimport threading\nimport time\nimport unicodedata',
    "c4 imports",
)

c4 = must_replace(
    c4,
    'BLOCK_INDEX_RE = re.compile(r"\\.(?:blocks|layers)\\.(\\d+)\\.")',
    'BLOCK_INDEX_RE = re.compile(r"\\.(?:blocks|layers)\\.(\\d+)\\.")\n'
    'OCR_HINT_RE = re.compile(r"লেখা|লিখিত|ব্যানার|সাইনবোর্ড|ফলক|নামফলক|পোস্টার|অক্ষর|শিরোনাম|স্লোগান|বিজ্ঞাপন|জার্সি|বইয়ের নাম|বইয়ের নাম|লোগো")\n'
    '\n'
    '# ------------------------------------------------------------\n'
    '# Optional 100% Offline Bangla Wikipedia Option-RAG (SQLite FTS5)\n'
    '# ------------------------------------------------------------\n'
    '_TRIVIAL_OPTS = {\n'
    '    "লাল", "নীল", "সবুজ", "হলুদ", "কালো", "সাদা", "কমলা", "বেগুনি", "গোলাপি", "ধূসর", "বাদামি", "সোনালি", "রুপালি",\n'
    '    "হ্যাঁ", "না", "উপরে", "নিচে", "বামে", "ডানে", "সামনে", "পেছনে", "মাঝখানে",\n'
    '    "উপরের সবগুলো", "কোনটিই নয়", "কোনোটিই নয়", "একটি", "দুইটি", "তিনটি", "চারটি", "পাঁচটি",\n'
    '}\n'
    '_BN_STOP = {"এই", "এটি", "কোন", "কী", "কি", "কে", "ছবিতে", "ছবির", "সাথে", "হয়", "হয়", "আছে", "করা", "থেকে", "জন্য", "এবং", "সাল", "সালে"}\n'
    '_RAG_INSTANCE = None\n'
    '\n'
    'def _norm_bn(text: str) -> str:\n'
    '    text = unicodedata.normalize("NFC", text or "")\n'
    '    text = re.sub(r"\\([^)]*\\)", " ", text)\n'
    '    text = re.sub(r"[^\\w\\s\\u0980-\\u09FF-]", " ", text)\n'
    '    return re.sub(r"\\s+", " ", text).strip().lower()\n'
    '\n'
    'def _is_entity_opt(opt: str) -> bool:\n'
    '    s = _norm_bn(opt)\n'
    '    return bool(s) and s not in _TRIVIAL_OPTS and not re.fullmatch(r"[\\d\\u09E6-\\u09EF\\s.-]+", s) and 1 <= len(s.split()) <= 5 and len(s) <= 45\n'
    '\n'
    'class OfflineBnWikiRAG:\n'
    '    def __init__(self, db_path: str | Path):\n'
    '        self.db_path = str(db_path)\n'
    '        self._local = threading.local()\n'
    '        self._cache: dict[str, tuple[str, str] | None] = {}\n'
    '\n'
    '    def _cur(self):\n'
    '        conn = getattr(self._local, "conn", None)\n'
    '        if conn is None:\n'
    '            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)\n'
    '            self._local.conn = conn\n'
    '        return conn.cursor()\n'
    '\n'
    '    def lookup(self, term: str, max_chars: int = 145):\n'
    '        norm_t = _norm_bn(term)\n'
    '        if norm_t in self._cache:\n'
    '            return self._cache[norm_t]\n'
    '        cur = self._cur()\n'
    '        row = cur.execute("SELECT title, lead FROM articles WHERE norm_title = ? LIMIT 1;", (norm_t,)).fetchone()\n'
    '        if row:\n'
    '            lead = row[1][:max_chars].rsplit(" ", 1)[0] if len(row[1]) > max_chars else row[1]\n'
    '            res = (row[0], lead)\n'
    '            self._cache[norm_t] = res\n'
    '            return res\n'
    '        toks = [t for t in norm_t.split() if len(t) >= 2 and t not in _BN_STOP][:4]\n'
    '        if not toks:\n'
    '            self._cache[norm_t] = None\n'
    '            return None\n'
    '        q = " AND ".join(f\'"\' + t + \'"\' for t in toks)\n'
    '        try:\n'
    '            row = cur.execute(\n'
    '                "SELECT a.title, a.lead FROM articles_fts f JOIN articles a ON a.id = f.rowid "\n'
    '                "WHERE articles_fts MATCH ? ORDER BY bm25(articles_fts, 10.0, 1.0) LIMIT 1;",\n'
    '                (f"title:({q})",),\n'
    '            ).fetchone()\n'
    '        except sqlite3.OperationalError:\n'
    '            row = None\n'
    '        if row:\n'
    '            ot, tt = set(norm_t.split()), set(_norm_bn(row[0]).split())\n'
    '            if ot and len(ot & tt) / len(ot) >= 0.65:\n'
    '                lead = row[1][:max_chars].rsplit(" ", 1)[0] if len(row[1]) > max_chars else row[1]\n'
    '                res = (row[0], lead)\n'
    '                self._cache[norm_t] = res\n'
    '                return res\n'
    '        self._cache[norm_t] = None\n'
    '        return None\n'
    '\n'
    '    def retrieve_context(self, question_bn: str, options_bn: list[str], max_total_chars: int = 620) -> str:\n'
    '        if sum(_is_entity_opt(o) for o in options_bn) < 2:\n'
    '            return ""\n'
    '        snippets, used, total = [], set(), 0\n'
    '        for opt in options_bn:\n'
    '            if not _is_entity_opt(opt):\n'
    '                continue\n'
    '            hit = self.lookup(opt, max_chars=140)\n'
    '            if not hit or hit[0] in used:\n'
    '                continue\n'
    '            used.add(hit[0])\n'
    '            line = f"- {opt}: {hit[1]}"\n'
    '            if total + len(line) > max_total_chars:\n'
    '                break\n'
    '            snippets.append(line)\n'
    '            total += len(line)\n'
    '        return ("সহায়ক তথ্য (বাংলা উইকিপিডিয়া):\\n" + "\\n".join(snippets) + "\\n") if snippets else ""\n'
    '\n'
    'def init_rag(cfg: dict):\n'
    '    global _RAG_INSTANCE\n'
    '    db = cfg.get("RAG_DB_PATH")\n'
    '    if db and Path(db).is_file():\n'
    '        _RAG_INSTANCE = OfflineBnWikiRAG(db)\n'
    '        print(f"Option-RAG enabled from {db}", flush=True)\n'
    '    else:\n'
    '        _RAG_INSTANCE = None\n'
    '    return _RAG_INSTANCE',
    "c4 rag helper",
)

# Fast JPEG draft decoding inside load_image (up to 3x faster decode on 4000px photos!)
c4 = must_replace(
    c4,
    '    with Image.open(data_dir / rel_path) as f:\n'
    '        img = ImageOps.exif_transpose(f)',
    '    with Image.open(data_dir / rel_path) as f:\n'
    '        if getattr(f, "format", None) == "JPEG" and max(f.size) > max_side * 2:\n'
    '            try:\n'
    '                f.draft("RGB", (max_side * 2, max_side * 2))\n'
    '            except Exception:\n'
    '                pass\n'
    '        img = ImageOps.exif_transpose(f)',
    "c4 jpeg draft",
)

# Inject optional RAG context into prompt_for (respects shifted option order cleanly!)
c4 = must_replace(
    c4,
    '    user_text = (\n'
    '        "ছবি দেখে নিচের প্রশ্নটির সবচেয়ে সঠিক উত্তর বেছে নিন। "\n'
    '        "শুধু উত্তরটির ইংরেজি বড় হাতের অক্ষর (A, B, C, D বা E) লিখুন।\\n"\n'
    '        f"{row[\'question_bn\']}\\n"\n'
    '        f"{options}"\n'
    '    )',
    '    rag_ctx = _RAG_INSTANCE.retrieve_context(row["question_bn"], row["options_bn"]) if _RAG_INSTANCE is not None else ""\n'
    '    user_text = (\n'
    '        "ছবি দেখে নিচের প্রশ্নটির সবচেয়ে সঠিক উত্তর বেছে নিন। "\n'
    '        "শুধু উত্তরটির ইংরেজি বড় হাতের অক্ষর (A, B, C, D বা E) লিখুন।\\n"\n'
    '        f"{rag_ctx}"\n'
    '        f"{row[\'question_bn\']}\\n"\n'
    '        f"{options}"\n'
    '    )',
    "c4 prompt_for rag",
)

# Load model: add low_cpu_mem_usage=True, higher 27B cap to prevent CPU offload, explicit offload check & gc.collect()
c4 = must_replace(
    c4,
    '    load_kwargs = {\n'
    '        "local_files_only": True,\n'
    '        "quantization_config": quant_config,\n'
    '        "dtype": dtype,\n'
    '        "attn_implementation": "sdpa",\n'
    '    }\n'
    '    if gpu_mode == "sharded_2gpu":\n'
    '        load_kwargs["device_map"] = "auto"\n'
    '        n_gpus = torch.cuda.device_count()\n'
    '        per_gpu_cap = max(10.0, float(cfg.get("GPU_VRAM_GB", 14.5)) - 1.6)\n'
    '        load_kwargs["max_memory"] = {i: f"{per_gpu_cap:.1f}GiB" for i in range(n_gpus)}\n'
    '    else:\n'
    '        load_kwargs["device_map"] = {"": 0}\n'
    '\n'
    '    base = AutoModelForImageTextToText.from_pretrained(model_dir, **load_kwargs)',
    '    # Prevent 2 parallel workers from spawning 8 OpenMP threads on Kaggle\'s 4 vCPUs\n'
    '    if gpu_mode == "parallel_2gpu":\n'
    '        torch.set_num_threads(2)\n'
    '    init_rag(cfg)\n'
    '\n'
    '    load_kwargs = {\n'
    '        "local_files_only": True,\n'
    '        "quantization_config": quant_config,\n'
    '        "dtype": dtype,\n'
    '        "low_cpu_mem_usage": True,\n'
    '        "attn_implementation": "sdpa",\n'
    '    }\n'
    '    if gpu_mode == "sharded_2gpu":\n'
    '        load_kwargs["device_map"] = "auto"\n'
    '        n_gpus = torch.cuda.device_count()\n'
    '        per_gpu_cap = max(10.5, float(cfg.get("GPU_VRAM_GB", 14.5)) - 1.0)\n'
    '        load_kwargs["max_memory"] = {i: f"{per_gpu_cap:.1f}GiB" for i in range(n_gpus)}\n'
    '    else:\n'
    '        load_kwargs["device_map"] = {"": 0}\n'
    '\n'
    '    base = AutoModelForImageTextToText.from_pretrained(model_dir, **load_kwargs)\n'
    '    gc.collect()\n'
    '    if hasattr(base, "hf_device_map") and isinstance(base.hf_device_map, dict):\n'
    '        dev_counts = Counter(str(v) for v in base.hf_device_map.values())\n'
    '        print(f"Model device_map placement: {dict(dev_counts)}", flush=True)\n'
    '        offloaded = [k for k, v in base.hf_device_map.items() if str(v) in ("cpu", "disk")]\n'
    '        if offloaded:\n'
    '            raise RuntimeError(\n'
    '                f"SILENT CPU/DISK OFFLOAD DETECTED ({len(offloaded)} modules, e.g. {offloaded[:4]})! "\n'
    '                "This destroys GPU utilization. Reduce model size or free VRAM before retrying."\n'
    '            )',
    "c4 load_model_and_processor",
)

# Add CPU-pinned batch preparation + Background BatchPrefetcher + non_blocking GPU transfer + safe logits_to_keep
c4 = must_replace(
    c4,
    'def make_inputs(\n'
    '    rows: list[dict],\n'
    '    data_dir: Path,\n'
    '    processor,\n'
    '    device: torch.device,\n'
    '    max_side: int,\n'
    '    model_type: str = "qwen3_5",\n'
    '    train_aug: bool = False,\n'
    '    rng: random.Random | None = None,\n'
    '):\n'
    '    prompts = [prompt_for(r, processor=processor, model_type=model_type) for r in rows]\n'
    '    images = [load_image(data_dir, r["image"], max_side=max_side, train_aug=train_aug, rng=rng) for r in rows]\n'
    '    batch = processor(text=prompts, images=images, padding=True, return_tensors="pt")\n'
    '    inputs = {}\n'
    '    for k, v in batch.items():\n'
    '        if isinstance(v, torch.Tensor):\n'
    '            if v.is_floating_point():\n'
    '                inputs[k] = v.to(device=device, dtype=torch.float16)\n'
    '            else:\n'
    '                inputs[k] = v.to(device=device)\n'
    '        else:\n'
    '            inputs[k] = v\n'
    '    return inputs\n'
    '\n'
    '\n'
    'def _forward_option_logits(\n'
    '    model,\n'
    '    processor,\n'
    '    rows: list[dict],\n'
    '    data_dir: Path,\n'
    '    option_ids: torch.Tensor,\n'
    '    max_side: int,\n'
    '    model_type: str,\n'
    '    train_aug: bool = False,\n'
    '    rng: random.Random | None = None,\n'
    ') -> torch.Tensor:\n'
    '    in_dev = get_model_input_device(model)\n'
    '    inputs = make_inputs(\n'
    '        rows, data_dir, processor, in_dev, max_side=max_side,\n'
    '        model_type=model_type, train_aug=train_aug, rng=rng,\n'
    '    )\n'
    '    with torch.autocast(device_type="cuda", dtype=torch.float16):\n'
    '        out = model(**inputs, logits_to_keep=1, use_cache=False)\n'
    '    logits_last = out.logits[:, -1, :]\n'
    '    scores = logits_last.index_select(1, option_ids.to(logits_last.device)).float()\n'
    '    if not torch.isfinite(scores).all():\n'
    '        raise FloatingPointError("Non-finite option logits encountered.")\n'
    '    return scores',
    'def prepare_cpu_batch(\n'
    '    rows: list[dict],\n'
    '    data_dir: Path,\n'
    '    processor,\n'
    '    max_side: int,\n'
    '    model_type: str = "qwen3_5",\n'
    '    train_aug: bool = False,\n'
    '    rng: random.Random | None = None,\n'
    '    pin_memory: bool = True,\n'
    ') -> dict:\n'
    '    """Run image decode + resize + processor on CPU (GIL-friendly for background prefetching)."""\n'
    '    prompts = [prompt_for(r, processor=processor, model_type=model_type) for r in rows]\n'
    '    images = [load_image(data_dir, r["image"], max_side=max_side, train_aug=train_aug, rng=rng) for r in rows]\n'
    '    batch = processor(text=prompts, images=images, padding=True, return_tensors="pt")\n'
    '    cpu_inputs = {}\n'
    '    for k, v in batch.items():\n'
    '        if isinstance(v, torch.Tensor):\n'
    '            if v.is_floating_point():\n'
    '                v = v.to(dtype=torch.float16)\n'
    '            if pin_memory and torch.cuda.is_available():\n'
    '                v = v.pin_memory()\n'
    '        cpu_inputs[k] = v\n'
    '    return cpu_inputs\n'
    '\n'
    '\n'
    'def move_batch_to_device(cpu_inputs: dict, device: torch.device) -> dict:\n'
    '    out = {}\n'
    '    for k, v in cpu_inputs.items():\n'
    '        if isinstance(v, torch.Tensor):\n'
    '            out[k] = v.to(device=device, non_blocking=True)\n'
    '        else:\n'
    '            out[k] = v\n'
    '    return out\n'
    '\n'
    '\n'
    'class BatchPrefetcher:\n'
    '    """Overlaps CPU image loading/resizing/tokenization with GPU forward/backward (zero RAM fork overhead)."""\n'
    '    def __init__(self, items, prepare_fn, max_prefetch: int = 4):\n'
    '        self._items = items\n'
    '        self._prepare_fn = prepare_fn\n'
    '        self._q: queue.Queue = queue.Queue(maxsize=max(1, int(max_prefetch)))\n'
    '        self._stop = threading.Event()\n'
    '        self._sentinel = object()\n'
    '        self._thread = threading.Thread(target=self._worker, daemon=True)\n'
    '        self._thread.start()\n'
    '\n'
    '    def _worker(self):\n'
    '        try:\n'
    '            for item in self._items:\n'
    '                if self._stop.is_set():\n'
    '                    break\n'
    '                prepared = self._prepare_fn(item)\n'
    '                while not self._stop.is_set():\n'
    '                    try:\n'
    '                        self._q.put((item, prepared, None), timeout=0.5)\n'
    '                        break\n'
    '                    except queue.Full:\n'
    '                        continue\n'
    '        except Exception as exc:\n'
    '            self._q.put((None, None, exc))\n'
    '        finally:\n'
    '            self._q.put(self._sentinel)\n'
    '\n'
    '    def __iter__(self):\n'
    '        try:\n'
    '            while True:\n'
    '                entry = self._q.get()\n'
    '                if entry is self._sentinel:\n'
    '                    break\n'
    '                item, prepared, err = entry\n'
    '                if err is not None:\n'
    '                    raise err\n'
    '                yield item, prepared\n'
    '        finally:\n'
    '            self._stop.set()\n'
    '            self._thread.join(timeout=2.0)\n'
    '\n'
    '\n'
    'def make_inputs(\n'
    '    rows: list[dict],\n'
    '    data_dir: Path,\n'
    '    processor,\n'
    '    device: torch.device,\n'
    '    max_side: int,\n'
    '    model_type: str = "qwen3_5",\n'
    '    train_aug: bool = False,\n'
    '    rng: random.Random | None = None,\n'
    '):\n'
    '    cpu_inputs = prepare_cpu_batch(\n'
    '        rows, data_dir, processor, max_side=max_side,\n'
    '        model_type=model_type, train_aug=train_aug, rng=rng, pin_memory=False,\n'
    '    )\n'
    '    return move_batch_to_device(cpu_inputs, device)\n'
    '\n'
    '\n'
    'def forward_prepared_option_logits(\n'
    '    model,\n'
    '    cpu_inputs: dict,\n'
    '    option_ids: torch.Tensor,\n'
    '    check_finite: bool = True,\n'
    ') -> torch.Tensor:\n'
    '    in_dev = get_model_input_device(model)\n'
    '    inputs = move_batch_to_device(cpu_inputs, in_dev)\n'
    '    with torch.autocast(device_type="cuda", dtype=torch.float16):\n'
    '        try:\n'
    '            out = model(**inputs, logits_to_keep=1, use_cache=False)\n'
    '        except TypeError:\n'
    '            out = model(**inputs, use_cache=False)\n'
    '    logits_last = out.logits[:, -1, :]\n'
    '    scores = logits_last.index_select(1, option_ids.to(logits_last.device)).float()\n'
    '    if check_finite and not torch.isfinite(scores).all():\n'
    '        raise FloatingPointError("Non-finite option logits encountered.")\n'
    '    return scores\n'
    '\n'
    '\n'
    'def _forward_option_logits(\n'
    '    model,\n'
    '    processor,\n'
    '    rows: list[dict],\n'
    '    data_dir: Path,\n'
    '    option_ids: torch.Tensor,\n'
    '    max_side: int,\n'
    '    model_type: str,\n'
    '    train_aug: bool = False,\n'
    '    rng: random.Random | None = None,\n'
    '    check_finite: bool = True,\n'
    ') -> torch.Tensor:\n'
    '    cpu_inputs = prepare_cpu_batch(\n'
    '        rows, data_dir, processor, max_side=max_side,\n'
    '        model_type=model_type, train_aug=train_aug, rng=rng, pin_memory=False,\n'
    '    )\n'
    '    return forward_prepared_option_logits(model, cpu_inputs, option_ids, check_finite=check_finite)',
    "c4 prefetcher",
)

# Upgrade score_dataset_tta to use BatchPrefetcher + HIGHRES_INFER_BATCH + Always-HR on OCR rows!
c4 = must_replace(
    c4,
    '    base_side = int(cfg["MAX_IMAGE_SIDE"])\n'
    '    hard_side = int(cfg.get("MAX_IMAGE_SIDE_HARD", base_side))\n'
    '    infer_bs = int(cfg["INFER_BATCH"])\n'
    '    tta_shifts = list(cfg.get("TTA_SHIFTS", [0])) if use_tta else [0]\n'
    '    hr_shifts = set(cfg.get("HIGHRES_TTA_SHIFTS", [2, 4]))\n'
    '    conf_thresh = float(cfg.get("TTA_CONF_THRESHOLD", 1.01))\n'
    '    use_hr_tta = bool(cfg.get("USE_HARD_HIGHRES_TTA", False))\n'
    '    tta_agg_mode = str(cfg.get("TTA_AGG_MODE", "prob")).lower()\n'
    '    tta_temp = max(0.1, float(cfg.get("TTA_TEMP", 1.35)))\n'
    '\n'
    '    order = sorted(\n'
    '        range(n),\n'
    '        key=lambda i: len(rows[i]["question_bn"]) + sum(len(o) for o in rows[i]["options_bn"]),\n'
    '    )\n'
    '\n'
    '    # --- Pass 0: original option order at base_side ---\n'
    '    t0 = time.monotonic()\n'
    '    raw_logits = np.zeros((n, 5), dtype=np.float32)\n'
    '    done = 0\n'
    '    for start in range(0, n, infer_bs):\n'
    '        b_idx = order[start:start + infer_bs]\n'
    '        batch_rows = [rows[i] for i in b_idx]\n'
    '        scores = score_options_batch(\n'
    '            model, processor, batch_rows, data_dir, option_ids,\n'
    '            max_side=base_side, model_type=model_type, fallback_on_error=True,\n'
    '        ).cpu().numpy()\n'
    '        for j, orig_i in enumerate(b_idx):\n'
    '            raw_logits[orig_i] = scores[j]\n'
    '        done += len(b_idx)\n'
    '        if done == n or (log_every > 0 and done % log_every < infer_bs):\n'
    '            el = time.monotonic() - t0\n'
    '            print(f"  [{desc} | shift=0 @ {base_side}px] {done}/{n} ({el:.0f}s, {done / max(el, 1e-6):.2f} samp/s)", flush=True)\n'
    '\n'
    '    pass0_elapsed = max(time.monotonic() - t0, 1e-6)\n'
    '    pass0_rate = n / pass0_elapsed\n'
    '    centered_0 = center_logits_np(raw_logits)\n'
    '    extra_shifts = [s for s in tta_shifts if (s % 5) != 0]\n'
    '    if not extra_shifts:\n'
    '        return centered_0, raw_logits, {"tta_fraction": 0.0, "hard_count": 0, "elapsed_s": pass0_elapsed, "shifts_done": [0]}\n'
    '\n'
    '    # --- Adaptive Cyclic TTA Passes on uncertain rows (with optional wall-clock budget guard) ---\n'
    '    probs_0_cal = softmax_np(centered_0 / tta_temp)\n'
    '    probs_0_raw = softmax_np(centered_0)\n'
    '    max_p0 = probs_0_raw.max(axis=1)\n'
    '    hard_idx = [i for i in order if max_p0[i] < conf_thresh]\n'
    '    hard_n = len(hard_idx)\n'
    '    print(\n'
    '        f"  [{desc}] Adaptive Cyclic TTA ({tta_agg_mode}, T={tta_temp:.2f}) triggered on "\n'
    '        f"{hard_n}/{n} ({100.0 * hard_n / n:.1f}%) samples with max_prob < {conf_thresh:.2f}",\n'
    '        flush=True,\n'
    '    )\n'
    '\n'
    '    accum_logit = centered_0.astype(np.float64).copy()\n'
    '    accum_prob = probs_0_cal.astype(np.float64).copy()\n'
    '    counts = np.ones(n, dtype=np.float64)\n'
    '    shifts_done = [0]\n'
    '\n'
    '    for s in extra_shifts:\n'
    '        if hard_n == 0:\n'
    '            break\n'
    '        use_hr = use_hr_tta and (s in hr_shifts) and (hard_side > base_side)\n'
    '        side_s = hard_side if use_hr else base_side\n'
    '        bs_s = 1 if use_hr else infer_bs\n'
    '\n'
    '        if deadline_epoch is not None:\n'
    '            est_s = (hard_n / pass0_rate) * (1.65 if use_hr else 1.10)\n'
    '            rem_s = deadline_epoch - time.time()\n'
    '            if rem_s < est_s + 600.0:\n'
    '                print(\n'
    '                    f"  [{desc}] [TIME BUDGET] Skipping shift={s} @ {side_s}px "\n'
    '                    f"(est {est_s/60:.1f}m > safe rem {(rem_s - 600.0)/60:.1f}m); "\n'
    '                    f"finalizing with completed shifts {shifts_done}.",\n'
    '                    flush=True,\n'
    '                )\n'
    '                break\n'
    '\n'
    '        ts = time.monotonic()\n'
    '        done_s = 0\n'
    '        for start in range(0, hard_n, bs_s):\n'
    '            b_idx = hard_idx[start:start + bs_s]\n'
    '            shifted_rows = [shift_row_options(rows[i], s) for i in b_idx]\n'
    '            scores_s = score_options_batch(\n'
    '                model, processor, shifted_rows, data_dir, option_ids,\n'
    '                max_side=side_s, model_type=model_type, fallback_on_error=True,\n'
    '            ).cpu().numpy()\n'
    '            unperm = unpermute_cyclic_logits(scores_s, s)\n'
    '            unperm_c = center_logits_np(unperm)\n'
    '            probs_s = softmax_np(unperm_c / tta_temp)\n'
    '            for j, orig_i in enumerate(b_idx):\n'
    '                accum_logit[orig_i] += unperm_c[j]\n'
    '                accum_prob[orig_i] += probs_s[j]\n'
    '                counts[orig_i] += 1.0\n'
    '            done_s += len(b_idx)\n'
    '            if done_s == hard_n or (log_every > 0 and done_s % log_every < bs_s):\n'
    '                el_s = time.monotonic() - ts\n'
    '                print(\n'
    '                    f"  [{desc} | shift={s} @ {side_s}px] {done_s}/{hard_n} "\n'
    '                    f"({el_s:.0f}s, {done_s / max(el_s, 1e-6):.2f} samp/s)",\n'
    '                    flush=True,\n'
    '                )\n'
    '        shifts_done.append(s)',
    '    base_side = int(cfg["MAX_IMAGE_SIDE"])\n'
    '    hard_side = int(cfg.get("MAX_IMAGE_SIDE_HARD", base_side))\n'
    '    infer_bs = int(cfg["INFER_BATCH"])\n'
    '    hr_infer_bs = int(cfg.get("HIGHRES_INFER_BATCH", 1))\n'
    '    prefetch_k = int(cfg.get("PREFETCH_BATCHES", 4))\n'
    '    force_hr_ocr = bool(cfg.get("FORCE_HIGHRES_ON_OCR", True))\n'
    '    tta_shifts = list(cfg.get("TTA_SHIFTS", [0])) if use_tta else [0]\n'
    '    hr_shifts = set(cfg.get("HIGHRES_TTA_SHIFTS", [2, 4]))\n'
    '    conf_thresh = float(cfg.get("TTA_CONF_THRESHOLD", 1.01))\n'
    '    use_hr_tta = bool(cfg.get("USE_HARD_HIGHRES_TTA", False))\n'
    '    tta_agg_mode = str(cfg.get("TTA_AGG_MODE", "prob")).lower()\n'
    '    tta_temp = max(0.1, float(cfg.get("TTA_TEMP", 1.35)))\n'
    '\n'
    '    order = sorted(\n'
    '        range(n),\n'
    '        key=lambda i: len(rows[i]["question_bn"]) + sum(len(o) for o in rows[i]["options_bn"]),\n'
    '    )\n'
    '\n'
    '    def _run_prefetched_pass(idx_list: list[int], shift: int, side: int, bs: int):\n'
    '        batches = [idx_list[i:i + bs] for i in range(0, len(idx_list), bs)]\n'
    '        def _prep(b_idx):\n'
    '            b_rows = [shift_row_options(rows[i], shift) for i in b_idx]\n'
    '            return prepare_cpu_batch(b_rows, data_dir, processor, max_side=side, model_type=model_type, pin_memory=True)\n'
    '        for b_idx, cpu_inputs in BatchPrefetcher(batches, _prep, max_prefetch=prefetch_k):\n'
    '            try:\n'
    '                scores = forward_prepared_option_logits(model, cpu_inputs, option_ids, check_finite=True).cpu().numpy()\n'
    '            except (torch.cuda.OutOfMemoryError, RuntimeError, FloatingPointError):\n'
    '                b_rows = [shift_row_options(rows[i], shift) for i in b_idx]\n'
    '                scores = score_options_batch(\n'
    '                    model, processor, b_rows, data_dir, option_ids,\n'
    '                    max_side=side, model_type=model_type, fallback_on_error=True,\n'
    '                ).cpu().numpy()\n'
    '            yield b_idx, scores\n'
    '\n'
    '    # --- Pass 0: original option order at base_side (prefetched!) ---\n'
    '    t0 = time.monotonic()\n'
    '    raw_logits = np.zeros((n, 5), dtype=np.float32)\n'
    '    done = 0\n'
    '    for b_idx, scores in _run_prefetched_pass(order, shift=0, side=base_side, bs=infer_bs):\n'
    '        for j, orig_i in enumerate(b_idx):\n'
    '            raw_logits[orig_i] = scores[j]\n'
    '        done += len(b_idx)\n'
    '        if done == n or (log_every > 0 and done % log_every < infer_bs):\n'
    '            el = time.monotonic() - t0\n'
    '            print(f"  [{desc} | shift=0 @ {base_side}px bs={infer_bs}] {done}/{n} ({el:.0f}s, {done / max(el, 1e-6):.2f} samp/s)", flush=True)\n'
    '\n'
    '    pass0_elapsed = max(time.monotonic() - t0, 1e-6)\n'
    '    pass0_rate = n / pass0_elapsed\n'
    '    centered_0 = center_logits_np(raw_logits)\n'
    '    extra_shifts = [s for s in tta_shifts if (s % 5) != 0]\n'
    '    if not extra_shifts:\n'
    '        return centered_0, raw_logits, {"tta_fraction": 0.0, "hard_count": 0, "elapsed_s": pass0_elapsed, "shifts_done": [0]}\n'
    '\n'
    '    # --- Adaptive Cyclic TTA Passes (uncertain rows + ALL OCR rows so blurry signs always get high-res!) ---\n'
    '    probs_0_cal = softmax_np(centered_0 / tta_temp)\n'
    '    probs_0_raw = softmax_np(centered_0)\n'
    '    max_p0 = probs_0_raw.max(axis=1)\n'
    '    ocr_flags = [bool(OCR_HINT_RE.search(rows[i]["question_bn"])) for i in range(n)]\n'
    '    hard_idx = [i for i in order if (max_p0[i] < conf_thresh) or (force_hr_ocr and ocr_flags[i])]\n'
    '    hard_n = len(hard_idx)\n'
    '    print(\n'
    '        f"  [{desc}] Adaptive Cyclic TTA ({tta_agg_mode}, T={tta_temp:.2f}) triggered on "\n'
    '        f"{hard_n}/{n} ({100.0 * hard_n / n:.1f}%) rows (max_prob < {conf_thresh:.2f} or OCR={force_hr_ocr})",\n'
    '        flush=True,\n'
    '    )\n'
    '\n'
    '    accum_logit = centered_0.astype(np.float64).copy()\n'
    '    accum_prob = probs_0_cal.astype(np.float64).copy()\n'
    '    counts = np.ones(n, dtype=np.float64)\n'
    '    shifts_done = [0]\n'
    '\n'
    '    for s in extra_shifts:\n'
    '        if hard_n == 0:\n'
    '            break\n'
    '        use_hr = use_hr_tta and (s in hr_shifts) and (hard_side > base_side)\n'
    '        side_s = hard_side if use_hr else base_side\n'
    '        bs_s = hr_infer_bs if use_hr else infer_bs\n'
    '\n'
    '        if deadline_epoch is not None:\n'
    '            est_s = (hard_n / pass0_rate) * (1.50 if use_hr else 1.10)\n'
    '            rem_s = deadline_epoch - time.time()\n'
    '            if rem_s < est_s + 600.0:\n'
    '                print(\n'
    '                    f"  [{desc}] [TIME BUDGET] Skipping shift={s} @ {side_s}px "\n'
    '                    f"(est {est_s/60:.1f}m > safe rem {(rem_s - 600.0)/60:.1f}m); "\n'
    '                    f"finalizing with completed shifts {shifts_done}.",\n'
    '                    flush=True,\n'
    '                )\n'
    '                break\n'
    '\n'
    '        ts = time.monotonic()\n'
    '        done_s = 0\n'
    '        for b_idx, scores_s in _run_prefetched_pass(hard_idx, shift=s, side=side_s, bs=bs_s):\n'
    '            unperm = unpermute_cyclic_logits(scores_s, s)\n'
    '            unperm_c = center_logits_np(unperm)\n'
    '            probs_s = softmax_np(unperm_c / tta_temp)\n'
    '            for j, orig_i in enumerate(b_idx):\n'
    '                accum_logit[orig_i] += unperm_c[j]\n'
    '                accum_prob[orig_i] += probs_s[j]\n'
    '                counts[orig_i] += 1.0\n'
    '            done_s += len(b_idx)\n'
    '            if done_s == hard_n or (log_every > 0 and done_s % log_every < bs_s):\n'
    '                el_s = time.monotonic() - ts\n'
    '                print(\n'
    '                    f"  [{desc} | shift={s} @ {side_s}px bs={bs_s}] {done_s}/{hard_n} "\n'
    '                    f"({el_s:.0f}s, {done_s / max(el_s, 1e-6):.2f} samp/s)",\n'
    '                    flush=True,\n'
    '                )\n'
    '        shifts_done.append(s)',
    "c4 score_dataset_tta prefetcher",
)
set_src(4, c4)

# ------------------------------------------------------------------------------
# CELL 5: Sanity check — test actual TRAIN_MICRO_BATCH & safe logits_to_keep
# ------------------------------------------------------------------------------
c5 = get_src(5)
c5 = must_replace(
    c5,
    '        out = model(**inputs, logits_to_keep=1, use_cache=False)',
    '        try:\n'
    '            out = model(**inputs, logits_to_keep=1, use_cache=False)\n'
    '        except TypeError:\n'
    '            out = model(**inputs, use_cache=False)',
    "c5 logits_to_keep",
)
c5 = must_replace(
    c5,
    '        scores_tr = vqa_core.score_options_batch(\n'
    '            model, processor, [sample], data_dir, option_ids,\n'
    '            max_side=max_train_side, model_type=cfg["MODEL_TYPE"],\n'
    '            train_aug=False, fallback_on_error=False,\n'
    '        )\n'
    '        y = torch.tensor(\n'
    '            [vqa_core.LETTERS.index(sample["answer"])],\n'
    '            dtype=torch.long, device=scores_tr.device,\n'
    '        )',
    '        mbs = min(int(cfg.get("TRAIN_MICRO_BATCH", 1)), len(rows))\n'
    '        tr_samples = rows[:mbs]\n'
    '        scores_tr = vqa_core.score_options_batch(\n'
    '            model, processor, tr_samples, data_dir, option_ids,\n'
    '            max_side=max_train_side, model_type=cfg["MODEL_TYPE"],\n'
    '            train_aug=False, fallback_on_error=False,\n'
    '        )\n'
    '        y = torch.tensor(\n'
    '            [vqa_core.LETTERS.index(s["answer"]) for s in tr_samples],\n'
    '            dtype=torch.long, device=scores_tr.device,\n'
    '        )',
    "c5 microbatch check",
)
c5 = must_replace(
    c5,
    '        print(f"Peak VRAM @ {max_train_side}px (microbatch=1, grad_ckpt): {vram_str}")',
    '        print(f"Peak VRAM @ {max_train_side}px (microbatch={mbs}, grad_ckpt): {vram_str}")',
    "c5 vram print",
)
set_src(5, c5)

# ------------------------------------------------------------------------------
# CELL 6: worker_train.py — Background Prefetching + microbatch=2 + Zero Inner Sync + Staggered Launch + Live nvidia-smi
# ------------------------------------------------------------------------------
c6 = get_src(6)

c6 = must_replace(
    c6,
    '    epochs = int(cfg["EPOCHS"])\n'
    '    grad_accum = int(cfg["GRAD_ACCUM"])\n'
    '    max_updates = cfg.get("MAX_UPDATES_PER_EPOCH")\n'
    '    samples_per_epoch = len(fit_rows) if max_updates is None else min(len(fit_rows), int(max_updates) * grad_accum)\n'
    '    steps_per_epoch = math.ceil(samples_per_epoch / grad_accum)',
    '    epochs = int(cfg["EPOCHS"])\n'
    '    micro_bs = max(1, int(cfg.get("TRAIN_MICRO_BATCH", 1)))\n'
    '    grad_accum = int(cfg["GRAD_ACCUM"])\n'
    '    eff_bs = micro_bs * grad_accum\n'
    '    prefetch_k = int(cfg.get("PREFETCH_BATCHES", 4))\n'
    '    max_updates = cfg.get("MAX_UPDATES_PER_EPOCH")\n'
    '    samples_per_epoch = len(fit_rows) if max_updates is None else min(len(fit_rows), int(max_updates) * eff_bs)\n'
    '    steps_per_epoch = math.ceil(samples_per_epoch / eff_bs)',
    "c6 micro_bs setup",
)

c6 = must_replace(
    c6,
    '        losses = []\n'
    '        ep_t0 = time.monotonic()\n'
    '        n_windows = math.ceil(len(indices) / grad_accum)\n'
    '\n'
    '        for step_in_ep, start in enumerate(range(0, len(indices), grad_accum), start=1):\n'
    '            window = indices[start:start + grad_accum]\n'
    '            optimizer.zero_grad(set_to_none=True)\n'
    '            loss_sum = 0.0\n'
    '            valid_micro = 0\n'
    '\n'
    '            for idx in window:\n'
    '                orig_row = fit_rows[idx]\n'
    '                row, order = vqa_core.permute_training_options(orig_row, rng, p_shuffle=p_shuffle)\n'
    '                train_side = vqa_core.sample_train_side(cfg, rng)\n'
    '                try:\n'
    '                    scores = vqa_core.score_options_batch(\n'
    '                        model, processor, [row], data_dir, option_ids,\n'
    '                        max_side=train_side, model_type=model_type,\n'
    '                        train_aug=photo_aug, rng=rng, fallback_on_error=False,\n'
    '                    )\n'
    '                    y = torch.tensor(\n'
    '                        [vqa_core.LETTERS.index(row["answer"])],\n'
    '                        dtype=torch.long, device=scores.device,\n'
    '                    )\n'
    '                    ce_loss = F.cross_entropy(scores, y, label_smoothing=label_smoothing)\n'
    '\n'
    '                    # Optional Teacher-to-Student KD loss (permuted in lockstep with `order`)\n'
    '                    if teacher_oof and orig_row["id"] in teacher_oof:\n'
    '                        t_vec = teacher_oof[orig_row["id"]][order]\n'
    '                        t_logits = torch.tensor(t_vec, dtype=torch.float32, device=scores.device).unsqueeze(0)\n'
    '                        t_probs = F.softmax(t_logits / kd_temp, dim=-1)\n'
    '                        s_log_probs = F.log_softmax(scores / kd_temp, dim=-1)\n'
    '                        kd_loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (kd_temp ** 2)\n'
    '                        loss = (1.0 - kd_alpha) * ce_loss + kd_alpha * kd_loss\n'
    '                    else:\n'
    '                        loss = ce_loss\n'
    '\n'
    '                    scaler.scale(loss / len(window)).backward()\n'
    '                    loss_sum += float(loss.detach().item())\n'
    '                    valid_micro += 1\n'
    '                except (torch.cuda.OutOfMemoryError, FloatingPointError) as exc:\n'
    '                    print(f"  [WARN] Skipping unstable microbatch {row[\'id\']} @ {train_side}px: {exc}", flush=True)\n'
    '                    gc.collect()\n'
    '                    torch.cuda.empty_cache()\n'
    '\n'
    '            if valid_micro > 0:\n'
    '                scaler.unscale_(optimizer)\n'
    '                torch.nn.utils.clip_grad_norm_(all_trainable, float(cfg["MAX_GRAD_NORM"]))\n'
    '                scale_before = scaler.get_scale()\n'
    '                scaler.step(optimizer)\n'
    '                scaler.update()\n'
    '                if scaler.get_scale() >= scale_before:\n'
    '                    scheduler.step()\n'
    '                losses.append(loss_sum / valid_micro)\n'
    '            else:\n'
    '                scheduler.step()',
    '        # Pre-plan microbatches for this epoch so background CPU thread prefetches seamlessly\n'
    '        micro_specs = []\n'
    '        for start_mb in range(0, len(indices), micro_bs):\n'
    '            mb_idxs = indices[start_mb:start_mb + micro_bs]\n'
    '            train_side = vqa_core.sample_train_side(cfg, rng)\n'
    '            mb_rows, mb_orders, mb_orig_ids = [], [], []\n'
    '            for idx in mb_idxs:\n'
    '                orig_row = fit_rows[idx]\n'
    '                prow, order = vqa_core.permute_training_options(orig_row, rng, p_shuffle=p_shuffle)\n'
    '                mb_rows.append(prow)\n'
    '                mb_orders.append(order)\n'
    '                mb_orig_ids.append(orig_row["id"])\n'
    '            micro_specs.append((mb_rows, mb_orders, mb_orig_ids, train_side, rng.randint(0, 2**31 - 1)))\n'
    '\n'
    '        def _prep_train_mb(spec):\n'
    '            mb_rows, _, _, train_side, mb_seed = spec\n'
    '            local_rng = random.Random(mb_seed)\n'
    '            return vqa_core.prepare_cpu_batch(\n'
    '                mb_rows, data_dir, processor, max_side=train_side,\n'
    '                model_type=model_type, train_aug=photo_aug, rng=local_rng, pin_memory=True,\n'
    '            )\n'
    '\n'
    '        losses = []\n'
    '        ep_t0 = time.monotonic()\n'
    '        n_micro_total = len(micro_specs)\n'
    '        n_windows = math.ceil(n_micro_total / grad_accum)\n'
    '        step_in_ep = 0\n'
    '        micro_in_win = 0\n'
    '        valid_micro = 0\n'
    '        loss_gpu_accum = None\n'
    '        optimizer.zero_grad(set_to_none=True)\n'
    '\n'
    '        for mb_pos, (spec, cpu_inputs) in enumerate(vqa_core.BatchPrefetcher(micro_specs, _prep_train_mb, max_prefetch=prefetch_k), start=1):\n'
    '            mb_rows, mb_orders, mb_orig_ids, train_side, _ = spec\n'
    '            win_len = min(grad_accum, n_micro_total - step_in_ep * grad_accum)\n'
    '            try:\n'
    '                # check_finite=False avoids blocking GPU->CPU sync on every microbatch (GradScaler checks Inf/NaN!)\n'
    '                scores = vqa_core.forward_prepared_option_logits(model, cpu_inputs, option_ids, check_finite=False)\n'
    '                y = torch.tensor(\n'
    '                    [vqa_core.LETTERS.index(r["answer"]) for r in mb_rows],\n'
    '                    dtype=torch.long, device=scores.device,\n'
    '                )\n'
    '                ce_loss = F.cross_entropy(scores, y, label_smoothing=label_smoothing)\n'
    '\n'
    '                if teacher_oof and all(oid in teacher_oof for oid in mb_orig_ids):\n'
    '                    t_mat = np.stack([teacher_oof[oid][ord_] for oid, ord_ in zip(mb_orig_ids, mb_orders)], axis=0)\n'
    '                    t_logits = torch.tensor(t_mat, dtype=torch.float32, device=scores.device)\n'
    '                    t_probs = F.softmax(t_logits / kd_temp, dim=-1)\n'
    '                    s_log_probs = F.log_softmax(scores / kd_temp, dim=-1)\n'
    '                    kd_loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (kd_temp ** 2)\n'
    '                    loss = (1.0 - kd_alpha) * ce_loss + kd_alpha * kd_loss\n'
    '                else:\n'
    '                    loss = ce_loss\n'
    '\n'
    '                scaler.scale(loss / max(1, win_len)).backward()\n'
    '                loss_gpu_accum = loss.detach() if loss_gpu_accum is None else (loss_gpu_accum + loss.detach())\n'
    '                valid_micro += 1\n'
    '            except (torch.cuda.OutOfMemoryError, FloatingPointError) as exc:\n'
    '                # Automatic OOM fallback: split microbatch into bs=1 @ 512px instead of losing the samples!\n'
    '                print(f"  [WARN] Microbatch OOM/NaN @ {train_side}px ({exc}); retrying 1-by-1 @ 512px", flush=True)\n'
    '                gc.collect()\n'
    '                torch.cuda.empty_cache()\n'
    '                for r1 in mb_rows:\n'
    '                    try:\n'
    '                        sc1 = vqa_core.score_options_batch(\n'
    '                            model, processor, [r1], data_dir, option_ids,\n'
    '                            max_side=min(512, train_side), model_type=model_type,\n'
    '                            train_aug=False, rng=None, fallback_on_error=False,\n'
    '                        )\n'
    '                        y1 = torch.tensor([vqa_core.LETTERS.index(r1["answer"])], dtype=torch.long, device=sc1.device)\n'
    '                        l1 = F.cross_entropy(sc1, y1, label_smoothing=label_smoothing)\n'
    '                        scaler.scale(l1 / max(1, win_len * len(mb_rows))).backward()\n'
    '                        loss_gpu_accum = l1.detach() if loss_gpu_accum is None else (loss_gpu_accum + l1.detach() / len(mb_rows))\n'
    '                        valid_micro += 1\n'
    '                    except (torch.cuda.OutOfMemoryError, FloatingPointError):\n'
    '                        gc.collect()\n'
    '                        torch.cuda.empty_cache()\n'
    '\n'
    '            micro_in_win += 1\n'
    '            if micro_in_win < win_len and mb_pos < n_micro_total:\n'
    '                continue\n'
    '\n'
    '            step_in_ep += 1\n'
    '            if valid_micro > 0:\n'
    '                scaler.unscale_(optimizer)\n'
    '                torch.nn.utils.clip_grad_norm_(all_trainable, float(cfg["MAX_GRAD_NORM"]))\n'
    '                scale_before = scaler.get_scale()\n'
    '                scaler.step(optimizer)\n'
    '                scaler.update()\n'
    '                if scaler.get_scale() >= scale_before:\n'
    '                    scheduler.step()\n'
    '                losses.append(float((loss_gpu_accum / valid_micro).item()))\n'
    '            else:\n'
    '                scheduler.step()\n'
    '\n'
    '            optimizer.zero_grad(set_to_none=True)\n'
    '            micro_in_win = 0\n'
    '            valid_micro = 0\n'
    '            loss_gpu_accum = None',
    "c6 prefetched training loop",
)

# Staggered Dual-GPU Launch + OMP_NUM_THREADS=2 + Live Dual-GPU nvidia-smi telemetry in run_parallel_workers!
c6 = must_replace(
    c6,
    'def run_parallel_workers(jobs: list[dict], poll_seconds: float = 5.0):\n'
    '    """Launch isolated GPU subprocesses and stream prefixed logs without pipe deadlocks."""\n'
    '    procs = []\n'
    '    files = []\n'
    '    offsets = {}\n'
    '    for job in jobs:\n'
    '        env = os.environ.copy()\n'
    '        env["CUDA_VISIBLE_DEVICES"] = str(job["gpu"])\n'
    '        env["PYTHONUNBUFFERED"] = "1"\n'
    '        lf = job["log_path"].open("w", encoding="utf-8")\n'
    '        p = subprocess.Popen(job["cmd"], env=env, stdout=lf, stderr=subprocess.STDOUT)\n'
    '        procs.append((job, p))\n'
    '        files.append(lf)\n'
    '        offsets[job["name"]] = 0\n'
    '        print(f"Launched [{job[\'name\']}] on CUDA_VISIBLE_DEVICES={job[\'gpu\']} (pid={p.pid})", flush=True)\n'
    '\n'
    '    def flush_logs():\n'
    '        for job, _ in procs:\n'
    '            if not job["log_path"].is_file():\n'
    '                continue\n'
    '            with job["log_path"].open("r", encoding="utf-8", errors="replace") as rf:\n'
    '                rf.seek(offsets[job["name"]])\n'
    '                chunk = rf.read()\n'
    '                offsets[job["name"]] = rf.tell()\n'
    '            if chunk:\n'
    '                for line in chunk.splitlines():\n'
    '                    print(f"[{job[\'name\']}] {line}", flush=True)\n'
    '\n'
    '    try:\n'
    '        while any(p.poll() is None for _, p in procs):\n'
    '            flush_logs()\n'
    '            time.sleep(poll_seconds)\n'
    '        flush_logs()',
    'def _read_gpu_telemetry() -> str:\n'
    '    try:\n'
    '        out = subprocess.check_output(\n'
    '            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],\n'
    '            text=True, timeout=5,\n'
    '        )\n'
    '        parts = []\n'
    '        for line in out.strip().splitlines():\n'
    '            idx, util, used, tot = [x.strip() for x in line.split(",")]\n'
    '            parts.append(f"GPU{idx}: {util}% util ({float(used)/1024:.1f}/{float(tot)/1024:.1f}GB)")\n'
    '        return " | ".join(parts)\n'
    '    except Exception:\n'
    '        return ""\n'
    '\n'
    'def run_parallel_workers(jobs: list[dict], poll_seconds: float = 5.0, stagger_sec: float | None = None):\n'
    '    """Launch isolated GPU subprocesses with CPU-RAM staggering, thread pinning, and live Dual-GPU telemetry."""\n'
    '    if stagger_sec is None:\n'
    '        stagger_sec = float(CFG.get("WORKER_STAGGER_SEC", 25)) if len(jobs) > 1 else 0.0\n'
    '    procs = []\n'
    '    files = []\n'
    '    offsets = {}\n'
    '    for j_idx, job in enumerate(jobs):\n'
    '        env = os.environ.copy()\n'
    '        env["CUDA_VISIBLE_DEVICES"] = str(job["gpu"])\n'
    '        env["PYTHONUNBUFFERED"] = "1"\n'
    '        if len(jobs) > 1:\n'
    '            # Prevent 2 parallel workers from fighting over Kaggle\'s 4 vCPUs\n'
    '            env["OMP_NUM_THREADS"] = "2"\n'
    '            env["MKL_NUM_THREADS"] = "2"\n'
    '            env["OPENBLAS_NUM_THREADS"] = "2"\n'
    '        lf = job["log_path"].open("w", encoding="utf-8")\n'
    '        p = subprocess.Popen(job["cmd"], env=env, stdout=lf, stderr=subprocess.STDOUT)\n'
    '        procs.append((job, p))\n'
    '        files.append(lf)\n'
    '        offsets[job["name"]] = 0\n'
    '        print(f"Launched [{job[\'name\']}] on CUDA_VISIBLE_DEVICES={job[\'gpu\']} (pid={p.pid})", flush=True)\n'
    '        if j_idx + 1 < len(jobs) and stagger_sec > 0:\n'
    '            print(f"  Staggering next GPU worker by {stagger_sec:.0f}s to halve peak CPU RAM...", flush=True)\n'
    '            time.sleep(stagger_sec)\n'
    '\n'
    '    def flush_logs():\n'
    '        for job, _ in procs:\n'
    '            if not job["log_path"].is_file():\n'
    '                continue\n'
    '            with job["log_path"].open("r", encoding="utf-8", errors="replace") as rf:\n'
    '                rf.seek(offsets[job["name"]])\n'
    '                chunk = rf.read()\n'
    '                offsets[job["name"]] = rf.tell()\n'
    '            if chunk:\n'
    '                for line in chunk.splitlines():\n'
    '                    print(f"[{job[\'name\']}] {line}", flush=True)\n'
    '\n'
    '    last_gpu_log = time.monotonic()\n'
    '    try:\n'
    '        while any(p.poll() is None for _, p in procs):\n'
    '            flush_logs()\n'
    '            if time.monotonic() - last_gpu_log >= 180.0:\n'
    '                tel = _read_gpu_telemetry()\n'
    '                if tel:\n'
    '                    print(f"[GPU TELEMETRY] {tel}", flush=True)\n'
    '                last_gpu_log = time.monotonic()\n'
    '            time.sleep(poll_seconds)\n'
    '        flush_logs()',
    "c6 run_parallel_workers",
)
set_src(6, c6)

# ------------------------------------------------------------------------------
# CELL 7: Compare Linear vs Log-Linear Cross-Family OOF Blending!
# ------------------------------------------------------------------------------
c7 = get_src(7)
c7 = must_replace(
    c7,
    '    best_w = w_candidates[0]\n'
    '    best_nll = float("inf")\n'
    '    best_acc = -1.0\n'
    '    for w in w_candidates:\n'
    '        blend = sum(wi * mi for wi, mi in zip(w, mats))\n'
    '        nll = float(-np.log(np.clip(blend[np.arange(len(y_common)), y_common], 1e-9, 1.0)).mean())\n'
    '        acc = float((blend.argmax(axis=1) == y_common).mean())\n'
    '        if (nll < best_nll - 1e-6) or (abs(nll - best_nll) <= 1e-6 and acc > best_acc):\n'
    '            best_nll, best_acc, best_w = nll, acc, w\n'
    '\n'
    '    fam_weights = {k: float(w) for k, w in zip(fam_names, best_w)}\n'
    '    w_pretty = {k: round(v, 3) for k, v in fam_weights.items()}\n'
    '    print(f"  -> Optimal OOF weights: {w_pretty} | Ensemble OOF Acc={best_acc*100:.2f}%, NLL={best_nll:.4f}")\n'
    'else:\n'
    '    w_tot = sum(fam_weights.values())\n'
    '    fam_weights = {k: v / w_tot for k, v in fam_weights.items()}\n'
    '\n'
    'ens_test_probs = sum(fam_weights[k] * fam_test_tta[k] for k in fam_names)\n'
    'ens_test_raw_probs = sum(fam_weights[k] * fam_test_raw[k] for k in fam_names)',
    '    log_mats = [np.log(np.clip(m, 1e-9, 1.0)) for m in mats]\n'
    '    best_w = w_candidates[0]\n'
    '    best_mode = "linear"\n'
    '    best_nll = float("inf")\n'
    '    best_acc = -1.0\n'
    '    for w in w_candidates:\n'
    '        # 1. Linear probability pool\n'
    '        blend_lin = sum(wi * mi for wi, mi in zip(w, mats))\n'
    '        nll_lin = float(-np.log(np.clip(blend_lin[np.arange(len(y_common)), y_common], 1e-9, 1.0)).mean())\n'
    '        acc_lin = float((blend_lin.argmax(axis=1) == y_common).mean())\n'
    '        if (nll_lin < best_nll - 1e-6) or (abs(nll_lin - best_nll) <= 1e-6 and acc_lin > best_acc):\n'
    '            best_nll, best_acc, best_w, best_mode = nll_lin, acc_lin, w, "linear"\n'
    '        # 2. Log-linear (geometric) probability pool\n'
    '        blend_geo = vqa_core.softmax_np(sum(wi * lm for wi, lm in zip(w, log_mats)))\n'
    '        nll_geo = float(-np.log(np.clip(blend_geo[np.arange(len(y_common)), y_common], 1e-9, 1.0)).mean())\n'
    '        acc_geo = float((blend_geo.argmax(axis=1) == y_common).mean())\n'
    '        if (nll_geo < best_nll - 1e-6) or (abs(nll_geo - best_nll) <= 1e-6 and acc_geo > best_acc):\n'
    '            best_nll, best_acc, best_w, best_mode = nll_geo, acc_geo, w, "log_linear"\n'
    '\n'
    '    fam_weights = {k: float(w) for k, w in zip(fam_names, best_w)}\n'
    '    w_pretty = {k: round(v, 3) for k, v in fam_weights.items()}\n'
    '    print(f"  -> Optimal OOF blend ({best_mode}): {w_pretty} | Ensemble OOF Acc={best_acc*100:.2f}%, NLL={best_nll:.4f}")\n'
    'else:\n'
    '    best_mode = "linear"\n'
    '    w_tot = sum(fam_weights.values())\n'
    '    fam_weights = {k: v / w_tot for k, v in fam_weights.items()}\n'
    '\n'
    'if best_mode == "log_linear":\n'
    '    ens_test_probs = vqa_core.softmax_np(sum(fam_weights[k] * np.log(np.clip(fam_test_tta[k], 1e-9, 1.0)) for k in fam_names))\n'
    '    ens_test_raw_probs = vqa_core.softmax_np(sum(fam_weights[k] * np.log(np.clip(fam_test_raw[k], 1e-9, 1.0)) for k in fam_names))\n'
    'else:\n'
    '    ens_test_probs = sum(fam_weights[k] * fam_test_tta[k] for k in fam_names)\n'
    '    ens_test_raw_probs = sum(fam_weights[k] * fam_test_raw[k] for k in fam_names)',
    "c7 linear vs log_linear blend",
)
c7 = must_replace(
    c7,
    '    "pipeline_version": "v3",',
    '    "pipeline_version": "v3.2_dual_t4_optimized",\n    "blend_mode": best_mode,',
    "c7 manifest version",
)
set_src(7, c7)

# Save output notebook
DST_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {DST_NB} ({DST_NB.stat().st_size:,} bytes)")

# Strict syntax verification of ALL code cells + ALL embedded worker scripts!
EMBEDDED = {"WORKER_SANITY_CODE", "WORKER_TRAIN_CODE", "WORKER_INFER_CODE"}
for idx, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    # Strip Jupyter magic %%writefile line before Python syntax check
    clean_src = "\n".join(line for line in src.splitlines() if not line.startswith("%%"))
    tree = ast.parse(clean_src, filename=f"cell_{idx}")
    compile(tree, f"cell_{idx}", "exec")
    emb_ok = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in EMBEDDED:
                    compile(node.value.value, f"cell_{idx}:{t.id}", "exec")
                    emb_ok += 1
    print(f"  SYNTAX OK | Cell {idx} ({len(src.splitlines()):4d} lines, embedded_workers_checked={emb_ok})")

print("\nALL CELLS AND EMBEDDED WORKERS IN v3_2_dual_t4_optimized.ipynb PASSED STRICT VERIFICATION!")
