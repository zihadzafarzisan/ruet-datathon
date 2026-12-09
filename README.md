# RUET CSE Fest 2K27 AI Datathon — Bangla VQA (Onneshon Pipeline)

Kaggle-only, offline-ready multi-model Vision-Language pipeline for the **RUET CSE Fest 2K27 AI Datathon (Bangla 5-Way Multiple-Choice VQA)**.

> **Dataset Notice:** Per competition rules (Section 4), all organizer-provided datasets (`images/`, `train.jsonl`, `test.jsonl`, `sample_submission.csv`), derived label files, binary wheels, model weights, and submission CSVs are strictly excluded from this repository via `.gitignore`.

## Repository Structure

### 1. Utility & Reproducibility Scripts (`scripts/`)
- `scripts/make_folds.py` — Deterministic Stratified 5-Fold split generator across `(question_category, answer)`.
- `scripts/export_and_verify_notebooks.py` — Strict Python AST/syntax verifier and `.py` → `.ipynb` exporter.
- `scripts/build_v3_2.py` — Reproducible patch builder converting `v3.ipynb` → `v3_2_dual_t4_optimized.ipynb`.

### 2. Modular Kaggle Pipeline Notebooks (`notebooks/00`–`07`)
- `00_download_offline_wheels_and_models` — Builds compact Linux/Python offline pip wheelhouse for Internet-OFF Kaggle runs.
- `01_qwen35_9b_zeroshot_cv_tta` — Dual-T4 parallel `Qwen3.5-9B` (4-bit NF4) high-res + Cyclic TTA benchmark.
- `02_qwen35_9b_qlora_train_infer` — Discriminative 5-way QLoRA fine-tuning + option-order shuffling on Kaggle T4×2.
- `03_build_offline_bnwiki_rag_index` — Programmatic offline Bangla Wikipedia (`wikimedia/wikipedia`, `20231101.bn`) SQLite FTS5 Option-RAG index builder.
- `04_gemma4_multimodal_qlora_rag` — Cross-family Google Gemma multimodal QLoRA + Option-RAG pipeline.
- `05_qwen35_35b_moe_ocr_rag_infer` — Sharded 2×T4 `Qwen3.5-35B-A3B` MoE + overlapping Dual-View OCR zoom + Option-RAG.
- `06_oof_calibrated_ensemble_and_error_analysis` — Nested-CV temperature scaling, stacking ensemble, ablation tables & error analysis.
- `07_offline_finalist_inference_package` — 100% Internet-OFF frozen finalist inference package (`HF_HUB_OFFLINE=1`, ≤12h on 2×T4).

### 3. Competition Iteration Notebooks (`notebooks/`)
- `62%.ipynb` — Zero-shot `Qwen3.5-9B` high-res Dual-T4 baseline (`62.42%` Fold-0 CV / `~62%` Public LB).
- `72%.ipynb` — Onneshon v2 (`Qwen3.5-4B` QLoRA + Vision-Language Merger + Adaptive 5-Shift Cyclic TTA, 2 folds → `72%` Public LB).
- `v3.ipynb` — Onneshon v3.1 (12h wall-clock guards, 3-Tier LoRA, memory-safe k-bit prep, Prob-TTA, KD hook).
- `v3_2_dual_t4_optimized.ipynb` — Onneshon v3.2 (Dual-T4 saturation with `BatchPrefetcher`, pinned memory, 25s staggered launch, zero silent CPU offload check, always-high-res OCR, Option-RAG & Linear/Log-Linear OOF ensembling).
- `75.7%.ipynb` — Executed `Qwen3.5-27B` Fold-0 v3.2 run (`75.17%` OOF RAW / `75.7%` Public LB).
