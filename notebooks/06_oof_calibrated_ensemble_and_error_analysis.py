# ==============================================================================
# NOTEBOOK 6: Phase 4 — Calibrated OOF Stacking Ensemble & Paper Error Analysis
# Purpose:
#   1. Auto-discovers saved `*_probs.csv` from Notebooks 1, 2, 4, 5 (and multi-fold runs)
#   2. Fits temperature scaling + ensemble weights via Nested CV (zero overfitting!)
#   3. Compares Equal Blend vs. Weighted Log-Linear Pool vs. Weighted Linear Prob Pool
#   4. Produces:
#        - Final ensembled `submission.csv`
#        - `ensemble_weights.json` (ready to plug into Notebook 7 Offline Finalist Package)
#        - `paper_ablation_report.md` (ready-to-use tables + diversity matrix for Approach Paper)
#        - `error_analysis.csv` (hardest errors grouped by question category)
#
# Kaggle Settings:
#   - Accelerator: None (CPU only, runs in < 10 seconds!)
#   - Internet: OFF
#   - Input: Attach (1) Bangla VQA competition dataset, (2) Notebook Outputs / Datasets
#            containing your saved `*_probs.csv` files
# ==============================================================================


# %% === CELL 1: Load Competition Data & Discover Saved Model Predictions ===
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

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

train_rows = [json.loads(line) for line in (DATA_DIR / "train.jsonl").open(encoding="utf-8") if line.strip()]
train_by_id = {r["id"]: r for r in train_rows}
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

def classify_question(q: str) -> str:
    for cat, pat in TAXONOMY_RULES:
        if re.search(pat, q):
            return cat
    return "other"

cat_by_id = {r["id"]: classify_question(r["question_bn"]) for r in train_rows}

# Option A (Explicit — recommended when you have specific runs to combine):
# Fill MODEL_FILES as: {"short_name": (Path(".../val_probs.csv"), Path(".../test_probs.csv"))}
# Leave empty {} to auto-discover all matching (*_val*_probs.csv / *_oof*_probs.csv) + (*_test_probs.csv) pairs!
MODEL_FILES: dict[str, tuple[Path, Path]] = {}

if not MODEL_FILES:
    all_prob_csvs = sorted(list(INPUT.rglob("*_probs.csv")) + list(OUTPUT.rglob("*_probs.csv")))
    test_map = {}
    val_map = {}
    for p in all_prob_csvs:
        name = p.name
        if name.endswith("_test_probs.csv"):
            prefix = name[: -len("_test_probs.csv")]
            test_map[prefix] = p
        elif "_val_" in name or "_oof_" in name:
            prefix = re.split(r"_(val|oof)_", name, maxsplit=1)[0]
            val_map[prefix] = p
    for prefix in sorted(set(val_map) & set(test_map)):
        MODEL_FILES[prefix] = (val_map[prefix], test_map[prefix])

print(f"Found {len(MODEL_FILES)} paired model(s):")
for k, (vp, tp) in MODEL_FILES.items():
    print(f"  - {k}\n      val : {vp}\n      test: {tp}")
if not MODEL_FILES:
    raise RuntimeError("No paired *_probs.csv files found! Attach your Notebooks 1/2/4/5 outputs as Inputs.")


# %% === CELL 2: Load Log-Probabilities, Align Common OOF IDs & Single-Model Audit ===
def load_log_probs_csv(path: Path) -> dict[str, np.ndarray]:
    out = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        has_lp = all(f"lp_{l}" in reader.fieldnames for l in LETTERS)
        for row in reader:
            if has_lp:
                vec = np.array([float(row[f"lp_{l}"]) for l in LETTERS], dtype=np.float64)
            else:
                pr = np.clip(np.array([float(row[f"p_{l}"]) for l in LETTERS], dtype=np.float64), 1e-7, 1.0)
                vec = np.log(pr)
            out[row["id"]] = log_softmax(vec)
    return out

model_names = list(MODEL_FILES.keys())
val_dicts = {m: load_log_probs_csv(MODEL_FILES[m][0]) for m in model_names}
test_dicts = {m: load_log_probs_csv(MODEL_FILES[m][1]) for m in model_names}

# Align to common validation IDs shared across all models
common_val_ids = sorted(set.intersection(*(set(d.keys()) for d in val_dicts.values())))
y_true = np.array([LETTERS.index(train_by_id[i]["answer"]) for i in common_val_ids], dtype=np.int64)
val_cats = [cat_by_id[i] for i in common_val_ids]

# Shape: (M, N_val, 5) and (M, N_test, 5)
L_val = np.stack([np.stack([val_dicts[m][i] for i in common_val_ids]) for m in model_names], axis=0)
L_test = np.stack([np.stack([test_dicts[m][i] for i in submission_ids]) for m in model_names], axis=0)
M, N_val, _ = L_val.shape
print(f"Aligned {M} models on {N_val:,} common validation samples and {len(submission_ids):,} test samples.")

def nll_loss(log_probs: np.ndarray, y: np.ndarray) -> float:
    lp = log_softmax(log_probs, axis=-1)
    return float(-np.mean(lp[np.arange(len(y)), y]))

def accuracy(log_probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.argmax(log_probs, axis=-1) == y))

def compute_ece(log_probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    probs = softmax(log_probs, axis=-1)
    confs = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    acc_vec = (preds == y).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (confs > b0) & (confs <= b1)
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(acc_vec[mask]) - np.mean(confs[mask]))
    return float(ece)

print("\n=== INDIVIDUAL MODEL PERFORMANCE (Common Val Set) ===")
for idx, m in enumerate(model_names):
    acc = accuracy(L_val[idx], y_true)
    nll = nll_loss(L_val[idx], y_true)
    ece = compute_ece(L_val[idx], y_true)
    print(f"  {m:40s} | Acc={acc*100:6.2f}% | NLL={nll:.4f} | ECE={ece:.4f}")


# %% === CELL 3: Temperature Calibration & Nested-CV Weighted Ensemble Optimization ===
def fit_temperature(lp: np.ndarray, y: np.ndarray) -> float:
    res = minimize(lambda t: nll_loss(lp / float(t[0]), y), x0=[1.0], bounds=[(0.2, 5.0)], method="L-BFGS-B")
    return float(res.x[0])

def fit_simplex_weights_loglinear(L_cal: np.ndarray, y: np.ndarray, l2_reg: float = 0.02) -> np.ndarray:
    m_cnt = L_cal.shape[0]
    def obj(raw_w):
        w = softmax(raw_w)
        blend = np.tensordot(w, L_cal, axes=(0, 0))
        # Mild L2 towards uniform weights prevents overfitting when M >= 3
        reg = l2_reg * float(np.sum((w - 1.0 / m_cnt) ** 2))
        return nll_loss(blend, y) + reg
    res = minimize(obj, x0=np.zeros(m_cnt), method="BFGS")
    return softmax(res.x)

def fit_simplex_weights_linear(P_cal: np.ndarray, y: np.ndarray, l2_reg: float = 0.02) -> np.ndarray:
    m_cnt = P_cal.shape[0]
    def obj(raw_w):
        w = softmax(raw_w)
        blend_p = np.clip(np.tensordot(w, P_cal, axes=(0, 0)), 1e-9, 1.0)
        reg = l2_reg * float(np.sum((w - 1.0 / m_cnt) ** 2))
        return float(-np.mean(np.log(blend_p[np.arange(len(y)), y]))) + reg
    res = minimize(obj, x0=np.zeros(m_cnt), method="BFGS")
    return softmax(res.x)

# Nested 5-fold CV inside common_val_ids to verify true out-of-sample ensemble gain!
nested_loglin = np.zeros((N_val, 5), dtype=np.float64)
nested_lin = np.zeros((N_val, 5), dtype=np.float64)
equal_loglin = np.mean(L_val, axis=0)

rng = np.random.default_rng(42)
perm_idx = rng.permutation(N_val)
splits = np.array_split(perm_idx, 5)

for hold_fold in range(5):
    te_idx = splits[hold_fold]
    tr_idx = np.concatenate([splits[k] for k in range(5) if k != hold_fold])

    temps = [fit_temperature(L_val[m, tr_idx], y_true[tr_idx]) for m in range(M)]
    L_tr_cal = np.stack([log_softmax(L_val[m, tr_idx] / temps[m], axis=-1) for m in range(M)], axis=0)
    L_te_cal = np.stack([log_softmax(L_val[m, te_idx] / temps[m], axis=-1) for m in range(M)], axis=0)

    w_ll = fit_simplex_weights_loglinear(L_tr_cal, y_true[tr_idx])
    nested_loglin[te_idx] = log_softmax(np.tensordot(w_ll, L_te_cal, axes=(0, 0)), axis=-1)

    P_tr_cal = softmax(L_tr_cal, axis=-1)
    P_te_cal = softmax(L_te_cal, axis=-1)
    w_lin = fit_simplex_weights_linear(P_tr_cal, y_true[tr_idx])
    nested_lin[te_idx] = np.log(np.clip(np.tensordot(w_lin, P_te_cal, axes=(0, 0)), 1e-9, 1.0))

candidates = {
    "equal_log_linear": (equal_loglin, accuracy(equal_loglin, y_true), nll_loss(equal_loglin, y_true)),
    "calibrated_weighted_log_linear": (nested_loglin, accuracy(nested_loglin, y_true), nll_loss(nested_loglin, y_true)),
    "calibrated_weighted_linear_prob": (nested_lin, accuracy(nested_lin, y_true), nll_loss(nested_lin, y_true)),
}

print("\n=== NESTED-CV ENSEMBLE COMPARISON (Zero Weight Overfitting) ===")
for name, (_, acc, nll) in candidates.items():
    print(f"  {name:35s} | Nested-CV Acc={acc*100:6.2f}% | NLL={nll:.4f}")

best_strategy = max(candidates.keys(), key=lambda k: (candidates[k][1], -candidates[k][2]))
best_oof_lp = candidates[best_strategy][0]
print(f"\n>>> Selected Best Ensemble Strategy: {best_strategy} ({candidates[best_strategy][1]*100:.2f}%)")

# Fit final temperatures & weights on ALL common_val_ids for test prediction
final_temps = [fit_temperature(L_val[m], y_true) for m in range(M)]
L_val_cal = np.stack([log_softmax(L_val[m] / final_temps[m], axis=-1) for m in range(M)], axis=0)
L_test_cal = np.stack([log_softmax(L_test[m] / final_temps[m], axis=-1) for m in range(M)], axis=0)

if best_strategy == "equal_log_linear":
    final_weights = np.full(M, 1.0 / M)
    final_test_lp = np.mean(L_test, axis=0)
elif best_strategy == "calibrated_weighted_log_linear":
    final_weights = fit_simplex_weights_loglinear(L_val_cal, y_true)
    final_test_lp = log_softmax(np.tensordot(final_weights, L_test_cal, axes=(0, 0)), axis=-1)
else:
    final_weights = fit_simplex_weights_linear(softmax(L_val_cal, axis=-1), y_true)
    final_test_lp = np.log(np.clip(np.tensordot(final_weights, softmax(L_test_cal, axis=-1), axes=(0, 0)), 1e-9, 1.0))

print("\nFinal Frozen Ensemble Parameters:")
for m, t, w in zip(model_names, final_temps, final_weights):
    print(f"  {m:40s} | temp={t:.3f} | weight={w:.4f}")


# %% === CELL 4: Save Final submission.csv, Frozen Weights & Approach Paper Reports ===
ens_config = {
    "strategy": best_strategy,
    "nested_cv_acc": round(candidates[best_strategy][1], 5),
    "nested_cv_nll": round(candidates[best_strategy][2], 5),
    "models": [
        {"name": m, "temperature": round(float(t), 5), "weight": round(float(w), 5)}
        for m, t, w in zip(model_names, final_temps, final_weights)
    ],
}
(OUTPUT / "ensemble_weights.json").write_text(json.dumps(ens_config, indent=2), encoding="utf-8")

# Write final submission.csv
test_preds = [LETTERS[int(i)] for i in np.argmax(final_test_lp, axis=-1)]
with (OUTPUT / "submission.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["id", "answer"])
    for item_id, ans in zip(submission_ids, test_preds):
        w.writerow([item_id, ans])
print(f"Saved ensembled submission.csv ({len(test_preds):,} rows) | dist={dict(sorted(Counter(test_preds).items()))}")

# Build Markdown Ablation & Per-Category Report for the Approach Paper
cats = sorted(set(val_cats))
lines = ["# Approach Paper — Validation Ablation & Ensemble Report\n"]
lines.append("## 1. Overall & Per-Category Accuracy (%)\n")
header_cols = ["Model / System", "Overall", "NLL", "ECE"] + cats
lines.append("| " + " | ".join(header_cols) + " |")
lines.append("| " + " | ".join(["---"] * len(header_cols)) + " |")

def row_str(label, lp_mat):
    vals = [
        label,
        f"{accuracy(lp_mat, y_true)*100:.2f}",
        f"{nll_loss(lp_mat, y_true):.4f}",
        f"{compute_ece(lp_mat, y_true):.4f}",
    ]
    preds = np.argmax(lp_mat, axis=-1)
    for c in cats:
        mask = np.array([vc == c for vc in val_cats])
        vals.append(f"{np.mean(preds[mask] == y_true[mask])*100:.1f}")
    return "| " + " | ".join(vals) + " |"

for idx, m in enumerate(model_names):
    lines.append(row_str(m, L_val[idx]))
lines.append(row_str(f"**Ensemble ({best_strategy})**", best_oof_lp))

lines.append("\n## 2. Pairwise Prediction Agreement Matrix (%)\n")
lines.append("| Model | " + " | ".join(model_names) + " |")
lines.append("| --- | " + " | ".join(["---"] * M) + " |")
pred_mats = [np.argmax(L_val[i], axis=-1) for i in range(M)]
for i, mi in enumerate(model_names):
    agrees = [f"{np.mean(pred_mats[i] == pred_mats[j])*100:.1f}" for j in range(M)]
    lines.append(f"| {mi} | " + " | ".join(agrees) + " |")

report_text = "\n".join(lines) + "\n"
(OUTPUT / "paper_ablation_report.md").write_text(report_text, encoding="utf-8")
print("\n" + report_text)

# Export detailed error analysis CSV sorted by highest wrong-prediction confidence
ens_probs = softmax(best_oof_lp, axis=-1)
ens_preds = np.argmax(ens_probs, axis=-1)
err_rows = []
for idx, item_id in enumerate(common_val_ids):
    if ens_preds[idx] != y_true[idx]:
        r = train_by_id[item_id]
        err_rows.append([
            item_id, val_cats[idx], r["answer"], LETTERS[ens_preds[idx]],
            round(float(ens_probs[idx, ens_preds[idx]]), 4),
            round(float(ens_probs[idx, y_true[idx]]), 4),
            r["question_bn"],
            r["options_bn"][y_true[idx]],
            r["options_bn"][ens_preds[idx]],
        ])
err_rows.sort(key=lambda x: -x[4])
with (OUTPUT / "error_analysis.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "category", "gt", "pred", "pred_conf", "gt_conf", "question_bn", "gt_option", "pred_option"])
    w.writerows(err_rows)
print(f"Saved error_analysis.csv ({len(err_rows)} errors out of {N_val}) and paper_ablation_report.md")
