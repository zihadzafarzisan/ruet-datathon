import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path(r"e:\RUET DATATHON")
OUT_DIR = DATA_DIR / "artifacts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    """Pure-Python deterministic stratified k-fold by (category, answer)."""
    buckets = defaultdict(list)
    for row in rows:
        cat = classify_question(row["question_bn"])
        buckets[(cat, row["answer"])].append(row["id"])

    rng = random.Random(seed)
    fold_by_id = {}
    cat_by_id = {}

    # Sort bucket keys deterministically so fold balance is exact across runs
    global_idx = 0
    for key in sorted(buckets.keys()):
        ids = sorted(buckets[key])
        rng.shuffle(ids)
        cat = key[0]
        for item_id in ids:
            fold_by_id[item_id] = global_idx % n_splits
            cat_by_id[item_id] = cat
            global_idx += 1

    return fold_by_id, cat_by_id


def main():
    with (DATA_DIR / "train.jsonl").open(encoding="utf-8") as f:
        train_rows = [json.loads(line) for line in f if line.strip()]

    fold_by_id, cat_by_id = assign_stratified_folds(train_rows, n_splits=5, seed=42)

    out_path = OUT_DIR / "folds.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "fold", "category", "answer"])
        for r in train_rows:
            writer.writerow([r["id"], fold_by_id[r["id"]], cat_by_id[r["id"]], r["answer"]])

    print(f"Saved {len(train_rows)} fold assignments to {out_path}")
    for fold in range(5):
        f_rows = [r for r in train_rows if fold_by_id[r["id"]] == fold]
        ans_dist = Counter(r["answer"] for r in f_rows)
        cat_dist = Counter(cat_by_id[r["id"]] for r in f_rows)
        print(f"Fold {fold}: n={len(f_rows)} | ans={dict(sorted(ans_dist.items()))} | ocr={cat_dist['ocr']}")


if __name__ == "__main__":
    main()
