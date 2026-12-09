# ==============================================================================
# NOTEBOOK 00: Download Offline Dependencies (Pip Wheelhouse + Optional Model Cache)
# Purpose:
#   Run this ONCE in a Kaggle Notebook with Internet = ON (CPU is fine, ~2 min!).
#   Saves a clean, lightweight offline wheelhouse (`/kaggle/working/offline_wheels`)
#   built for Kaggle's EXACT Linux + Python 3.13 environment.
#
# How to use the output:
#   1. Run Cell 1 & Cell 2 with Accelerator=None (CPU), Internet=ON.
#   2. Click "Save Version" -> "Save & Run All (Commit)".
#   3. In the Output tab, click "New Dataset" (e.g., `bangla-vqa-offline-wheels`).
#   4. Attach `bangla-vqa-offline-wheels` to ANY Internet-OFF notebook and install via:
#        pip install --no-index --find-links=/kaggle/input/bangla-vqa-offline-wheels \
#            transformers==5.13.0 bitsandbytes accelerate peft
# ==============================================================================


# %% === CELL 1: Diagnostics (Python, Disk, Internet & HF Offline Flag Check) ===
import os
import shutil
import sys
import urllib.request

# Ensure online mode for downloading dependencies
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

print("Python:", sys.version)
total, used, free = shutil.disk_usage("/kaggle/working")
print(f"/kaggle/working disk: free={free/1024**3:.1f} GB / total={total/1024**3:.1f} GB")

try:
    urllib.request.urlopen("https://pypi.org", timeout=5)
    print("Internet check: ONLINE (PyPI reachable)")
except Exception as e:
    raise RuntimeError(
        "Internet is OFF! In the right sidebar under 'Session options', toggle 'Internet' -> ON, then rerun."
    ) from e


# %% === CELL 2: Download Compact Offline Wheelhouse (Auto-Prunes Preinstalled Torch/CUDA) ===
import subprocess
from pathlib import Path

WHEEL_DIR = Path("/kaggle/working/offline_wheels")
if WHEEL_DIR.exists():
    shutil.rmtree(WHEEL_DIR)
WHEEL_DIR.mkdir(parents=True, exist_ok=True)

PACKAGES = [
    "transformers==5.13.0",
    "bitsandbytes>=0.45.0",
    "accelerate>=1.0.0",
    "peft>=0.14.0",
    "huggingface-hub",
    "safetensors",
    "tokenizers",
    "sentencepiece",
    "protobuf",
]

print("Downloading wheels for Kaggle's exact Linux/Python environment...", flush=True)
subprocess.run(
    [sys.executable, "-m", "pip", "download", "-d", str(WHEEL_DIR), *PACKAGES],
    check=True,
)

# Remove giant Torch/NVIDIA/Triton wheels that are ALREADY preinstalled on Kaggle GPU images
# (Keeps the wheelhouse tiny ~150-250 MB instead of 4+ GB!)
PRUNE_PREFIXES = ("torch-", "torchvision-", "torchaudio-", "nvidia_", "triton-", "cuda_", "cupy_")
pruned = []
for f in list(WHEEL_DIR.iterdir()):
    if f.name.lower().startswith(PRUNE_PREFIXES):
        pruned.append((f.name, f.stat().st_size / 1024**2))
        f.unlink()

kept_files = sorted(WHEEL_DIR.iterdir())
total_mb = sum(f.stat().st_size for f in kept_files) / (1024 ** 2)
print(f"\nPruned {len(pruned)} redundant Torch/CUDA wheels ({sum(x[1] for x in pruned):.1f} MB saved).")
print(f"Kept {len(kept_files)} offline wheels totaling {total_mb:.1f} MB in {WHEEL_DIR}:")
for f in kept_files[:20]:
    print(f"  - {f.name} ({f.stat().st_size/1024**2:.1f} MB)")
if len(kept_files) > 20:
    print(f"  ... and {len(kept_files) - 20} more.")

# Verify offline installation works cleanly right now (--no-index)
print("\nVerifying strictly offline install (--no-index)...", flush=True)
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
import transformers, peft, accelerate, bitsandbytes
print(
    f"OFFLINE INSTALL VERIFIED! transformers={transformers.__version__} | "
    f"peft={peft.__version__} | accelerate={accelerate.__version__} | bnb={bitsandbytes.__version__}"
)


# %% === CELL 3 (OPTIONAL): Download Open-Weight Model Snapshot to /kaggle/working ===
# Leave DOWNLOAD_MODEL = False when creating the small `offline_wheels` dataset!
# If you also want to save a model as a separate Kaggle Dataset (note: /kaggle/working max ~20GB),
# run a separate copy of this notebook with DOWNLOAD_MODEL = True and ONLY Cell 1 + Cell 3.
DOWNLOAD_MODEL = False
MODEL_ID = "Qwen/Qwen3.5-9B"   # ~18 GB (fits in 20GB output limit; use separate notebook per model)
MODEL_OUT_NAME = "qwen35_9b"

if DOWNLOAD_MODEL:
    import huggingface_hub.constants as hf_c
    hf_c.HF_HUB_OFFLINE = False
    from huggingface_hub import snapshot_download

    # Optional HF token from Kaggle Secrets (needed only for gated google/gemma-* models)
    hf_token = os.environ.get("HF_TOKEN", "")
    if not hf_token:
        try:
            from kaggle_secrets import UserSecretsClient
            hf_token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            hf_token = ""

    out_dir = Path("/kaggle/working") / MODEL_OUT_NAME
    print(f"Downloading {MODEL_ID} -> {out_dir} ...", flush=True)
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(out_dir),
        token=hf_token or None,
        ignore_patterns=["*.gguf", "*.onnx", "*.msgpack", "*.h5", "*.ot"],
    )
    size_gb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024 ** 3)
    print(f"Downloaded {MODEL_ID} ({size_gb:.2f} GB) -> {out_dir}. Save Output as a Kaggle Dataset!")
else:
    print("DOWNLOAD_MODEL is False. Ready to Save Version -> New Dataset (`bangla-vqa-offline-wheels`).")
