#!/bin/bash
# Download Qwen 2.5 7B Instruct model weights from Hugging Face.
set -euo pipefail

export MODEL_ID="Qwen/Qwen2.5-7B-Instruct"
export TARGET_DIR="/scratch/ap7897/hf-models/Qwen2.5-7B-Instruct"
export HF_HOME="/scratch/ap7897/.cache/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

mkdir -p "${TARGET_DIR}" "${HF_HOME}" "${TRANSFORMERS_CACHE}"

# HF_TOKEN must be exported before running this script:
#   export HF_TOKEN="hf_..."
if [ -z "${HF_TOKEN:-}" ]; then
    echo "WARNING: HF_TOKEN not set. Model download may fail for gated repos."
fi

echo "Downloading ${MODEL_ID} to ${TARGET_DIR}..."
python3 - <<EOF
from huggingface_hub import snapshot_download
import os
snapshot_download(
    repo_id=os.environ["MODEL_ID"],
    local_dir=os.environ["TARGET_DIR"],
    token=os.environ.get("HF_TOKEN"),
)
print("Download complete.")
EOF
