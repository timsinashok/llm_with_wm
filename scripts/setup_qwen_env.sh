#!/bin/bash
# Set up the wm-qwen Conda environment for Qwen inference.
set -euo pipefail

ENV_NAME="wm-qwen"
PYTHON_VERSION="3.10"

CONDA_BASE="$(conda info --base 2>/dev/null || echo '/share/apps/NYUAD5/miniconda/3-4.11.0')"
source "${CONDA_BASE}/etc/profile.d/conda.sh"

# Check if environment already exists
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "Conda env '${ENV_NAME}' already exists — skipping creation."
else
    echo "Creating conda env '${ENV_NAME}' with Python ${PYTHON_VERSION}..."
    conda create -y -n "${ENV_NAME}" python="${PYTHON_VERSION}"
fi

conda activate "${ENV_NAME}" >/dev/null 2>&1
echo "Installing dependencies..."
pip install --upgrade pip -q
pip install -r requirements.txt -q
pip install -r requirements-qwen.txt -q
echo "Done. Activate with: conda activate ${ENV_NAME}"
