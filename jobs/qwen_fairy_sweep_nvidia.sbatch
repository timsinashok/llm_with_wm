#!/bin/bash
#SBATCH -J qwen_fairy_sweep
#SBATCH -p nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH -t 24:00:00
#SBATCH --chdir=/scratch/ap7897/dir_std
#SBATCH -o /scratch/ap7897/dir_std/logs/%x_%j.out
#SBATCH -e /scratch/ap7897/dir_std/logs/%x_%j.err

set -euo pipefail

module purge
CONDA_BASE="/share/apps/NYUAD5/miniconda/3-4.11.0"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate wm-qwen >/dev/null 2>&1

mkdir -p /scratch/ap7897/dir_std/logs
export HF_HOME="/scratch/ap7897/.cache/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
mkdir -p "${HF_HOME}" "${TRANSFORMERS_CACHE}"

MODEL_PATH="/scratch/ap7897/hf-models/Qwen2.5-7B-Instruct"
if [ -d "${MODEL_PATH}" ]; then
  QWEN_MODEL="${MODEL_PATH}"
else
  QWEN_MODEL="Qwen/Qwen2.5-7B-Instruct"
fi

echo "[$(date)] Starting qwen_fairy_sweep"
echo "Using model: ${QWEN_MODEL}"
echo "Working directory: $(pwd)"

python -u run_fairy_seed_sweep.py \
  --condition all_with_qwen \
  --num-tasks 100 \
  --depth 2 \
  --task-mode planning_3ply \
  --max-target-fraction 0.3 \
  --seed-start 1 \
  --num-seeds 10 \
  --qwen-model "${QWEN_MODEL}" \
  --max-new-tokens 128 \
  --qwen-max-steps 8 \
  --save-traces \
  --out-dir /scratch/ap7897/dir_std/artifacts/fairy_sweep_planning

echo "[$(date)] Fairy sweep completed"
