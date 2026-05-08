#!/bin/bash
#SBATCH --job-name=qwen_p2_sweep
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=28:00:00
#SBATCH --chdir=/scratch/ap7897/dir_std
#SBATCH --output=/scratch/ap7897/dir_std/logs/qwen_phase2_sweep_%j.out
#SBATCH --error=/scratch/ap7897/dir_std/logs/qwen_phase2_sweep_%j.err

echo "=== Phase 2 Fairy Chess sweep started at $(date) ==="
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"

module load miniconda/3-4.11.0
source "$(conda info --base)/etc/profile.d/conda.sh"

# Activate wm-qwen environment — show errors so failures are visible
conda activate wm-qwen
if [ $? -ne 0 ]; then
    echo "ERROR: conda activate wm-qwen failed. Run: conda env list to check."
    exit 1
fi
echo "Python: $(which python3) -- $(python3 --version)"

# Verify transformers is importable before we start the long sweep
python3 -c "import transformers; print('transformers', transformers.__version__)"
if [ $? -ne 0 ]; then
    echo "ERROR: transformers not found in active Python env. Aborting."
    exit 1
fi

export HF_HOME=/scratch/ap7897/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME

# Prefer local model if already downloaded
LOCAL_MODEL=/scratch/ap7897/models/Qwen2.5-7B-Instruct
if [ -d "$LOCAL_MODEL" ]; then
    MODEL_PATH="$LOCAL_MODEL"
else
    MODEL_PATH="Qwen/Qwen2.5-7B-Instruct"
fi
echo "Using model: $MODEL_PATH"

mkdir -p /scratch/ap7897/dir_std/logs
mkdir -p /scratch/ap7897/dir_std/artifacts

echo "=== Starting sweep at $(date) ==="

python3 run_phase2_seed_sweep.py \
    --seeds 0 1 2 3 4 5 6 7 8 9 \
    --n-tasks 100 \
    --oracle-depth 5 \
    --max-target-fraction 0.3 \
    --conditions random ab_depth3 qwen_1step qwen_multistep random_tree \
    --qwen-model "$MODEL_PATH" \
    --qwen-max-steps-1step 10 \
    --qwen-max-steps-multistep 25 \
    --random-tree-budget 25 \
    --save-traces

echo "=== Phase 2 sweep finished at $(date) ==="
