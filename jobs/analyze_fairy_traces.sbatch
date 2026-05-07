#!/bin/bash
#SBATCH -J fairy_trace_analysis
#SBATCH -p compute
#SBATCH -c 2
#SBATCH -t 00:30:00
#SBATCH --chdir=/scratch/ap7897/dir_std
#SBATCH -o /scratch/ap7897/dir_std/logs/%x_%j.out
#SBATCH -e /scratch/ap7897/dir_std/logs/%x_%j.err

# CPU-only trace analysis job — no GPU needed.

set -euo pipefail

module purge
CONDA_BASE="/share/apps/NYUAD5/miniconda/3-4.11.0"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate wm-qwen >/dev/null 2>&1

TRACES="artifacts/fairy_sweep_planning/traces.json"
if [ ! -f "${TRACES}" ]; then
  echo "ERROR: ${TRACES} not found. Run fairy sweep with --save-traces first."
  exit 1
fi

echo "[$(date)] Starting trace analysis"
python -u analyze_traces.py --traces "${TRACES}" --n-examples 5
echo "[$(date)] Trace analysis complete"
