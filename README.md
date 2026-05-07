# LLM Tool-Use for Planning

Research codebase: evaluating Qwen 2.5 7B as a tool-using agent in novel game domains.

## Structure

```
phase1_baseline/
  game.py              4×4 Tic-Tac-Toe game logic
  world_model.py       World Model API + ToolTrace for TTT
  fairy_chess.py       Fairy Chess game logic (8×8, custom pieces)
  fairy_world_model.py World Model API for Fairy Chess (+ deep_eval variant)
  experiment.py        TTT experiment runner (all conditions)
  fairy_experiment.py  Fairy Chess experiment runner (all conditions)
  qwen_client.py       Qwen model client (shared cache, ReAct, no-tool)

run_experiment.py          Single-seed TTT run
run_fairy_experiment.py    Single-seed Fairy Chess run
run_phase1_seed_sweep.py   Multi-seed TTT sweep
run_fairy_seed_sweep.py    Multi-seed Fairy Chess sweep (--save-traces)
analyze_traces.py          Qualitative trace inspector

scripts/
  setup_qwen_env.sh    Create wm-qwen Conda environment
  download_qwen_model.sh Download Qwen weights to scratch

jobs/
  qwen_phase1_sweep_nvidia.sbatch   SLURM: TTT 10-seed sweep
  qwen_fairy_sweep_nvidia.sbatch    SLURM: Fairy 10-seed sweep + traces
  analyze_fairy_traces.sbatch       SLURM: CPU trace analysis
```

## Quick Start

```bash
# 1. Set up environment (first time only)
module load miniconda/3-4.11.0
bash scripts/setup_qwen_env.sh

# 2. Download model (optional — falls back to HF Hub)
export HF_TOKEN="hf_..."
bash scripts/download_qwen_model.sh

# 3. Submit sweeps
sbatch jobs/qwen_fairy_sweep_nvidia.sbatch
sbatch jobs/qwen_phase1_sweep_nvidia.sbatch

# 4. Inspect results
python analyze_traces.py --traces artifacts/fairy_sweep_planning/traces.json
```

## Conditions

| Condition | Description |
|---|---|
| `no_tool` | Random blind pick |
| `legal_only` | Random pick from legal moves |
| `one_step_sim` | Simulate all moves, pick immediate win |
| `n_step_sim` | Minimax DFS |
| `with_evaluator` | Minimax + heuristic (oracle) |
| `qwen_no_tool` | Qwen blind (no rules, no tools) |
| `qwen_rules_no_tool` | Qwen with rules but no simulator |
| `qwen_legal_only` | Qwen picks from legal-move list |
| `qwen_react` | Qwen ReAct loop with simulator |
| `qwen_react_deep_eval` | Qwen ReAct with 2-ply eval tool |

See `report.md` for full results and analysis.
