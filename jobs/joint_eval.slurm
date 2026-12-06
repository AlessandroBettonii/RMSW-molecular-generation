#!/bin/bash
#SBATCH -A naiss2026-3-466-gpu
#SBATCH -p gpu
#SBATCH --job-name=joint_eval
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --output=logs/joint_eval_%j.out
#SBATCH --error=logs/joint_eval_%j.err

# Joint evaluation: validation losses on fixed draws (paired with the
# coordinate release checkpoint) and sampling from both init values.
# Usage: [EVAL_SEED=N] sbatch jobs/joint_eval.slurm [joint_checkpoint.pt [coordinate_checkpoint.pt]]
#
# EVAL_SEED (default 0, the value this job always used) seeds the atom counts and the prior
# noise; outputs are named <checkpoint dir>_evalseed<EVAL_SEED>_{eval.json,samples.pt}, and the
# directory name carries the training seed (..._seed<N>). Use eval seeds at least 10 apart
# (chunk k of seed s is seeded s+k). Pair with jobs/fisher_eval.slurm at the same EVAL_SEED.
#
# Works for Phase 4 (coordinates + atom types) and Phase 5 (+ charges + bonds)
# checkpoints. evaluate_joint.py reads the checkpoint's loss_terms and samples
# exactly the fields it trained; Phase 5 reports go to outputs/phase5/ and add
# the charge/bond diagnostics, three stability tables and the bond checks.

set -euo pipefail

PROJECT_DIR="/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation"
cd "$PROJECT_DIR"

module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source .venv/bin/activate

DATA_DIR="$PROJECT_DIR/data/qm9/smol"
JOINT="${1:-checkpoints/joint/coord_atom_B32_3M/best.pt}"
COORD="${2:-checkpoints/release/coordinate_baseline_B_batch32_3M_best.pt}"
NAME=$(basename "$(dirname "$JOINT")")
EVAL_SEED="${EVAL_SEED:-0}"
case "$EVAL_SEED" in (*[!0-9]*|"") echo "ERROR: EVAL_SEED must be a non-negative integer, got '$EVAL_SEED'"; exit 1 ;; esac
OUT="${NAME}_evalseed${EVAL_SEED}"

# Phase from the checkpoint itself, not from its directory name.  Read with torch
# alone: the project scripts put src/ on sys.path themselves, and setting
# PYTHONPATH as a command prefix here would REPLACE the one the PyTorch module
# exports, hiding numpy and torch (the failure of job 5838624).
OBJECTIVE=$(python -c "
import torch
print(torch.load('$JOINT', map_location='cpu', weights_only=False).get('objective'))")
case "$OBJECTIVE" in
    joint_coordinate_atom_charge_bond) PHASE_DIR=outputs/phase5 ;;
    joint_coordinate_atom) PHASE_DIR=outputs/phase4 ;;
    *) echo "ERROR: $JOINT has objective '$OBJECTIVE', not a joint checkpoint"; exit 1 ;;
esac
mkdir -p logs "$PHASE_DIR"

echo "Hostname: $(hostname)  Date: $(date)"
echo "Checkpoint $JOINT: objective $OBJECTIVE, eval seed $EVAL_SEED -> $PHASE_DIR/$OUT"
nvidia-smi

python -u scripts/evaluate_joint.py "$JOINT" \
    --coordinate-checkpoint "$COORD" \
    --data-dir "$DATA_DIR" \
    --device cuda:0 \
    --num-samples 2000 \
    --steps 100 \
    --batch-size 500 \
    --seed "$EVAL_SEED" \
    --output "$PHASE_DIR/${OUT}_eval.json" \
    --save-samples "$PHASE_DIR/${OUT}_samples.pt"

echo "Done: $(date)"
