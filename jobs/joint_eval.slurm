#!/bin/bash
#SBATCH -A naiss2026-3-466-gpu
#SBATCH -p gpu
#SBATCH --job-name=joint_eval
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=logs/joint_eval_%j.out
#SBATCH --error=logs/joint_eval_%j.err

# Phase 4 evaluation: validation losses on fixed draws (paired with the
# coordinate release checkpoint) and sampling from both init values.
# Usage: sbatch jobs/joint_eval.slurm [joint_checkpoint.pt [coordinate_checkpoint.pt]]

set -euo pipefail

PROJECT_DIR="/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation"
cd "$PROJECT_DIR"

module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source .venv/bin/activate

mkdir -p logs outputs/phase4
DATA_DIR="$PROJECT_DIR/data/qm9/smol"
JOINT="${1:-checkpoints/joint/coord_atom_B32_3M/best.pt}"
COORD="${2:-checkpoints/release/coordinate_baseline_B_batch32_3M_best.pt}"
NAME=$(basename "$(dirname "$JOINT")")

echo "Hostname: $(hostname)  Date: $(date)"
nvidia-smi

python -u scripts/evaluate_joint.py "$JOINT" \
    --coordinate-checkpoint "$COORD" \
    --data-dir "$DATA_DIR" \
    --device cuda:0 \
    --num-samples 2000 \
    --steps 100 \
    --batch-size 500 \
    --output "outputs/phase4/${NAME}_eval.json" \
    --save-samples "outputs/phase4/${NAME}_samples.pt"

echo "Done: $(date)"
