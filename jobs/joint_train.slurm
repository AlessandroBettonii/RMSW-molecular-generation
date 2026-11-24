#!/bin/bash
#SBATCH -A naiss2026-3-466-gpu
#SBATCH -p gpu
#SBATCH --job-name=joint_coord_atom
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/joint_train_%j.out
#SBATCH --error=logs/joint_train_%j.err

# Phase 4: joint coordinate + atom-type model trained with the coordinate
# release recipe (B_batch32_3M: batch 32, LR 1e-4, 93,750 optimizer steps,
# seed 0).  Same seed and batch size mean the same data order, model init,
# validation batches and validation (t, z) draws as the release checkpoint,
# so the validation coordinate loss is directly comparable to its 1.0751.
# Adjust --time to the cluster's measured throughput for the coordinate run.

set -euo pipefail

PROJECT_DIR="/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation"
cd "$PROJECT_DIR"

module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source .venv/bin/activate

mkdir -p logs checkpoints/joint
DATA_DIR="$PROJECT_DIR/data/qm9/smol"
NAME="coord_atom_B32_3M"

echo "Hostname: $(hostname)  Date: $(date)"
nvidia-smi

test -d "$DATA_DIR" || { echo "ERROR: Dataset directory not found: $DATA_DIR"; exit 1; }

python -u scripts/train_joint_baseline.py \
    --device cuda:0 \
    --data-dir "$DATA_DIR" \
    --checkpoint-dir "$PROJECT_DIR/checkpoints/joint/$NAME" \
    --batch-size 32 \
    --learning-rate 1e-4 \
    --max-optimizer-steps 93750 \
    --num-workers 0 \
    --log-interval 1 \
    --hash-sources \
    2>&1 | tee "logs/$NAME.log"

echo "Done: $(date)"
