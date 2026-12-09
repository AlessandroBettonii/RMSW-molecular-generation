#!/bin/bash
#SBATCH -A naiss2026-3-466-gpu
#SBATCH -p gpu
#SBATCH --job-name=pair_geometry
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=logs/pair_geometry_%j.out
#SBATCH --error=logs/pair_geometry_%j.err

# Element-pair-resolved W1 and TV of the 18 seed-sweep samples files (scripts/pair_resolved_geometry.py).
# Re-scoring of samples that already exist: no training, no sampling. CPU-only work (--gpus=1 only follows the
# account and partition convention of the other jobs; drop it if this allocation accepts CPU-only jobs).
# Usage (project root, after the 18 evals have written outputs/phase5/*_samples.pt and outputs/fisher/*_samples.pt):
#   sbatch jobs/pair_resolved_geometry.slurm
# Outputs: outputs/seed_sweep/pair_resolved.{md,json}. The script stops if its two consistency gates fail
# (replayed atom counts differ from the saved ones; pooled W1 recomputed from the per-pair distances differs
# from the eval report), so a finished job with output means the reference is the one the pooled W1 used.

set -euo pipefail

PROJECT_DIR="/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation"
cd "$PROJECT_DIR"

module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source .venv/bin/activate

mkdir -p logs outputs/seed_sweep

echo "Hostname: $(hostname)  Date: $(date)"
ls outputs/phase5/*_samples.pt outputs/fisher/*_samples.pt | wc -l

python -u scripts/pair_resolved_geometry.py \
    --phase5-dir outputs/phase5 \
    --fisher-dir outputs/fisher \
    --data-dir "$PROJECT_DIR/data/qm9/smol" \
    --output-json outputs/seed_sweep/pair_resolved.json \
    --output-md outputs/seed_sweep/pair_resolved.md

echo "Done: $(date)"
