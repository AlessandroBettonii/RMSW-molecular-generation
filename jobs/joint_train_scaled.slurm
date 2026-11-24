#!/bin/bash
#SBATCH -A naiss2026-3-466-gpu
#SBATCH -p gpu
#SBATCH --job-name=joint_scaled
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/joint_scaled_%j.out
#SBATCH --error=logs/joint_scaled_%j.err

# Phase 4 follow-up: joint training at a larger budget and/or capacity.
#
# The B32_3M run reached 93,750 steps at batch 32 = 3.0M molecule
# presentations = 31 epochs, with a 4-layer / 128-wide EGNN.  Its samples have
# correct mean bond lengths but 3-4x too much spread, which puts EDM atom
# stability at 0.59 and molecule stability at 0.000 (see
# md/PHASE4_SAMPLE_QUALITY.md).  Budget and capacity are the two leading
# suspects; this job varies either, one at a time.
#
# Settings come from the environment so one file covers the whole grid:
#
#   NAME     checkpoint and log directory name     (default: derived below)
#   STEPS    optimizer steps                       (default: 937500 = ~310 epochs)
#   LAYERS   EGNN message-passing layers           (default: 4, the baseline)
#   HIDDEN   EGNN hidden width                     (default: 128, the baseline)
#   BATCH    batch size                            (default: 32, the baseline)
#   LR       learning rate                         (default: 1e-4, the baseline)
#
# Usage:
#   # A. budget only: same 4/128 model, 10x the steps
#   sbatch jobs/joint_train_scaled.slurm
#   # B. capacity only: EDM-sized 9/256 model at the original 93,750 steps
#   STEPS=93750 LAYERS=9 HIDDEN=256 NAME=coord_atom_L9H256_3M sbatch jobs/joint_train_scaled.slurm
#   # C. both
#   LAYERS=9 HIDDEN=256 NAME=coord_atom_L9H256_30M sbatch jobs/joint_train_scaled.slurm
#
# Change exactly one of budget and capacity per run, otherwise the result does
# not attribute the improvement to either.
#
# The job RESUMES automatically from last.pt in the checkpoint directory, so a
# budget longer than one wall-clock allocation is reached by resubmitting the
# same command (optionally chained: sbatch --dependency=afterok:<id> ...).
# The trainer refuses a resume whose model configuration differs, so a new
# capacity needs a new NAME.
#
# Keep STEPS fixed across the resubmissions of one NAME.  The warmup-cosine
# schedule is built from it and restored from the checkpoint, so raising it
# mid-run leaves the learning rate at the end of the *old* schedule.  For the
# same reason this job starts fresh rather than continuing
# checkpoints/joint/coord_atom_B32_3M: that run's schedule has already decayed
# to min_learning_rate, so warm-starting from it would train at ~1e-6 and is
# not the same experiment as a longer schedule.

set -euo pipefail

PROJECT_DIR="/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation"
cd "$PROJECT_DIR"

module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source .venv/bin/activate

STEPS="${STEPS:-937500}"
LAYERS="${LAYERS:-4}"
HIDDEN="${HIDDEN:-128}"
BATCH="${BATCH:-32}"
LR="${LR:-1e-4}"
NAME="${NAME:-coord_atom_L${LAYERS}H${HIDDEN}_B${BATCH}_S${STEPS}}"

mkdir -p logs checkpoints/joint
DATA_DIR="$PROJECT_DIR/data/qm9/smol"
CHECKPOINT_DIR="$PROJECT_DIR/checkpoints/joint/$NAME"

echo "Hostname: $(hostname)  Date: $(date)"
echo "Run $NAME: steps=$STEPS layers=$LAYERS hidden=$HIDDEN batch=$BATCH lr=$LR"
nvidia-smi

test -d "$DATA_DIR" || { echo "ERROR: Dataset directory not found: $DATA_DIR"; exit 1; }

# Continue an earlier allocation of the same run when one is present.
RESUME=()
if [ -f "$CHECKPOINT_DIR/last.pt" ]; then
    echo "Resuming from $CHECKPOINT_DIR/last.pt"
    RESUME=(--resume-from "$CHECKPOINT_DIR/last.pt")
fi

python -u scripts/train_joint_baseline.py \
    --device cuda:0 \
    --data-dir "$DATA_DIR" \
    --checkpoint-dir "$CHECKPOINT_DIR" \
    --batch-size "$BATCH" \
    --learning-rate "$LR" \
    --max-optimizer-steps "$STEPS" \
    --num-layers "$LAYERS" \
    --hidden-dim "$HIDDEN" \
    --num-workers 0 \
    --log-interval 5 \
    --hash-sources \
    "${RESUME[@]}" \
    2>&1 | tee -a "logs/$NAME.log"

echo "Done: $(date)"
echo "Next: sbatch jobs/joint_eval.slurm checkpoints/joint/$NAME/best.pt"
