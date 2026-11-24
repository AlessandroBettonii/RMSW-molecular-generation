#!/bin/bash
#SBATCH -A naiss2026-3-466-gpu
#SBATCH -p gpu
#SBATCH --job-name=joint_overfit
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/joint_overfit_%j.out
#SBATCH --error=logs/joint_overfit_%j.err

# Phase 4 follow-up: separate "under-trained" from "broken".
#
# Train the joint model on a few hundred molecules until the training loss is
# near zero, then sample.  A model that has effectively memorized its training
# set must be able to emit chemically stable geometries.  If stability stays
# near zero here, no amount of budget or capacity will help and there is a
# defect in the path, the objective or the sampler.  If it is high, the
# architecture and flow are sound and the B32_3M result is a scale problem.
#
# Cheap by design: a small subset, so this is minutes, not hours.  Run it
# before committing GPU-days to jobs/joint_train_scaled.slurm.
#
# This runs at the BASELINE 4-layer / 128-wide capacity on purpose.  It tests
# the implementation, not a new architecture: a model that cannot reproduce
# molecules it has memorized is broken at any size.  Capacity is varied only
# in jobs/joint_train_scaled.slurm.
#
#   MOLECULES  training molecules      (default: 256)
#   STEPS      optimizer steps         (default: 20000)
#
# Caveat: the evaluation's atom-count prior comes from the full training
# split, so some requested sizes will be ones the subset never contained.
# Read the stability numbers, not the diversity numbers, from this run.
#
# Usage: sbatch jobs/joint_overfit_check.slurm

set -euo pipefail

PROJECT_DIR="/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation"
cd "$PROJECT_DIR"

module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source .venv/bin/activate

MOLECULES="${MOLECULES:-256}"
STEPS="${STEPS:-20000}"
NAME="joint_overfit_${MOLECULES}"

mkdir -p logs outputs/phase4 checkpoints/joint
DATA_DIR="$PROJECT_DIR/data/qm9/smol"
CHECKPOINT_DIR="$PROJECT_DIR/checkpoints/joint/$NAME"

echo "Hostname: $(hostname)  Date: $(date)"
echo "Overfitting $MOLECULES molecules for $STEPS steps"
nvidia-smi

test -d "$DATA_DIR" || { echo "ERROR: Dataset directory not found: $DATA_DIR"; exit 1; }

# Validation is the first MOLECULES of the *val* split, so its loss is not
# meaningful on a deliberately overfitted run; it exists only because the
# trainer requires a validation loader when checkpointing.  Watch the TRAIN
# loss in the log, and note that the evaluation below uses last.pt, since
# best.pt is selected on that meaningless validation loss.
python -u scripts/train_joint_baseline.py \
    --device cuda:0 \
    --data-dir "$DATA_DIR" \
    --checkpoint-dir "$CHECKPOINT_DIR" \
    --batch-size 32 \
    --learning-rate 3e-4 \
    --max-optimizer-steps "$STEPS" \
    --max-train-molecules "$MOLECULES" \
    --max-validation-molecules "$MOLECULES" \
    --num-workers 0 \
    --log-interval 20 \
    2>&1 | tee "logs/$NAME.log"

# last.pt, not best.pt: the lowest training loss is what this test wants.
python -u scripts/evaluate_joint.py "$CHECKPOINT_DIR/last.pt" \
    --data-dir "$DATA_DIR" \
    --device cuda:0 \
    --skip-validation \
    --num-samples 500 \
    --steps 500 \
    --batch-size 250 \
    --inits gumbel \
    --output "outputs/phase4/${NAME}_eval.json" \
    2>&1 | tee -a "logs/$NAME.log"

echo "Done: $(date)"
echo "Read 'stability: atom ... | molecule ...' above."
echo "Near zero after memorizing => implementation defect; high => scale problem."
