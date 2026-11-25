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
# Train the joint model on a few hundred molecules until it has memorized them,
# then sample at the sizes it trained on.  A model that has effectively
# memorized its training set must be able to emit chemically stable
# geometries.  If stability stays near zero here, no amount of budget or
# capacity will help and there is a defect in the path, the objective or the
# sampler.  If it is high, the architecture and flow are sound and the B32_3M
# result is a scale problem.
#
# "Memorized" is NOT "training loss near zero".  The flow-matching loss has a
# positive floor even for a perfect memorizer: near t=0 the noisy state does not
# say which molecule (or which rotation of it) it will become, so the target
# velocity has irreducible variance there.  Read the per-time losses on the
# training molecules instead (the evaluation prints them on the train split).
# The path is deterministic given its endpoints (x_t = (1-t) z + t x), so once
# x_t identifies the molecule the target has no variance left: memorization
# means the coordinate loss in the last bins, t >= 0.8, goes towards zero.
# Those bins set the final geometry.  For scale, the full-data B32_3M model
# scores c=0.623 at [0.8) and c=0.453 at [0.9) on validation molecules.
#
# Cheap by design: a small subset, so this is minutes, not hours.  Run it
# before committing GPU-days to jobs/joint_train_scaled.slurm.
#
# This runs at the BASELINE 4-layer / 128-wide capacity on purpose.  It tests
# the implementation, not a new architecture: a model that cannot reproduce
# molecules it has memorized is broken at any size.  Capacity is varied only
# in jobs/joint_train_scaled.slurm.
#
#   MOLECULES  training molecules                        (default: 256)
#   STEPS      optimizer steps                           (default: 20000)
#   EVAL_ONLY  1 = skip training, re-evaluate last.pt    (default: 0)
#
# The subset is the first MOLECULES of the training split, which in QM9's file
# order are its smallest molecules (for 256: 3-20 atoms, mean 11.6, against
# 3-29 and 18.0 for the full split).  The evaluation therefore passes
# --train-subset so atom counts, class frequencies and the reference
# chemistry all come from those same molecules.  Without it, about a third of
# the samples request a size the subset never contained (the first run of this
# job, 2026-11-24, did exactly that and is inconclusive for this reason).
#
# Usage:
#   sbatch jobs/joint_overfit_check.slurm                 # train, then evaluate
#   EVAL_ONLY=1 sbatch jobs/joint_overfit_check.slurm     # re-score an existing run

set -euo pipefail

PROJECT_DIR="/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation"
cd "$PROJECT_DIR"

module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source .venv/bin/activate

MOLECULES="${MOLECULES:-256}"
STEPS="${STEPS:-20000}"
EVAL_ONLY="${EVAL_ONLY:-0}"
NAME="joint_overfit_${MOLECULES}"

mkdir -p logs outputs/phase4 checkpoints/joint
DATA_DIR="$PROJECT_DIR/data/qm9/smol"
CHECKPOINT_DIR="$PROJECT_DIR/checkpoints/joint/$NAME"

echo "Hostname: $(hostname)  Date: $(date)"
echo "Overfit check on $MOLECULES molecules ($STEPS steps, EVAL_ONLY=$EVAL_ONLY)"
nvidia-smi

test -d "$DATA_DIR" || { echo "ERROR: Dataset directory not found: $DATA_DIR"; exit 1; }

if [ "$EVAL_ONLY" = "1" ]; then
    test -f "$CHECKPOINT_DIR/last.pt" || { echo "ERROR: EVAL_ONLY=1 but $CHECKPOINT_DIR/last.pt is missing"; exit 1; }
    echo "EVAL_ONLY=1: skipping training, re-evaluating $CHECKPOINT_DIR/last.pt"
else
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
fi

# last.pt, not best.pt: the lowest training loss is what this test wants.
# --train-subset: sample the sizes the model trained on, calibrate against the
# same molecules.  --validation-split train: the per-time losses are printed on
# the memorized molecules ("by t" line), which is the memorization criterion.
python -u scripts/evaluate_joint.py "$CHECKPOINT_DIR/last.pt" \
    --data-dir "$DATA_DIR" \
    --device cuda:0 \
    --train-subset "$MOLECULES" \
    --validation-split train \
    --num-samples 500 \
    --steps 500 \
    --batch-size 250 \
    --inits gumbel \
    --output "outputs/phase4/${NAME}_subset_eval.json" \
    --save-samples "outputs/phase4/${NAME}_subset_samples.pt" \
    2>&1 | tee -a "logs/$NAME.log"

echo "Done: $(date)"
echo "Read the 'by t' coordinate losses (memorized? t >= 0.8 near zero) and then"
echo "'stability: atom ... | molecule ...' against the subset's reference line."
echo "Memorized but near-zero stability => implementation defect; high => scale problem."
