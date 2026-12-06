#!/bin/bash
#SBATCH -A naiss2026-3-466-gpu
#SBATCH -p gpu
#SBATCH --job-name=fisher_full
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/fisher_full_%j.out
#SBATCH --error=logs/fisher_full_%j.err

# Fisher-Flow run 1: joint coordinates + atom types + formal charges + bonds,
# with the Fisher-Rao categorical path on all three fields
# (scripts/train_joint_baseline.py --path fisher --fields all;
# md/FISHER_FLOW_IMPLEMENTATION.md §17.4, §21).
#
# This is jobs/joint_train_full.slurm with one change, --path fisher. The run
# is paired with Phase 5 run 1, checkpoints/joint/full_L9H256_B32_S93750
# (§26 item 15 (c)): same initial parameters, same batches in the same order,
# same coordinate draws. They differ only in the categorical path.
#
#   *** Every default below must equal Phase 5's, or the pairing is void. ***
#   STEPS=93750 LAYERS=9 HIDDEN=256 BATCH=32 LR=1e-4, the same SEED, all loss
#   weights 1.0, no time weighting. Phase 5 used joint_train_full.slurm with
#   no overrides, which is exactly these values (its script default seed is 0).
#
# There are no loss-weight or time-weighting variables: --path fisher refuses
# any loss weight other than 1.0 and any --time-weighting other than none.
# Overriding STEPS / LAYERS / HIDDEN / BATCH / LR is allowed, but the job then
# warns that the run is NOT paired with Phase 5. It needs a same-recipe
# Gumbel run to pair with.
#
# Settings come from the environment:
#
#   NAME      checkpoint and log directory name, must start with fisher_
#             (default: fisher_full_L<LAYERS>H<HIDDEN>_B<BATCH>_S<STEPS>_seed<SEED>)
#   STEPS     optimizer steps                     (default: 93750)
#   LAYERS    EGNN message-passing layers         (default: 9)
#   HIDDEN    EGNN hidden width                   (default: 256)
#   BATCH     batch size                          (default: 32)
#   LR        learning rate                       (default: 1e-4)
#   SEED      training seed: init, batch order, noise (default: 0). Pair a
#             Fisher run with the Gumbel run of the SAME seed.
#
# Usage:
#   # Run 1
#   sbatch jobs/fisher_train_full.slurm
#   # Another training seed (jobs/submit_seed_sweep.sh does this for the whole sweep)
#   SEED=1 sbatch --job-name=fisher_full_seed1 --output=logs/fisher_full_seed1_%j.out \
#                 --error=logs/fisher_full_seed1_%j.err jobs/fisher_train_full.slurm
#
# A Fisher run starts in a fresh directory (§18.4). The fisher_ prefix keeps
# it apart from every Gumbel run, and the trainer refuses a resume across the
# two objectives in both directions anyway. Within one NAME the job RESUMES
# automatically from last.pt, so a budget longer than one allocation is reached
# by resubmitting the same command. Keep STEPS fixed across resubmissions of
# one NAME (the warmup-cosine schedule is built from it and restored from the
# checkpoint).
#
# Wall clock is expected to equal Phase 5's (one 12 h allocation): the Fisher
# path adds no parameters and no forward cost. Verify this on the first run.
#
# 9/256 checkpoints carry optimizer state and are 105.8 MB (100.9 MiB, measured
# on the §28.9 smoke checkpoint): do NOT push them to GitHub (100 MiB file
# limit). Copy logs/$NAME.log into logs/fisher/.

set -euo pipefail

PROJECT_DIR="/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation"
cd "$PROJECT_DIR"

module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source .venv/bin/activate

# The Phase 5 recipe, which the pairing needs.
PHASE5_STEPS=93750
PHASE5_LAYERS=9
PHASE5_HIDDEN=256
PHASE5_BATCH=32

STEPS="${STEPS:-$PHASE5_STEPS}"
LAYERS="${LAYERS:-$PHASE5_LAYERS}"
HIDDEN="${HIDDEN:-$PHASE5_HIDDEN}"
BATCH="${BATCH:-$PHASE5_BATCH}"
LR="${LR:-1e-4}"
SEED="${SEED:-0}"
case "$SEED" in (*[!0-9]*|"") echo "ERROR: SEED must be a non-negative integer, got '$SEED'"; exit 1 ;; esac

# LR is not part of the derived NAME, so a non-default LR needs an explicit
# NAME. Otherwise it would share a directory with the default run.
LR_DEFAULT=0
case "$LR" in 1e-4|1.0e-4|0.0001) LR_DEFAULT=1 ;; esac
if [ -z "${NAME:-}" ] && [ "$LR_DEFAULT" != 1 ]; then
    echo "ERROR: a non-default LR needs an explicit NAME (e.g. NAME=fisher_full_..._lr3e-4)"; exit 1
fi
NAME="${NAME:-fisher_full_L${LAYERS}H${HIDDEN}_B${BATCH}_S${STEPS}_seed${SEED}}"
case "$NAME" in
    fisher_*) ;;
    *) echo "ERROR: NAME must start with fisher_ (a fresh directory, §18.4); got '$NAME'"; exit 1 ;;
esac

PAIRED=1
if [ "$STEPS" != "$PHASE5_STEPS" ] || [ "$LAYERS" != "$PHASE5_LAYERS" ] || \
   [ "$HIDDEN" != "$PHASE5_HIDDEN" ] || [ "$BATCH" != "$PHASE5_BATCH" ] || [ "$LR_DEFAULT" != 1 ]; then
    PAIRED=0
fi

mkdir -p logs checkpoints/joint
DATA_DIR="$PROJECT_DIR/data/qm9/smol"
CHECKPOINT_DIR="$PROJECT_DIR/checkpoints/joint/$NAME"

echo "Hostname: $(hostname)  Date: $(date)"
echo "Fisher-Flow run $NAME: steps=$STEPS layers=$LAYERS hidden=$HIDDEN batch=$BATCH lr=$LR seed=$SEED"
if [ "$PAIRED" = 1 ]; then
    echo "Recipe equals Phase 5's: paired with checkpoints/joint/full_L9H256_B32_S93750_seed$SEED"
else
    echo "WARNING: recipe differs from Phase 5's (steps=$PHASE5_STEPS layers=$PHASE5_LAYERS" \
         "hidden=$PHASE5_HIDDEN batch=$PHASE5_BATCH lr=1e-4). This run is NOT paired with Phase 5."
fi
nvidia-smi

test -d "$DATA_DIR" || { echo "ERROR: Dataset directory not found: $DATA_DIR"; exit 1; }

RESUME=()
if [ -f "$CHECKPOINT_DIR/last.pt" ]; then
    echo "Resuming from $CHECKPOINT_DIR/last.pt"
    RESUME=(--resume-from "$CHECKPOINT_DIR/last.pt")
fi

python -u scripts/train_joint_baseline.py \
    --path fisher \
    --fields all \
    --device cuda:0 \
    --data-dir "$DATA_DIR" \
    --checkpoint-dir "$CHECKPOINT_DIR" \
    --batch-size "$BATCH" \
    --learning-rate "$LR" \
    --max-optimizer-steps "$STEPS" \
    --num-layers "$LAYERS" \
    --hidden-dim "$HIDDEN" \
    --seed "$SEED" \
    --num-workers 0 \
    --log-interval 1 \
    --hash-sources \
    "${RESUME[@]}" \
    2>&1 | tee -a "logs/$NAME.log"

echo "Done: $(date)"
echo "Next: sbatch jobs/fisher_eval.slurm checkpoints/joint/$NAME/best.pt"
