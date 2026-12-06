#!/bin/bash
#SBATCH -A naiss2026-3-466-gpu
#SBATCH -p gpu
#SBATCH --job-name=joint_full
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/joint_full_%j.out
#SBATCH --error=logs/joint_full_%j.err

# Phase 5: joint coordinates + atom types + formal charges + bonds
# (scripts/train_joint_baseline.py --fields all; md/PHASE5_PLAN.md).
#
# Defaults are the recipe proposed for gate G1 in md/PHASE4_SAMPLE_QUALITY.md §9:
# capacity 9 layers / 256 hidden at 93,750 steps, batch 32, LR 1e-4. Its
# same-recipe Phase 4 baseline is checkpoints/joint/coord_atom_L9H256_3M/best.pt.
# Run 1 is unweighted (all four loss weights 1.0), per PHASE5_PLAN.md §7.
#
# Settings come from the environment:
#
#   NAME      checkpoint and log directory name   (default: derived below,
#             full_L<LAYERS>H<HIDDEN>_B<BATCH>_S<STEPS>_seed<SEED>)
#   STEPS     optimizer steps                     (default: 93750)
#   LAYERS    EGNN message-passing layers         (default: 9)
#   HIDDEN    EGNN hidden width                   (default: 256)
#   BATCH     batch size                          (default: 32)
#   LR        learning rate                       (default: 1e-4)
#   SEED      training seed: init, batch order, noise (default: 0)
#   COORD_W, ATOM_W, CHARGE_W, BOND_W  loss weights (default: 1.0 each)
#
# Usage:
#   # Run 1, the Phase 5 baseline
#   sbatch jobs/joint_train_full.slurm
#   # Another training seed: its own directory, log and checkpoints, all carrying _seed<N>
#   SEED=1 sbatch --job-name=joint_full_seed1 --output=logs/joint_full_seed1_%j.out \
#                 --error=logs/joint_full_seed1_%j.err jobs/joint_train_full.slurm
#   (jobs/submit_seed_sweep.sh does this for the whole sweep.)
#   # Run 2, ONLY if run 1's class-resolved diagnostics show collapse (PHASE5_PLAN.md §7, gate G4)
#   ATOM_W=0.2 NAME=full_L9H256_B32_S93750_wA0.2 sbatch jobs/joint_train_full.slurm
#   # Same fields at the budget recipe (4/128), if G1 goes the other way
#   STEPS=937500 LAYERS=4 HIDDEN=128 sbatch jobs/joint_train_full.slurm
#
# A Phase 5 run must start in a fresh directory: the trainer refuses to resume
# a checkpoint whose objective, loss terms or loss weights differ, so it will
# never continue a Phase 4 coord_atom_* run (and must not: that schedule has
# decayed). Within one NAME it RESUMES automatically from last.pt, so a budget
# longer than one allocation is reached by resubmitting the same command. Keep
# STEPS fixed across resubmissions of one NAME (the cosine schedule is built
# from it).
#
# 9/256 checkpoints carry optimizer state and are about 95 MB: do NOT push them
# to GitHub (100 MiB file limit). Copy logs/$NAME.log into logs/phase5/.

set -euo pipefail

PROJECT_DIR="/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation"
cd "$PROJECT_DIR"

module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source .venv/bin/activate

STEPS="${STEPS:-93750}"
LAYERS="${LAYERS:-9}"
HIDDEN="${HIDDEN:-256}"
BATCH="${BATCH:-32}"
LR="${LR:-1e-4}"
COORD_W="${COORD_W:-1.0}"
ATOM_W="${ATOM_W:-1.0}"
CHARGE_W="${CHARGE_W:-1.0}"
BOND_W="${BOND_W:-1.0}"
SEED="${SEED:-0}"
case "$SEED" in (*[!0-9]*|"") echo "ERROR: SEED must be a non-negative integer, got '$SEED'"; exit 1 ;; esac

# A weighted run must say so in its name, or two different objectives would
# share a directory (the trainer would refuse the resume, but only after queueing).
if [ -z "${NAME:-}" ]; then
    for weight in "$COORD_W" "$ATOM_W" "$CHARGE_W" "$BOND_W"; do
        if [ "$weight" != "1.0" ] && [ "$weight" != "1" ]; then
            echo "ERROR: non-default loss weights need an explicit NAME (e.g. NAME=full_..._wA0.2)"; exit 1
        fi
    done
fi
NAME="${NAME:-full_L${LAYERS}H${HIDDEN}_B${BATCH}_S${STEPS}_seed${SEED}}"

mkdir -p logs checkpoints/joint
DATA_DIR="$PROJECT_DIR/data/qm9/smol"
CHECKPOINT_DIR="$PROJECT_DIR/checkpoints/joint/$NAME"

echo "Hostname: $(hostname)  Date: $(date)"
echo "Phase 5 run $NAME: steps=$STEPS layers=$LAYERS hidden=$HIDDEN batch=$BATCH lr=$LR seed=$SEED"
echo "Loss weights: coord=$COORD_W atom=$ATOM_W charge=$CHARGE_W bond=$BOND_W"
nvidia-smi

test -d "$DATA_DIR" || { echo "ERROR: Dataset directory not found: $DATA_DIR"; exit 1; }

RESUME=()
if [ -f "$CHECKPOINT_DIR/last.pt" ]; then
    echo "Resuming from $CHECKPOINT_DIR/last.pt"
    RESUME=(--resume-from "$CHECKPOINT_DIR/last.pt")
fi

python -u scripts/train_joint_baseline.py \
    --fields all \
    --device cuda:0 \
    --data-dir "$DATA_DIR" \
    --checkpoint-dir "$CHECKPOINT_DIR" \
    --batch-size "$BATCH" \
    --learning-rate "$LR" \
    --max-optimizer-steps "$STEPS" \
    --num-layers "$LAYERS" \
    --hidden-dim "$HIDDEN" \
    --coord-weight "$COORD_W" \
    --atom-weight "$ATOM_W" \
    --charge-weight "$CHARGE_W" \
    --bond-weight "$BOND_W" \
    --seed "$SEED" \
    --num-workers 0 \
    --log-interval 1 \
    --hash-sources \
    "${RESUME[@]}" \
    2>&1 | tee -a "logs/$NAME.log"

echo "Done: $(date)"
echo "Next: sbatch jobs/joint_eval.slurm checkpoints/joint/$NAME/best.pt"
