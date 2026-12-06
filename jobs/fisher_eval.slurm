#!/bin/bash
#SBATCH -A naiss2026-3-466-gpu
#SBATCH -p gpu
#SBATCH --job-name=fisher_eval
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --output=logs/fisher_eval_%j.out
#SBATCH --error=logs/fisher_eval_%j.err

# Fisher-Flow evaluation: validation losses on fixed draws (paired with the
# coordinate release checkpoint) and sampling under both inference fields.
# Usage: sbatch jobs/fisher_eval.slurm [fisher_checkpoint.pt [coordinate_checkpoint.pt]]
#
# This is jobs/joint_eval.slurm for Fisher checkpoints
# (md/FISHER_FLOW_IMPLEMENTATION.md §17.4.6, §21). Reports go to outputs/fisher/.
# Gumbel checkpoints are refused here: evaluate them with jobs/joint_eval.slurm.
#
# Pairing with the Phase 5 report (outputs/phase5/full_L9H256_B32_S93750_eval.json):
# --num-samples 2000, --steps 100, --batch-size 500 and --seed 0 must equal
# joint_eval.slurm's, which passes no --seed and gets the default 0. The
# sampling chunk k is seeded with seed + k, so the chunk size matters too.
# With these values both reports sample from the same atom counts and the
# same coordinate prior noise. The fixed validation draws use the same
# coordinate seed, so the per-t coordinate MSE is paired draw for draw.
#
# The checkpoint is sampled once per inference field, from identical counts,
# coordinate noise and categorical priors: mixture_logs is the primary sampler
# (md/FISHER_FLOW_IMPLEMENTATION.md §28.10, 2026-12-06) and eq28 is reported
# beside it. It is an inference-time choice: no retraining. --steps stays 100
# for both, equal to the Gumbel arm's, and both decode by argmax. The only
# Fisher start is uniform_sphere. The Phase 5 comparator row is its gumbel init.

set -euo pipefail

PROJECT_DIR="/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation"
cd "$PROJECT_DIR"

module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source .venv/bin/activate

DATA_DIR="$PROJECT_DIR/data/qm9/smol"
JOINT="${1:-checkpoints/joint/fisher_full_L9H256_B32_S93750/best.pt}"
COORD="${2:-checkpoints/release/coordinate_baseline_B_batch32_3M_best.pt}"
NAME=$(basename "$(dirname "$JOINT")")

# Path from the checkpoint itself, not from its directory name (§18.2 reader
# rule). Read with torch alone: setting PYTHONPATH as a command prefix here
# would REPLACE the one the PyTorch module exports (the failure of job 5838624).
OBJECTIVE=$(python -c "
import torch
print(torch.load('$JOINT', map_location='cpu', weights_only=False).get('objective'))")
case "$OBJECTIVE" in
    joint_coordinate_atom_charge_bond_fisher) PHASE_DIR=outputs/fisher ;;
    joint_coordinate_atom_charge_bond|joint_coordinate_atom)
        echo "ERROR: $JOINT is a Gumbel checkpoint ($OBJECTIVE); use jobs/joint_eval.slurm"; exit 1 ;;
    *) echo "ERROR: $JOINT has objective '$OBJECTIVE', not a Fisher-Flow joint checkpoint"; exit 1 ;;
esac
mkdir -p logs "$PHASE_DIR"

echo "Hostname: $(hostname)  Date: $(date)"
echo "Checkpoint $JOINT: objective $OBJECTIVE -> $PHASE_DIR"
nvidia-smi

python -u scripts/evaluate_joint.py "$JOINT" \
    --coordinate-checkpoint "$COORD" \
    --data-dir "$DATA_DIR" \
    --device cuda:0 \
    --num-samples 2000 \
    --steps 100 \
    --batch-size 500 \
    --seed 0 \
    --inits uniform_sphere \
    --inference-fields mixture_logs eq28 \
    --output "$PHASE_DIR/${NAME}_eval.json" \
    --save-samples "$PHASE_DIR/${NAME}_samples.pt"

echo "Done: $(date)"
