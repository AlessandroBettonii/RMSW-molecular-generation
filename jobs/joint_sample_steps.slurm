#!/bin/bash
#SBATCH -A naiss2026-3-466-gpu
#SBATCH -p gpu
#SBATCH --job-name=joint_steps
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=logs/joint_steps_%j.out
#SBATCH --error=logs/joint_steps_%j.err

# Phase 4 follow-up: how much of the sample error is Euler discretization?
#
# The B32_3M evaluation sampled with 100 steps and took 8 s for 2,000
# molecules, so more steps are nearly free.  If stability and the bond-length
# spread are flat in the number of steps, the error is in the model and the
# fix is budget or capacity (jobs/joint_train_scaled.slurm).  If they improve,
# part of it is the integrator and the release step count should go up.
#
# One checkpoint, one set of atom counts and one coordinate prior per step
# count (the seeds do not depend on --steps), so the runs are comparable.
# Validation losses are skipped: they do not depend on the sampler.
#
# Usage: sbatch jobs/joint_sample_steps.slurm [joint_checkpoint.pt]

set -euo pipefail

PROJECT_DIR="/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation"
cd "$PROJECT_DIR"

module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source .venv/bin/activate

mkdir -p logs outputs/phase4
DATA_DIR="$PROJECT_DIR/data/qm9/smol"
JOINT="${1:-checkpoints/joint/coord_atom_B32_3M/best.pt}"
NAME=$(basename "$(dirname "$JOINT")")
STEP_COUNTS="${STEP_COUNTS:-100 250 500 1000}"

echo "Hostname: $(hostname)  Date: $(date)"
echo "Checkpoint: $JOINT   step counts: $STEP_COUNTS"
nvidia-smi

for STEPS in $STEP_COUNTS; do
    echo ""
    echo "================ ${STEPS} sampler steps ================"
    python -u scripts/evaluate_joint.py "$JOINT" \
        --data-dir "$DATA_DIR" \
        --device cuda:0 \
        --skip-validation \
        --num-samples 2000 \
        --steps "$STEPS" \
        --batch-size 500 \
        --output "outputs/phase4/${NAME}_steps${STEPS}.json"
done

echo ""
echo "Summary (steps: atom stability / molecule stability / single fragment at 1.6 A):"
python - "$NAME" $STEP_COUNTS <<'PYTHON'
import json
import sys
from pathlib import Path

name, *step_counts = sys.argv[1:]
for steps in step_counts:
    path = Path("outputs/phase4") / f"{name}_steps{steps}.json"
    if not path.is_file():
        print(f"  {steps:>5s}: missing {path}")
        continue
    report = json.loads(path.read_text())
    for init, value in report["generated"].items():
        chemistry = value["chemistry"]
        pair = chemistry["pair_distances"].get("C-H", {})
        spread = pair.get("q75", 0.0) - pair.get("q25", 0.0)
        print(f"  {steps:>5s} {init:>8s}: {chemistry['atom_stability']:.3f} / "
              f"{chemistry['molecule_stability']:.4f} / "
              f"{chemistry['geometric_connectivity'].get('1.6', float('nan')):.3f}"
              f"   C-H IQR {spread:.3f} A")
PYTHON

echo "Done: $(date)"
