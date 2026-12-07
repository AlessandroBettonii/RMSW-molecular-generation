#!/bin/bash
#SBATCH -A naiss2026-3-466-gpu
#SBATCH -p gpu
#SBATCH --job-name=molecule_eval
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/molecule_eval_%j.out
#SBATCH --error=logs/molecule_eval_%j.err

# Phase 6 RDKit evaluation (md/PHASE6_PLAN.md §10) of samples that already exist: no sampling.
# Usage: sbatch jobs/molecule_eval.slurm SAMPLES.pt [SAMPLES.pt ...]
#
# jobs/submit_seed_sweep.sh submits this once, after all 18 eval jobs (dependency afterany), with
# the 18 samples files as arguments. For each file it runs scripts/evaluate_molecules.py once,
# which decodes every variant in it (Gumbel: gumbel + uniform; Fisher: mixture_logs + eq28) and
# writes outputs/phase6/<name>_evalseed<E>_molecules.json. The <name>_evalseed<E>_eval.json next
# to the samples file is read for provenance; scripts/aggregate_seeds.py joins the two.
#
# Step 1 builds (or reuses) the training reference outputs/phase6/train_reference.json, which is
# gate G6: the training split decoded through the same code must sanitize at >= 0.99, else the
# job stops before scoring any sample. It is done once, before the loop, so the files never race
# to build it. Missing samples files (an eval job that failed) are skipped and reported; the job
# then exits non-zero so sacct shows it.
#
# The work is CPU-only (RDKit). --gpus=1 only follows the other jobs' account and partition
# convention; drop it if this allocation accepts CPU-only jobs. Expected time: ~4 min for the
# reference on first use, ~10 s per samples file.

set -euo pipefail

PROJECT_DIR="/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation"
cd "$PROJECT_DIR"

module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source .venv/bin/activate

DATA_DIR="$PROJECT_DIR/data/qm9/smol"
mkdir -p logs outputs/phase6

if [ "$#" -eq 0 ]; then
    echo "usage: sbatch jobs/molecule_eval.slurm SAMPLES.pt [SAMPLES.pt ...]"; exit 2
fi
if ! python -c "import rdkit" 2>/dev/null; then
    echo "ERROR: RDKit is not installed in the cluster venv. Install it once from a GPU (gh200) node, not"
    echo "the login node (x86, while the module and venv are aarch64):"
    echo "  srun -A naiss2026-3-466-gpu -p gpu --gpus=1 -t 00:15:00 --pty bash"
    echo "  module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb && source .venv/bin/activate && pip install rdkit==2025.9.2"
    exit 1
fi

echo "Hostname: $(hostname)  Date: $(date)"
python -c "import rdkit, torch; print('rdkit', rdkit.__version__, '| torch', torch.__version__)"

python -u scripts/evaluate_molecules.py --reference-only --data-dir "$DATA_DIR"

scored=0
failed=()
for samples in "$@"; do
    echo
    echo "=== $samples ==="
    if [ ! -f "$samples" ]; then
        echo "MISSING: $samples (did its eval job fail?)"
        failed+=("$samples")
        continue
    fi
    name=$(basename "$samples" _samples.pt)
    if python -u scripts/evaluate_molecules.py "$samples" --data-dir "$DATA_DIR" \
            --output "outputs/phase6/${name}_molecules.json"; then
        scored=$((scored + 1))
    else
        echo "FAILED: $samples"
        failed+=("$samples")
    fi
done

echo
echo "Scored $scored of $# samples files."
if [ "${#failed[@]}" -gt 0 ]; then
    printf 'Not scored: %s\n' "${failed[@]}"
    exit 1
fi
echo "Done: $(date)"
