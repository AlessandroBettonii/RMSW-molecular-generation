#!/bin/bash
#SBATCH -A naiss2026-3-466-gpu
#SBATCH -p gpu
#SBATCH --job-name=coord_batch_sweep
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/coord_sweep_%j.out
#SBATCH --error=logs/coord_sweep_%j.err

set -euo pipefail

# Project directory
PROJECT_DIR="/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation"

cd "$PROJECT_DIR"

module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source .venv/bin/activate

mkdir -p logs
mkdir -p checkpoints/batch-sweep

DATA_DIR="$PROJECT_DIR/data/qm9/smol"
LR=1e-4

# Initial checks
echo "=========================================="
echo "Coordinate Baseline - Batch Size Sweep"
echo "=========================================="

echo "Hostname: $(hostname)"
echo "Date: $(date)"
echo "GPU:"
nvidia-smi

test -d "$DATA_DIR" || {
    echo "ERROR: Dataset directory not found: $DATA_DIR"
    exit 1
}

test -f scripts/train_coordinate_baseline.py || {
    echo "ERROR: Training script not found"
    exit 1
}

# Training function
run_experiment() {

    local NAME=$1
    local BATCH_SIZE=$2
    local STEPS=$3

    echo ""
    echo "=========================================="
    echo "Experiment: $NAME"
    echo "Batch size: $BATCH_SIZE"
    echo "Optimizer steps: $STEPS"
    echo "Learning rate: $LR"
    echo "=========================================="

    local CHECKPOINT_DIR="$PROJECT_DIR/checkpoints/batch-sweep/$NAME"
    local LOG_FILE="$PROJECT_DIR/logs/$NAME.log"

    mkdir -p "$CHECKPOINT_DIR"

    srun python -u scripts/train_coordinate_baseline.py \
        --device cuda:0 \
        --data-dir "$DATA_DIR" \
        --checkpoint-dir "$CHECKPOINT_DIR" \
        --batch-size "$BATCH_SIZE" \
        --num-workers 0 \
        --learning-rate "$LR" \
        --max-optimizer-steps "$STEPS" \
        --log-interval 1 \
        2>&1 | tee "$LOG_FILE"

    echo "Finished: $NAME"
    echo "Date: $(date)"
}

# ==========================================
# TEST A: SAME OPTIMIZER STEPS
# ==========================================

run_experiment "A_batch32_10k" 32 10000
run_experiment "A_batch64_10k" 64 10000
run_experiment "A_batch128_10k" 128 10000

# ==========================================
# TEST B: SAME NUMBER OF MOLECULES
# ==========================================

run_experiment "B_batch32_3M" 32 93750
run_experiment "B_batch64_3M" 64 46875
run_experiment "B_batch128_3M" 128 23438

echo ""
echo "=========================================="
echo "ALL SIX EXPERIMENTS COMPLETED"
echo "=========================================="

date
nvidia-smi
