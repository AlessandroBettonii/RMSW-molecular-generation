#!/bin/bash
# Seed sweep for the Gumbel-Softmax vs Fisher-Flow comparison.
#
#   Training seeds 0, 1, 2   seed 0 is the existing pair of runs; seeds 1 and 2 are retrained
#                            for BOTH arms with the same recipe (9 layers, 256 hidden, batch 32,
#                            LR 1e-4, 93,750 steps). A Gumbel and a Fisher run of the same seed
#                            share initial parameters, batches and coordinate draws.
#   Eval seeds 0, 1000, 2000 every checkpoint is sampled at each eval seed (2,000 molecules,
#                            100 steps, batch 500, argmax decoding), with both inference fields
#                            for Fisher. Spaced by 1000 because chunk k of eval seed s is seeded
#                            s+k: seeds 0 and 1 would share noise streams.
#
#   RDKit (Phase 6)          after the 18 evals, one jobs/molecule_eval.slurm job decodes each of
#                            the 18 samples files once (every variant in it) with RDKit. It waits
#                            for all 18 with afterany, so one failed eval does not cancel it: the
#                            missing file is skipped and reported.
#
# Usage (from the project root, on the cluster):
#   jobs/submit_seed_sweep.sh train    submit the 4 training jobs (Gumbel and Fisher, seeds 1, 2)
#   jobs/submit_seed_sweep.sh eval     submit the 18 evals (6 checkpoints x 3 eval seeds) and the
#                                      RDKit job behind them; needs all 6 best.pt to exist
#   jobs/submit_seed_sweep.sh all      train, then each seed's evals queued behind its training,
#                                      then the RDKit job behind all 18 evals
#   jobs/submit_seed_sweep.sh rdkit    only the RDKit job, on samples files that already exist
#   jobs/submit_seed_sweep.sh rdkit JOBID [JOBID ...]
#                                      only the RDKit job, queued behind eval jobs already submitted
#                                      (afterany), e.g. the ids from: squeue -u $USER -h -o %i
#   DRY_RUN=1 jobs/submit_seed_sweep.sh all    print the sbatch commands only
#
# Naming. Checkpoints: checkpoints/joint/{,fisher_}full_L9H256_B32_S93750_seed<N>/. Training logs:
# logs/<name>.log (written by the job) and logs/{joint,fisher}_full_seed<N>_<jobid>.{out,err}.
# Eval reports: outputs/{phase5,fisher}/<name>_evalseed<E>_{eval.json,samples.pt}; eval stdout:
# logs/{joint,fisher}_eval_<name>_evalseed<E>_<jobid>.{out,err}. RDKit reports:
# outputs/phase6/<name>_evalseed<E>_molecules.json; stdout logs/molecule_eval_seed_sweep_<jobid>.out.
# Seed 0 keeps its existing directories; this script adds symlinks <name>_seed0 -> <old name>, so
# nothing is moved or renamed.

set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-}"
BASE="full_L9H256_B32_S93750"
NEW_TRAIN_SEEDS=(1 2)
ALL_TRAIN_SEEDS=(0 1 2)
EVAL_SEEDS=(0 1000 2000)

submit() {  # echoes the job id (or a placeholder on a dry run)
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "sbatch $*" >&2; echo "DRYRUN"; else sbatch --parsable "$@"; fi
}

mkdir -p logs

submit_training() {
    for s in "${NEW_TRAIN_SEEDS[@]}"; do
        GJOB[$s]=$(submit --job-name="joint_full_seed$s" --output="logs/joint_full_seed${s}_%j.out" \
            --error="logs/joint_full_seed${s}_%j.err" --export=ALL,SEED="$s" jobs/joint_train_full.slurm)
        FJOB[$s]=$(submit --job-name="fisher_full_seed$s" --output="logs/fisher_full_seed${s}_%j.out" \
            --error="logs/fisher_full_seed${s}_%j.err" --export=ALL,SEED="$s" jobs/fisher_train_full.slurm)
        echo "seed $s: gumbel training job ${GJOB[$s]}, fisher training job ${FJOB[$s]}"
    done
}

samples_files() {  # the 18 samples paths the evals write, in submission order
    for s in "${ALL_TRAIN_SEEDS[@]}"; do
        for e in "${EVAL_SEEDS[@]}"; do
            echo "outputs/phase5/${BASE}_seed${s}_evalseed${e}_samples.pt"
            echo "outputs/fisher/fisher_${BASE}_seed${s}_evalseed${e}_samples.pt"
        done
    done
}

submit_rdkit() {  # $@ = eval job ids to wait for (none: the samples files must already exist)
    files=()
    while IFS= read -r f; do files+=("$f"); done < <(samples_files)
    dep=()
    if [ "$#" -gt 0 ]; then
        dep=(--dependency="afterany:$(IFS=:; echo "$*")")
    elif [ "${DRY_RUN:-0}" != 1 ]; then
        present=0
        for f in "${files[@]}"; do [ -f "$f" ] && present=$((present + 1)); done
        echo "$present of ${#files[@]} samples files exist; missing ones are skipped by the job"
        [ "$present" -gt 0 ] || { echo "ERROR: no samples file exists yet; run '$0 eval' first" >&2; exit 1; }
    fi
    id=$(submit --job-name=molecule_eval_seed_sweep ${dep[@]+"${dep[@]}"} \
        --output="logs/molecule_eval_seed_sweep_%j.out" --error="logs/molecule_eval_seed_sweep_%j.err" \
        jobs/molecule_eval.slurm "${files[@]}")
    echo "RDKit evaluation of ${#files[@]} samples files: job $id${dep[0]:+ (${dep[0]#--dependency=})}"
}

submit_evals() {  # $1 = "chained" to queue each seed's evals behind its training
    # Seed 0 is the existing pair: give it the seeded names without moving anything.
    for pair in "${BASE}:${BASE}_seed0" "fisher_${BASE}:fisher_${BASE}_seed0"; do
        old="checkpoints/joint/${pair%%:*}"; new="checkpoints/joint/${pair##*:}"
        if [ ! -e "$new" ] && [ -d "$old" ]; then
            if [ "${DRY_RUN:-0}" = 1 ]; then echo "ln -s ${pair%%:*} $new" >&2; else ln -s "${pair%%:*}" "$new"; fi
        fi
    done
    for s in "${ALL_TRAIN_SEEDS[@]}"; do
        for arm in gumbel fisher; do
            if [ "$arm" = gumbel ]; then name="${BASE}_seed${s}"; script=jobs/joint_eval.slurm; tag=joint
            else name="fisher_${BASE}_seed${s}"; script=jobs/fisher_eval.slurm; tag=fisher; fi
            ckpt="checkpoints/joint/$name/best.pt"
            dep=()
            if [ "${1:-}" = chained ] && [ "$s" != 0 ]; then
                job="${GJOB[$s]}"; [ "$arm" = fisher ] && job="${FJOB[$s]}"
                dep=(--dependency="afterok:$job")
            elif [ "${DRY_RUN:-0}" != 1 ] && [ ! -f "$ckpt" ]; then
                echo "ERROR: $ckpt does not exist yet; run '$0 train' first and wait for it" >&2; exit 1
            fi
            for e in "${EVAL_SEEDS[@]}"; do
                id=$(submit --job-name="${tag}_eval_s${s}_e${e}" ${dep[@]+"${dep[@]}"} \
                    --output="logs/${tag}_eval_${name}_evalseed${e}_%j.out" \
                    --error="logs/${tag}_eval_${name}_evalseed${e}_%j.err" \
                    --export=ALL,EVAL_SEED="$e" "$script" "$ckpt")
                echo "eval $arm train-seed $s eval-seed $e: job $id"
                EVAL_JOBS+=("$id")
            done
        done
    done
    submit_rdkit "${EVAL_JOBS[@]}"
}

GJOB=(); FJOB=(); EVAL_JOBS=()
case "$MODE" in
    train) submit_training ;;
    eval)  submit_evals ;;
    all)   submit_training; submit_evals chained ;;
    rdkit) shift; submit_rdkit "$@" ;;
    *) echo "usage: $0 train|eval|all|rdkit [JOBID ...]   (DRY_RUN=1 to print only)" >&2; exit 2 ;;
esac
