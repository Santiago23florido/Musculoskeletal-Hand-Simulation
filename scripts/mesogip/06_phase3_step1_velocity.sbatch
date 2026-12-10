#!/bin/bash
#SBATCH --job-name=embc-p3-vel1
#SBATCH --partition=ENSTA-l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:50:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# EMBC 2027 Phase 3 (Step 1) on Mesogip:
#   Self-contained 2x2 factorial screening isolating GRU/FiLM velocity representation
#   vs self-attention temporal horizon (t-2, t-1, t = 300 ms):
#     1. Selective Zenodo fetch of sub-01..03 training data/calibrations via node-local /tmp
#        (never extracts sub-05; deletes /tmp archives immediately).
#     2. Generates neutral 180-trajectory train + 20 val + 20 final_val bundle directly on node.
#     3. Trains 4 arms x 3 seeds (5 epochs, L40S GPU):
#          - setrec24_ctrl    : exact setrec24 control (1 prev batch, legacy [q, dq_2s])
#          - setrec_vel       : 1 prev batch + multiscale causal OLS velocity + zero-lag FiLM
#          - setrec_attn3     : 2 prev batches (300 ms) + legacy [q, dq_2s]
#          - setrec_vel_attn3 : both wider attention (300 ms) and multiscale velocity GRU/FiLM
#     4. TPE selection strictly on sub-04, sealed sub-04 open-loop evaluation, closed-loop
#        (beta_max=0) OOD diagnostic on conf-01..03 NeuroMotion (ramp10s/5s/3s/sinusoid),
#        and 4-thread CPU latency profiling.

set -euo pipefail
mkdir -p logs

REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
VENV_DIR="${MESOGIP_VENV:-$HOME/venvs/pareto-mc}"
STEP1_TMP="/tmp/ensta_santiago_step1_${SLURM_JOB_ID:-local}"
TMP_FDSI="$STEP1_TMP/zenodo_dl"

echo "=== Job $SLURM_JOB_ID on $(hostname) at $(date -u) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
df -h /tmp "$HOME"

mkdir -p "$STEP1_TMP"
cleanup() {
    rm -rf "$STEP1_TMP"
}
trap cleanup EXIT
trap 'echo "[WARN] Approaching 4h walltime limit (SIGUSR1) at $(date -u). All trained seeds, TPE studies, and sealed outputs are resumable."; cleanup' USR1

source "$VENV_DIR/bin/activate"
cd "$REPO_ROOT"

export PYTHONPATH="$REPO_ROOT"
export PARETO_MC_OUTPUT="${PARETO_MC_OUTPUT:-outputs/pareto_mc/development_v2}"
export EMBC_STEP1_FDSI_DIR="$STEP1_TMP/fdsi_train"
export EMBC_STEP1_BUNDLE_DIR="$STEP1_TMP/cluster_bundle"
export OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE
export KMP_BLOCKTIME=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1

python -m benchmarks.pareto_mc.embc_velocity run-all \
    --tmp-dir "$TMP_FDSI" \
    --dl-workers 16 \
    --workers 4 \
    --threads 2 \
    --epochs 5

echo "=== Phase 3 Step 1 finished at $(date -u) ==="
