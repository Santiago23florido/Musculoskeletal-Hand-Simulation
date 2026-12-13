#!/bin/bash
#SBATCH --job-name=embc-p3-conf
#SBATCH --partition=ENSTA-l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:50:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# EMBC 2027 Phase 3 (Step 2) on Mesogip:
#   Preregistered sealed confirmatory evaluation on 3 brand-new unseen NeuroMotion
#   subjects (conf-04..06, seeds 210604-210606, 24 recordings) comparing frozen:
#     Pareto, L2 (3 seeds), P3 no mem (3 seeds), setrec24_ctrl (3 seeds),
#     and the sub-04 winner setrec_vel (3 seeds).
#   Zero retraining, zero threshold retuning, SHA-256 sealing before scoring.
#   All bulky files (.sif container + ~2.5 GB EMG .npz) stay in node-local /tmp
#   and are cleaned on EXIT/USR1 (<35 MB written to NFS $HOME).

set -euo pipefail
mkdir -p logs

REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
VENV_DIR="${MESOGIP_VENV:-$HOME/venvs/pareto-mc}"
STEP2_TMP="/tmp/ensta_santiago_step2_${SLURM_JOB_ID:-local}"
SIF_DIR="$STEP2_TMP/sif"
SIF_PATH="$SIF_DIR/muniverse_neuromotion.sif"

echo "=== Job $SLURM_JOB_ID on $(hostname) at $(date -u) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
df -h /tmp "$HOME"

mkdir -p "$SIF_DIR/cache" "$SIF_DIR/tmp" "$STEP2_TMP/emg_tmp"
cleanup() {
    rm -rf "$STEP2_TMP"
}
trap cleanup EXIT
trap 'echo "[WARN] Approaching 4h walltime limit (SIGUSR1) at $(date -u). All calibrations and completed arm predictions are resumable."; cleanup' USR1

source "$VENV_DIR/bin/activate"
cd "$REPO_ROOT"

export PYTHONPATH="$REPO_ROOT"
export PARETO_MC_OUTPUT="${PARETO_MC_OUTPUT:-outputs/pareto_mc/development_v2}"
export EMBC_STEP2_EMG_DIR="$STEP2_TMP/emg_tmp"
export SINGULARITY_CACHEDIR="$SIF_DIR/cache"
export SINGULARITY_TMPDIR="$SIF_DIR/tmp"
export OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE
export KMP_BLOCKTIME=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1

MUNIVERSE_DIR="$REPO_ROOT/external/pareto_mc_muniverse"
if [ ! -d "$MUNIVERSE_DIR/.git" ]; then
    mkdir -p "$REPO_ROOT/external"
    git clone https://github.com/dfarinagroup/muniverse.git "$MUNIVERSE_DIR"
    git -C "$MUNIVERSE_DIR" checkout 94fbfab253f037e3b3cbfdbc6aed85b781f0ea49
fi

if [ ! -f "$SIF_PATH" ]; then
    echo "--- Pulling official NeuroMotion container into node-local /tmp ---"
    singularity pull "$SIF_PATH" docker://pranavm19/muniverse:neuromotion
fi

python -m benchmarks.pareto_mc.embc_velocity_confirm run-all \
    --sif "$SIF_PATH" \
    --workers 8 \
    --threads 2

echo "=== Phase 3 Step 2 finished at $(date -u) ==="
