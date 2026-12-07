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
#   2x2 open-loop screening on the exact P2 dataset (420 sub-01..03 trajectories,
#   sub-04 validation/TPE, zero sub-05 access) isolating:
#     - setrec_vel       : causal multi-scale OLS velocity + zero-lag velocity FiLM (1 prev batch)
#     - setrec_attn3     : 2 prev batches attention (300 ms) + legacy [q, dq_2s]
#     - setrec_vel_attn3 : both velocity GRU/FiLM and 300 ms attention
#   Followed by sub-04 open-loop scoring, closed-loop (beta_max=0) OOD diagnostic on
#   conf-01..03 NeuroMotion (ramp10s, ramp5s, ramp3s, sinusoid-0.1Hz), and 4-thread CPU latency.

set -euo pipefail
mkdir -p logs

REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
VENV_DIR="${MESOGIP_VENV:-$HOME/venvs/pareto-mc}"

echo "=== Job $SLURM_JOB_ID on $(hostname) at $(date -u) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

source "$VENV_DIR/bin/activate"
cd "$REPO_ROOT"

export PYTHONPATH="$REPO_ROOT"
export PARETO_MC_OUTPUT="${PARETO_MC_OUTPUT:-outputs/pareto_mc/development_v2}"
export OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE
export KMP_BLOCKTIME=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1

trap 'echo "[WARN] Approaching 4h walltime limit (SIGUSR1) at $(date -u). All trained seeds, TPE studies, and sealed evaluations are resumable."' USR1

python -m benchmarks.pareto_mc.embc_velocity run-all --workers 4 --threads 2

echo "=== Phase 3 Step 1 finished at $(date -u) ==="
