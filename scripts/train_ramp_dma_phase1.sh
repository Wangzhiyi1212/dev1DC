#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Conservative short gate for Phase 1 DMA-only. Override these env vars for a
# longer run after the first gate shows clean residual and validation behavior.
: "${GPU_IDS:=0}"
: "${NPROC:=1}"
: "${BATCH_SIZE:=1}"
: "${ACCUM_STEPS:=1}"
: "${NUM_WORKERS:=2}"
: "${TOTAL_STEPS:=200}"
: "${SCHEDULER_TOTAL_STEPS:=$TOTAL_STEPS}"
: "${SAVE_INTERVAL:=$TOTAL_STEPS}"
: "${EVAL_INTERVAL:=0}"
: "${LOG_INTERVAL:=10}"
: "${USE_WANDB:=0}"
: "${RUN_NAME:=ramp_dma_phase1_vitb_gate_$(date +%Y%m%d_%H%M%S)}"

: "${USE_DMA:=1}"
: "${LOSS_W_METRIC_DISP:=0.05}"
: "${LOSS_W_METRIC_ANCHOR:=0.10}"
: "${LOSS_W_ALIGN_ANCHOR:=0.05}"

# Keep this as DMA-only: do not enable RME, CPE, DA-FRP, or NEC in this script.
export GPU_IDS NPROC BATCH_SIZE ACCUM_STEPS NUM_WORKERS TOTAL_STEPS SCHEDULER_TOTAL_STEPS
export SAVE_INTERVAL EVAL_INTERVAL LOG_INTERVAL USE_WANDB RUN_NAME
export USE_DMA LOSS_W_METRIC_DISP LOSS_W_METRIC_ANCHOR LOSS_W_ALIGN_ANCHOR

exec "$SCRIPT_DIR/train_any2full.sh"
