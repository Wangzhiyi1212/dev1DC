#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_DIR="$(dirname "$SCRIPT_DIR")"

: "${DMA_PRESET:=f1_weak}"
case "$DMA_PRESET" in
    f1_weak)
        : "${LOSS_W_METRIC_DISP:=0.02}"
        : "${LOSS_W_METRIC_ANCHOR:=0.03}"
        : "${LOSS_W_ALIGN_ANCHOR:=0.02}"
        ;;
    f2_current)
        : "${LOSS_W_METRIC_DISP:=0.05}"
        : "${LOSS_W_METRIC_ANCHOR:=0.10}"
        : "${LOSS_W_ALIGN_ANCHOR:=0.05}"
        ;;
    *)
        echo "ERROR: DMA_PRESET must be f1_weak or f2_current, got: $DMA_PRESET"
        exit 1
        ;;
esac

: "${GPU_IDS:=0}"
: "${NPROC:=1}"
: "${MASTER_PORT:=29511}"
: "${BATCH_SIZE:=1}"
: "${ACCUM_STEPS:=1}"
: "${NUM_WORKERS:=4}"
: "${TOTAL_STEPS:=2000}"
: "${SCHEDULER_TOTAL_STEPS:=$TOTAL_STEPS}"
: "${SAVE_INTERVAL:=500}"
: "${EVAL_INTERVAL:=0}"
: "${LOG_INTERVAL:=10}"
: "${USE_WANDB:=0}"
: "${LR:=5e-6}"
: "${RESUME_ANY2FULL:=$PROJ_DIR/pretrained/Any2Full_vitb.pth.tar}"
: "${RUN_NAME:=official_ft_dma_${DMA_PRESET}_2k}"

: "${USE_DMA:=1}"

export GPU_IDS NPROC MASTER_PORT BATCH_SIZE ACCUM_STEPS NUM_WORKERS TOTAL_STEPS SCHEDULER_TOTAL_STEPS
export SAVE_INTERVAL EVAL_INTERVAL LOG_INTERVAL USE_WANDB LR RESUME_ANY2FULL RUN_NAME
export USE_DMA LOSS_W_METRIC_DISP LOSS_W_METRIC_ANCHOR LOSS_W_ALIGN_ANCHOR DMA_PRESET

exec "$SCRIPT_DIR/train_any2full.sh"
