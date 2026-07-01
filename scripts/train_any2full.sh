#!/usr/bin/env bash
set -euo pipefail

# ── Defaults ──────────────────────────────────────────────────────────────────
: "${GPU_IDS:=0,1,2,3}"
: "${NPROC:=4}"
: "${MASTER_PORT:=29500}"
: "${BATCH_SIZE:=2}"
: "${ACCUM_STEPS:=2}"
: "${NUM_WORKERS:=4}"
: "${PREFETCH_FACTOR:=2}"
: "${TOTAL_STEPS:=30000}"
: "${SCHEDULER_TOTAL_STEPS:=$TOTAL_STEPS}"
: "${START_STEP:=0}"
: "${RESUME_MODEL:=}"
: "${RESUME_ANY2FULL:=}"
: "${RESUME_EMA:=}"
: "${BEST_RMSE:=inf}"
: "${WARMUP_STEPS:=2000}"
: "${LR:=5e-5}"
: "${WEIGHT_DECAY:=0.0}"
: "${SAVE_INTERVAL:=5000}"
: "${EVAL_INTERVAL:=5000}"
: "${LOG_INTERVAL:=100}"
: "${VAL_SAMPLES:=1000}"
: "${VAL_SEED:=2026}"
: "${VAL_NUM_WORKERS:=2}"
: "${TRAIN_DEPTH_PROTOCOL:=omnidc_like}"
: "${USE_WANDB:=1}"
: "${WANDB_PROJECT:=any2full-training}"
: "${ENCODER:=vitb}"
: "${DATA_ROOT:=/data1/wzy/datasets}"
: "${DA_CKPT:=/data1/wzy/ws/pretrained/pretraind2/depth_anything_v2_vitb.pth}"
: "${KITTI_VAL_ROOT:=datasets/kitti_dc/depth_selection/val_selection_cropped}"
: "${NYU_VAL_ROOT:=datasets/nyudepthv2/val/official}"
: "${VOID_VAL_ROOT:=datasets/void_release}"
: "${VAL_VIS_SAMPLES:=4}"
: "${VAL_VIS_TILE_WIDTH:=320}"
: "${LOSS_W_SSI:=0.5}"
: "${LOSS_W_GM:=0.5}"
: "${LOSS_W_ANCHOR:=0.5}"
: "${LOSS_W_RSSIM:=0.5}"
: "${PROMPT_SCALE_LIMIT:=1.0}"
: "${PROMPT_FUSION_SCALE:=1.0}"
: "${PROMPT_WARMUP_STEPS:=10000}"
: "${PROMPT_SCALE_FINAL_LIMIT:=$PROMPT_SCALE_LIMIT}"
: "${PROMPT_FUSION_FINAL_SCALE:=$PROMPT_FUSION_SCALE}"
: "${PROMPT_CAPACITY_RAMP_START:=$PROMPT_WARMUP_STEPS}"
: "${PROMPT_CAPACITY_RAMP_STEPS:=0}"
: "${PROMPT_DELTA_REG_WEIGHT:=0.0}"
: "${FUSION_DELTA_REG_WEIGHT:=0.0}"
: "${USE_DMA:=0}"
: "${DMA_EPS:=1e-6}"
: "${DMA_MIN_POINTS:=2}"
: "${LOSS_W_METRIC_DISP:=0.0}"
: "${LOSS_W_METRIC_ANCHOR:=0.0}"
: "${LOSS_W_ALIGN_ANCHOR:=0.0}"
: "${TRAIN_INNER_PROMPT_DEPTH:=1}"
: "${PROMPT_TRAIN_MODE:=sape_full}"
: "${PROMPT_RESIDUAL_MODE:=raw}"
: "${LOSS_SPIKE_THRESHOLD:=-1}"
: "${DISP_REG_WEIGHT:=0.0}"
: "${DISP_REG_MAX:=100.0}"
: "${RUN_NAME:=any2full_${ENCODER}_$(date +%Y%m%d_%H%M%S)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_DIR="$(dirname "$SCRIPT_DIR")"
OUT_DIR="$PROJ_DIR/experiments/$RUN_NAME"
if [[ -n "$RESUME_ANY2FULL" && ! -f "$RESUME_ANY2FULL" && -f "$PROJ_DIR/$RESUME_ANY2FULL" ]]; then
    RESUME_ANY2FULL="$PROJ_DIR/$RESUME_ANY2FULL"
fi

# ── Pre-launch checks ─────────────────────────────────────────────────────────
[[ -f "$PROJ_DIR/train.py" ]]    || { echo "ERROR: train.py not found at $PROJ_DIR/train.py"; exit 1; }
[[ -f "$DA_CKPT" ]]              || { echo "ERROR: DA checkpoint not found: $DA_CKPT"; exit 1; }
[[ -z "$RESUME_ANY2FULL" || -f "$RESUME_ANY2FULL" ]] || { echo "ERROR: RESUME_ANY2FULL checkpoint not found: $RESUME_ANY2FULL"; exit 1; }
[[ -d "$DATA_ROOT" ]]            || { echo "ERROR: data_root not found: $DATA_ROOT"; exit 1; }
for ds in hypersim vkitti2 tartanair; do
    [[ -d "$DATA_ROOT/$ds" ]] || echo "WARNING: $DATA_ROOT/$ds not found"
done

# ── Resolve torchrun ──────────────────────────────────────────────────────────
: "${TORCHRUN:=/data1/wzy/miniconda3/envs/a2f/bin/torchrun}"
if [[ -x "$TORCHRUN" ]]; then
    TORCHRUN_CMD="$TORCHRUN"
elif command -v "$TORCHRUN" &>/dev/null; then
    TORCHRUN_CMD="$TORCHRUN"
elif command -v torchrun &>/dev/null; then
    TORCHRUN_CMD="torchrun"
else
    echo "ERROR: torchrun not found. Set TORCHRUN=/path/to/torchrun"; exit 1
fi

# ── W&B args ──────────────────────────────────────────────────────────────────
WANDB_ARGS=()
[[ "$USE_WANDB" == "1" ]] && WANDB_ARGS+=(--use_wandb --wandb_project "$WANDB_PROJECT")

RESUME_ARGS=()
if [[ -n "$RESUME_ANY2FULL" ]]; then
    RESUME_ARGS+=(--resume_any2full "$RESUME_ANY2FULL")
fi
if [[ -n "$RESUME_MODEL" ]]; then
    RESUME_ARGS+=(--resume_model "$RESUME_MODEL")
fi
if [[ -n "$RESUME_EMA" ]]; then
    RESUME_ARGS+=(--resume_ema "$RESUME_EMA")
fi

EFFECTIVE_BATCH=$(( BATCH_SIZE * ACCUM_STEPS * NPROC ))

# ── Print resolved config ─────────────────────────────────────────────────────
mkdir -p "$OUT_DIR"

cat <<EOF | tee "$OUT_DIR/resolved_config.txt"
=== Any2Full training config ===
RUN_NAME:               $RUN_NAME
OUT_DIR:                $OUT_DIR
GPU_IDS:                $GPU_IDS  (NPROC=$NPROC)
ENCODER:                $ENCODER
DATA_ROOT:              $DATA_ROOT
DA_CKPT:                $DA_CKPT
BATCH_SIZE:             $BATCH_SIZE  (per GPU micro-batch)
ACCUM_STEPS:            $ACCUM_STEPS
EFFECTIVE_BATCH:        $EFFECTIVE_BATCH
TOTAL_STEPS:            $TOTAL_STEPS
SCHEDULER_TOTAL_STEPS:  $SCHEDULER_TOTAL_STEPS
START_STEP:             $START_STEP
RESUME_MODEL:           ${RESUME_MODEL:-<none>}
RESUME_ANY2FULL:        ${RESUME_ANY2FULL:-<none>}
RESUME_EMA:             ${RESUME_EMA:-<none>}
BEST_RMSE:              $BEST_RMSE
WARMUP_STEPS:           $WARMUP_STEPS
LR:                     $LR
WEIGHT_DECAY:           $WEIGHT_DECAY
SAVE_INTERVAL:          $SAVE_INTERVAL
EVAL_INTERVAL:          $EVAL_INTERVAL
LOG_INTERVAL:           $LOG_INTERVAL
TRAIN_DEPTH_PROTOCOL:   $TRAIN_DEPTH_PROTOCOL
KITTI_VAL_ROOT:         $KITTI_VAL_ROOT
NYU_VAL_ROOT:           $NYU_VAL_ROOT
VOID_VAL_ROOT:          $VOID_VAL_ROOT
LOSS_W_SSI:             $LOSS_W_SSI
LOSS_W_GM:              $LOSS_W_GM
LOSS_W_ANCHOR:          $LOSS_W_ANCHOR
LOSS_W_RSSIM:           $LOSS_W_RSSIM
PROMPT_SCALE_LIMIT:     $PROMPT_SCALE_LIMIT
PROMPT_FUSION_SCALE:    $PROMPT_FUSION_SCALE
PROMPT_WARMUP_STEPS:    $PROMPT_WARMUP_STEPS
PROMPT_SCALE_FINAL_LIMIT:$PROMPT_SCALE_FINAL_LIMIT
PROMPT_FUSION_FINAL_SCALE:$PROMPT_FUSION_FINAL_SCALE
PROMPT_CAPACITY_RAMP_START:$PROMPT_CAPACITY_RAMP_START
PROMPT_CAPACITY_RAMP_STEPS:$PROMPT_CAPACITY_RAMP_STEPS
PROMPT_DELTA_REG_WEIGHT:$PROMPT_DELTA_REG_WEIGHT
FUSION_DELTA_REG_WEIGHT:$FUSION_DELTA_REG_WEIGHT
USE_DMA:                $USE_DMA
DMA_EPS:                $DMA_EPS
DMA_MIN_POINTS:         $DMA_MIN_POINTS
LOSS_W_METRIC_DISP:     $LOSS_W_METRIC_DISP
LOSS_W_METRIC_ANCHOR:   $LOSS_W_METRIC_ANCHOR
LOSS_W_ALIGN_ANCHOR:    $LOSS_W_ALIGN_ANCHOR
TRAIN_INNER_PROMPT:     $TRAIN_INNER_PROMPT_DEPTH
PROMPT_TRAIN_MODE:      $PROMPT_TRAIN_MODE
PROMPT_RESIDUAL_MODE:   $PROMPT_RESIDUAL_MODE
LOSS_SPIKE_THRESHOLD:   $LOSS_SPIKE_THRESHOLD
DISP_REG_WEIGHT:        $DISP_REG_WEIGHT
DISP_REG_MAX:           $DISP_REG_MAX
USE_WANDB:              $USE_WANDB
torchrun:               $TORCHRUN_CMD
================================
EOF

LOG_FILE="$OUT_DIR/train.log"
echo "Logging to $LOG_FILE"

# ── Launch ────────────────────────────────────────────────────────────────────
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"

"$TORCHRUN_CMD" \
    --nproc_per_node="$NPROC" \
    --master_port="$MASTER_PORT" \
    "$PROJ_DIR/train.py" \
    --data_root         "$DATA_ROOT" \
    --da_ckpt_path      "$DA_CKPT" \
    --encoder           "$ENCODER" \
    --out_dir           "$OUT_DIR" \
    --batch_size        "$BATCH_SIZE" \
    --accum_steps       "$ACCUM_STEPS" \
    --num_workers       "$NUM_WORKERS" \
    --prefetch_factor   "$PREFETCH_FACTOR" \
    --total_steps       "$TOTAL_STEPS" \
    --scheduler_total_steps "$SCHEDULER_TOTAL_STEPS" \
    --start_step        "$START_STEP" \
    --best_rmse         "$BEST_RMSE" \
    --warmup_steps      "$WARMUP_STEPS" \
    --lr                "$LR" \
    --weight_decay      "$WEIGHT_DECAY" \
    --n_hypersim        60000 \
    --n_vkitti2         10000 \
    --n_tartanair       15000 \
    --save_interval     "$SAVE_INTERVAL" \
    --eval_interval     "$EVAL_INTERVAL" \
    --log_interval      "$LOG_INTERVAL" \
    --val_samples       "$VAL_SAMPLES" \
    --val_seed          "$VAL_SEED" \
    --val_num_workers   "$VAL_NUM_WORKERS" \
    --val_vis_samples   "$VAL_VIS_SAMPLES" \
    --val_vis_tile_width "$VAL_VIS_TILE_WIDTH" \
    --kitti_val_root    "$KITTI_VAL_ROOT" \
    --nyu_val_root      "$NYU_VAL_ROOT" \
    --void_val_root     "$VOID_VAL_ROOT" \
    --train_depth_protocol "$TRAIN_DEPTH_PROTOCOL" \
    --loss_w_ssi       "$LOSS_W_SSI" \
    --loss_w_gm        "$LOSS_W_GM" \
    --loss_w_anchor    "$LOSS_W_ANCHOR" \
    --loss_w_rssim     "$LOSS_W_RSSIM" \
    --prompt_scale_limit "$PROMPT_SCALE_LIMIT" \
    --prompt_fusion_scale "$PROMPT_FUSION_SCALE" \
    --prompt_warmup_steps "$PROMPT_WARMUP_STEPS" \
    --prompt_scale_final_limit "$PROMPT_SCALE_FINAL_LIMIT" \
    --prompt_fusion_final_scale "$PROMPT_FUSION_FINAL_SCALE" \
    --prompt_capacity_ramp_start "$PROMPT_CAPACITY_RAMP_START" \
    --prompt_capacity_ramp_steps "$PROMPT_CAPACITY_RAMP_STEPS" \
    --prompt_delta_reg_weight "$PROMPT_DELTA_REG_WEIGHT" \
    --fusion_delta_reg_weight "$FUSION_DELTA_REG_WEIGHT" \
    --use_dma "$USE_DMA" \
    --dma_eps "$DMA_EPS" \
    --dma_min_points "$DMA_MIN_POINTS" \
    --loss_w_metric_disp "$LOSS_W_METRIC_DISP" \
    --loss_w_metric_anchor "$LOSS_W_METRIC_ANCHOR" \
    --loss_w_align_anchor "$LOSS_W_ALIGN_ANCHOR" \
    --train_inner_prompt_depth "$TRAIN_INNER_PROMPT_DEPTH" \
    --prompt_train_mode "$PROMPT_TRAIN_MODE" \
    --prompt_residual_mode "$PROMPT_RESIDUAL_MODE" \
    --loss_spike_threshold "$LOSS_SPIKE_THRESHOLD" \
    --disp_reg_weight "$DISP_REG_WEIGHT" \
    --disp_reg_max "$DISP_REG_MAX" \
    --bad_loss_threshold 5.0 \
    "${RESUME_ARGS[@]}" \
    "${WANDB_ARGS[@]}" 2>&1 | tee "$LOG_FILE"
