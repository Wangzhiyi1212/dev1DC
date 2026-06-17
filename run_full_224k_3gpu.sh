#!/bin/bash
# 3-GPU full training. This is an approximate paper run when only 3 GPUs are
# available; the paper recipe is batch size 16 on 4 devices.
set -euo pipefail

: "${GPU_IDS:=1,2,3}"
: "${NPROC:=3}"
: "${MASTER_PORT:=29501}"
: "${BATCH_SIZE:=2}"
: "${ACCUM_STEPS:=3}"
: "${NUM_WORKERS:=4}"
: "${PREFETCH_FACTOR:=2}"
: "${TOTAL_STEPS:=224000}"
: "${SCHEDULER_TOTAL_STEPS:=$TOTAL_STEPS}"
: "${START_STEP:=0}"
: "${RESUME_MODEL:=}"
: "${RESUME_EMA:=}"
: "${BEST_RMSE:=inf}"
: "${WARMUP_STEPS:=10000}"
: "${LR:=5e-5}"
: "${SAVE_INTERVAL:=10000}"
: "${EVAL_INTERVAL:=5000}"
: "${LOG_INTERVAL:=50}"
: "${VAL_SAMPLES:=1000}"
: "${VAL_SEED:=2026}"
: "${VAL_NUM_WORKERS:=2}"
: "${VAL_VIS_SAMPLES:=4}"
: "${PROMPT_SCALE_LIMIT:=1.0}"
: "${PROMPT_FUSION_SCALE:=1.0}"
: "${PROMPT_WARMUP_STEPS:=10000}"
: "${PROMPT_SCALE_FINAL_LIMIT:=$PROMPT_SCALE_LIMIT}"
: "${PROMPT_FUSION_FINAL_SCALE:=$PROMPT_FUSION_SCALE}"
: "${PROMPT_CAPACITY_RAMP_START:=$PROMPT_WARMUP_STEPS}"
: "${PROMPT_CAPACITY_RAMP_STEPS:=0}"
: "${PROMPT_DELTA_REG_WEIGHT:=0.0}"
: "${FUSION_DELTA_REG_WEIGHT:=0.0}"
: "${TRAIN_INNER_PROMPT_DEPTH:=1}"
: "${PROMPT_TRAIN_MODE:=sape_full}"
: "${PROMPT_RESIDUAL_MODE:=raw}"
: "${LOSS_SPIKE_THRESHOLD:=-1}"
: "${DISP_REG_WEIGHT:=0.0}"
: "${DISP_REG_MAX:=100.0}"
: "${WEIGHT_DECAY:=0.0}"
: "${TRAIN_DEPTH_PROTOCOL:=omnidc_like}"
: "${USE_WANDB:=1}"
: "${WANDB_PROJECT:=any2full-training}"
: "${RUN_NAME:=any2full_vitb_224k_paper_$(date +%Y%m%d_%H%M%S)}"

OUT_DIR="experiments/$RUN_NAME"
LOG_FILE="$OUT_DIR/train.log"

mkdir -p "$OUT_DIR"

# 打印配置
cat > "$OUT_DIR/resolved_config.txt" << EOF
=== Any2Full training config ===
RUN_NAME:               $RUN_NAME
OUT_DIR:                $OUT_DIR
GPU_IDS:                $GPU_IDS  (NPROC=$NPROC)
ENCODER:                vitb
BATCH_SIZE:             $BATCH_SIZE
ACCUM_STEPS:            $ACCUM_STEPS
EFFECTIVE_BATCH:        $((NPROC * BATCH_SIZE * ACCUM_STEPS))  (${NPROC} GPUs x ${BATCH_SIZE} per-GPU x accum ${ACCUM_STEPS})
TOTAL_STEPS:            $TOTAL_STEPS
SCHEDULER_TOTAL_STEPS:  $SCHEDULER_TOTAL_STEPS
WARMUP_STEPS:           $WARMUP_STEPS
LR:                     $LR
START_STEP:             $START_STEP
RESUME_MODEL:           ${RESUME_MODEL:-<none>}
RESUME_EMA:             ${RESUME_EMA:-<none>}
BEST_RMSE:              $BEST_RMSE
PROMPT_SCALE_LIMIT:     $PROMPT_SCALE_LIMIT
PROMPT_FUSION_SCALE:    $PROMPT_FUSION_SCALE
PROMPT_SCALE_FINAL_LIMIT:$PROMPT_SCALE_FINAL_LIMIT
PROMPT_FUSION_FINAL_SCALE:$PROMPT_FUSION_FINAL_SCALE
PROMPT_CAPACITY_RAMP_START:$PROMPT_CAPACITY_RAMP_START
PROMPT_CAPACITY_RAMP_STEPS:$PROMPT_CAPACITY_RAMP_STEPS
PROMPT_WARMUP_STEPS:    $PROMPT_WARMUP_STEPS
PROMPT_DELTA_REG_WEIGHT:$PROMPT_DELTA_REG_WEIGHT
FUSION_DELTA_REG_WEIGHT:$FUSION_DELTA_REG_WEIGHT
TRAIN_INNER_PROMPT:     $TRAIN_INNER_PROMPT_DEPTH
PROMPT_TRAIN_MODE:      $PROMPT_TRAIN_MODE
PROMPT_RESIDUAL_MODE:   $PROMPT_RESIDUAL_MODE
LOSS_SPIKE_THRESHOLD:   $LOSS_SPIKE_THRESHOLD
DISP_REG_WEIGHT:        $DISP_REG_WEIGHT
DISP_REG_MAX:           $DISP_REG_MAX
TRAIN_DEPTH_PROTOCOL:   $TRAIN_DEPTH_PROTOCOL
USE_WANDB:              $USE_WANDB
WANDB_PROJECT:          $WANDB_PROJECT
================================
EOF
cat "$OUT_DIR/resolved_config.txt"

export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

TORCHRUN=/data1/wzy/miniconda3/envs/a2f/bin/torchrun

echo "Logging to $LOG_FILE"

RESUME_ARGS=()
if [[ -n "$RESUME_MODEL" ]]; then
    RESUME_ARGS+=(--resume_model "$RESUME_MODEL")
fi
if [[ -n "$RESUME_EMA" ]]; then
    RESUME_ARGS+=(--resume_ema "$RESUME_EMA")
fi

WANDB_ARGS=()
if [[ "$USE_WANDB" == "1" ]]; then
    WANDB_ARGS+=(--use_wandb --wandb_project "$WANDB_PROJECT")
fi

"$TORCHRUN" \
    --nproc_per_node="$NPROC" \
    --master_port="$MASTER_PORT" \
    train.py \
    --data_root /data1/wzy/datasets \
    --da_ckpt_path /data1/wzy/ws/pretrained/pretraind2/depth_anything_v2_vitb.pth \
    --encoder vitb \
    --out_dir "$OUT_DIR" \
    --batch_size "$BATCH_SIZE" \
    --accum_steps "$ACCUM_STEPS" \
    --num_workers "$NUM_WORKERS" \
    --prefetch_factor "$PREFETCH_FACTOR" \
    --total_steps "$TOTAL_STEPS" \
    --scheduler_total_steps "$SCHEDULER_TOTAL_STEPS" \
    --start_step "$START_STEP" \
    --best_rmse "$BEST_RMSE" \
    --warmup_steps "$WARMUP_STEPS" \
    --lr "$LR" \
    --n_hypersim 60000 \
    --n_vkitti2 10000 \
    --n_tartanair 15000 \
    --save_interval "$SAVE_INTERVAL" \
    --eval_interval "$EVAL_INTERVAL" \
    --log_interval "$LOG_INTERVAL" \
    --val_samples "$VAL_SAMPLES" \
    --val_seed "$VAL_SEED" \
    --val_num_workers "$VAL_NUM_WORKERS" \
    --val_vis_samples "$VAL_VIS_SAMPLES" \
    --nyu_val_root datasets/nyudepthv2/val/official \
    --void_val_root datasets/void_release \
    --weight_decay "$WEIGHT_DECAY" \
    --loss_w_ssi 0.5 \
    --loss_w_gm 0.5 \
    --loss_w_anchor 0.5 \
    --loss_w_rssim 0.5 \
    --prompt_scale_limit "$PROMPT_SCALE_LIMIT" \
    --prompt_fusion_scale "$PROMPT_FUSION_SCALE" \
    --prompt_scale_final_limit "$PROMPT_SCALE_FINAL_LIMIT" \
    --prompt_fusion_final_scale "$PROMPT_FUSION_FINAL_SCALE" \
    --prompt_capacity_ramp_start "$PROMPT_CAPACITY_RAMP_START" \
    --prompt_capacity_ramp_steps "$PROMPT_CAPACITY_RAMP_STEPS" \
    --prompt_warmup_steps "$PROMPT_WARMUP_STEPS" \
    --prompt_delta_reg_weight "$PROMPT_DELTA_REG_WEIGHT" \
    --fusion_delta_reg_weight "$FUSION_DELTA_REG_WEIGHT" \
    --train_inner_prompt_depth "$TRAIN_INNER_PROMPT_DEPTH" \
    --prompt_train_mode "$PROMPT_TRAIN_MODE" \
    --prompt_residual_mode "$PROMPT_RESIDUAL_MODE" \
    --loss_spike_threshold "$LOSS_SPIKE_THRESHOLD" \
    --disp_reg_weight "$DISP_REG_WEIGHT" \
    --disp_reg_max "$DISP_REG_MAX" \
    --train_depth_protocol "$TRAIN_DEPTH_PROTOCOL" \
    "${RESUME_ARGS[@]}" \
    "${WANDB_ARGS[@]}" \
    2>&1 | tee "$LOG_FILE"
