#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

: "${PYTHON:=python}"
: "${GPUS:=0,1,2,3}"
: "${CKPT:=/data1/wzy/ws/proj/Any2Full/pretrained/Any2Full_vitb.pth.tar}"
: "${DA_CKPT:=/data1/wzy/ws/pretrained/pretraind2/depth_anything_v2_vitb.pth}"
: "${OUT_ROOT:=eval_results/baseline_a2f_4gpu}"
: "${MPLCONFIGDIR:=/tmp/a2f_mplconfig}"

export CUDA_VISIBLE_DEVICES="$GPUS"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR

mkdir -p "$OUT_ROOT"

echo "Python:       $("$PYTHON" -c 'import sys; print(sys.executable)')"
echo "GPUs:         $GPUS"
echo "Checkpoint:   $CKPT"
echo "DA checkpoint:$DA_CKPT"
echo "Output root:  $OUT_ROOT"
echo ""

echo "=== KITTI-DC ==="
"$PYTHON" evalScripts/eval_kitti_dc.py \
  --checkpoint "$CKPT" \
  --encoder vitb \
  --da_ckpt_path "$DA_CKPT" \
  --data_root datasets/kitti_dc/depth_selection/val_selection_cropped \
  --limit 1000 \
  --use_dma 0 \
  --use_da_frp 0 \
  --current_step 1000000000 \
  --out_dir "$OUT_ROOT/kittidc" \
  --gpus "$GPUS"

for DENSITY in 1500 500 150; do
  echo ""
  echo "=== VOID-${DENSITY} ==="
  "$PYTHON" evalScripts/eval_void.py \
    --checkpoint "$CKPT" \
    --encoder vitb \
    --da_ckpt_path "$DA_CKPT" \
    --data_root datasets/void_release \
    --density "$DENSITY" \
    --eval_min_depth 0.2 \
    --eval_max_depth 5.0 \
    --pred_clip_min 0.1 \
    --pred_clip_max 8.0 \
    --use_dma 0 \
    --use_da_frp 0 \
    --current_step 1000000000 \
    --out_dir "$OUT_ROOT/void${DENSITY}" \
    --gpus "$GPUS"
done

echo ""
echo "=== NYUv2 ==="
"$PYTHON" evalScripts/eval_nyu.py \
  --checkpoint "$CKPT" \
  --encoder vitb \
  --da_ckpt_path "$DA_CKPT" \
  --data_root datasets/nyudepthv2/val/official \
  --n_sparse 500 \
  --eval_min_depth 0.0 \
  --eval_max_depth 10.0 \
  --pred_clip_min 1e-6 \
  --pred_clip_max 10.0 \
  --use_dma 0 \
  --use_da_frp 0 \
  --current_step 1000000000 \
  --out_dir "$OUT_ROOT/nyuv2" \
  --gpus "$GPUS"

echo ""
echo "=== iBims-1 ==="
"$PYTHON" evalScripts/eval_ibims.py \
  --checkpoint "$CKPT" \
  --encoder vitb \
  --da_ckpt_path "$DA_CKPT" \
  --data_root datasets/ibims \
  --n_sparse 1000 \
  --eval_min_depth 0.1 \
  --eval_max_depth 50.0 \
  --pred_clip_min 0.1 \
  --pred_clip_max 50.0 \
  --max_depth 50.0 \
  --use_dma 0 \
  --use_da_frp 0 \
  --current_step 1000000000 \
  --out_dir "$OUT_ROOT/ibims" \
  --gpus "$GPUS"

for SPLIT in indoor outdoor; do
  echo ""
  echo "=== DIODE-${SPLIT} ==="
  "$PYTHON" evalScripts/eval_diode.py \
    --checkpoint "$CKPT" \
    --encoder vitb \
    --da_ckpt_path "$DA_CKPT" \
    --data_root datasets/diode \
    --split "$SPLIT" \
    --sparse_ratio 0.001 \
    --eval_min_depth 0.6 \
    --eval_max_depth 80.0 \
    --pred_clip_min 0.6 \
    --pred_clip_max 80.0 \
    --max_depth 80.0 \
    --use_dma 0 \
    --use_da_frp 0 \
    --current_step 1000000000 \
    --out_dir "$OUT_ROOT/diode_${SPLIT}_0p6_80" \
    --gpus "$GPUS"
done

echo ""
echo "=== Summary Files ==="
echo "$OUT_ROOT/kittidc/eval_kitti_dc.txt"
for DENSITY in 1500 500 150; do
  echo "$OUT_ROOT/void${DENSITY}/eval_void.txt"
done
echo "$OUT_ROOT/nyuv2/eval_nyu.txt"
echo "$OUT_ROOT/ibims/eval_ibims.txt"
for SPLIT in indoor outdoor; do
  echo "$OUT_ROOT/diode_${SPLIT}_0p6_80/eval_diode.txt"
done
