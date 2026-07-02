#!/bin/bash
set -e

PYTHON=/data1/wzy/miniconda3/envs/a2f/bin/python
DA_CKPT=/data1/wzy/ws/pretrained/pretraind2/depth_anything_v2_vitb.pth
GPUS="${GPUS:-0,1,2,3}"

: "${CHECKPOINT:=pretrained/Any2Full_vitb.pth.tar}"
: "${OUT_PREFIX:=eval_results/pretrained}"

cd /data1/wzy/ws/proj/Any2Full

for DENSITY in 150 500 1500; do
  echo "=== VOID-${DENSITY} ==="
  CUDA_VISIBLE_DEVICES=$GPUS $PYTHON evalScripts/eval_void.py \
    --checkpoint "$CHECKPOINT" \
    --encoder vitb \
    --da_ckpt_path "$DA_CKPT" \
    --data_root datasets/void_release \
    --density $DENSITY \
    --out_dir "${OUT_PREFIX}_void${DENSITY}" \
    --gpus "$GPUS"
done

echo "=== NYUDepthV2 ==="
CUDA_VISIBLE_DEVICES=$GPUS $PYTHON evalScripts/eval_nyu.py \
  --checkpoint "$CHECKPOINT" \
  --encoder vitb \
  --da_ckpt_path "$DA_CKPT" \
  --data_root datasets/nyudepthv2/val/official \
  --out_dir "${OUT_PREFIX}_nyu" \
  --gpus "$GPUS"

echo ""
echo "=== Results ==="
for DENSITY in 150 500 1500; do
  echo "--- VOID-${DENSITY} ---"
  cat "${OUT_PREFIX}_void${DENSITY}/eval_void.txt"
  echo ""
done
echo "--- NYU ---"
cat "${OUT_PREFIX}_nyu/eval_nyu.txt"
