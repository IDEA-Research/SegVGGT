#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$REPO_ROOT"

# Local evaluation settings.
# Override from shell when needed, e.g.:
# GPU_ID=1 DATASET=scannet bash scripts/eval.sh
GPU_ID=${GPU_ID:-0}
DATASET=${DATASET:-scannet200}   # scannet | scannet200
SAMPLE_NUM=${SAMPLE_NUM:--1}
DOWNSAMPLE_FACTOR=${DOWNSAMPLE_FACTOR:-20}
MASK_THR=${MASK_THR:-0.4}

case "$DATASET" in
    scannet)
        DEFAULT_CONFIG="segvggt_scannetv2"
        DEFAULT_CHECKPOINT="checkpoint/segvggt_scannetv2.pt"
        ;;
    scannet200)
        DEFAULT_CONFIG="segvggt_scannet200"
        DEFAULT_CHECKPOINT="checkpoint/segvggt_scannet200.pt"
        ;;
    *)
        echo "Unsupported DATASET: $DATASET"
        echo "Expected one of: scannet, scannet200"
        exit 1
        ;;
esac

CONFIG=${CONFIG:-$DEFAULT_CONFIG}
CHECKPOINT=${CHECKPOINT:-$DEFAULT_CHECKPOINT}
EVAL_MODULE="eval.eval_instance_seg"

echo "Running local evaluation"
echo "  GPU_ID=$GPU_ID"
echo "  DATASET=$DATASET"
echo "  CONFIG=$CONFIG"
echo "  CHECKPOINT=$CHECKPOINT"
echo "  SPLIT=val"
echo "  SAMPLE_NUM=$SAMPLE_NUM"
echo "  DOWNSAMPLE_FACTOR=$DOWNSAMPLE_FACTOR"
echo "  MASK_THR=$MASK_THR"

CUDA_VISIBLE_DEVICES="$GPU_ID" \
python -m "$EVAL_MODULE" \
    --dataset "$DATASET" \
    --config "$CONFIG.yaml" \
    --ckpt_path "$CHECKPOINT" \
    --sample_num "$SAMPLE_NUM" \
    --downsample_factor "$DOWNSAMPLE_FACTOR" \
    --mask_thr "$MASK_THR"
