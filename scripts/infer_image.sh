#!/usr/bin/env bash
set -euo pipefail

# Native-resolution VIS-IR image fusion wrapper.
# Usage:
#   bash scripts/infer_image.sh [VISIBLE] [INFRARED] [OUTPUT] [CHECKPOINT_DIR]
# Set WAN_DIR=./checkpoints/Wan2.2-TI2V-5B to enable full 2.54B causal world-model inference.

VIS="${1:-examples/image_fusion/visible.png}"
IR="${2:-examples/image_fusion/infrared.png}"
OUT="${3:-outputs/image_fusion/fused.png}"
CKPT="${4:-checkpoints/omnispec_world}"

EXTRA_ARGS=()
if [[ -e "${CKPT}" ]]; then
  EXTRA_ARGS+=(--checkpoint "${CKPT}")
fi
if [[ -n "${WAN_DIR:-}" && -d "${WAN_DIR}" ]]; then
  EXTRA_ARGS+=(--wan-dir "${WAN_DIR}")
fi

python3 -m omnispec_world.cli.infer_image \
  --visible "${VIS}" \
  --infrared "${IR}" \
  --config configs/inference_image.yaml \
  --output "${OUT}" \
  --save-intermediates \
  "${EXTRA_ARGS[@]}"
