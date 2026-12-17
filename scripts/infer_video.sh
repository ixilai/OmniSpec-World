#!/usr/bin/env bash
set -euo pipefail

# 8-frame causal streaming VIS-IR video fusion wrapper.
# Usage:
#   bash scripts/infer_video.sh [VISIBLE_DIR] [INFRARED_DIR] [OUTPUT_DIR] [CHECKPOINT_DIR]
# Set WAN_DIR=./checkpoints/Wan2.2-TI2V-5B to enable full 2.54B W=6 causal video world inference.

VIS_DIR="${1:-examples/thermal_outage/visible}"
IR_DIR="${2:-examples/thermal_outage/infrared}"
OUT_DIR="${3:-outputs/video_fusion}"
CKPT="${4:-checkpoints/omnispec_world}"

EXTRA_ARGS=()
if [[ -e "${CKPT}" ]]; then
  EXTRA_ARGS+=(--checkpoint "${CKPT}")
fi
if [[ -n "${WAN_DIR:-}" && -d "${WAN_DIR}" ]]; then
  EXTRA_ARGS+=(--wan-dir "${WAN_DIR}")
fi

python3 -m omnispec_world.cli.infer_video \
  --visible-dir "${VIS_DIR}" \
  --infrared-dir "${IR_DIR}" \
  --output-dir "${OUT_DIR}" \
  --chunk-size 8 \
  --window 6 \
  "${EXTRA_ARGS[@]}"
