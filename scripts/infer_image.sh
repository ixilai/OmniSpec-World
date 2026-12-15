#!/usr/bin/env bash
set -euo pipefail

python3 -m omnispec_world.cli.infer_image \
  --visible "${1:-examples/image_fusion/visible.png}" \
  --infrared "${2:-examples/image_fusion/infrared.png}" \
  --config configs/inference_image.yaml \
  --output "${3:-outputs/image_fusion/fused.png}" \
  --save-intermediates
