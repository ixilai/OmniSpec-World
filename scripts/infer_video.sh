#!/usr/bin/env bash
set -euo pipefail

python3 -m omnispec_world.cli.infer_video \
  --visible-dir "${1:-examples/thermal_outage/visible}" \
  --infrared-dir "${2:-examples/thermal_outage/infrared}" \
  --output-dir "${3:-outputs/video_fusion}" \
  --chunk-size 8 \
  --window 6
