#!/usr/bin/env bash
set -euo pipefail

# Track E cross-task fusion wrapper (mff | mef | mif).
# Usage:
#   bash scripts/infer_crosstask.sh <mff|mef|mif> <IMG_A> <IMG_B> <OUTPUT> [CHECKPOINT_DIR] [--color-func]

TASK="${1:?Specify task: mff, mef, or mif}"
IMG_A="${2:?Specify source image A (or MRI) file/dir}"
IMG_B="${3:?Specify source image B (or CT/PET/SPECT) file/dir}"
OUT="${4:?Specify output file/dir}"
CKPT="${5:-checkpoints/omnispec_world}"
shift $(( $# >= 5 ? 5 : $# ))

python3 -m omnispec_world.cli.infer_crosstask \
  --task "${TASK}" \
  --img-a "${IMG_A}" \
  --img-b "${IMG_B}" \
  --checkpoint "${CKPT}" \
  --output "${OUT}" \
  "$@"
