#!/usr/bin/env bash
set -euo pipefail

# Download the unified OmniSpec-World v1.0.0 checkpoint (147.1 MiB total across 4 standard
# safetensors shards + omnispec_world_v1.safetensors.index.json) from GitHub Release v1.0.0
# with automatic SHA-256 verification, plus optional upstream Wan-AI/Wan2.2-TI2V-5B base weights.
#
# Usage:
#   bash scripts/download_weights.sh [TARGET_DIR] [--skip-wan]

TARGET_DIR="${1:-./checkpoints}"
SKIP_WAN=0
for arg in "$@"; do
  if [[ "${arg}" == "--skip-wan" ]]; then
    SKIP_WAN=1
  fi
done

RELEASE_TAG="v1.0.0"
RELEASE_BASE="https://github.com/ixilai/OmniSpec-World/releases/download/${RELEASE_TAG}"
OUT_DIR="${TARGET_DIR}/omnispec_world"
mkdir -p "${OUT_DIR}"

FILES=(
  "omnispec_world_v1.safetensors.index.json"
  "omnispec_world_v1-00001-of-00004.safetensors"
  "omnispec_world_v1-00002-of-00004.safetensors"
  "omnispec_world_v1-00003-of-00004.safetensors"
  "omnispec_world_v1-00004-of-00004.safetensors"
  "SHA256SUMS.txt"
)

echo "[OmniSpec-World] Target checkpoint directory: ${TARGET_DIR}"
echo "[1/3] Downloading unified OmniSpec-World ${RELEASE_TAG} checkpoint (147.1 MiB, 4 safetensors shards + index)..."
for fname in "${FILES[@]}"; do
  echo "  -> ${fname}"
  curl -fL --retry 3 --retry-delay 2 -C - -o "${OUT_DIR}/${fname}" "${RELEASE_BASE}/${fname}"
done

echo "[2/3] Verifying cryptographic SHA-256 checksums against SHA256SUMS.txt..."
(
  cd "${OUT_DIR}"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS.txt
  else
    shasum -a 256 -c SHA256SUMS.txt
  fi
)

if [[ "${SKIP_WAN}" -eq 1 ]]; then
  echo "[3/3] Skipped upstream Wan-AI/Wan2.2-TI2V-5B download (--skip-wan)."
  exit 0
fi

echo "[3/3] Fetching official upstream Wan-AI/Wan2.2-TI2V-5B base model (Apache-2.0)..."
if command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir "${TARGET_DIR}/Wan2.2-TI2V-5B"
elif command -v hf >/dev/null 2>&1; then
  hf download Wan-AI/Wan2.2-TI2V-5B --local-dir "${TARGET_DIR}/Wan2.2-TI2V-5B"
else
  echo "  -> huggingface-cli not found. Install 'pip install huggingface_hub' and run:"
  echo "     huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir ${TARGET_DIR}/Wan2.2-TI2V-5B"
fi
echo "[OmniSpec-World] Unified checkpoint downloaded and verified under ${OUT_DIR}."
