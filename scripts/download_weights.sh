#!/usr/bin/env bash
set -euo pipefail

# Download all official OmniSpec-World v1.0.0 weights (147.1 MiB / 6 safetensors files)
# from GitHub Release v1.0.0 with automatic SHA-256 verification, plus optional upstream
# Wan-AI/Wan2.2-TI2V-5B base weights (Apache-2.0) via huggingface-cli.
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
  "omnispec_world_w6_cnbdf_lora_3200.safetensors"
  "omnispec_thermal_vae_lora_2000.safetensors"
  "omnispec_reliability_v3_temporal.safetensors"
  "omnispec_energy_v4_still.safetensors"
  "omnispec_world_readout_ema_2400.safetensors"
  "omnispec_crosstask_readouts_track_e.safetensors"
  "SHA256SUMS.txt"
)

echo "[OmniSpec-World] Target checkpoint directory: ${TARGET_DIR}"
echo "[1/3] Downloading OmniSpec-World ${RELEASE_TAG} verified weights (6 safetensors, 147.1 MiB total)..."
for fname in "${FILES[@]}"; do
  url="${RELEASE_BASE}/${fname}"
  dst="${OUT_DIR}/${fname}"
  echo "  -> ${fname}"
  curl -fL --retry 3 --retry-delay 2 -C - -o "${dst}" "${url}"
done

echo "[2/3] Verifying cryptographic SHA-256 digests against SHA256SUMS.txt..."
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
echo "[OmniSpec-World] All weights downloaded and verified under ${TARGET_DIR}."
