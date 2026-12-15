#!/usr/bin/env bash
set -euo pipefail

# Download official Apache-2.0 Wan2.2-TI2V-5B base weights + OmniSpec-World ~130 MB adapters/readout (Scheme B)
TARGET_DIR="${1:-./checkpoints}"
mkdir -p "${TARGET_DIR}"

echo "[OmniSpec-World] Target checkpoint directory: ${TARGET_DIR}"
echo "[1/2] Fetching official upstream Wan-AI/Wan2.2-TI2V-5B base model (Apache-2.0) via huggingface-cli..."
if command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir "${TARGET_DIR}/Wan2.2-TI2V-5B"
else
  echo "  -> Install huggingface_hub ('pip install huggingface_hub') and run:"
  echo "     huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir ${TARGET_DIR}/Wan2.2-TI2V-5B"
fi

echo "[2/2] OmniSpec-World proprietary adapters (~130 MB: 22.59M Stage-1 CN-BDF LoRA + 0.015M GPUReliabilityNet + 9.52M Stage-2 EMA Readout):"
echo "  -> Place released adapter safetensors under ${TARGET_DIR}/omnispec_world/ and verify SHA-256 digests against MODEL_CARD.md."
