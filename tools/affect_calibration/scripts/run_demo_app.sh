#!/usr/bin/env bash
# Launch the interactive Streamlit demo for the mechanism basis.
#
# First run installs streamlit/torch/transformers/etc into a uv-managed env (~30s).
# Subsequent runs reuse the env and start in seconds.
# Model load (Qwen3.5-9B onto GPU) takes another ~30s on first browser request.
set -euo pipefail

cd "$(dirname "$0")/.."

# Pick GPU 1 by default; override with CUDA_VISIBLE_DEVICES=0 ./run_demo_app.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

exec uv run \
  --with 'streamlit>=1.40' \
  --with 'torch>=2.4' \
  --with 'transformers>=4.46' \
  --with 'huggingface_hub>=0.23' \
  --with 'numpy>=1.26' \
  --with 'plotly>=5.20' \
  streamlit run scripts/demo_app.py \
  --server.headless true \
  --server.port "${STREAMLIT_PORT:-8501}" \
  --browser.gatherUsageStats false \
  "$@"
