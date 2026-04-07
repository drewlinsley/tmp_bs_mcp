#!/bin/bash
# NeoCog EEG MCP Server — RunPod Install Script
# Run this on the RunPod instance after uploading neocog_deploy.tar.gz
#
# Usage:
#   tar xzf neocog_deploy.tar.gz
#   cd neocog_deploy
#   bash install.sh
#   # Server starts automatically on port 8080

set -e

echo "=== NeoCog EEG MCP Server — Install ==="

# Install Python deps
echo "Installing Python dependencies..."
pip install --no-cache-dir -r requirements.txt 2>&1 | tail -3

# Verify GPU
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_mem/1e9:.1f}GB)')" 2>/dev/null || echo "WARNING: No GPU detected"

# Verify model loads
echo "Verifying model..."
python -c "
import sys; sys.path.insert(0, '.')
from server.inference import EEGInferenceEngine
engine = EEGInferenceEngine('checkpoint/best_model.pt', device='cuda')
print(f'Encoder loaded: {engine.hidden_dim}D, max_ch={engine.max_channels}')
" 2>&1 | grep -E "Encoder loaded|Error"

echo ""
echo "=== Starting server on port 8080 ==="
echo "Health check: curl http://localhost:8080/health"
echo "Upload page: http://localhost:8080/upload"
echo ""

python server/mcp_server.py \
    --checkpoint checkpoint/best_model.pt \
    --classifier-dir server/classifiers \
    --feature-classifier-dir server/feature_classifiers \
    --port 8080 \
    --device cuda
