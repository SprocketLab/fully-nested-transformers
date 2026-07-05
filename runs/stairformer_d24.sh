#!/bin/bash

# Reproduces the main experiment from the Fully Nested Transformers blog post:
# trains the dense d9 and d23 baselines at the default tokens-per-parameter
# ratio, sums their final training FLOPs from checkpoint metadata, then trains
# the d24 StairFormer (nested blocks of 6 + 18 heads) to that summed budget,
# and CORE-evals everything (the nested model at kfront=1 and full).
# Designed for an 8-GPU node.
#
# Example launch:
#   bash runs/stairformer_d24.sh

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
mkdir -p $NANOCHAT_BASE_DIR

# -----------------------------------------------------------------------------
# Python venv setup with uv
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

# -----------------------------------------------------------------------------
# Tokenizer + data (same pipeline as runs/speedrun.sh)
python -m nanochat.dataset -n 8
python -m nanochat.dataset -n 170 &
DATASET_DOWNLOAD_PID=$!
python -m scripts.tok_train
python -m scripts.tok_eval

echo "Waiting for dataset download to complete..."
wait $DATASET_DOWNLOAD_PID

# -----------------------------------------------------------------------------
# Dense baselines -> summed-FLOP budget -> StairFormer training -> CORE evals
python -m scripts.run_d24_sumflops_experiment --device-batch-size=16
