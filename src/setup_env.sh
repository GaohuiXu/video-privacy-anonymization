#!/usr/bin/env bash
# Source this file before running inference, training, or evaluation on shared GPU servers:
#   source src/setup_env.sh
#
# Prevents writing large model/compiler caches to space-limited root partitions (/home or /tmp).

export PIPELINE_SHARED="${PIPELINE_SHARED:-/path/to/shared/video_privacy_anonymization}"
export CACHE_DIR="${CACHE_DIR:-/path/to/data_disk/$USER/.cache/video_privacy_anonymization}"
export RUNS_DIR="${RUNS_DIR:-$CACHE_DIR/runs}"

export WEIGHTS_DIR="${WEIGHTS_DIR:-$PIPELINE_SHARED/weights}"
export ASSET_BANK_DIR="${ASSET_BANK_DIR:-$PIPELINE_SHARED/asset_bank}"
export DATA_ROOT="${DATA_ROOT:-$PIPELINE_SHARED}"

export HF_HOME="$CACHE_DIR/hf"
export HUGGINGFACE_HUB_CACHE="$CACHE_DIR/hf/hub"
export TORCH_HOME="$CACHE_DIR/torch"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_DIR/inductor"
export TRITON_CACHE_DIR="$CACHE_DIR/triton"
export YOLO_CONFIG_DIR="$CACHE_DIR/ultralytics"
export TMPDIR="$CACHE_DIR/tmp"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" "$TORCH_HOME" "$PIP_CACHE_DIR" \
         "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$YOLO_CONFIG_DIR" "$TMPDIR"

echo "[setup_env] PIPELINE_SHARED=$PIPELINE_SHARED"
echo "[setup_env] CACHE_DIR=$CACHE_DIR"
echo "[setup_env] RUNS_DIR=$RUNS_DIR"
