#!/usr/bin/env bash
# Source this file before running inference, training, or evaluation on shared GPU servers:
#   source src/setup_env.sh
#
# Prevents writing large model/compiler caches to space-limited root partitions (/home or /tmp).

_SETUP_SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

if [[ -z "${CACHE_DIR:-}" || "${CACHE_DIR:-}" == /path/to/* ]]; then
  echo "[setup_env ERROR] Please export CACHE_DIR to a writable data-disk directory before sourcing src/setup_env.sh (e.g. export CACHE_DIR=/data_disk/${USER:-user}/.cache/video_privacy_anonymization)" >&2
  unset _SETUP_SRC_DIR
  return 1 2>/dev/null || exit 1
fi

export CACHE_DIR
export RUNS_DIR="${RUNS_DIR:-$CACHE_DIR/runs}"

if [[ -n "${PIPELINE_SHARED:-}" && "${PIPELINE_SHARED}" != /path/to/* ]]; then
  export PIPELINE_SHARED
  export WEIGHTS_DIR="${WEIGHTS_DIR:-$PIPELINE_SHARED/weights}"
  export ASSET_BANK_DIR="${ASSET_BANK_DIR:-$PIPELINE_SHARED/asset_bank}"
  export DATA_ROOT="${DATA_ROOT:-$PIPELINE_SHARED}"
elif [[ -z "${WEIGHTS_DIR:-}" || -z "${ASSET_BANK_DIR:-}" ]]; then
  echo "[setup_env WARN] PIPELINE_SHARED is unset or still a placeholder; export PIPELINE_SHARED=/path/to/shared_assets and re-source src/setup_env.sh before inference/training." >&2
fi

case ":${PYTHONPATH:-}:" in
  *":${_SETUP_SRC_DIR}:"*) ;;
  *) export PYTHONPATH="${_SETUP_SRC_DIR}${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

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
         "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$YOLO_CONFIG_DIR" "$TMPDIR" "$RUNS_DIR"

echo "[setup_env] PIPELINE_SHARED=${PIPELINE_SHARED:-<unset>}"
echo "[setup_env] CACHE_DIR=$CACHE_DIR"
echo "[setup_env] RUNS_DIR=$RUNS_DIR"
echo "[setup_env] PYTHONPATH=$PYTHONPATH"

unset _SETUP_SRC_DIR
