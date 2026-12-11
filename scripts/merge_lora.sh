#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    echo "Usage: bash $0 ADAPTER_DIR MERGED_MODEL_DIR" >&2
    exit 2
fi

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

python "$project_dir/src/merge_lora_weights.py" \
    --model-path "$1" \
    --model-base "${MODEL_ID:-Qwen/Qwen2.5-VL-7B-Instruct}" \
    --save-model-path "$2" \
    --safe-serialization
