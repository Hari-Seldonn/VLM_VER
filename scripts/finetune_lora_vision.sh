#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 )); then
    echo "Usage: bash $0 TRAIN_JSON IMAGE_DIR OUTPUT_DIR [training arguments...]" >&2
    exit 2
fi

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
train_json="$1"
image_dir="$2"
output_dir="$3"
shift 3

export PYTHONPATH="$project_dir/src${PYTHONPATH:+:$PYTHONPATH}"

deepspeed --num_gpus "${NUM_GPUS:-1}" "$project_dir/src/train/train_sft.py" \
    --model_id "${MODEL_ID:-Qwen/Qwen2.5-VL-7B-Instruct}" \
    --data_path "$train_json" \
    --image_folder "$image_dir" \
    --output_dir "$output_dir" \
    --deepspeed "$project_dir/scripts/zero3.json" \
    --lora_enable True \
    --vision_lora True \
    --lora_namespan_exclude "['lm_head', 'embed_tokens', 'visual.merger']" \
    --lora_rank 64 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --freeze_llm True \
    --freeze_vision_tower True \
    --freeze_merger True \
    --bf16 True \
    --disable_flash_attn2 True \
    --gradient_checkpointing True \
    --remove_unused_columns False \
    --num_train_epochs 1 \
    --per_device_train_batch_size "${BATCH_PER_DEVICE:-1}" \
    --gradient_accumulation_steps "${GRAD_ACCUM_STEPS:-8}" \
    --image_min_pixels "$((256 * 28 * 28))" \
    --image_max_pixels "$((1280 * 28 * 28))" \
    --learning_rate 2e-4 \
    --weight_decay 0.1 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --logging_steps 10 \
    --report_to none \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 3 \
    "$@"
