#!/usr/bin/env bash
# Stage 2: CoT-format LoRA SFT on the reasoning annotations. Run on a GPU node.
set -euo pipefail
source "$(dirname "$0")/common.sh"

MODEL="${MODEL:?Set MODEL to the merged Stage-1 checkpoint.}"
DATASET="${DATASET:?Set DATASET to the reasoning-annotation JSONL file.}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR for Stage-2 checkpoints.}"

require_compute_node
require_path "${MODEL}" MODEL
require_file "${DATASET}" DATASET
verify_transformers_patch

NPROC_PER_NODE="${NPROC_PER_NODE}" "${SWIFT_BIN}" sft \
  --model "${MODEL}" \
  --model_type qwen3_vl \
  --dataset "${DATASET}" \
  --system "${CODE_ROOT}/prompts/system.txt" \
  --train_type lora \
  --torch_dtype bfloat16 \
  --num_train_epochs 3 \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 4 \
  --learning_rate 5e-5 \
  --lora_rank 64 \
  --lora_alpha 128 \
  --target_modules all-linear \
  --freeze_vit false \
  --freeze_llm false \
  --freeze_aligner false \
  --gradient_accumulation_steps "$((16 / NPROC_PER_NODE))" \
  --save_steps 50 \
  --save_total_limit 2 \
  --logging_steps 5 \
  --max_length 7168 \
  --output_dir "${OUTPUT_DIR}" \
  --warmup_ratio 0.05 \
  --dataloader_num_workers 4 \
  --deepspeed zero3 \
  --report_to tensorboard
