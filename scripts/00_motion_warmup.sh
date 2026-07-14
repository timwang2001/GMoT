#!/usr/bin/env bash
# Stage 0: warm up only motion_token and motion_gate. Run on an allocated GPU node.
set -euo pipefail
source "$(dirname "$0")/common.sh"

MODEL="${MODEL:?Set MODEL to Qwen3-VL-8B-Instruct or a local checkpoint path.}"
DATASET="${DATASET:?Set DATASET to the video-label JSONL file.}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR for Stage-0 checkpoints.}"

require_compute_node
require_file "${DATASET}" DATASET
verify_transformers_patch

NPROC_PER_NODE="${NPROC_PER_NODE}" "${SWIFT_BIN}" sft \
  --model "${MODEL}" \
  --model_type qwen3_vl \
  --dataset "${DATASET}" \
  --system "${CODE_ROOT}/prompts/system.txt" \
  --train_type full \
  --torch_dtype bfloat16 \
  --num_train_epochs 0.5 \
  --per_device_train_batch_size 4 \
  --per_device_eval_batch_size 4 \
  --learning_rate 1e-4 \
  --freeze_vit false \
  --freeze_aligner false \
  --freeze_parameters_ratio 1 \
  --trainable_parameters model.visual.motion_token model.visual.motion_gate \
  --gradient_accumulation_steps "$((16 / NPROC_PER_NODE))" \
  --save_steps 50 \
  --save_total_limit 2 \
  --logging_steps 5 \
  --max_length 6144 \
  --output_dir "${OUTPUT_DIR}" \
  --warmup_ratio 0.05 \
  --dataloader_num_workers 4 \
  --deepspeed zero3 \
  --report_to tensorboard
