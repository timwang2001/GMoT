#!/usr/bin/env bash
# Stage 3: grouped-rollout policy refinement. Run on an allocated GPU node.
set -euo pipefail
source "$(dirname "$0")/common.sh"

MODEL="${MODEL:?Set MODEL to the merged Stage-2 checkpoint.}"
DATASET="${DATASET:?Set DATASET to the GRPO JSONL file containing solution.}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR for Stage-3 checkpoints.}"
REWARD_MODE="${REWARD_MODE:-imigue}"

require_compute_node
require_path "${MODEL}" MODEL
require_file "${DATASET}" DATASET
verify_transformers_patch

export MICRO_GESTURE_REWARD_MODE="${REWARD_MODE}"

NPROC_PER_NODE="${NPROC_PER_NODE}" "${SWIFT_BIN}" rlhf \
  --rlhf_type grpo \
  --model "${MODEL}" \
  --model_type qwen3_vl \
  --external_plugins "${CODE_ROOT}/plugins/micro_gesture_reward.py" \
  --reward_funcs micro_gesture_reward \
  --dataset "${DATASET}" \
  --system "${CODE_ROOT}/prompts/system.txt" \
  --train_type full \
  --torch_dtype bfloat16 \
  --num_train_epochs "${NUM_TRAIN_EPOCHS:-0.5}" \
  --use_vllm true \
  --vllm_mode colocate \
  --vllm_gpu_memory_utilization 0.3 \
  --vllm_tensor_parallel_size 1 \
  --vllm_max_model_len 8192 \
  --vllm_enable_lora false \
  --per_device_train_batch_size 4 \
  --learning_rate 1e-6 \
  --gradient_accumulation_steps 4 \
  --steps_per_generation 4 \
  --num_generations 8 \
  --temperature 1.0 \
  --max_completion_length 1024 \
  --importance_sampling_level token \
  --epsilon 0.2 \
  --epsilon_high 0.28 \
  --beta 0.04 \
  --num_iterations 2 \
  --async_generate false \
  --overlong_filter false \
  --offload_model false \
  --offload_optimizer false \
  --loss_type grpo \
  --advantage_estimator grpo \
  --save_steps 20 \
  --save_total_limit 10 \
  --logging_steps 1 \
  --dataloader_num_workers 2 \
  --output_dir "${OUTPUT_DIR}" \
  --deepspeed zero3 \
  --log_completions true \
  --report_to tensorboard
