# Gated Motion-Aware Tokenization for Fine-Grained Micro-Gesture Video Reasoning with Multimodal LLMs

**[Project page](https://timwang2001.github.io/GMoT/) · [Paper](https://arxiv.org/abs/2607.16322)**

This directory contains the implementation of ACM MM 2026' **GMoT: Gated Motion-Aware Tokenization for Fine-Grained Micro-Gesture Video Reasoning with Multimodal LLMs**.

GMoT spatially pools the patch tokens within each frame, summarizes signed and absolute adjacent-frame differences, and injects the resulting motion token through a learnable scalar gate. The visual sequence length is unchanged.

## Released components

- `gmot/module.py`: standalone spatial scorer and motion tokenization module.
- `gmot/runtime.py`: patch-free runtime attachment for stock Qwen3-VL and Qwen2.5-VL.
- `plugins/register_ms_swift.py`: custom model registration for ms-swift 3.11.x.
- `patches/transformers-4.57.1/`: versioned compatibility patches extracted from the paper environment.
- `plugins/micro_gesture_reward.py`: label, lazy-class, format, and observation-focus rewards.
- `scripts/00_motion_warmup.sh` through `03_policy_refinement.sh`: parameterized four-stage training commands.
- `examples/`: minimal ms-swift SFT and GRPO JSONL records.

## Environment

The archived experiment environment used:

```text
Python             3.10.19
PyTorch            2.8.0
torchvision        0.23.0
Transformers       4.57.1
ms-swift           3.11.2
qwen-vl-utils      0.0.14
DeepSpeed          0.17.6
PEFT               0.17.1
Accelerate         1.11.0
vLLM               0.11.0
```

Install the pinned Python dependencies in a fresh environment:

```bash
pip install -r code/requirements.txt
```

CUDA, FlashAttention, and the PyTorch wheel must match the target cluster. Installing PyTorch separately from the appropriate CUDA index before the remaining requirements is usually safer.

## Integration choices

### Exact paper reproduction

The original runs used small edits to Transformers 4.57.1. For exact checkpoint compatibility, apply the released patches to a clean checkout and install it in editable mode:

```bash
git clone --branch v4.57.1 https://github.com/huggingface/transformers.git
bash code/scripts/apply_transformers_patch.sh repo /path/to/transformers
pip install -e /path/to/transformers
```

The script performs a dry run, refuses incompatible source, and is idempotent. It can also patch an isolated environment directly:

```bash
bash code/scripts/apply_transformers_patch.sh environment /path/to/env/bin/python
```

Patching an editable checkout is preferred because the change remains auditable and reversible.

### Patch-free integration

For new training runs from an unmodified base model, ms-swift can register the standalone runtime implementation:

```bash
swift sft \
  --custom_register_path code/plugins/register_ms_swift.py \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --model_type gmot_qwen3_vl \
  --dataset /path/to/train.jsonl \
  ...
```

Use `gmot_qwen2_5_vl` for Qwen2.5-VL. For old merged checkpoints whose GMoT parameters are embedded in Transformers weight shards, use the exact-patch route so the GMoT layers exist before `from_pretrained` loads the state dict. The optional `GMOT_STATE_DICT` environment variable loads a separately exported GMoT state dict after patch-free registration.

## Data format

The datasets themselves are not redistributed. Download iMiGUE and SMG under their respective terms and convert each example to the standard ms-swift multimodal format. See:

- `examples/sft_sample.jsonl` for label/CoT SFT;
- `examples/grpo_sample.jsonl` for policy refinement, including the required `solution` field.

Use the system prompt in `prompts/system.txt` consistently across the training stages. Replace the example video path and class name with the real record values.

## Four-stage training

The released scripts intentionally contain no personal paths. Set `MODEL`, `DATASET`, and `OUTPUT_DIR` for each stage:

```bash
MODEL=/path/to/Qwen3-VL-8B-Instruct \
DATASET=/path/to/video_label.jsonl \
OUTPUT_DIR=/path/to/stage0 \
bash code/scripts/00_motion_warmup.sh

MODEL=/path/to/stage0/checkpoint \
DATASET=/path/to/imigue_label.jsonl \
OUTPUT_DIR=/path/to/stage1 \
bash code/scripts/01_label_sft.sh

MODEL=/path/to/stage1-merged \
DATASET=/path/to/reasoning_annotations.jsonl \
OUTPUT_DIR=/path/to/stage2 \
bash code/scripts/02_cot_sft.sh

MODEL=/path/to/stage2-merged \
DATASET=/path/to/grpo.jsonl \
OUTPUT_DIR=/path/to/stage3 \
REWARD_MODE=imigue \
bash code/scripts/03_policy_refinement.sh
```

The training scripts refuse to start on a Slurm login node. Submit them through the cluster scheduler. The paper used eight NVIDIA H100 GPUs, DeepSpeed ZeRO-3, 4 FPS, at most 12 frames, at most 786,432 pixels per frame, and at most 896 visual tokens.

Stage boundaries requiring a merged LoRA checkpoint should use the standard ms-swift export/merge command appropriate to ms-swift 3.11.2.

## Verification

The standalone module has a CPU-only shape and gradient check:

```bash
python code/scripts/verify_install.py
```

To verify a clean Transformers checkout without changing it:

```bash
for patch_file in code/patches/transformers-4.57.1/*.patch; do
  patch --dry-run -p1 -d /path/to/transformers < "$patch_file"
done
```

## Citation

If you find our work useful, please cite us

```
@misc{wang2026gmotgatedmotionawaretokenization,
      title={GMoT: Gated Motion-Aware Tokenization for Fine-Grained Micro-Gesture Video Reasoning with Multimodal LLMs}, 
      author={Taorui Wang and Wei Xia and Hui Ma and Zijia Song and Jiayu Zhang and Zeheng Wang and Yong Xu and Zitong Yu},
      year={2026},
      eprint={2607.16322},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2607.16322}, 
}
```
