#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
SWIFT_BIN="${SWIFT_BIN:-swift}"

export FPS="${FPS:-4}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-12}"
export VIDEO_MAX_PIXELS="${VIDEO_MAX_PIXELS:-786432}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-896}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

require_file() {
  local value="$1"
  local name="$2"
  if [[ -z "${value}" || ! -f "${value}" ]]; then
    echo "${name} must point to an existing file; got '${value}'." >&2
    exit 2
  fi
}

require_path() {
  local value="$1"
  local name="$2"
  if [[ -z "${value}" || ! -e "${value}" ]]; then
    echo "${name} must point to an existing path; got '${value}'." >&2
    exit 2
  fi
}

require_compute_node() {
  if command -v scontrol >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Refusing to launch training outside a Slurm allocation." >&2
    echo "Submit this script from the login node with sbatch/srun." >&2
    exit 2
  fi
}

verify_transformers_patch() {
  python - <<'PY'
import inspect
from transformers.models.qwen3_vl import modeling_qwen3_vl

source = inspect.getsource(modeling_qwen3_vl.Qwen3VLVisionModel)
if "motion_token" not in source or "motion_gate" not in source:
    raise SystemExit(
        "The exact-reproduction scripts require the Transformers 4.57.1 "
        "GMoT patch. Run code/scripts/apply_transformers_patch.sh first."
    )
PY
}
