#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH_DIR="${CODE_ROOT}/patches/transformers-4.57.1"
TARGET_MODE="${1:-repo}"
TARGET_PATH="${2:-}"

if [[ "${TARGET_MODE}" == "repo" ]]; then
  if [[ -z "${TARGET_PATH}" ]]; then
    echo "Usage: $0 repo /path/to/transformers-v4.57.1" >&2
    exit 2
  fi
  PATCH_LEVEL=1
  QWEN3_FILE="${TARGET_PATH}/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py"
  QWEN25_FILE="${TARGET_PATH}/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py"
elif [[ "${TARGET_MODE}" == "environment" ]]; then
  PYTHON_BIN="${TARGET_PATH:-python}"
  TARGET_PATH="$(${PYTHON_BIN} -c 'import pathlib, transformers; print(pathlib.Path(transformers.__file__).resolve().parents[1])')"
  VERSION="$(${PYTHON_BIN} -c 'import transformers; print(transformers.__version__)')"
  if [[ "${VERSION}" != "4.57.1" ]]; then
    echo "Expected transformers 4.57.1, found ${VERSION}." >&2
    exit 2
  fi
  PATCH_LEVEL=2
  QWEN3_FILE="${TARGET_PATH}/transformers/models/qwen3_vl/modeling_qwen3_vl.py"
  QWEN25_FILE="${TARGET_PATH}/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py"
else
  echo "First argument must be 'repo' or 'environment'." >&2
  exit 2
fi

apply_patch_file() {
  local patch_file="$1"
  local target_file="$2"
  if grep -q '^class MotionToken' "${target_file}"; then
    echo "Already applied: $(basename "${patch_file}")"
    return
  fi
  patch --batch --forward --dry-run -p"${PATCH_LEVEL}" -d "${TARGET_PATH}" < "${patch_file}" >/dev/null
  patch --batch --forward -p"${PATCH_LEVEL}" -d "${TARGET_PATH}" < "${patch_file}"
}

apply_patch_file "${PATCH_DIR}/qwen3_vl_gmot.patch" "${QWEN3_FILE}"
apply_patch_file "${PATCH_DIR}/qwen2_5_vl_gmot.patch" "${QWEN25_FILE}"

echo "GMoT patches applied to ${TARGET_PATH}."
