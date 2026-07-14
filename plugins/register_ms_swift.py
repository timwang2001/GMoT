"""Register patch-free GMoT variants with ms-swift 3.11.x.

Usage:
    swift sft --custom_register_path code/plugins/register_ms_swift.py \
        --model_type gmot_qwen3_vl ...
"""

from __future__ import annotations

import os
import sys
from copy import deepcopy
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from gmot import attach_gmot, load_gmot_state_dict  # noqa: E402
from swift.llm.model import MODEL_MAPPING, register_model  # noqa: E402


def _register_gmot_variant(base_model_type: str, gmot_model_type: str) -> None:
    base_meta = MODEL_MAPPING[base_model_type]
    base_loader = base_meta.get_function

    def get_model_tokenizer_gmot(*args, **kwargs):
        model, processor = base_loader(*args, **kwargs)
        if model is not None:
            attach_gmot(model)
            state_dict = os.environ.get("GMOT_STATE_DICT")
            if state_dict:
                load_gmot_state_dict(model, state_dict)
        return model, processor

    metadata = deepcopy(base_meta)
    metadata.model_type = gmot_model_type
    metadata.get_function = get_model_tokenizer_gmot
    register_model(metadata, exist_ok=True)


_register_gmot_variant("qwen3_vl", "gmot_qwen3_vl")
_register_gmot_variant("qwen2_5_vl", "gmot_qwen2_5_vl")
