"""Small, dependency-free access helper for the Qwen3 decoder body."""

from __future__ import annotations

from typing import Any


def get_qwen3_transformer_body(causal_lm: Any) -> Any:
    """Return Qwen3ForCausalLM.model, the Qwen3Model decoder body.

    Plain Qwen3ForCausalLM does not expose PEFT's get_base_model() method.
    Qwen3 uses its model submodule for the decoder body, including the final
    normalization that feeds lm_head.
    """
    body = getattr(causal_lm, "model", None)
    if body is None or not callable(body):
        raise TypeError(
            "Ожидалась Qwen3ForCausalLM с вызываемым decoder submodule model; "
            "совместимый final-hidden -> lm_head path не найден."
        )
    return body
