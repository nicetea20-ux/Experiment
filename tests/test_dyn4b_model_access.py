from __future__ import annotations

from types import SimpleNamespace

import pytest

from worker.qwen3_model_access import get_qwen3_transformer_body


class DummyDecoder:
    def __call__(self, *args, **kwargs):
        return None


def test_qwen3_transformer_body_uses_model_submodule() -> None:
    decoder = DummyDecoder()
    causal_lm = SimpleNamespace(model=decoder)
    assert get_qwen3_transformer_body(causal_lm) is decoder


@pytest.mark.parametrize(
    "causal_lm",
    [
        SimpleNamespace(),
        SimpleNamespace(model=None),
        SimpleNamespace(model=object()),
    ],
)
def test_qwen3_transformer_body_fails_closed_for_unsupported_shape(causal_lm) -> None:
    with pytest.raises(TypeError, match="decoder submodule"):
        get_qwen3_transformer_body(causal_lm)
