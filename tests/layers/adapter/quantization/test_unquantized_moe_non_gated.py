# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for non-gated (is_act_and_mul=False) weight/bias padding in
VllmUnquantizedFusedMoEMethod.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter.quantization import unquantized as module
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedFusedMoEMethod,
)


def _make_method(
    *, is_act_and_mul: bool, has_bias: bool, activation_str: str
) -> VllmUnquantizedFusedMoEMethod:
    method = VllmUnquantizedFusedMoEMethod.__new__(VllmUnquantizedFusedMoEMethod)
    method.moe = SimpleNamespace(
        is_act_and_mul=is_act_and_mul,
        has_bias=has_bias,
    )
    method._skip_padded_tokens = False
    method._tpu_topk_weights_float32 = False
    method._set_tpu_activation = lambda layer: activation_str
    return method


def _make_layer(
    *,
    num_experts: int,
    hidden_size: int,
    inter_size: int,
    is_act_and_mul: bool,
    has_bias: bool,
):
    w13_dim = 2 * inter_size if is_act_and_mul else inter_size
    w13 = (
        torch.arange(
            1,
            num_experts * w13_dim * hidden_size + 1,
            dtype=torch.float32,
        )
        .reshape(num_experts, w13_dim, hidden_size)
        .to(torch.bfloat16)
    )
    w2 = (
        torch.arange(
            1,
            num_experts * hidden_size * inter_size + 1,
            dtype=torch.float32,
        )
        .reshape(num_experts, hidden_size, inter_size)
        .to(torch.bfloat16)
    )
    layer = SimpleNamespace(
        w13_weight=torch.nn.Parameter(w13.clone(), requires_grad=False),
        w2_weight=torch.nn.Parameter(w2.clone(), requires_grad=False),
        w13_bias=(
            torch.nn.Parameter(
                torch.arange(
                    1, num_experts * w13_dim + 1, dtype=torch.bfloat16
                ).reshape(num_experts, w13_dim),
                requires_grad=False,
            )
            if has_bias
            else None
        ),
        w2_bias=(
            torch.nn.Parameter(
                torch.ones(num_experts, hidden_size, dtype=torch.bfloat16),
                requires_grad=False,
            )
            if has_bias
            else None
        ),
        moe_config=SimpleNamespace(
            experts_per_token=2,
            moe_parallel_config=SimpleNamespace(use_ep=False),
        ),
    )
    return layer, w13, w2


@pytest.mark.parametrize("inter_size", [96, 256, 464])
@pytest.mark.parametrize("has_bias", [False, True])
def test_non_gated_weight_padding_preserves_values(monkeypatch, inter_size, has_bias):
    monkeypatch.setattr(module, "RoutedExperts", SimpleNamespace)
    monkeypatch.setattr(module, "prebuild_fused_moe_kernel", lambda **kwargs: None)
    monkeypatch.setattr(
        module.moe_routing,
        "register_experts_start_buffer",
        lambda layer, device: None,
    )

    num_experts, hidden_size = 4, 128
    aligned_inter = (inter_size + 127) // 128 * 128
    layer, orig_w13, orig_w2 = _make_layer(
        num_experts=num_experts,
        hidden_size=hidden_size,
        inter_size=inter_size,
        is_act_and_mul=False,
        has_bias=has_bias,
    )
    orig_w13_bias = layer.w13_bias.data.clone() if has_bias else None

    method = _make_method(
        is_act_and_mul=False, has_bias=has_bias, activation_str="relu2_no_mul"
    )
    method.process_weights_after_loading(layer)

    assert tuple(layer.w13_weight.shape) == (num_experts, hidden_size, aligned_inter)
    assert tuple(layer.w2_weight.shape) == (num_experts, aligned_inter, hidden_size)

    # Active [0:inter_size] slice must match transposed original weights exactly,
    # with zero padding strictly at [inter_size:aligned_inter].
    torch.testing.assert_close(
        layer.w13_weight[..., :inter_size], orig_w13.transpose(1, 2)
    )
    torch.testing.assert_close(
        layer.w2_weight[:, :inter_size, :], orig_w2.transpose(1, 2)
    )
    if aligned_inter > inter_size:
        assert torch.all(layer.w13_weight[..., inter_size:] == 0)
        assert torch.all(layer.w2_weight[:, inter_size:, :] == 0)

    if has_bias:
        assert tuple(layer.w13_bias.shape) == (num_experts, 1, aligned_inter)
        torch.testing.assert_close(
            layer.w13_bias[:, 0, :inter_size], orig_w13_bias.to(torch.float32)
        )
        if aligned_inter > inter_size:
            assert torch.all(layer.w13_bias[:, 0, inter_size:] == 0)


def test_gated_weight_padding_splits_halves(monkeypatch):
    monkeypatch.setattr(module, "RoutedExperts", SimpleNamespace)
    monkeypatch.setattr(module, "prebuild_fused_moe_kernel", lambda **kwargs: None)
    monkeypatch.setattr(
        module.moe_routing,
        "register_experts_start_buffer",
        lambda layer, device: None,
    )

    num_experts, hidden_size, inter_size = 4, 128, 96
    aligned_inter = 128
    layer, orig_w13, orig_w2 = _make_layer(
        num_experts=num_experts,
        hidden_size=hidden_size,
        inter_size=inter_size,
        is_act_and_mul=True,
        has_bias=True,
    )
    orig_w13_t = orig_w13.transpose(1, 2)
    orig_w13_bias = layer.w13_bias.data.clone()

    method = _make_method(is_act_and_mul=True, has_bias=True, activation_str="silu")
    method.process_weights_after_loading(layer)

    assert tuple(layer.w13_weight.shape) == (
        num_experts,
        hidden_size,
        2 * aligned_inter,
    )
    assert tuple(layer.w2_weight.shape) == (num_experts, aligned_inter, hidden_size)
    torch.testing.assert_close(
        layer.w13_weight[..., :inter_size], orig_w13_t[..., :inter_size]
    )
    assert torch.all(layer.w13_weight[..., inter_size:aligned_inter] == 0)
    torch.testing.assert_close(
        layer.w13_weight[..., aligned_inter : aligned_inter + inter_size],
        orig_w13_t[..., inter_size:],
    )
    assert torch.all(layer.w13_weight[..., aligned_inter + inter_size :] == 0)
    torch.testing.assert_close(
        layer.w13_bias[:, 0, :inter_size],
        orig_w13_bias[:, :inter_size].to(torch.float32),
    )
    assert torch.all(layer.w13_bias[:, 0, inter_size:aligned_inter] == 0)
    torch.testing.assert_close(
        layer.w13_bias[:, 0, aligned_inter : aligned_inter + inter_size],
        orig_w13_bias[:, inter_size:].to(torch.float32),
    )
    assert torch.all(layer.w13_bias[:, 0, aligned_inter + inter_size :] == 0)
