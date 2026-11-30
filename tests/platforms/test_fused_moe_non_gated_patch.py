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
"""Tests for the TPU FusedMoEConfig is_act_and_mul=False patch."""

import pytest
import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from vllm.platforms import current_platform

from vllm_torchtpu import _patch_fused_moe_config_non_gated, patch_registry


def _parallel_cfg() -> FusedMoEParallelConfig:
    return FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        sp_size=1,
        pcp_size=1,
        pcp_rank=0,
        use_ep=False,
        all2all_backend="naive",
        enable_eplb=False,
    )


def test_patch_registered_in_active_stages():
    targets = {p.target: p.stages for p in patch_registry.PATCHES}
    target = "vllm_torchtpu:_patch_fused_moe_config_non_gated"
    assert target in targets
    assert "platform_activation" in targets[target]
    assert "worker_init" in targets[target]


def test_fused_moe_config_allows_non_gated_on_tpu(monkeypatch):
    _patch_fused_moe_config_non_gated()
    # TpuPlatform is an OOT plugin: is_tpu() is False while device_type == "tpu".
    monkeypatch.setattr(current_platform, "is_tpu", lambda: False)
    monkeypatch.setattr(current_platform, "device_type", "tpu")
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: False)
    monkeypatch.setattr(current_platform, "is_xpu", lambda: False)

    cfg = FusedMoEConfig(
        num_experts=16,
        experts_per_token=2,
        hidden_dim=128,
        intermediate_size=256,
        num_local_experts=16,
        num_logical_experts=16,
        device="cpu",
        routing_method=None,
        moe_parallel_config=_parallel_cfg(),
        in_dtype=torch.bfloat16,
        activation=MoEActivation.RELU2_NO_MUL,
    )
    assert cfg.is_act_and_mul is False
    assert cfg.intermediate_size_per_partition == 256

    monkeypatch.setattr(current_platform, "device_type", "cpu")
    with pytest.raises(NotImplementedError, match="is_act_and_mul=False"):
        FusedMoEConfig(
            num_experts=16,
            experts_per_token=2,
            hidden_dim=128,
            intermediate_size=256,
            num_local_experts=16,
            num_logical_experts=16,
            device="cpu",
            routing_method=None,
            moe_parallel_config=_parallel_cfg(),
            in_dtype=torch.bfloat16,
            activation=MoEActivation.RELU2_NO_MUL,
        )
