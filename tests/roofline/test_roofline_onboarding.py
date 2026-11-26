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
"""Onboarding audit, key-tracker, param-count, PP memory, and doc tests."""

from __future__ import annotations

import argparse
import inspect
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.roofline import render_docs_tables
from tests.roofline.conftest import (
    LOCKED_FIXTURE_FILES,
    load_locked_bundle,
    load_locked_config,
    override_locked_config,
)
from vllm_torchtpu.roofline import (
    CHIPS,
    INSPECT_SCHEMA,
    SUPPORTED_MODELS,
    ChipOverrides,
    ChipSpec,
    ConfigAudit,
    Dtypes,
    HfConfigDiff,
    ModelGeometry,
    ModelSpec,
    Parallel,
    ParamBreakdown,
    SeqKvLayout,
    SliceTopology,
    audit_hf_config,
    cli,
    count_layer_types,
    dtypes_from_hf_config,
    from_hf_config,
    load_hf_config_with_identity,
    offloaded_host_table_params,
    param_counts,
    pass_costs,
    pp_stage_layer_scale,
    resolve_model_identity,
    scale_pp_stage_floor,
    supports,
)
from vllm_torchtpu.roofline.chips import chip_catalog, from_jax
from vllm_torchtpu.roofline.constants import (
    GLU_MATMUL_COUNT,
    NON_GATED_MATMUL_COUNT,
    VALID_CHIP_PROVENANCE,
)
from vllm_torchtpu.roofline.geometry import _from_hf_config_dry_run
from vllm_torchtpu.roofline.memory import (
    compute_w_attn,
    compute_w_ffn,
    compute_w_rec,
    hbm_breakdown_per_core_bytes,
)
from vllm_torchtpu.roofline.modules import StepShape, kv_bytes_per_token_per_layer
from vllm_torchtpu.roofline.solver import is_valid_gdn_degree

if TYPE_CHECKING:
    from collections.abc import Callable

_KDA_EXPECTED_LAYERS = 6
_KDA_EXPECTED_GQA = 2
_KDA_VALID_TP = 8
_KDA_SUB_TP = 4
_KDA_PAIR_TP = 2
_KDA_BAD_DIV_TP = 3
_KDA_OVER_HEADS_TP = 16
_INVALID_FFN_MATRICES = 4
_EIGHT_LAYER_COUNT = 8
_FOUR_LAYER_COUNT = 4
_THREE_LAYER_COUNT = 3
_TWO_LAYER_COUNT = 2
_CONTEXT_1024 = 1024
_PP_FOUR = 4
_TP_EIGHT = 8
_EXPECTED_LOCKED_MODELS = 7


def _mla_dense_8layer_cfg() -> dict[str, object]:
    """Build an 8-layer MLA+DSA-capable dense config for layer-routing tests."""
    return {
        "model_type": "glm_moe_dsa",
        "architectures": ["GlmMoeDsaForCausalLM"],
        "hidden_size": 1024,
        "num_hidden_layers": _EIGHT_LAYER_COUNT,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "head_dim": 64,
        "kv_lora_rank": 512,
        "q_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "index_n_heads": 8,
        "index_head_dim": 64,
        "index_topk": 256,
        "intermediate_size": 2048,
        "vocab_size": 32000,
    }


def test_memory_pp_worst_stage_head_mtp_and_replicated_dsa_indexer() -> None:
    """Verify PP>1 keeps whole head and MTP weights on the worst stage."""
    q35_bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    q35_geom = q35_bundle.geometry
    q35_dtypes = q35_bundle.dtypes
    pp1_par = Parallel(tp=1, pp=1)
    pp4_par = Parallel(tp=1, pp=_PP_FOUR)
    hbm_pp1 = hbm_breakdown_per_core_bytes(
        q35_geom, q35_dtypes, pp1_par, SeqKvLayout(0, 0)
    )
    hbm_pp4 = hbm_breakdown_per_core_bytes(
        q35_geom, q35_dtypes, pp4_par, SeqKvLayout(0, 0)
    )
    q35_counts = count_layer_types(q35_geom)
    trunk_pp1 = (
        compute_w_attn(q35_geom, q35_dtypes, pp1_par, q35_counts)
        + compute_w_rec(q35_geom, q35_dtypes, pp1_par, q35_counts)
        + compute_w_ffn(q35_geom, q35_dtypes, pp1_par)[0]
    )
    head_plus_mtp_pp1 = hbm_pp1.weights - trunk_pp1
    emb_bytes = float(q35_geom.vocab * q35_geom.hidden) * q35_dtypes.w_aux
    last_stage_head_mtp = head_plus_mtp_pp1 - emb_bytes
    stage_scale = pp_stage_layer_scale(q35_geom.num_layers, _PP_FOUR)
    expected_pp4_weights = stage_scale * trunk_pp1 + max(emb_bytes, last_stage_head_mtp)
    assert hbm_pp4.weights == pytest.approx(expected_pp4_weights, rel=1e-9)
    assert hbm_pp4.weights > hbm_pp1.weights / float(_PP_FOUR)


def test_partial_dsa_layers_and_kda_without_kimi_name() -> None:
    """Verify partial DSA KV/weight accounting and non-substring KDA checks."""
    base_mla = _mla_dense_8layer_cfg()
    geom_partial = from_hf_config({**base_mla, "dsa_layers": [0, 1, 2, 3]})
    geom_indexer = from_hf_config({**base_mla, "indexer_layers": [4, 5, 6, 7]})
    geom_full_dsa = from_hf_config(base_mla)

    counts_partial = count_layer_types(geom_partial)
    counts_indexer = count_layer_types(geom_indexer)
    counts_full = count_layer_types(geom_full_dsa)
    assert (counts_partial.mla, counts_partial.dsa) == (
        _EIGHT_LAYER_COUNT,
        _FOUR_LAYER_COUNT,
    )
    assert (counts_indexer.mla, counts_indexer.dsa) == (
        _EIGHT_LAYER_COUNT,
        _FOUR_LAYER_COUNT,
    )
    assert (counts_full.mla, counts_full.dsa) == (
        _EIGHT_LAYER_COUNT,
        _EIGHT_LAYER_COUNT,
    )

    dtypes = Dtypes(kv=1.0)
    parallel = Parallel(tp=1)
    layout = SeqKvLayout(seqs_per_dp=_TWO_LAYER_COUNT, context=_CONTEXT_1024)
    hbm_partial = hbm_breakdown_per_core_bytes(geom_partial, dtypes, parallel, layout)
    hbm_full = hbm_breakdown_per_core_bytes(geom_full_dsa, dtypes, parallel, layout)
    mla_only_b = kv_bytes_per_token_per_layer(
        geom_partial, dtypes, parallel, "mla", physical=layout.physical_kv_layout
    )
    dsa_b = kv_bytes_per_token_per_layer(
        geom_partial, dtypes, parallel, "dsa", physical=layout.physical_kv_layout
    )
    assert hbm_partial.kv < hbm_full.kv
    assert hbm_full.kv - hbm_partial.kv == pytest.approx(
        float(_FOUR_LAYER_COUNT * _TWO_LAYER_COUNT * _CONTEXT_1024)
        * (dsa_b - mla_only_b)
    )

    attn_costs = {
        module.name: module.hbm_bytes
        for module in pass_costs(
            geom_partial, parallel, StepShape(batch=1, context=0), dtypes
        )
        if module.name in ("mla", "dsa")
    }
    expected_attn_bytes = compute_w_attn(geom_partial, dtypes, parallel, counts_partial)
    assert set(attn_costs) == {"mla", "dsa"}
    assert sum(attn_costs.values()) == pytest.approx(expected_attn_bytes)

    kda_cfg: dict[str, object] = {
        "architectures": ["CustomHybridCausalLM"],
        "model_type": "custom_hybrid_kda",
        "hidden_size": 512,
        "num_hidden_layers": _EIGHT_LAYER_COUNT,
        "num_attention_heads": _KDA_VALID_TP,
        "num_key_value_heads": _KDA_EXPECTED_GQA,
        "head_dim": 64,
        "full_attention_interval": 4,
        "linear_attn_config": {
            "num_heads": _KDA_VALID_TP,
            "head_dim": 64,
            "short_conv_kernel_size": 4,
        },
        "intermediate_size": 1024,
        "vocab_size": 32000,
    }
    kda_geom = _from_hf_config_dry_run(kda_cfg)
    kda_counts = count_layer_types(kda_geom)
    assert kda_counts.kda == _KDA_EXPECTED_LAYERS
    assert kda_counts.gqa == _KDA_EXPECTED_GQA
    assert is_valid_gdn_degree(kda_geom, _KDA_VALID_TP)
    assert not is_valid_gdn_degree(kda_geom, _KDA_BAD_DIV_TP)
    assert not is_valid_gdn_degree(kda_geom, _KDA_OVER_HEADS_TP)
    assert is_valid_gdn_degree(kda_geom, 1)
    assert is_valid_gdn_degree(kda_geom, _KDA_PAIR_TP)
    assert is_valid_gdn_degree(kda_geom, _KDA_SUB_TP)


@pytest.mark.parametrize(
    ("overrides", "expected_matrices"),
    [
        ({"ffn_num_matrices": NON_GATED_MATMUL_COUNT}, NON_GATED_MATMUL_COUNT),
        ({"ffn_num_matrices": GLU_MATMUL_COUNT}, GLU_MATMUL_COUNT),
        ({"is_gated_mlp": False}, NON_GATED_MATMUL_COUNT),
        ({"is_gated_mlp": True}, GLU_MATMUL_COUNT),
    ],
)
def test_ffn_matrix_count_overrides_and_moe_two_matrix(
    overrides: dict[str, object],
    expected_matrices: int,
) -> None:
    """Verify explicit ffn_num_matrices and is_gated_mlp overrides on locked config."""
    geometry = from_hf_config(
        override_locked_config("qwen3_5_397b_fp8.json", overrides)
    )
    assert geometry.ffn_num_matrices == expected_matrices


def test_moe_ffn_two_matrix_ratio_and_invalid_matrix_count() -> None:
    """Verify invalid ffn_num_matrices rejection and exact 2/3 MoE FFN weight ratio."""
    with pytest.raises(ValueError, match="Unsupported ffn_num_matrices"):
        from_hf_config(
            override_locked_config(
                "qwen3_5_397b_fp8.json", {"ffn_num_matrices": _INVALID_FFN_MATRICES}
            )
        )

    moe_gated = from_hf_config(load_locked_config("glm_5_2_fp8.json"))
    moe_non_gated = from_hf_config(
        override_locked_config(
            "glm_5_2_fp8.json", {"ffn_num_matrices": NON_GATED_MATMUL_COUNT}
        )
    )
    unit_no_router = Dtypes(router=0.0)
    gated_total, gated_dense = compute_w_ffn(moe_gated, unit_no_router, Parallel(tp=1))
    non_gated_total, non_gated_dense = compute_w_ffn(
        moe_non_gated, unit_no_router, Parallel(tp=1)
    )
    ratio = NON_GATED_MATMUL_COUNT / GLU_MATMUL_COUNT
    assert non_gated_dense / gated_dense == pytest.approx(ratio, rel=1e-9)
    assert (non_gated_total - non_gated_dense) / (
        gated_total - gated_dense
    ) == pytest.approx(ratio, rel=1e-9)


def test_dsa_layer_selection_masks_aliases_and_errors() -> None:
    """Verify bool masks, MLA/DSA/full-attention aliases, and invalid dsa_layers."""
    base_mla = _mla_dense_8layer_cfg()
    bool_mask = [True, False, True, False, False, False, False, False]
    mask_geom = from_hf_config({**base_mla, "dsa_layers": bool_mask})
    assert mask_geom.layer_types == (
        "dsa",
        "mla",
        "dsa",
        "mla",
        "mla",
        "mla",
        "mla",
        "mla",
    )
    mask_counts = count_layer_types(mask_geom)
    assert (mask_counts.mla, mask_counts.dsa) == (_EIGHT_LAYER_COUNT, _TWO_LAYER_COUNT)
    conflict_geom = from_hf_config(
        {
            **base_mla,
            "layer_types": ["dsa", "mla", "dsa", "mla", "mla", "mla", "mla", "mla"],
            "dsa_layers": [1, 3],
        }
    )
    assert conflict_geom.layer_types == (
        "mla",
        "dsa",
        "mla",
        "dsa",
        "mla",
        "mla",
        "mla",
        "mla",
    )

    alias_types = [
        "mla_attention",
        "dsa_attention",
        "sparse_mla",
        "attention",
        "mla",
        "dsa",
        "full_attention",
        "mla_attention",
    ]
    alias_geom = from_hf_config(
        {**base_mla, "layer_types": alias_types, "dsa_layers": [1, 2, 5]}
    )
    assert alias_geom.layer_types == (
        "mla",
        "dsa",
        "dsa",
        "mla",
        "mla",
        "dsa",
        "mla",
        "mla",
    )
    alias_counts = count_layer_types(alias_geom)
    assert (alias_counts.mla, alias_counts.dsa) == (
        _EIGHT_LAYER_COUNT,
        _THREE_LAYER_COUNT,
    )

    for bad_dsa_layers in (
        [True, False],
        [True, 1],
        ["0"],
        [-1],
        [_EIGHT_LAYER_COUNT],
    ):
        with pytest.raises(ValueError, match="dsa_layers"):
            from_hf_config({**base_mla, "dsa_layers": bad_dsa_layers})


def test_memory_tied_embeddings_replicated_on_pipeline_stages() -> None:
    """Verify tied embeddings charge an lm_head replica when PP > 1."""
    tied_cfg = override_locked_config(
        "qwen3_5_397b_fp8.json", {"tie_word_embeddings": True}
    )
    untied_cfg = override_locked_config(
        "qwen3_5_397b_fp8.json", {"tie_word_embeddings": False}
    )
    tied_geom = from_hf_config(tied_cfg)
    untied_geom = from_hf_config(untied_cfg)
    dtypes = load_locked_bundle("qwen3_5_397b_fp8.json").dtypes
    empty_kv = SeqKvLayout(0, 0)
    pp1_tied = hbm_breakdown_per_core_bytes(
        tied_geom, dtypes, Parallel(tp=_TP_EIGHT, pp=1), empty_kv
    )
    pp1_untied = hbm_breakdown_per_core_bytes(
        untied_geom, dtypes, Parallel(tp=_TP_EIGHT, pp=1), empty_kv
    )
    expected_lm_head_bytes = (
        float(tied_geom.vocab * tied_geom.hidden) * dtypes.lm_head / float(_TP_EIGHT)
    )
    assert (pp1_untied.weights - pp1_tied.weights) == pytest.approx(
        expected_lm_head_bytes, rel=1e-9
    )

    pp4_tied = hbm_breakdown_per_core_bytes(
        tied_geom, dtypes, Parallel(tp=_TP_EIGHT, pp=_PP_FOUR), empty_kv
    )
    pp4_untied = hbm_breakdown_per_core_bytes(
        untied_geom, dtypes, Parallel(tp=_TP_EIGHT, pp=_PP_FOUR), empty_kv
    )
    assert pp4_tied.weights == pytest.approx(pp4_untied.weights, rel=1e-9)


_UNIT_BYTE_TOL = 1e-6


@pytest.mark.parametrize("fixture_name", list(LOCKED_FIXTURE_FILES))
def test_audit_hf_config_locked_fixtures_tier0_and_param_parity(
    fixture_name: str,
) -> None:
    """Verify audit_hf_config reaches tier0_ready and param_counts matches unit HBM."""
    config = load_locked_config(fixture_name)
    audit = audit_hf_config(config)
    assert isinstance(audit, ConfigAudit)
    assert audit.onboarding_tier == "tier0_ready"
    assert audit.model_type_status == "listed"
    assert audit.unmapped_structural_keys == ()
    assert audit.blocking_reasons == ()
    assert audit.geometry == from_hf_config(config)
    assert audit.dtypes == dtypes_from_hf_config(config)
    assert audit.geometry is not None
    assert audit.layer_counts == count_layer_types(audit.geometry)
    assert isinstance(audit.param_counts, ParamBreakdown)
    assert audit.param_counts == param_counts(audit.geometry)

    unit_dtypes = Dtypes(
        w_dense=1.0,
        w_expert=1.0,
        w_aux=1.0,
        kv=1.0,
        state=1.0,
        conv=1.0,
        router=1.0,
        lm_head=1.0,
    )
    empty_kv = SeqKvLayout(seqs_per_dp=0, context=0)
    hbm_unit = hbm_breakdown_per_core_bytes(
        audit.geometry,
        unit_dtypes,
        Parallel(tp=1, pp=1, ep=1),
        empty_kv,
    )
    offloaded_host_tables = offloaded_host_table_params(
        audit.geometry, empty_kv.host_table_residency
    )
    assert (
        abs(
            (audit.param_counts.total_params - offloaded_host_tables) - hbm_unit.weights
        )
        <= _UNIT_BYTE_TOL
    )
    assert (
        0.0
        < audit.param_counts.active_params_per_token
        <= audit.param_counts.total_params
    )


def test_inspect_zero_drift_key_tracker_flags_unmapped_structural_key() -> None:
    """Verify KeyTracker catches unknown structural keys and isolates vision_config."""
    base_cfg = load_locked_config("glm_5_2_fp8.json")
    clean_audit = audit_hf_config(base_cfg)
    assert clean_audit.onboarding_tier == "tier0_ready"
    assert clean_audit.unmapped_structural_keys == ()

    drifted_cfg: dict[str, object] = {
        **base_cfg,
        "custom_sparse_router_dim": 64,
        "ssm_cfg": {"d_state": 16},
        "state_size": 16,
    }
    drifted_audit = audit_hf_config(drifted_cfg)
    assert drifted_audit.onboarding_tier == "tier1_config_needed"
    assert drifted_audit.blocking_reasons
    assert drifted_audit.model_type_status == "listed"
    assert "custom_sparse_router_dim" in drifted_audit.unmapped_structural_keys
    assert "ssm_cfg" in drifted_audit.unmapped_structural_keys
    assert "state_size" in drifted_audit.unmapped_structural_keys
    for excluded in ("hidden_size", "kv_lora_rank", "vocab_size"):
        assert excluded not in drifted_audit.unmapped_structural_keys

    q35_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    mm_audit = audit_hf_config(q35_cfg)
    assert mm_audit.onboarding_tier == "tier0_ready"
    assert "vision_config" in mm_audit.ignored_non_text_keys
    assert mm_audit.unmapped_structural_keys == ()


def test_param_counts_conservation_locked_and_overrides() -> None:
    """Verify closed-form parameter conservation on locked Qwen3.5 and overrides."""
    hybrid_geometry = from_hf_config(load_locked_config("qwen3_5_397b_fp8.json"))
    hybrid_params = param_counts(hybrid_geometry)
    exp_attn = 15.0 * (4096 * (32 * 256 * 2 + 32 * 256 + 2 * 2 * 256))
    exp_qkv_r = 2 * 16 * 128 + 64 * 128
    exp_z_r = 64 * 128
    exp_rec = 45.0 * (
        4096 * (exp_qkv_r + exp_z_r) + exp_z_r * 4096 + 4096 * 2 * 64 + exp_qkv_r * 4
    )
    exp_routed = 60.0 * 512 * 3 * 4096 * 1024
    exp_shared = 60.0 * 3 * 4096 * 1024
    exp_router = 60.0 * 4096 * 512
    exp_emb = float(248320 * 4096)
    exp_head = float(248320 * 4096)
    exp_mtp = (
        2.0 * 4096 * 4096
        + exp_attn / 15.0
        + (exp_routed + exp_shared + exp_router) / 60.0
    )
    exp_total = (
        exp_attn
        + exp_rec
        + exp_routed
        + exp_shared
        + exp_router
        + exp_emb
        + exp_head
        + exp_mtp
    )
    exp_inactive = (60.0 + 1.0) * (512 - 10) * 3.0 * 4096 * 1024
    assert hybrid_params.attention == pytest.approx(exp_attn)
    assert hybrid_params.linear_attention == pytest.approx(exp_rec)
    assert hybrid_params.moe_routed_ffn == pytest.approx(exp_routed)
    assert hybrid_params.moe_shared_ffn == pytest.approx(exp_shared)
    assert hybrid_params.router == pytest.approx(exp_router)
    assert hybrid_params.embedding == pytest.approx(exp_emb)
    assert hybrid_params.lm_head == pytest.approx(exp_head)
    assert hybrid_params.mtp == pytest.approx(exp_mtp)
    assert hybrid_params.total_params == pytest.approx(exp_total)
    assert hybrid_params.active_params_per_token == pytest.approx(
        exp_total - exp_inactive
    )

    tied_params = param_counts(
        from_hf_config(
            override_locked_config(
                "qwen3_5_397b_fp8.json", {"tie_word_embeddings": True}
            )
        )
    )
    assert tied_params.lm_head == 0.0
    assert (hybrid_params.total_params - tied_params.total_params) == pytest.approx(
        exp_head
    )

    two_mat_params = param_counts(
        from_hf_config(
            override_locked_config(
                "glm_5_2_fp8.json", {"ffn_num_matrices": NON_GATED_MATMUL_COUNT}
            )
        )
    )
    three_mat_params = param_counts(
        from_hf_config(load_locked_config("glm_5_2_fp8.json"))
    )
    ratio = NON_GATED_MATMUL_COUNT / GLU_MATMUL_COUNT
    assert (two_mat_params.dense_ffn / three_mat_params.dense_ffn) == pytest.approx(
        ratio
    )
    assert (
        two_mat_params.moe_routed_ffn / three_mat_params.moe_routed_ffn
    ) == pytest.approx(ratio)


def test_audit_hf_config_blocked_tier_returns_none_payload_fields() -> None:
    """Verify blocked audit tiers emit None geometry/dtypes/counts/params."""
    mutated = override_locked_config(
        "qwen3_5_397b_fp8.json", {"unknown_structural_knob": 42}
    )
    audit = audit_hf_config(mutated)
    assert audit.onboarding_tier == "tier1_config_needed"
    assert "unknown_structural_knob" in audit.unmapped_structural_keys
    assert audit.geometry is None
    assert audit.dtypes is None
    assert audit.layer_counts is None
    assert audit.param_counts is None


@pytest.mark.parametrize("fixture_name", list(LOCKED_FIXTURE_FILES))
def test_cli_inspect_locked_fixtures_text_and_json(
    fixture_name: str,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI inspect emits tier0_ready text and JSON for locked fixtures."""
    config_path = locked_config_path(fixture_name)
    text_exit_code = cli.main(["inspect", "--config", str(config_path)])
    assert text_exit_code == 0
    text_out = capsys.readouterr().out
    assert "onboarding_tier: tier0_ready" in text_out
    assert "model_type_status: listed" in text_out
    assert "param_counts:" in text_out

    json_exit_code = cli.main(["inspect", "--config", str(config_path), "--json"])
    assert json_exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == INSPECT_SCHEMA
    assert payload["onboarding_tier"] == "tier0_ready"
    assert payload["model_type_status"] == "listed"
    assert payload["param_counts"]["total_params"] > 0.0
    assert payload["dtypes"] is not None


def test_cli_inspect_fail_closed_tier2_blocker(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI inspect fails closed with exit code 2 on unlisted architectures."""
    unlisted_path = tmp_path / "unsupported_synthetic_arch.json"
    unlisted_path.write_text(
        json.dumps(
            {
                "model_type": "unsupported_synthetic_arch",
                "architectures": ["UnsupportedSyntheticForCausalLM"],
                "hidden_size": 4096,
                "num_hidden_layers": 4,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 64000,
                "torch_dtype": "bfloat16",
                "o_lora_rank": 16,
            }
        ),
        encoding="utf-8",
    )
    blocked_exit_code = cli.main(["inspect", "--config", str(unlisted_path)])
    assert blocked_exit_code == cli.EXIT_ERROR
    out_blocked = capsys.readouterr().out
    assert "onboarding_tier: tier2_primitive_needed" in out_blocked
    assert "model_type_status: unlisted_blocked" in out_blocked


_GENERATED_TABLES_START = "<!-- BEGIN GENERATED: roofline-doc-tables -->"
_GENERATED_TABLES_END = "<!-- END GENERATED -->"
_DOC_FLAG_PATTERN = re.compile(r"(?<![A-Za-z0-9_-])--[a-z][a-z0-9-]+")
_HELPER_SCRIPT_CHECK_PATTERN = re.compile(r"\S+\.py\s+--check\b")
_TEST_FILE_PATTERN = re.compile(r"\btest_[a-z0-9_]+\.py\b")


def _repo_root_with_docs_or_skip() -> Path:
    """Return repo root or skip when docs/ is excluded from packaged images."""
    repo_root = Path(__file__).resolve().parents[2]
    docs_dir = repo_root / "docs"
    if not docs_dir.is_dir():
        pytest.skip("docs/ directory is absent in packaged container builds.")
    return repo_root


def _read_onboarding_doc_or_skip() -> str:
    """Read roofline_onboarding.md or skip when docs/ is absent."""
    repo_root = _repo_root_with_docs_or_skip()
    doc_path = repo_root / "docs" / "user_guide" / "roofline_onboarding.md"
    return doc_path.read_text(encoding="utf-8")


def _collect_parser_long_flags(parser: argparse.ArgumentParser) -> set[str]:
    """Collect every registered --long-option across parser and all subparsers."""
    flags: set[str] = set()
    actions = getattr(parser, "_actions", ())
    for action in actions:
        for option in action.option_strings:
            if option.startswith("--"):
                flags.add(option)
        choices = getattr(action, "choices", None)
        if isinstance(choices, Mapping):
            for subparser in choices.values():
                if isinstance(subparser, argparse.ArgumentParser):
                    flags.update(_collect_parser_long_flags(subparser))
    return flags


def test_onboarding_doc_provenance_flags_populate_supplied_values(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Layer-2 diffs, raw HF override round-trip, and supplied_values."""
    q35_path = Path(__file__).resolve().parent / "fixtures" / "qwen3_5_397b_fp8.json"
    base_argv = [
        "solve",
        "--config",
        str(q35_path),
        "--mode",
        "mixed",
        "--max-chips",
        "4",
        "--isl",
        "4096",
        "--osl",
        "512",
        "--prefix-hit-rate",
        "0.5",
        "--accept-len",
        "1.0",
        "--think-time-s",
        "0.0",
        "--concurrency",
        "16",
    ]
    assert cli.main([*base_argv, "--json"]) == 0
    default_payload = json.loads(capsys.readouterr().out)
    default_diffs = default_payload["provenance"]["hf_config_diffs"]
    assert default_diffs == default_payload["dtypes"]["hf_config_diffs"]
    assert {diff["field"]: diff["effective"] for diff in default_diffs} == {
        "kv_dtype": "fp8",
        "state_dtype": "bf16",
    }
    assert all(diff["source"] == "tpu_serving_bound" for diff in default_diffs)

    assert (
        cli.main([*base_argv, "--kv-dtype", "bf16", "--state-dtype", "fp32", "--json"])
        == 0
    )
    raw_hf_payload = json.loads(capsys.readouterr().out)
    assert raw_hf_payload["dtypes"]["kv_dtype"] == "bf16"
    assert raw_hf_payload["dtypes"]["kv_source"] == "flag"
    assert raw_hf_payload["dtypes"]["state_dtype"] == "float32"
    assert raw_hf_payload["dtypes"]["state_source"] == "flag"
    assert raw_hf_payload["provenance"]["hf_config_diffs"] == []
    assert raw_hf_payload["dtypes"]["hf_config_diffs"] == []

    rc = cli.main(
        [
            *base_argv,
            "--hbm-reserve-gb",
            "8",
            "--collective-latency-us",
            "5",
            "--moe-activation",
            "pigeonhole",
            "--kv-offload-gb",
            "64",
            "--dcn-gbit-per-s",
            "200",
            "--weight-dtype",
            "bf16",
            "--expert-weight-dtype",
            "fp8",
            "--kv-dtype",
            "bf16",
            "--state-dtype",
            "fp32",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    weight_diffs = {
        diff["field"]: (diff["effective"], diff["source"])
        for diff in payload["provenance"]["hf_config_diffs"]
    }
    assert weight_diffs == {
        "w_dense_dtype": ("bf16", "flag"),
        "w_expert_dtype": ("fp8", "flag"),
    }
    supplied_flags = {
        entry["flag"] for entry in payload["provenance"]["supplied_values"]
    }
    expected_flags = {
        "--hbm-reserve-gb",
        "--collective-latency-us",
        "--moe-activation",
        "--kv-offload-gb",
        "--dcn-gbit-per-s",
        "--weight-dtype",
        "--expert-weight-dtype",
        "--kv-dtype",
        "--state-dtype",
    }
    assert expected_flags.issubset(supplied_flags)
    doc_text = _read_onboarding_doc_or_skip()
    for flag in expected_flags:
        assert flag in doc_text


def test_onboarding_doc_tables_match_generator() -> None:
    """Verify onboarding tables match render_docs_tables across all 7 models."""
    assert render_docs_tables.main(["--check"]) == 0
    doc_text = _read_onboarding_doc_or_skip()
    rendered = render_docs_tables.render_doc_tables()
    anchor = "## Supported Basis Models"
    expected_block = rendered[rendered.index(anchor) :].strip()
    start_idx = doc_text.index(_GENERATED_TABLES_START) + len(_GENERATED_TABLES_START)
    end_idx = doc_text.index(_GENERATED_TABLES_END, start_idx)
    actual_block = doc_text[start_idx:end_idx].strip()
    assert actual_block == expected_block
    assert len(LOCKED_FIXTURE_FILES) == _EXPECTED_LOCKED_MODELS
    for fixture_name in LOCKED_FIXTURE_FILES:
        assert fixture_name in actual_block
        assert Path(fixture_name).stem in actual_block


def test_onboarding_doc_flags_exist_in_cli_parser() -> None:
    """Verify every CLI flag referenced in roofline_onboarding exists in cli parser."""
    doc_text = _read_onboarding_doc_or_skip()
    registered_flags = _collect_parser_long_flags(cli.build_parser())
    cleaned_doc = _HELPER_SCRIPT_CHECK_PATTERN.sub("", doc_text)
    documented_flags = set(_DOC_FLAG_PATTERN.findall(cleaned_doc))
    assert documented_flags
    unknown_flags = sorted(documented_flags - registered_flags)
    assert not unknown_flags, (
        f"Documented flags missing from CLI parser: {unknown_flags}"
    )
    required_guide_flags = {
        "--mode",
        "--pairs",
        "--max-instances",
        "--top-k",
        "--reference-layout",
        "--html",
        "--max-num-batched-tokens",
        "--prefill-draft",
        "--hbm-reserve-gb",
        "--kv-dtype",
        "--state-dtype",
        "--execution",
        "--host-table-residency",
        "--draft-config",
    }
    assert required_guide_flags.issubset(documented_flags)


def test_onboarding_doc_symbols_and_nav_contracts() -> None:
    """Verify documented symbols, canonical IDs, test filenames, and docs nav."""
    documented_callables = (
        supports,
        from_hf_config,
        audit_hf_config,
        resolve_model_identity,
        load_hf_config_with_identity,
        scale_pp_stage_floor,
        dtypes_from_hf_config,
        from_jax,
        chip_catalog,
    )
    for fn in documented_callables:
        assert callable(fn)
    documented_types = (
        ConfigAudit,
        ChipOverrides,
        ChipSpec,
        SliceTopology,
        ModelGeometry,
        Dtypes,
        HfConfigDiff,
        ModelSpec,
    )
    for cls in documented_types:
        assert isinstance(cls, type)
    expected_canonical = {
        "qwen3_5_moe",
        "glm_moe_dsa",
        "deepseek_v41",
        "minimax_m3_vl",
        "qwen4_exp",
    }
    assert expected_canonical == set(SUPPORTED_MODELS)
    tpu7x = CHIPS["tpu7x"]
    assert isinstance(tpu7x.supports_fp8_matmul, bool)
    assert isinstance(tpu7x.supports_int8_matmul, bool)
    assert isinstance(tpu7x.supports_int4_matmul, bool)
    assert "serving_bound" in inspect.signature(dtypes_from_hf_config).parameters
    assert tuple(inspect.signature(from_jax).parameters) == (
        "name",
        "version",
        "overrides",
    )
    assert set(VALID_CHIP_PROVENANCE) == {
        "public_spec",
        "jax_tpu_info",
        "measured_microbench",
        "projected",
    }
    doc_text = _read_onboarding_doc_or_skip()
    for symbol_name in (
        *expected_canonical,
        "supports",
        "from_hf_config",
        "audit_hf_config",
        "ConfigAudit",
        "resolve_model_identity",
        "load_hf_config_with_identity",
        "SUPPORTED_MODELS",
        "CHIPS",
        "scale_pp_stage_floor",
        "dtypes_from_hf_config",
        "serving_bound=False",
        "hf_config_diffs",
        "HfConfigDiff",
        "from_jax",
        "chip_catalog",
        "ChipOverrides",
        "ChipSpec",
        "supports_fp8_matmul",
        "supports_int8_matmul",
        "supports_int4_matmul",
        "SliceTopology",
        "ModelGeometry",
        "Dtypes",
        "ModelSpec",
        "VALID_CHIP_PROVENANCE",
    ):
        assert symbol_name in doc_text
    for stale_symbol in ("_DEFAULT_TPU_CAPS", "TPU_7X", "test_roofline_invariants.py"):
        assert stale_symbol not in doc_text

    tests_dir = Path(__file__).resolve().parent
    referenced_tests = set(_TEST_FILE_PATTERN.findall(doc_text))
    assert referenced_tests
    missing_tests = sorted(
        name for name in referenced_tests if not (tests_dir / name).is_file()
    )
    assert not missing_tests, f"Missing test files cited in doc: {missing_tests}"

    repo_root = _repo_root_with_docs_or_skip()
    readme_text = (repo_root / "docs" / "README.md").read_text(encoding="utf-8")
    assert "user_guide/roofline_onboarding.md" in readme_text
    mkdocs_path = repo_root / "mkdocs.yml"
    if mkdocs_path.is_file():
        assert "user_guide/roofline_onboarding.md" in mkdocs_path.read_text(
            encoding="utf-8"
        )
