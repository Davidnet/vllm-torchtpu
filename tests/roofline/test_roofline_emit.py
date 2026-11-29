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
"""CPU unit tests for physics-only ceiling curve export and solve JSON payloads."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Literal

import pytest

import vllm_torchtpu.roofline as rf_pkg
from tests.roofline.conftest import (
    LOCKED_FIXTURE_FILES,
    load_locked_bundle,
    make_scenario,
    run_cli_json,
)
from vllm_torchtpu.roofline import (
    CHIPS,
    TOPOLOGIES,
    CeilingRow,
    SolveOptions,
    TrafficScenario,
    build_solve_payload,
    cli,
    emit_ceiling_rows,
    format_parallelism,
    format_solve_json,
    format_submodule_parallelism,
    pool_label,
    solve_serving_plan,
)
from vllm_torchtpu.roofline.constants import (
    CHIP_SPEC_SCHEMA,
    DEFAULT_TOP_K,
    NO_FEASIBLE_LAYOUT_WARNING,
    SOLVE_SCHEMA,
    UNKNOWN_THINK_TIME_WARNING,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from vllm_torchtpu.roofline.schema import ReferenceLayoutReport

_CEILING_KEYS: tuple[str, ...] = (
    "est_interactivity_tok_s",
    "token_throughput_per_chip",
    "output_throughput_per_chip",
    "est_ttft_ms",
    "est_tpot_ms",
    "bound_tpot_ms",
    "concurrency",
    "total_chips",
    "mode",
    "binding_unit",
    "min_decode_seqs",
    "floor_throughput_per_chip",
    "slo_met",
    "is_pareto",
    "decode_topology",
    "decode_parallelism",
    "prefill_topology",
    "prefill_parallelism",
)
_USAGE_EXIT_CODE: int = 2
_MIN_ENTRIES_FOR_OPPOSITE_ROLE: int = 2
_TOP_K_TWO: int = 2
_TOP_K_THREE: int = 3
_RANK_TWO: int = 2
_RANK_THREE: int = 3
_MIN_SYNTH_CANDIDATES: int = 3
_BUDGET_EIGHT_CHIPS: int = 8
_BUDGET_SIXTEEN_CHIPS: int = 16
_ASYM_PREFILL_INSTANCES: int = 2
_NUM_CHIPS_FOUR: int = 4
_CONCURRENCY_FOUR: int = 4
_KV_SPLIT_TWO: int = 2
_PP_FOUR: int = 4
_MAX_INSTANCES_TWO: int = 2
_DEFAULT_CONCURRENCIES: tuple[int, ...] = (1, 16)
_SORT_SCENARIO_ISL: int = 4096
_SORT_SCENARIO_OSL: int = 256
_PINNED_ISL: int = 1024
_PINNED_OSL: int = 128
_PINNED_TPOT_SLO_MS: float = 25.0
_TP_EIGHT: int = 8
_EP_FOUR: int = 4
_TP_FOUR: int = 4
_PP_TWO: int = 2
_POOL_TWO_INSTANCES: int = 2


def _write_single_slice_chip_spec(path: Path) -> Path:
    """Write a minimal single-2x2x1-slice chip spec for bounded CLI disagg tests."""
    path.write_text(
        json.dumps(
            {
                "schema_version": CHIP_SPEC_SCHEMA,
                "provenance": "jax_tpu_info",
                "name": "tpu7x_single_slice",
                "base": "tpu7x",
                "topologies": [{"name": "2x2x1", "chip_axes": [2, 2, 1]}],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_solve_and_ceiling_output_have_no_launch_commands(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify solve/ceiling emit pure JSON, no launch args, and stderr HF diffs."""
    assert CeilingRow is rf_pkg.CeilingRow
    assert tuple(CeilingRow.__annotations__) == _CEILING_KEYS

    with pytest.raises(SystemExit) as emit_exc:
        cli.main(["emit", "--help"])
    assert emit_exc.value.code != 0
    capsys.readouterr()

    with pytest.raises(SystemExit) as help_exc:
        cli.main(["--help"])
    assert help_exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "ceiling" in help_text
    assert "solve" in help_text

    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    solve_payload = run_cli_json(
        capsys,
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--concurrency",
            "8",
        ],
    )
    assert isinstance(solve_payload, dict)
    assert "vllm serve" not in json.dumps(solve_payload)
    assert "commands" not in solve_payload
    assert "cli_args" not in solve_payload
    assert "prefill_cli_args" not in solve_payload

    ceiling_argv = [
        "ceiling",
        "--config",
        str(cfg_path),
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        "auto",
        "--max-chips",
        "8",
        "--concurrency",
        "8",
    ]
    assert cli.main([*ceiling_argv, "--json"]) == 0
    json_cap = capsys.readouterr()
    assert "vllm serve" not in json_cap.out
    assert "# HF config diffs" not in json_cap.out
    assert "WARNING:" not in json_cap.out
    assert "# HF config diffs:" in json_cap.err
    assert "kv_dtype" in json_cap.err
    assert "state_dtype" in json_cap.err
    assert "WARNING:" not in json_cap.err
    json_rows = json.loads(json_cap.out)
    assert json_rows
    assert tuple(json_rows[0]) == _CEILING_KEYS

    assert cli.main(ceiling_argv) == 0
    jsonl_cap = capsys.readouterr()
    assert "# HF config diffs:" in jsonl_cap.err
    jsonl_rows = [
        json.loads(line) for line in jsonl_cap.out.splitlines() if line.strip()
    ]
    assert jsonl_rows == json_rows

    assert (
        cli.main(
            [
                *ceiling_argv,
                "--kv-dtype",
                "bf16",
                "--state-dtype",
                "fp32",
                "--json",
            ]
        )
        == 0
    )
    restored_cap = capsys.readouterr()
    assert "# HF config diffs" not in restored_cap.err
    assert json.loads(restored_cap.out)


@pytest.mark.parametrize("fixture_name", list(LOCKED_FIXTURE_FILES))
@pytest.mark.parametrize("mode", ["mixed", "disagg", "auto"])
def test_emit_ceiling_rows_covers_every_candidate(
    fixture_name: str,
    mode: Literal["mixed", "disagg", "auto"],
) -> None:
    """Verify emit_ceiling_rows preserves every candidate across fixtures and modes."""
    bundle = load_locked_bundle(fixture_name)
    scenario = make_scenario(
        "chat-8k1k",
        prefix_hit_rate=0.5,
        concurrencies=(1, 8),
    )
    serving_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        scenario,
        SolveOptions(
            mode=mode,
            max_chips=8,
            include_pairs=mode in ("disagg", "auto"),
        ),
    )
    rows: list[CeilingRow] = emit_ceiling_rows(serving_plan)
    assert len(rows) == len(serving_plan.candidates)
    assert rows
    assert tuple(rows[0]) == _CEILING_KEYS
    assert any(row["is_pareto"] for row in rows)


def test_ceiling_cli_infeasible_slo_and_pool_only(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify infeasible SLO exports slo_met=False rows and pool-only yields []."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    rc_ceil = cli.main(
        [
            "ceiling",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--concurrency",
            "16",
            "--tpot-slo-ms",
            "0.001",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc_ceil == 0
    rows = json.loads(captured.out)
    assert len(rows) >= 1
    assert all(not row["slo_met"] for row in rows)
    assert "WARNING:" in captured.err
    assert "# HF config diffs:" in captured.err

    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    pool_only_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        make_scenario("disagg-pool-only", tpot_slo_ms=0.001),
        SolveOptions(
            mode="disagg",
            max_chips=8,
            include_pairs=False,
            topologies=(TOPOLOGIES["2x2x1"],),
        ),
    )
    assert emit_ceiling_rows(pool_only_plan) == []
    assert any("DISAGG_PAIRS_NOT_EVALUATED" in warn for warn in pool_only_plan.warnings)


@pytest.mark.parametrize(
    ("extra_flags", "expected_warning"),
    [
        (
            ["--mode", "mixed", "--max-chips", "4", "--hbm-reserve-gb", "102.9"],
            f"WARNING: {NO_FEASIBLE_LAYOUT_WARNING}",
        ),
        (
            ["--mode", "disagg", "--max-chips", "4"],
            "WARNING:",
        ),
        (
            [
                "--chip-spec",
                "{chip_spec}",
                "--mode",
                "disagg",
                "--pairs",
                "--max-instances",
                "2",
                "--hbm-reserve-gb",
                "191.9",
            ],
            f"WARNING: {NO_FEASIBLE_LAYOUT_WARNING}",
        ),
    ],
    ids=[
        "mixed_hbm_blocked",
        "disagg_4chips_no_pair",
        "disagg_pairs_max_instances_hbm_blocked",
    ],
)
def test_ceiling_cli_warns_and_exits_nonzero_when_no_layout_fits(
    extra_flags: list[str],
    expected_warning: str,
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Write warning to stderr and exit 1 with empty JSON list when nothing fits."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    spec_path = _write_single_slice_chip_spec(tmp_path / "chip_2x2x1.json")
    resolved_flags = [flag.format(chip_spec=spec_path) for flag in extra_flags]
    argv = [
        "ceiling",
        "--config",
        str(cfg_path),
        "--example-scenario",
        "chat-8k1k",
        "--concurrency",
        "8",
        *resolved_flags,
        "--json",
    ]
    exit_code = cli.main(argv)
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out.strip() == "[]"
    assert expected_warning in captured.err
    assert "# HF config diffs:" in captured.err


@pytest.mark.parametrize("mode", ["auto", "mixed", "disagg"])
def test_ceiling_cli_max_instances_validation(
    mode: Literal["auto", "mixed", "disagg"],
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Enforce --max-chips or pins when --max-instances is used without --pairs."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    spec_path = _write_single_slice_chip_spec(tmp_path / "chip_2x2x1.json")
    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "ceiling",
                "--config",
                str(cfg_path),
                "--chip-spec",
                str(spec_path),
                "--example-scenario",
                "chat-8k1k",
                "--mode",
                mode,
                "--max-instances",
                "1",
                "--concurrency",
                "8",
            ]
        )
    assert exc_info.value.code == _USAGE_EXIT_CODE
    err = capsys.readouterr().err
    assert "--max-chips or complete pins" in err
    assert "--mode disagg --pairs with --max-instances" in err


def test_ceiling_cli_disagg_pairs_allows_max_instances(
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Allow ceiling --mode disagg --pairs with --max-instances without --max-chips."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    spec_path = _write_single_slice_chip_spec(tmp_path / "chip_2x2x1.json")
    rc_too_few_inst = cli.main(
        [
            "ceiling",
            "--config",
            str(cfg_path),
            "--chip-spec",
            str(spec_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "disagg",
            "--pairs",
            "--max-instances",
            "1",
            "--concurrency",
            "8",
            "--json",
        ]
    )
    assert rc_too_few_inst == 1
    capsys.readouterr()

    rows = run_cli_json(
        capsys,
        [
            "ceiling",
            "--config",
            str(cfg_path),
            "--chip-spec",
            str(spec_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "disagg",
            "--pairs",
            "--max-instances",
            "2",
            "--concurrency",
            "8",
        ],
    )
    assert isinstance(rows, list)
    assert rows
    assert tuple(rows[0]) == _CEILING_KEYS
    assert all(row["mode"] == "disagg" for row in rows)


def test_ceiling_cli_top_k_and_sort_by_bounds_rows(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --top-k bounds rows per concurrency and --sort-by changes ranking."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    top_k_limit = 2
    concurrencies = (1, 8)
    base_argv = [
        "ceiling",
        "--config",
        str(cfg_path),
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        "auto",
        "--max-chips",
        "8",
        "--concurrency",
        "1,8",
    ]
    unbounded_rows = run_cli_json(capsys, [*base_argv, "--sort-by", "throughput"])
    tput_rows = run_cli_json(
        capsys,
        [*base_argv, "--sort-by", "throughput", "--top-k", str(top_k_limit)],
    )
    inter_rows = run_cli_json(
        capsys,
        [*base_argv, "--sort-by", "interactivity", "--top-k", str(top_k_limit)],
    )
    assert isinstance(unbounded_rows, list)
    assert isinstance(tput_rows, list)
    assert isinstance(inter_rows, list)
    assert len(tput_rows) == top_k_limit * len(concurrencies)
    assert len(inter_rows) == top_k_limit * len(concurrencies)

    for conc in concurrencies:
        unbounded_group = [row for row in unbounded_rows if row["concurrency"] == conc]
        tput_group = [row for row in tput_rows if row["concurrency"] == conc]
        inter_group = [row for row in inter_rows if row["concurrency"] == conc]
        assert len(unbounded_group) > top_k_limit
        assert len(tput_group) == top_k_limit
        assert len(inter_group) == top_k_limit
        assert tput_group == unbounded_group[:top_k_limit]
        assert tuple(tput_group[0]) == _CEILING_KEYS
        assert tuple(inter_group[0]) == _CEILING_KEYS
        assert (
            tput_group[0]["token_throughput_per_chip"]
            >= tput_group[1]["token_throughput_per_chip"]
        )
        assert (
            inter_group[0]["est_interactivity_tok_s"]
            >= inter_group[1]["est_interactivity_tok_s"]
        )
        assert (
            tput_group[0]["token_throughput_per_chip"]
            > inter_group[0]["token_throughput_per_chip"]
        )
        assert (
            inter_group[0]["est_interactivity_tok_s"]
            > tput_group[0]["est_interactivity_tok_s"]
        )


def test_solve_default_returns_all_layouts_ordered_per_concurrency(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify solve --json returns all legal layouts ordered per concurrency."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    rc = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "auto",
            "--max-chips",
            str(_NUM_CHIPS_FOUR),
            "--concurrency",
            "1,16",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == SOLVE_SCHEMA
    assert payload["top_k_limit"] is None
    assert payload["sort_by"] == "throughput"
    assert payload["prefill_pools"]
    assert payload["decode_pools"]
    assert payload["provenance"]["calibrated"] is False
    assert "p90" not in payload["provenance"]["basis"].lower()
    assert payload["model"] == str(cfg_path)
    for concurrency in _DEFAULT_CONCURRENCIES:
        cands = [p for p in payload["candidates"] if p["concurrency"] == concurrency]
        assert len(cands) > DEFAULT_TOP_K
        assert any(p["is_pareto"] for p in cands)
        tputs = [p["token_throughput_per_chip"] for p in cands]
        assert tputs == sorted(tputs, reverse=True)
    for entry in payload["top_k"]:
        assert "launch" not in entry


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
@pytest.mark.parametrize("sort_by", ["throughput", "interactivity"])
def test_sort_by_roles_margins_floor_bounds_and_residual(
    fixture_name: str,
    sort_by: Literal["throughput", "interactivity"],
) -> None:
    """Verify sort_by roles/margins, FloorTimes 4-bound max, and residual payload."""
    bundle = load_locked_bundle(fixture_name)
    chip = CHIPS["tpu7x"]
    scenario = TrafficScenario(
        name="sort-roles-check",
        isl=_SORT_SCENARIO_ISL,
        osl=_SORT_SCENARIO_OSL,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=_DEFAULT_CONCURRENCIES,
        kv_working_set_turns=1.0,
    )
    serving_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=_NUM_CHIPS_FOUR, sort_by=sort_by),
    )
    payload = build_solve_payload(
        serving_plan, chip=chip, dtypes=bundle.dtypes, top_k=_TOP_K_THREE
    )
    assert format_solve_json(payload)
    assert payload["sort_by"] == sort_by
    assert "p90" not in payload["provenance"]["basis"].lower()
    top_entries = payload["top_k"]
    assert top_entries
    expected_rank1_role = (
        "max_interactivity" if sort_by == "interactivity" else "max_throughput"
    )
    assert top_entries[0]["frontier_role"] == expected_rank1_role
    assert top_entries[0]["margin_vs_rank1_pct"] == 0.0
    for entry in top_entries[1:]:
        assert entry["margin_vs_rank1_pct"] <= 0.0
    if len(top_entries) >= _MIN_ENTRIES_FOR_OPPOSITE_ROLE:
        expected_opp_role = (
            "max_throughput" if sort_by == "interactivity" else "max_interactivity"
        )
        opp_entries = [
            entry
            for entry in top_entries
            if entry["frontier_role"] == expected_opp_role
        ]
        assert len(opp_entries) == 1
        slo_cands = [pt for pt in serving_plan.candidates if pt.slo_met]
        if sort_by == "interactivity":
            global_opp = max(slo_cands, key=lambda pt: pt.token_throughput_per_chip)
            assert opp_entries[0]["point"][
                "token_throughput_per_chip"
            ] == pytest.approx(global_opp.token_throughput_per_chip, rel=1e-9)
        else:
            global_opp = max(slo_cands, key=lambda pt: pt.est_interactivity_tok_s)
            assert opp_entries[0]["point"]["est_interactivity_tok_s"] == pytest.approx(
                global_opp.est_interactivity_tok_s, rel=1e-9
            )
    for point in serving_plan.candidates:
        assert point.decode_floor is not None
        assert point.decode_pool.residual in ("replicated", "sp")
        max_bound = max(
            point.decode_floor.hbm_bound_ms,
            point.decode_floor.matmul_bound_ms,
            point.decode_floor.vector_bound_ms,
            point.decode_floor.coll_bound_ms,
        )
        assert max_bound == pytest.approx(point.decode_floor.hard_floor_ms, rel=1e-9)


@pytest.mark.parametrize("top_k", [None, 1, _TOP_K_THREE])
def test_top_k_preserves_frontier_and_single_host_fit_while_slicing_payload(
    top_k: int | None,
) -> None:
    """Verify top_k slices payload lists per concurrency without truncating plan."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = TrafficScenario(
        name="top-k-presentation-check",
        isl=_SORT_SCENARIO_ISL,
        osl=_SORT_SCENARIO_OSL,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=_DEFAULT_CONCURRENCIES,
        kv_working_set_turns=1.0,
    )
    serving_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="auto", max_chips=_BUDGET_EIGHT_CHIPS),
    )
    full_payload = build_solve_payload(serving_plan, chip=chip, top_k=None)
    k_payload = build_solve_payload(serving_plan, chip=chip, top_k=top_k)
    assert (
        k_payload["single_host_fit"]["status"]
        == full_payload["single_host_fit"]["status"]
    )
    assert len(k_payload["frontier"]) == len(full_payload["frontier"])
    if top_k is not None:
        assert len(k_payload["top_k"]) <= top_k
        for concurrency in _DEFAULT_CONCURRENCIES:
            cands = [
                p for p in k_payload["candidates"] if p["concurrency"] == concurrency
            ]
            pref = [
                r for r in k_payload["prefill_pools"] if r["concurrency"] == concurrency
            ]
            dec = [
                r for r in k_payload["decode_pools"] if r["concurrency"] == concurrency
            ]
            assert len(cands) == top_k
            assert len(pref) == top_k
            assert len(dec) == top_k


def test_solve_cli_pins_symmetric_and_asymmetric_budgets(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify symmetric and asymmetric topology/P:D pins derive budget and pools."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    sym_payload = run_cli_json(
        capsys,
        [
            "solve",
            "--config",
            str(cfg_path),
            "--isl",
            str(_PINNED_ISL),
            "--osl",
            str(_PINNED_OSL),
            "--prefix-hit-rate",
            "0.0",
            "--accept-len",
            "1.0",
            "--concurrency",
            "4",
            "--mode",
            "disagg",
            "--prefill-topology",
            "2x2x1",
            "--decode-topology",
            "2x2x1",
            "--pd",
            "1:1",
        ],
    )
    assert isinstance(sym_payload, dict)
    assert sym_payload["budget"] == _BUDGET_EIGHT_CHIPS
    assert sym_payload["budget_source"] == "pins"
    assert sym_payload["pins"] == {
        "prefill_topology": "2x2x1",
        "decode_topology": "2x2x1",
        "pd_ratio": "1:1",
    }
    assert sym_payload["scenario"]["think_time_s"] is None
    assert sym_payload["candidates"]
    assert all(
        point["total_chips"] == _BUDGET_EIGHT_CHIPS
        for point in sym_payload["candidates"]
    )

    asym_payload = run_cli_json(
        capsys,
        [
            "solve",
            "--config",
            str(cfg_path),
            "--isl",
            str(_PINNED_ISL),
            "--osl",
            str(_PINNED_OSL),
            "--prefix-hit-rate",
            "0.0",
            "--accept-len",
            "1.0",
            "--concurrency",
            "4",
            "--mode",
            "disagg",
            "--prefill-topology",
            "2x2x1",
            "--decode-topology",
            "2x2x2",
            "--pd",
            "2:1",
        ],
    )
    assert isinstance(asym_payload, dict)
    assert asym_payload["budget"] == _BUDGET_SIXTEEN_CHIPS
    assert asym_payload["budget_source"] == "pins"
    assert asym_payload["candidates"]
    for point in asym_payload["candidates"]:
        assert point["prefill_pool"]["instances"] == _ASYM_PREFILL_INSTANCES
        assert point["prefill_pool"]["topology"] == "2x2x1"
        assert point["decode_pool"]["instances"] == 1
        assert point["decode_pool"]["topology"] == "2x2x2"
        assert point["total_chips"] == _BUDGET_SIXTEEN_CHIPS


def test_solve_max_instances_budget_and_cli_guard(
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify max_instances library budget, CLI mixed rejection, and disagg pair."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    lib_scen = TrafficScenario(
        name="lib-max-inst",
        isl=_PINNED_ISL,
        osl=_PINNED_OSL,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(_CONCURRENCY_FOUR,),
        kv_working_set_turns=1.0,
    )
    lib_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        lib_scen,
        SolveOptions(mode="mixed", max_instances=_MAX_INSTANCES_TWO),
    )
    assert lib_plan.budget_source == "max_instances"
    lib_payload = build_solve_payload(lib_plan, chip=CHIPS["tpu7x"])
    assert lib_payload["budget_source"] == "max_instances"
    assert lib_payload["chip_budget"]["max_chips"] is None

    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    spec_path = _write_single_slice_chip_spec(tmp_path / "chip_2x2x1_solve.json")
    for mode in ("mixed", "auto", "disagg"):
        with pytest.raises(SystemExit) as exc_info:
            cli.main(
                [
                    "solve",
                    "--config",
                    str(cfg_path),
                    "--chip-spec",
                    str(spec_path),
                    "--example-scenario",
                    "chat-8k1k",
                    "--mode",
                    mode,
                    "--max-instances",
                    "1",
                    "--concurrency",
                    "4",
                    "--json",
                ]
            )
        assert exc_info.value.code == _USAGE_EXIT_CODE
        err = capsys.readouterr().err
        assert "--max-chips or complete pins" in err
        assert "--mode disagg --pairs with --max-instances" in err

    disagg_inst_payload = run_cli_json(
        capsys,
        [
            "solve",
            "--config",
            str(cfg_path),
            "--chip-spec",
            str(spec_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "disagg",
            "--pairs",
            "--max-instances",
            str(_MAX_INSTANCES_TWO),
            "--concurrency",
            "4",
        ],
    )
    assert isinstance(disagg_inst_payload, dict)
    assert disagg_inst_payload["budget_source"] == "max_instances"
    assert disagg_inst_payload["chip_budget"]["max_chips"] is None
    assert disagg_inst_payload["candidates"]


def test_solve_validation_rejects_invalid_pins_and_warns_unknown_think_time() -> None:
    """Verify invalid pin failures and UNKNOWN_THINK_TIME_WARNING on omitted pause."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    base_scen = TrafficScenario(
        name="pin-err",
        isl=_PINNED_ISL,
        osl=_PINNED_OSL,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(_CONCURRENCY_FOUR,),
        kv_working_set_turns=1.0,
        tpot_slo_ms=_PINNED_TPOT_SLO_MS,
    )
    with pytest.raises(ValueError, match="Unknown decode_topology"):
        solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            CHIPS["tpu7x"],
            base_scen,
            SolveOptions(
                mode="mixed",
                max_chips=_NUM_CHIPS_FOUR,
                decode_topology="9x9x9",
            ),
        )
    with pytest.raises(ValueError, match="mode='mixed'"):
        solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            CHIPS["tpu7x"],
            base_scen,
            SolveOptions(
                mode="mixed",
                max_chips=_BUDGET_EIGHT_CHIPS,
                pd_ratio=(1, 1),
            ),
        )
    single_slo_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        base_scen,
        SolveOptions(mode="mixed", max_chips=_NUM_CHIPS_FOUR),
    )
    assert UNKNOWN_THINK_TIME_WARNING in single_slo_plan.warnings


@pytest.mark.parametrize(
    ("pool", "moe_kind", "expected"),
    [
        (
            {"tp": _TP_EIGHT, "ep": _EP_FOUR, "dp": 1, "pp": 1, "pcp": 1},
            "moe",
            "Attn: TP8 · MoE: EP4 x TP2",
        ),
        (
            {"tp": _TP_EIGHT, "ep": _TP_EIGHT, "dp": 1, "pp": 1, "pcp": 1},
            "moe",
            "Attn: TP8 · MoE: EP8",
        ),
        (
            {"tp": _TP_FOUR, "ep": 1, "dp": _PP_TWO, "pp": _PP_TWO, "pcp": 1},
            "moe",
            "PP2 · Attn: TP4 x DP2 · MoE: TP4",
        ),
        (
            {"tp": _TP_FOUR, "ep": 1, "dp": _PP_TWO, "pp": 1, "pcp": 1},
            "dense",
            "TP4 x DP2",
        ),
    ],
    ids=["moe_subgroup", "moe_full_ep", "pp_moe_tp", "dense_no_moe"],
)
def test_format_submodule_parallelism(
    pool: dict[str, int],
    moe_kind: Literal["moe", "dense"],
    expected: str,
) -> None:
    """Verify format_submodule_parallelism renders EP x TP, PP, and dense layouts."""
    assert format_submodule_parallelism(pool, has_moe=moe_kind == "moe") == expected


@pytest.mark.parametrize(
    ("pool", "expected_par", "expected_label"),
    [
        (
            {
                "topology": "2x2x1",
                "instances": 1,
                "tp": _TP_EIGHT,
                "dp": 1,
                "ep": _TP_EIGHT,
                "pp": 1,
                "pcp": 1,
                "kv_split": 1,
            },
            "TP8 x EP8",
            "1x 2x2x1 (4 chips, 1 host, 8 cores): TP8 x EP8",
        ),
        (
            {
                "topology": "2x2x1",
                "instances": _POOL_TWO_INSTANCES,
                "tp": _TP_FOUR,
                "dp": _PP_TWO,
                "ep": 1,
                "pp": 1,
                "pcp": 1,
                "kv_split": 1,
            },
            "TP4 x DP2",
            "2x 2x2x1 (8 chips, 2 hosts, 16 cores): TP4 x DP2",
        ),
    ],
    ids=["single_2x2x1_tp8_ep8", "two_2x2x1_tp4_dp2"],
)
def test_format_parallelism_and_pool_label(
    pool: dict[str, object],
    expected_par: str,
    expected_label: str,
) -> None:
    """Verify format_parallelism and pool_label format slice hardware and axes."""
    assert format_parallelism(pool) == expected_par
    assert (
        pool_label(pool, chip=CHIPS["tpu7x"], topologies=TOPOLOGIES) == expected_label
    )


def test_cli_num_chips_alias_and_json_hf_config_diffs(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --num-chips alias and structured hf_config_diffs in solve JSON."""
    expected_num_chips = 4
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    base_argv = [
        "solve",
        "--config",
        str(cfg_path),
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        "mixed",
        "--num-chips",
        str(expected_num_chips),
        "--concurrency",
        "8",
    ]
    default_payload = run_cli_json(capsys, base_argv)
    assert isinstance(default_payload, dict)
    assert default_payload["budget"] == expected_num_chips
    assert default_payload["chip_budget"]["max_chips"] == expected_num_chips
    assert default_payload["candidates"]

    default_prov_diffs = default_payload["provenance"]["hf_config_diffs"]
    default_dtype_diffs = default_payload["dtypes"]["hf_config_diffs"]
    assert default_prov_diffs == default_dtype_diffs
    assert [diff["field"] for diff in default_prov_diffs] == [
        "kv_dtype",
        "state_dtype",
    ]
    assert {
        diff["field"]: (diff["effective"], diff["source"])
        for diff in default_prov_diffs
    } == {
        "kv_dtype": ("fp8", "tpu_serving_bound"),
        "state_dtype": ("bf16", "tpu_serving_bound"),
    }
    assert all(
        set(diff) == {"field", "hf_config", "effective", "source", "reason"}
        and diff["reason"]
        for diff in default_prov_diffs
    )
    assert default_payload["dtypes"]["kv_dtype"] == "fp8"
    assert default_payload["dtypes"]["kv_source"] == "tpu_serving_bound"
    assert default_payload["dtypes"]["state_dtype"] == "bf16"
    assert default_payload["dtypes"]["state_source"] == "tpu_serving_bound"

    restored_payload = run_cli_json(
        capsys, [*base_argv, "--kv-dtype", "bf16", "--state-dtype", "fp32"]
    )
    assert isinstance(restored_payload, dict)
    assert restored_payload["provenance"]["hf_config_diffs"] == []
    assert restored_payload["dtypes"]["hf_config_diffs"] == []
    assert restored_payload["dtypes"]["kv_dtype"] == "bf16"
    assert restored_payload["dtypes"]["kv_source"] == "flag"
    assert restored_payload["dtypes"]["state_dtype"] == "float32"
    assert restored_payload["dtypes"]["state_source"] == "flag"


def test_pool_label_joins_axes_with_x_and_omits_ones() -> None:
    """Verify format_parallelism and pool_label omit size-1 axes and join with x."""
    sample_pool = {
        "instances": 1,
        "topology": "2x2x1",
        "chips_per_instance": 4,
        "tp": 8,
        "dp": 1,
        "ep": 8,
        "pp": 1,
        "pcp": 1,
        "kv_split": 4,
    }
    assert rf_pkg.format_parallelism(sample_pool) == "TP8 x EP8 x DCP4"
    label = rf_pkg.pool_label(sample_pool)
    assert label.endswith(": TP8 x EP8 x DCP4")

    all_one_pool = {
        "instances": 1,
        "topology": "1x1x1",
        "chips_per_instance": 1,
        "tp": 1,
        "dp": 1,
        "ep": 1,
        "pp": 1,
        "pcp": 1,
        "kv_split": 1,
    }
    assert rf_pkg.format_parallelism(all_one_pool) == "TP1"


def test_format_submodule_parallelism_splits_attn_and_moe() -> None:
    """format_submodule_parallelism separates Attention, PP, and MoE sharding."""
    pcp_ep_pool = {"tp": 1, "dp": 1, "ep": 8, "pp": 1, "pcp": 8, "kv_split": 1}
    assert (
        rf_pkg.format_submodule_parallelism(pcp_ep_pool, has_moe=True)
        == "Attn: PCP8 · MoE: EP8"
    )

    tp_sliced_pool = {"tp": 8, "dp": 1, "ep": 1, "pp": 1, "pcp": 1, "kv_split": 4}
    assert (
        rf_pkg.format_submodule_parallelism(tp_sliced_pool, has_moe=True)
        == "Attn: TP8 x DCP4 · MoE: TP8"
    )

    pp_pcp_ep_pool = {"tp": 1, "dp": 1, "ep": 2, "pp": 4, "pcp": 2, "kv_split": 1}
    assert (
        rf_pkg.format_submodule_parallelism(pp_pcp_ep_pool, has_moe=True)
        == "PP4 · Attn: PCP2 · MoE: EP2"
    )

    dense_tp_pool = {"tp": 8, "dp": 1, "ep": 1, "pp": 1, "pcp": 1, "kv_split": 1}
    assert rf_pkg.format_submodule_parallelism(dense_tp_pool, has_moe=False) == "TP8"


def _assert_reference_peer_ranks(
    serving_plan: rf_pkg.ServingPlan,
    report: ReferenceLayoutReport,
    ref_layout_key: tuple[str | None, str],
    *,
    sort_by: Literal["throughput", "interactivity"] | None = None,
) -> None:
    """Verify reference report counts, strict peer ranks, and best point match."""
    assert report["found"] is True
    assert report["concurrency"] is not None
    same_concurrency_points = [
        point
        for point in serving_plan.candidates
        if point.concurrency == report["concurrency"]
    ]
    axis_groups: dict[
        tuple[str | None, str],
        list[rf_pkg.ParetoPoint],
    ] = {}
    for point in same_concurrency_points:
        group_key = (
            format_parallelism(asdict(point.prefill_pool))
            if point.prefill_pool is not None
            else None,
            format_parallelism(asdict(point.decode_pool)),
        )
        axis_groups.setdefault(group_key, []).append(point)
    assert ref_layout_key in axis_groups
    matching = axis_groups[ref_layout_key]
    for group_points in axis_groups.values():
        for point in group_points:
            assert point.decode_floor is not None
    expected_ref_bound = min(
        candidate.decode_floor.hard_floor_ms
        for candidate in matching
        if candidate.decode_floor is not None
    )
    expected_ref_tput = max(
        candidate.token_throughput_per_chip for candidate in matching
    )
    expected_bound_rank = 1 + sum(
        1
        for key, group_points in axis_groups.items()
        if key != ref_layout_key
        and min(
            point.decode_floor.hard_floor_ms
            for point in group_points
            if point.decode_floor is not None
        )
        < expected_ref_bound - 1e-9
    )
    expected_tput_rank = 1 + sum(
        1
        for key, group_points in axis_groups.items()
        if key != ref_layout_key
        and max(point.token_throughput_per_chip for point in group_points)
        > expected_ref_tput + 1e-9
    )
    assert report["candidates"] == len(axis_groups)
    assert report["rank_by_tpot_bound"] == expected_bound_rank
    assert report["rank_by_estimated_throughput"] == expected_tput_rank
    assert report["point"] is not None
    assert report["point"]["concurrency"] == report["concurrency"]
    if sort_by is not None:
        expected_best = min(
            matching,
            key=lambda candidate: (
                not candidate.slo_met,
                -(
                    candidate.est_interactivity_tok_s
                    if sort_by == "interactivity"
                    else candidate.token_throughput_per_chip
                ),
                -(
                    candidate.token_throughput_per_chip
                    if sort_by == "interactivity"
                    else candidate.est_interactivity_tok_s
                ),
                candidate.total_chips,
            ),
        )
        assert report["point"]["total_chips"] == expected_best.total_chips
        assert report["point"]["token_throughput_per_chip"] == pytest.approx(
            expected_best.token_throughput_per_chip
        )
        assert report["point"]["est_interactivity_tok_s"] == pytest.approx(
            expected_best.est_interactivity_tok_s
        )


def test_ordered_candidates_distinguish_prefill_mesh_families() -> None:
    """Real disagg solve keeps distinct prefill mesh families in ordered output."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry, dtypes = bundle.geometry, bundle.dtypes
    target_concurrency = 16
    scenario = rf_pkg.TrafficScenario(
        name="disagg-prefill-diversity",
        isl=4096,
        osl=512,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(target_concurrency,),
        kv_working_set_turns=1.0,
    )
    serving_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        scenario,
        rf_pkg.SolveOptions(
            mode="disagg",
            max_chips=8,
            prefill_topology="2x2x1",
            decode_topology="2x2x1",
            pd_ratio=(1, 1),
            include_pairs=True,
        ),
    )
    ordered = rf_pkg.ordered_candidates_by_concurrency(serving_plan)
    assert target_concurrency in ordered
    prefill_meshes = {
        (
            point.prefill_pool.tp,
            point.prefill_pool.dp,
            point.prefill_pool.ep,
            point.prefill_pool.pp,
            point.prefill_pool.pcp,
        )
        for point in ordered[target_concurrency]
        if point.prefill_pool is not None
    }
    assert len(prefill_meshes) > 1
    families = rf_pkg.build_bound_families_by_concurrency(serving_plan)
    assert len(families[str(target_concurrency)]) >= len(prefill_meshes)


def test_reference_layout_rank_compares_same_concurrency_peers() -> None:
    """Reference layout ranking compares strictly against same-concurrency peers."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry, dtypes = bundle.geometry, bundle.dtypes
    scenario = rf_pkg.TrafficScenario(
        name="ref-rank-same-conc",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(1, 64),
        kv_working_set_turns=1.0,
    )
    serving_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        scenario,
        rf_pkg.SolveOptions(mode="mixed", max_chips=4),
    )
    conc_one_points = [
        point for point in serving_plan.candidates if point.concurrency == 1
    ]
    assert len(conc_one_points) > 1
    assert len(serving_plan.candidates) > len(conc_one_points)
    report = rf_pkg.reference_layout_report(
        serving_plan,
        "TP8 x EP8",
        "",
    )
    assert report["ruled_out"] is False
    assert report["concurrency"] in (1, 64)
    _assert_reference_peer_ranks(serving_plan, report, (None, "TP8 x EP8"))


@pytest.mark.parametrize(
    ("layout_text", "options", "geom_variant", "expected_sub"),
    [
        (
            "P: PP4 / D: TP8 x EP8",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4),
            "none",
            "disaggregated mode",
        ),
        (
            "TP8 x EP8",
            rf_pkg.SolveOptions(mode="disagg", max_chips=8),
            "none",
            "single-pool layout",
        ),
        (
            "TP3",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4),
            "none",
            "does not divide the attention heads",
        ),
        (
            "TP16 x EP16",
            rf_pkg.SolveOptions(mode="mixed", max_chips=8),
            "gdn",
            "not a valid linear-attention shard degree",
        ),
        (
            "PP999",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4),
            "none",
            "exceeds model layers",
        ),
        (
            "TP2 x DCP4",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4),
            "none",
            "is not physically valid for TP2",
        ),
        (
            "TP8 x EP3",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4),
            "none",
            "is not physically divisible",
        ),
        (
            "TP4 x DP3 x EP6",
            rf_pkg.SolveOptions(mode="mixed", max_chips=8),
            "ep_gt_tp",
            "is not physically divisible",
        ),
        (
            "TP4 x PCP2 x EP8",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4),
            "none",
            "mixed layout requires PCP1",
        ),
        (
            "P: TP8 x EP8 / D: TP4 x PCP2 x EP8",
            rf_pkg.SolveOptions(mode="disagg", max_chips=8, include_pairs=True),
            "none",
            "decode pool requires PCP1",
        ),
        (
            "TP16 x EP16",
            rf_pkg.SolveOptions(mode="mixed", max_chips=8, decode_topology="2x2x1"),
            "none",
            "pinned decode topology 2x2x1",
        ),
        (
            "TP2 x DP3",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4),
            "none",
            "no searched slice has that many",
        ),
        (
            "TP16 x EP16",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4),
            "none",
            "exceeding max_chips=4",
        ),
        (
            "P: TP8 x EP8 / D: TP8 x EP8",
            rf_pkg.SolveOptions(
                mode="disagg", max_chips=8, pd_ratio=(2, 2), include_pairs=True
            ),
            "none",
            "exceeding max_chips=8",
        ),
        (
            "P: TP8 x EP8 / D: TP8 x EP8",
            rf_pkg.SolveOptions(mode="disagg", max_chips=4, include_pairs=True),
            "none",
            "1P+1D",
        ),
        (
            "P: TP8 x EP8 / D: TP8 x EP8",
            rf_pkg.SolveOptions(
                mode="disagg",
                max_chips=32,
                pd_ratio=(2, 2),
                max_instances=3,
                include_pairs=True,
            ),
            "none",
            "exceeding max_instances=3",
        ),
        (
            "P: TP8 x EP8 / D: TP8 x EP8",
            rf_pkg.SolveOptions(
                mode="disagg", max_chips=32, max_instances=1, include_pairs=True
            ),
            "none",
            "exceeding max_instances=1",
        ),
        (
            "P: TP8 x EP8 / D: TP8 x EP8",
            rf_pkg.SolveOptions(mode="disagg", max_chips=8, include_pairs=False),
            "none",
            "pair candidates are off",
        ),
        (
            "TP8 x EP8",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4),
            "none",
            "enumerated, but no searched point",
        ),
    ],
)
def test_parse_layout_and_explain_rejection_diagnostics(
    layout_text: str,
    options: rf_pkg.SolveOptions,
    geom_variant: Literal["none", "gdn", "ep_gt_tp"],
    expected_sub: str,
) -> None:
    """Verify explain_layout_rejection names the exact failing physical rule."""
    geometry = load_locked_bundle("qwen3_5_397b_fp8.json").geometry
    if geom_variant == "gdn":
        geometry = replace(geometry, linear_v_heads=8, linear_k_heads=4)
    elif geom_variant == "ep_gt_tp":
        geometry = replace(
            geometry,
            num_heads=16,
            num_kv_heads=4,
            num_experts=12,
            layer_types=("full_attention",) * 4,
            num_layers=4,
        )
    topos = tuple(rf_pkg.TOPOLOGIES.values())
    reason = rf_pkg.explain_layout_rejection(
        geometry, rf_pkg.parse_layout(layout_text), topos, options
    )
    assert expected_sub in reason


@pytest.mark.parametrize(
    ("bad_layout", "expected_msg"),
    [
        ("", "empty layout text"),
        ("   ", "empty layout text"),
        ("TP8 x QP2", "unknown parallelism axis"),
        ("TP4 x TP2", "axis given twice"),
        ("TP0", "at least 1"),
        ("TPbad", "malformed parallelism axis token"),
        ("P: TP8 / D: TP8 / D: TP4", "requires two parts separated by '/'"),
        ("X: TP8 / D: TP8", "unrecognized pool prefix"),
        ("P: TP8 / X: TP8", "unrecognized pool prefix"),
        ("P: TP8", "needs a decode part"),
    ],
    ids=[
        "empty",
        "whitespace",
        "unknown_axis",
        "duplicate_axis",
        "zero_degree",
        "malformed_token",
        "three_parts",
        "bad_prefill_prefix",
        "bad_decode_prefix",
        "missing_decode_part",
    ],
)
def test_parse_layout_rejects_invalid_specs(
    bad_layout: str,
    expected_msg: str,
) -> None:
    """Verify parse_layout raises ValueError with specific messages on bad inputs."""
    with pytest.raises(ValueError, match=expected_msg):
        rf_pkg.parse_layout(bad_layout)


def test_strict_rank_ties_and_directions() -> None:
    """Verify strict_rank handles ties and both optimization directions."""
    assert (
        rf_pkg.strict_rank(10.0, [5.0, 10.0, 10.0, 20.0], lower_is_better=True)
        == _RANK_TWO
    )
    assert (
        rf_pkg.strict_rank(10.0, [5.0, 10.0, 15.0, 20.0], lower_is_better=False)
        == _RANK_THREE
    )
    assert rf_pkg.strict_rank(5.0, [5.0, 5.0], lower_is_better=True) == 1
    assert rf_pkg.strict_rank(20.0, [20.0, 20.0], lower_is_better=False) == 1


def test_parse_layout_valid_and_cli_reference_rejection(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Cover valid D:/P: parse_layout syntax and CLI --reference-layout diagnostics."""
    parsed_pd = rf_pkg.parse_layout("P: PP4 x EP1 / D: TP8 x EP8 x DCP2")
    assert parsed_pd["prefill"]["pp"] == _PP_FOUR
    assert parsed_pd["decode"]["tp"] == _TP_EIGHT
    assert parsed_pd["decode"]["kv_split"] == _KV_SPLIT_TWO
    parsed_d = rf_pkg.parse_layout("D: TP8 x EP8")
    assert "prefill" not in parsed_d
    assert parsed_d["decode"]["tp"] == _TP_EIGHT
    assert parsed_d["decode"]["ep"] == _TP_EIGHT

    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "solve",
                "--config",
                str(cfg_path),
                "--example-scenario",
                "chat-8k1k",
                "--mode",
                "mixed",
                "--max-chips",
                "4",
                "--concurrency",
                "1",
                "--reference-layout",
                "TP8 x QP2",
            ]
        )
    assert exc_info.value.code == _USAGE_EXIT_CODE
    capsys.readouterr()

    base_argv = [
        "solve",
        "--config",
        str(cfg_path),
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        "mixed",
        "--max-chips",
        "4",
        "--concurrency",
        "1",
        "--reference-layout",
        "TP4 x PCP2 x EP8",
    ]
    payload = run_cli_json(capsys, base_argv)
    assert isinstance(payload, dict)
    assert payload["reference"]["found"] is False
    assert "PCP1" in payload["reference"]["rejected_by"]

    assert cli.main(base_argv) == 0
    text_out = capsys.readouterr().out
    assert "not found" in text_out
    assert "PCP1" in text_out


def test_concurrency_top_k_never_crowns_slo_failing_points() -> None:
    """concurrency_top_k labels SLO-failing candidates as ruled_out, never frontier."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry, dtypes = bundle.geometry, bundle.dtypes
    base_scenario = rf_pkg.TrafficScenario(
        name="slo-split-probe",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(16,),
        kv_working_set_turns=1.0,
    )
    base_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        base_scenario,
        rf_pkg.SolveOptions(mode="mixed", max_chips=8),
    )
    tpots = sorted(point.est_tpot_ms for point in base_plan.candidates)
    assert len(tpots) >= _MIN_SYNTH_CANDIDATES
    mid_tpot = 0.5 * (tpots[0] + tpots[-1])

    mixed_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        replace(base_scenario, name="slo-split-mixed", tpot_slo_ms=mid_tpot),
        rf_pkg.SolveOptions(mode="mixed", max_chips=8),
    )
    mixed_payload = build_solve_payload(
        mixed_plan, chip=rf_pkg.CHIPS["tpu7x"], dtypes=dtypes
    )
    entries = mixed_payload["concurrency_top_k"]["16"]
    assert any(entry["point"]["slo_met"] for entry in entries)
    assert any(not entry["point"]["slo_met"] for entry in entries)
    for entry in entries:
        if not entry["point"]["slo_met"]:
            expected_role = entry["point"].get("slo_verdict", "ruled_out")
            assert entry["frontier_role"] == expected_role
        else:
            assert entry["frontier_role"] not in ("ruled_out", "undecided")

    impossible_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        replace(base_scenario, name="slo-split-none", tpot_slo_ms=0.001),
        rf_pkg.SolveOptions(mode="mixed", max_chips=4),
    )
    impossible_payload = build_solve_payload(
        impossible_plan, chip=rf_pkg.CHIPS["tpu7x"], dtypes=dtypes
    )
    impossible_entries = impossible_payload["concurrency_top_k"]["16"]
    assert impossible_entries
    assert all(entry["frontier_role"] == "ruled_out" for entry in impossible_entries)


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_bound_families_apply_speculative_accept_len(fixture_name: str) -> None:
    """Speculative decode bound families divide TPOT lower bound by accept_len."""
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    scenario = rf_pkg.TrafficScenario(
        name="spec-decode-bound-family",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.5,
        accept_len=3.0,
        think_time_s=None,
        concurrencies=(1, 16),
        kv_working_set_turns=1.0,
    )
    serving_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        scenario,
        rf_pkg.SolveOptions(mode="mixed", max_chips=8),
    )
    families_by_conc = rf_pkg.build_bound_families_by_concurrency(serving_plan)
    assert families_by_conc
    for entries in families_by_conc.values():
        assert entries
        prev_bound = 0.0
        for entry in entries:
            min_bound = entry["min_bound_tpot_ms"]
            assert min_bound is not None
            assert min_bound > 0.0
            expected_min = min(
                member["decode_floor"]["hard_floor_ms"] / 3.0
                for member in entry["members"]
            )
            assert min_bound == pytest.approx(expected_min)
            assert min_bound >= prev_bound - 1e-9
            prev_bound = min_bound
            for member in entry["members"]:
                est_tpot = member["est_tpot_ms"]
                assert isinstance(est_tpot, (int, float))
                assert min_bound <= est_tpot + 1e-6


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_pool_only_disagg_families_rank_roles_separately_and_render_clean_html(
    fixture_name: str,
) -> None:
    """Pool-only disagg ranks decode and prefill separately with clean HTML members."""
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    scenario = rf_pkg.TrafficScenario(
        name="pool-only-disagg",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(4,),
        kv_working_set_turns=1.0,
    )
    serving_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        scenario,
        rf_pkg.SolveOptions(mode="disagg", max_chips=8, include_pairs=False),
    )
    payload = build_solve_payload(
        serving_plan, chip=rf_pkg.CHIPS["tpu7x"], dtypes=dtypes
    )
    families = payload["bound_families_by_concurrency"]["4"]
    decode_entries = [entry for entry in families if entry["family"][0] == "decode"]
    prefill_entries = [entry for entry in families if entry["family"][0] == "prefill"]
    assert decode_entries
    assert prefill_entries
    assert families[: len(decode_entries)] == decode_entries
    assert [entry["rank"] for entry in decode_entries] == list(
        range(1, len(decode_entries) + 1)
    )
    assert [entry["rank"] for entry in prefill_entries] == list(
        range(1, len(prefill_entries) + 1)
    )
    for entry in decode_entries:
        assert entry["min_bound_tpot_ms"] is not None
        assert entry["min_bound_ttft_ms"] is None
    for entry in prefill_entries:
        assert entry["min_bound_tpot_ms"] is None
        assert entry["min_bound_ttft_ms"] is not None
    html = rf_pkg.render_html(payload)
    assert "{'role'" not in html
    assert "{&#x27;role&#x27;" not in html


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
@pytest.mark.parametrize("sort_by", ["throughput", "interactivity"])
def test_reference_layout_multi_ratio_disagg_and_sort_by(
    fixture_name: str,
    sort_by: Literal["throughput", "interactivity"],
) -> None:
    """Multi-ratio disagg reference ranking uses symmetric floor and peer count."""
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    topo_2x2x2 = rf_pkg.TOPOLOGIES["2x2x2"]
    scenario = rf_pkg.TrafficScenario(
        name="disagg-multi-ratio",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(_CONCURRENCY_FOUR,),
        kv_working_set_turns=1.0,
    )
    serving_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        scenario,
        rf_pkg.SolveOptions(
            mode="disagg",
            max_chips=24,
            topologies=(topo_2x2x2,),
            sort_by=sort_by,
            include_pairs=True,
        ),
    )
    assert serving_plan.candidates
    sample = serving_plan.candidates[0]
    assert sample.prefill_pool is not None
    prefill_label = rf_pkg.format_parallelism(asdict(sample.prefill_pool))
    decode_label = rf_pkg.format_parallelism(asdict(sample.decode_pool))
    layout_text = f"P: {prefill_label} / D: {decode_label}"
    report = rf_pkg.reference_layout_report(
        serving_plan,
        layout_text,
        "",
    )
    assert report["concurrency"] == _CONCURRENCY_FOUR
    _assert_reference_peer_ranks(
        serving_plan,
        report,
        (prefill_label, decode_label),
        sort_by=sort_by,
    )


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_top_k_one_preserves_reference_and_interactivity_roles(
    fixture_name: str,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --top-k 1 keeps families and valid reference layout, honoring --sort-by."""
    cfg_path = locked_config_path(fixture_name)
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    scenario = rf_pkg.build_example_scenario(
        "chat-8k1k",
        overrides=rf_pkg.ScenarioOverrides(concurrencies=(1, 4)),
    )
    full_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        scenario,
        rf_pkg.SolveOptions(mode="mixed", max_chips=8, sort_by="interactivity"),
    )
    full_families = rf_pkg.build_bound_families_by_concurrency(full_plan)
    ref_candidate = full_plan.candidates[-1]
    ref_layout = rf_pkg.format_parallelism(asdict(ref_candidate.decode_pool))
    payload = run_cli_json(
        capsys,
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "8",
            "--concurrency",
            "1,4",
            "--sort-by",
            "interactivity",
            "--top-k",
            "1",
            "--reference-layout",
            ref_layout,
        ],
    )
    assert isinstance(payload, dict)
    assert payload["reference"]["found"] is True
    assert payload["reference"]["concurrency"] in (1, 4)
    assert "launch" not in payload["reference"]
    assert len(payload["bound_families_by_concurrency"]["1"]) == len(full_families["1"])
    concurrency_top_k = payload["concurrency_top_k"]["1"]
    assert len(concurrency_top_k) == 1
    assert concurrency_top_k[0]["frontier_role"] == "max_interactivity"
    assert concurrency_top_k[0]["margin_vs_rank1_pct"] == 0.0

    text_exit_code = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "8",
            "--concurrency",
            "1,4",
            "--sort-by",
            "interactivity",
            "--top-k",
            "1",
            "--reference-layout",
            ref_layout,
        ]
    )
    assert text_exit_code == 0
    text_out = capsys.readouterr().out
    assert f"reference {ref_layout}: c=" in text_out


def test_per_concurrency_frontier_and_roles_computed_before_top_k() -> None:
    """Per-concurrency frontier and roles evaluate all candidates before top_k slice."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = make_scenario("conc-top-k-before-roles", concurrencies=(1, 16))
    base_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=_BUDGET_EIGHT_CHIPS),
    )
    points_by_concurrency: dict[int, list[rf_pkg.ParetoPoint]] = {}
    for point in base_plan.candidates:
        points_by_concurrency.setdefault(point.concurrency, []).append(point)
    synth_candidates: list[rf_pkg.ParetoPoint] = []
    synth_frontier: list[rf_pkg.ParetoPoint] = []
    equal_bound_ms = 10.0
    for concurrency in (1, 16):
        concurrency_points = points_by_concurrency[concurrency]
        assert len(concurrency_points) >= _MIN_SYNTH_CANDIDATES
        throughput_point = replace(
            concurrency_points[0],
            token_throughput_per_chip=500.0,
            est_interactivity_tok_s=10.0,
            bound_tpot_ms=equal_bound_ms,
            slo_met=True,
            slo_verdict="estimate_meets",
        )
        knee_point = replace(
            concurrency_points[1],
            token_throughput_per_chip=400.0,
            est_interactivity_tok_s=20.0,
            bound_tpot_ms=equal_bound_ms,
            slo_met=True,
            slo_verdict="estimate_meets",
        )
        interactivity_point = replace(
            concurrency_points[2],
            token_throughput_per_chip=200.0,
            est_interactivity_tok_s=100.0,
            bound_tpot_ms=equal_bound_ms,
            slo_met=True,
            slo_verdict="estimate_meets",
        )
        synth_candidates.extend((throughput_point, knee_point, interactivity_point))
        synth_frontier.extend((throughput_point, knee_point, interactivity_point))
    synth_plan = replace(
        base_plan,
        candidates=tuple(synth_candidates),
        frontier=tuple(synth_frontier),
        sort_by="throughput",
    )
    full_payload = build_solve_payload(synth_plan, chip=chip, top_k=None)
    top1_payload = build_solve_payload(synth_plan, chip=chip, top_k=1)
    top2_payload = build_solve_payload(synth_plan, chip=chip, top_k=2)

    assert len(top1_payload["frontier"]) == len(full_payload["frontier"])
    for concurrency_key in ("1", "16"):
        full_entries = full_payload["concurrency_top_k"][concurrency_key]
        assert [entry["frontier_role"] for entry in full_entries] == [
            "max_throughput",
            "balanced_knee",
            "max_interactivity",
        ]
        top1_entries = top1_payload["concurrency_top_k"][concurrency_key]
        assert len(top1_entries) == 1
        assert top1_entries == full_entries[:1]
        top2_entries = top2_payload["concurrency_top_k"][concurrency_key]
        assert len(top2_entries) == _TOP_K_TWO
        assert top2_entries == full_entries[:_TOP_K_TWO]
        assert top2_entries[1]["frontier_role"] == "balanced_knee"


_TOP_K_FIVE: int = 5


def test_top_layouts_bounded_top_k_preserves_fastest_and_min_bound_anchors() -> None:
    """Bounded top_k keeps fastest at slot -1 and injects min_tpot_bound."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    base_plan = rf_pkg.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        rf_pkg.CHIPS["tpu7x"],
        rf_pkg.TrafficScenario(
            name="anchor-collision",
            isl=2048,
            osl=256,
            prefix_hit_rate=0.0,
            accept_len=1.0,
            think_time_s=0.0,
            concurrencies=(16,),
            kv_working_set_turns=1.0,
        ),
        rf_pkg.SolveOptions(mode="mixed", max_chips=8),
    )
    assert len(base_plan.candidates) >= _TOP_K_FIVE
    base_pts = list(base_plan.candidates[:_TOP_K_FIVE])

    # Case 1: fastest sits at ranked[top_k - 1] (index 2 for top_k=3),
    # while index 4 has the lowest bound_tpot_ms -> min_tpot_bound replaces index 1.
    p0 = replace(
        base_pts[0],
        token_throughput_per_chip=500.0,
        est_interactivity_tok_s=50.0,
        bound_tpot_ms=10.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    p1 = replace(
        base_pts[1],
        token_throughput_per_chip=400.0,
        est_interactivity_tok_s=60.0,
        bound_tpot_ms=9.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    p2_fastest = replace(
        base_pts[2],
        token_throughput_per_chip=300.0,
        est_interactivity_tok_s=200.0,
        bound_tpot_ms=8.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    p3 = replace(
        base_pts[3],
        token_throughput_per_chip=200.0,
        est_interactivity_tok_s=70.0,
        bound_tpot_ms=7.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    p4_min_bound = replace(
        base_pts[4],
        token_throughput_per_chip=100.0,
        est_interactivity_tok_s=80.0,
        bound_tpot_ms=2.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    syn_plan = replace(
        base_plan,
        candidates=(p0, p1, p2_fastest, p3, p4_min_bound),
        frontier=(p0, p2_fastest),
        sort_by="throughput",
    )
    top3 = rf_pkg.top_layouts(syn_plan, top_k=_TOP_K_THREE)
    assert len(top3) == _TOP_K_THREE
    assert {pt.token_throughput_per_chip for pt in top3} == {500.0, 300.0, 100.0}
    roles = {
        pt.token_throughput_per_chip: role
        for pt, role, _ in rf_pkg.top_layout_roles(
            top3, syn_plan.frontier, sort_by="throughput"
        )
    }
    assert roles[500.0] == "max_throughput"
    assert roles[300.0] == "max_interactivity"
    assert roles[100.0] == "min_tpot_bound"

    # Case 2: both fastest (index 3) and min_tpot_bound (index 4) start outside top 3.
    p2_mid = replace(p2_fastest, est_interactivity_tok_s=65.0)
    p3_fastest = replace(p3, est_interactivity_tok_s=220.0)
    syn_both = replace(
        syn_plan,
        candidates=(p0, p1, p2_mid, p3_fastest, p4_min_bound),
        frontier=(p0, p3_fastest),
    )
    top3_both = rf_pkg.top_layouts(syn_both, top_k=_TOP_K_THREE)
    assert {pt.token_throughput_per_chip for pt in top3_both} == {500.0, 200.0, 100.0}
    roles_both = {
        pt.token_throughput_per_chip: role
        for pt, role, _ in rf_pkg.top_layout_roles(
            top3_both, syn_both.frontier, sort_by="throughput"
        )
    }
    assert roles_both[500.0] == "max_throughput"
    assert roles_both[200.0] == "max_interactivity"
    assert roles_both[100.0] == "min_tpot_bound"


_TIE_TPOT_BOUND_MS: float = 10.0
_LOW_BOUND_TTFT_MS: float = 20.0
_HIGH_BOUND_TTFT_MS: float = 80.0
_LOW_EST_TTFT_MS: float = 100.0
_HIGH_EST_TTFT_MS: float = 500.0
_FALLBACK_EST_TTFT_MS: float = 15.0
_SINGLE_FAMILY_COUNT: int = 1


def test_bound_family_tie_breaks_best_point_on_ttft_floor() -> None:
    """When TPOT floors tie, best_point picks lower bound_ttft_ms over est_ttft_ms."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    base_plan = rf_pkg.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        rf_pkg.CHIPS["tpu7x"],
        rf_pkg.TrafficScenario(
            name="ttft-tie-break",
            isl=2048,
            osl=256,
            prefix_hit_rate=0.0,
            accept_len=1.0,
            think_time_s=0.0,
            concurrencies=(16,),
            kv_working_set_turns=1.0,
        ),
        rf_pkg.SolveOptions(mode="mixed", max_chips=8),
    )
    assert base_plan.candidates
    base_pt = base_plan.candidates[0]

    pt_low_bound_ttft = replace(
        base_pt,
        bound_tpot_ms=_TIE_TPOT_BOUND_MS,
        envelope_tpot_ms=0.0,
        bound_ttft_ms=_LOW_BOUND_TTFT_MS,
        est_ttft_ms=_HIGH_EST_TTFT_MS,
        binding="hbm",
        token_throughput_per_chip=100.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    pt_low_est_ttft = replace(
        base_pt,
        bound_tpot_ms=_TIE_TPOT_BOUND_MS,
        envelope_tpot_ms=0.0,
        bound_ttft_ms=_HIGH_BOUND_TTFT_MS,
        est_ttft_ms=_LOW_EST_TTFT_MS,
        binding="matmul",
        token_throughput_per_chip=400.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    families = rf_pkg.build_bound_families_by_concurrency(
        replace(
            base_plan,
            candidates=(pt_low_est_ttft, pt_low_bound_ttft),
            frontier=(pt_low_est_ttft,),
        )
    )
    conc_families = families["16"]
    assert len(conc_families) == _SINGLE_FAMILY_COUNT
    assert conc_families[0]["binding"] == "hbm"
    assert conc_families[0]["min_bound_ttft_ms"] == pytest.approx(_LOW_BOUND_TTFT_MS)

    pt_fallback = replace(
        pt_low_est_ttft,
        bound_ttft_ms=0.0,
        est_ttft_ms=_FALLBACK_EST_TTFT_MS,
        binding="vector",
    )
    fallback_families = rf_pkg.build_bound_families_by_concurrency(
        replace(
            base_plan,
            candidates=(pt_low_bound_ttft, pt_fallback),
            frontier=(pt_fallback,),
        )
    )
    fallback_conc_families = fallback_families["16"]
    assert len(fallback_conc_families) == _SINGLE_FAMILY_COUNT
    assert fallback_conc_families[0]["binding"] == "vector"
    assert fallback_conc_families[0]["min_bound_ttft_ms"] == pytest.approx(
        _FALLBACK_EST_TTFT_MS
    )
