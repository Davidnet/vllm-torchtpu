# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Unit tests for Mamba state gather and scatter helpers in mamba_utils."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.layers.core.mamba_utils import (
    gather_active_mamba_states,
    scatter_mamba_states,
)


def _numpy_gather(
    cache: np.ndarray,
    safe_slots: np.ndarray,
    should_read: np.ndarray,
    num_active: int,
) -> np.ndarray:
    k_cap = safe_slots.shape[0]
    out = np.zeros((k_cap, *cache.shape[1:]), dtype=np.float32)
    bound = max(0, min(num_active, k_cap))
    for i in range(bound):
        if should_read[i]:
            out[i] = cache[int(safe_slots[i])].astype(np.float32)
    return out


def _numpy_scatter(
    cache: np.ndarray,
    state_indices: np.ndarray,
    valid_mask: np.ndarray,
    updates: np.ndarray,
    num_active: int | None,
) -> np.ndarray:
    out = cache.copy()
    num_slots = cache.shape[0]
    k_cap = updates.shape[0]
    bound = k_cap if num_active is None else max(0, min(num_active, k_cap))
    for i in range(bound):
        slot = int(state_indices[i])
        if valid_mask[i] and 0 <= slot < num_slots:
            out[slot] = updates[i]
    return out


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("num_active_val", [0, 1, 4, 12, 16])
def test_gather_active_mamba_states_matches_numpy_oracle(dtype, num_active_val):
    rng = np.random.default_rng(42 + num_active_val)
    num_slots, k_cap = 32, 16
    cache = jnp.asarray(rng.standard_normal((num_slots, 4, 8, 16)), dtype=dtype)
    perm = rng.permutation(num_slots)[:k_cap].astype(np.int32)
    # Mark inactive entries with should_read=False and pre-clipped dummy slot 0.
    should_read_np = rng.random(k_cap) > 0.3
    if num_active_val == 0:
        should_read_np[:] = False
    safe_slots_np = np.where(should_read_np, perm, 0).astype(np.int32)

    ref = _numpy_gather(
        np.asarray(cache), safe_slots_np, should_read_np, num_active_val
    )
    got = np.asarray(
        jax.jit(gather_active_mamba_states)(
            cache,
            jnp.asarray(safe_slots_np, dtype=jnp.int32),
            jnp.asarray(should_read_np, dtype=jnp.bool_),
            num_active=jnp.int32(num_active_val),
        )
    )
    assert got.dtype == np.float32
    assert np.array_equal(got, ref)
    for i in range(k_cap):
        if i >= num_active_val or not should_read_np[i]:
            assert np.all(got[i] == 0.0)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("num_active_val", [None, 0, 1, 5, 16])
def test_scatter_mamba_states_matches_numpy_oracle_and_protects_bounds(
    dtype, num_active_val
):
    seed = 199 if num_active_val is None else 100 + num_active_val
    rng = np.random.default_rng(seed)
    num_slots, k_cap = 32, 16
    cache = jnp.asarray(rng.standard_normal((num_slots, 4, 8, 16)), dtype=dtype)
    updates = jnp.asarray(rng.standard_normal((k_cap, 4, 8, 16)), dtype=jnp.float32)

    # Draw distinct live slots from 1..num_slots-2 so both slot 0 and the last
    # slot (num_slots-1) stay untargeted; inject PAD_SLOT_ID (-1), OOB, and
    # valid_mask=False entries pointing at slot 0 and num_slots-1.
    live_slots = rng.choice(
        np.arange(1, num_slots - 1), size=k_cap, replace=False
    ).astype(np.int32)
    valid_mask_np = np.ones(k_cap, dtype=bool)
    live_slots[2] = -1  # PAD_SLOT_ID (must not wrap to num_slots - 1)
    live_slots[5] = num_slots + 3  # OOB
    live_slots[7] = 0
    valid_mask_np[7] = False
    live_slots[10] = num_slots - 1
    valid_mask_np[10] = False

    ref = _numpy_scatter(
        np.asarray(cache),
        live_slots,
        valid_mask_np,
        np.asarray(updates.astype(dtype)),
        num_active_val,
    )
    got = np.asarray(
        jax.jit(scatter_mamba_states)(
            cache,
            jnp.asarray(live_slots, dtype=jnp.int32),
            jnp.asarray(valid_mask_np, dtype=jnp.bool_),
            updates,
            num_active=None if num_active_val is None else jnp.int32(num_active_val),
        )
    )
    assert got.dtype == np.asarray(cache).dtype
    assert np.array_equal(got, ref)
    # Neither slot 0 nor the last slot (num_slots - 1) may be overwritten.
    assert np.array_equal(got[0], np.asarray(cache)[0])
    assert np.array_equal(got[num_slots - 1], np.asarray(cache)[num_slots - 1])
