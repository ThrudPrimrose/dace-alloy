# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the MI300A renamed-interface (Kestrel) causal benchmark harness."""

from __future__ import annotations

import pathlib
import sys

AGENTS = pathlib.Path(__file__).resolve().parents[1] / "agents"
sys.path.insert(0, str(AGENTS))  # agents/ is scripts, not an installed package (as in test_agents.py)

from kestrel import kestrel_check, kestrel_lookup

KESTREL_DIR = AGENTS / "kestrel"


def test_kestrel_reference_kernel_passes_contract() -> None:
    ref_code = (KESTREL_DIR / "ref_gemm.hip").read_text()
    ok, msg = kestrel_check.check_source(ref_code)
    assert ok, msg


def test_kestrel_contract_rejects_raw_mfma_and_missing_calls() -> None:
    raw_mfma = '#include "kestrel_tile.h"\nvoid f() { __builtin_amdgcn_mfma_f32_32x32x8f16(a,b,c,0,0,0); }\n'
    ok_raw, msg_raw = kestrel_check.check_source(raw_mfma)
    assert not ok_raw and "MFMA" in msg_raw

    scalar_only = '#include "kestrel_tile.h"\nvoid alloy_kernel() {}\n'
    ok_sc, msg_sc = kestrel_check.check_source(scalar_only)
    assert not ok_sc and "kestrel_stage_tile" in msg_sc


def test_kestrel_lookup_returns_blocking_wait_and_rejects_bad_swizzle() -> None:
    code_wait, out_wait = kestrel_lookup.answer_ask("wait", "xor8", "64x64")
    assert code_wait == 0
    assert "NEVER poll" in out_wait and "returns 1" in out_wait

    code_bad, out_bad = kestrel_lookup.answer_ask("mma", "linear", "64x64")
    assert code_bad == 1
    assert "infeasible (layout)" in out_bad and "xor8" in out_bad

    code_shape, out_shape = kestrel_lookup.answer_ask("copy", "xor8", "64x100")
    assert code_shape == 1
    assert "infeasible (shape)" in out_shape and "64x64" in out_shape
