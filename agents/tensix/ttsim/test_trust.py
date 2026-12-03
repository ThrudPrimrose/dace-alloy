# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ttsim trust check's own logic (no simulator): python -m pytest -x agents/tensix/ttsim/test_trust.py"""

import pathlib

import trust

AGENTS = pathlib.Path(__file__).resolve().parent.parent / "agents"


def test_every_card_verdict_names_a_kernel_folder_in_the_repo() -> None:
    missing = [rel for rel in trust.CARD if not (AGENTS / rel).is_dir()]
    assert missing == []


def test_the_card_record_holds_both_correct_and_wrong_kernels() -> None:
    oks = [card["ok"] for card in trust.CARD.values()]
    assert oks.count(True) >= 30 and oks.count(False) >= 20


def test_a_compute_kernel_gets_one_mutant_per_operator_it_uses() -> None:
    source = "add_binary_tile(0, 1, 0);\ntile_regs_wait();\npack_tile(t * 2, 16);\ncopy_tile(1, t, 1);\n"
    sut = trust.mutate(source)
    assert sorted(sut) == ["add2sub", "nowait", "operand", "packdst"]
    assert "sub_binary_tile(0, 1, 0)" in sut["add2sub"]
    assert "pack_tile((t * 2) + 1, 16)" in sut["packdst"]
    assert "tile_regs_wait" not in sut["nowait"]


def test_errors_agree_within_a_factor_of_two_or_below_rounding_noise() -> None:
    assert trust.close(0.0017301, 0.0017304)
    assert trust.close(1.4e-7, 2.4e-7)
    assert not trust.close(1.04, 33484.0)
    assert not trust.close(1e-3, 3e-3)
