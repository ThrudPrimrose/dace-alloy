# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The remote level of the abstract machine: another core's, block's, or cluster's scratchpad, reached over the network
on chip. SoftHier and Tensix answer copies and collectives from rows that ran on GVSoC and ttsim; the other targets
say why they cannot and how instead."""

import pytest

from alloy.isa.ask import Feasible, Infeasible, Operand, Request, Why, ask, parsed_request


def remote(target: str, op: str, dtype: str, shape: tuple[int, ...], into_peer: bool = True) -> Request:
    here, peer = Operand("shared", dtype, shape), Operand("remote", dtype, shape)
    src, dst = (here, peer) if into_peer else (peer, here)
    return Request(target, op, {"src": src, "dst": dst})


@pytest.mark.parametrize(
    ("request_", "unit", "call"),
    [
        (remote("softhier", "copy", "f16", (4096,)), "idma", "alloy_copy_1d(remote_cid(cid, offset), local(offset), 8192)"),
        (remote("softhier", "copy", "f32", (1024,), False), "idma", "alloy_copy_1d(local(offset), remote_cid(cid, offset), 4096)"),
        (remote("softhier", "broadcast", "f16", (4096,)), "idma", "alloy_broadcast_noc(dst_offset, src_offset, 8192, 0, 0)"),
        (remote("softhier", "reduce_add", "f16", (4096,), False), "idma", "alloy_reduce_add_noc(dst_offset, src_offset, 4096, 0, 0)"),
        (remote("tensix", "copy", "f32", (64, 32)), "noc", "noc_async_write(get_read_ptr(cb), dst, bytes)"),
        (remote("tensix", "broadcast", "bf16", (32, 32)), "noc", "noc_async_write_multicast(get_read_ptr(cb), dst, bytes, cores)"),
    ],
)  # fmt: skip
def test_a_network_move_is_answered_from_a_row_that_ran(request_: Request, unit: str, call: str) -> None:
    sut = ask(request_)

    assert isinstance(sut, Feasible), sut
    assert (sut.unit, sut.check.status) == (unit, "run")
    assert call in [step.spelling for step in sut.steps]
    assert sut.completion is not None


@pytest.mark.parametrize(
    ("request_", "why", "said"),
    [
        # Reproducer (12-04): GVSoC's iDMA max reduction starts from 0, so all-negative elements came back 0
        (remote("softhier", "reduce_max", "f16", (64,), False), Why.NO_ROW, "starts from 0"),
        (remote("softhier", "reduce_add", "f32", (64,), False), Why.ELEMENT_TYPE, "f16"),
        (remote("softhier", "copy", "f16", (64, 64)), Why.SHAPE, None),
        (remote("tensix", "reduce_add", "f32", (32, 32), False), Why.NO_ROW, "add_tiles"),
        (remote("tensix", "copy", "f32", (32, 32), False), Why.NOT_COVERED, "noc_async_read"),
        (remote("sm90", "copy", "f16", (64, 64)), Why.SPACE, "map_shared_rank"),
        (remote("gfx942", "copy", "f16", (64, 64)), Why.SPACE, "global memory"),
        (remote("avx512", "copy", "f32", (16,)), Why.SPACE, "global memory"),
    ],
)  # fmt: skip
def test_a_network_move_without_a_checked_row_says_why_and_how_instead(
    request_: Request, why: Why, said: str | None
) -> None:
    if request_.op == "copy" and request_.target == "softhier":  # a block of a larger matrix, not the whole operand
        request_ = Request("softhier", "copy", {"src": Operand("shared", "f16", (32, 64)),
                                                "dst": Operand("remote", "f16", (64, 64))})  # fmt: skip
    sut = ask(request_)

    assert isinstance(sut, Infeasible), sut
    assert sut.why == why
    if said is not None:
        assert said in sut.reason + sut.fix


@pytest.mark.parametrize(("target", "word"), [("sm90", "dsmem"), ("tensix", "remote_l1"), ("softhier", "remote_tcdm")])
def test_each_target_names_the_remote_level_in_its_own_words(target: str, word: str) -> None:
    sut = parsed_request(target, f"copy src=shared:f16:64 dst={word}:f16:64")

    assert sut.operands["dst"].space == "remote"
