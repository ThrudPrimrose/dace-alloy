# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Main-memory bandwidth, measured by a parallel copy."""

import concurrent.futures
import time

import pytest

from alloy import machine


def test_threads_that_ask_at_once_share_one_bandwidth_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cache does not serialize a miss: each thread's own measurement would run against the others and read low."""
    measured = []

    def stream(threads: int, rounds: int = 3) -> float:
        measured.append(threads)
        time.sleep(0.05)
        return float(len(measured))

    monkeypatch.setattr(machine, "stream_bandwidth", stream)
    machine.measured_bandwidth.cache_clear()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        sut = list(pool.map(lambda unused: machine.memory_bandwidth().bytes_per_second, range(4)))
    machine.measured_bandwidth.cache_clear()

    assert sut == [1.0, 1.0, 1.0, 1.0]
    assert len(measured) == 1
