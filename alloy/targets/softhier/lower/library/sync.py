# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Synchronization on SoftHier: DaCe's ``Sync`` node (a thread block is a cluster, the grid the mesh) and the waits for
the two asynchronous engines, iDMA and RedMulE. Each is one call. The nodes order by empty edges."""

from typing import ClassVar

import dace
from dace import library, nodes
from dace.libraries.standard.nodes.sync import Sync, SyncScope

from alloy.targets.softhier.lower.library.common import (
    COMPUTE_CORE,
    DMA_CORE,
    LoweringError,
    register,
    side_effect_tasklet,
)

IMPLEMENTATION = "SoftHier"

#: ``flex_intra_cluster_sync`` meets the cores of a cluster; ``flex_global_barrier_xy`` every core of the mesh.
SYNC_CODE = {SyncScope.BLOCK: "dsh_cluster_sync();", SyncScope.GRID: "dsh_global_barrier();"}


class EngineWait(nodes.LibraryNode):
    """The core that drives an asynchronous engine waits until the engine is done (``code``)."""

    implementations: ClassVar[dict[str, type]] = {}
    default_implementation = IMPLEMENTATION
    code: ClassVar[str]

    def has_side_effects(self, sdfg: dace.SDFG) -> bool:
        return True


@library.node
class DmaWait(EngineWait):
    """The DMA core waits until every transfer it issued has completed (``flex_dma_async_wait_all``)."""

    code = f"if ({DMA_CORE}) dsh_dma_wait();"


@library.node
class RedmuleWait(EngineWait):
    """The compute core waits until RedMulE has finished its product (``flex_redmule_wait``)."""

    code = f"if ({COMPUTE_CORE}) dsh_redmule_wait();"


def barrier(node: Sync, state: dace.SDFGState, sdfg: dace.SDFG) -> nodes.Tasklet:
    if node.scope not in SYNC_CODE:
        raise LoweringError(f"{node.label}: SoftHier has cluster (BLOCK) and mesh (GRID) barriers only")
    return side_effect_tasklet(state, node.label, SYNC_CODE[node.scope])


def wait(node: EngineWait, state: dace.SDFGState, sdfg: dace.SDFG) -> nodes.Tasklet:
    return side_effect_tasklet(state, node.label, node.code)


register(Sync, IMPLEMENTATION, barrier)
for node_type in (DmaWait, RedmuleWait):
    register(node_type, IMPLEMENTATION, wait)
