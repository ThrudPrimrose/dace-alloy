# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The SoftHier v1 architecture the lowering generates for: the fields it reads of ``softhier.toml``'s
``[target.config]``, the configuration Alloy's checked SoftHier rows ran on. The image's SDK carries the matching
``flex_cluster_arch.h``, and :func:`alloy.targets.softhier.isa.arch` writes the simulator's architecture file.
"""

from dataclasses import dataclass, fields

from alloy.targets.softhier import isa


@dataclass(frozen=True, slots=True)
class Arch:
    """Field names are the attribute names of the simulator's ``FlexClusterArch``."""

    num_cluster_x: int
    num_cluster_y: int
    cluster_tcdm_size: int
    hbm_start_base: int
    hbm_node_addr_space: int
    #: HBM channels on the west, north, east and south edge.
    hbm_chan_placement: list[int]
    instruction_mem_base: int
    instruction_mem_size: int

    @property
    def num_clusters(self) -> int:
        return self.num_cluster_x * self.num_cluster_y


#: The configuration the image's SDK header was generated for.
V1 = Arch(**{field.name: isa.config()[field.name] for field in fields(Arch)})


def node_bases() -> list[tuple[str, int]]:
    """The HBM nodes of the model in ``hbm_chan_placement`` order (west, north, east, south): one node per cluster row
    or column on an edge with channels, each with its base address."""
    nodes: list[tuple[str, int]] = []
    base = V1.hbm_start_base
    for edge, channels, count in zip(
        ("west", "north", "east", "south"),
        V1.hbm_chan_placement,
        (V1.num_cluster_y, V1.num_cluster_x, V1.num_cluster_y, V1.num_cluster_x),
        strict=True,
    ):
        if channels:
            nodes.extend((f"{edge}{node}", base + node * V1.hbm_node_addr_space) for node in range(count))
        base += count * V1.hbm_node_addr_space
    return nodes
