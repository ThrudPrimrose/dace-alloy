# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The front both tile backends share (softhiergen, tensixgen): a NumPy program's SDFG to tile nodes at the target's
tile width. Each backend then places the arrays and expands the tile nodes to its own rows; :func:`lower` is the one
entry point to both."""

import warnings
from typing import TYPE_CHECKING, Literal, overload

from dace.libraries.standard.nodes.merge_node import MergeLibraryNode
from dace.libraries.tileops.nodes import TileMaskGen
from dace.sdfg import SDFG
from dace.transformation.dataflow import MapFusionVertical, RedundantArray, RedundantSecondArray
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_cpu_multi_dim import VectorizeCPUMultiDim

if TYPE_CHECKING:
    from alloy.targets.tensix.lower.split import Program


class Unsupported(ValueError):
    """A program or node a tile backend does not lower; the message says why. Each backend's refusal is one."""


@overload
def lower(sdfg: SDFG, target: Literal["softhier"], scalars: dict[str, float] | None = None,
          name: str | None = None) -> str: ...  # fmt: skip
@overload
def lower(sdfg: SDFG, target: Literal["tensix"], scalars: dict[str, float] | None = None,
          name: str | None = None) -> "Program": ...  # fmt: skip
def lower(sdfg: SDFG, target: Literal["softhier", "tensix"], scalars: dict[str, float] | None = None,
          name: str | None = None) -> "str | Program":  # fmt: skip
    """Lower a specialized ``sdfg`` in place for a tile accelerator target.

    :param sdfg: Input SDFG with all size symbols specialized.
    :param target: Tile backend name (``"softhier"`` or ``"tensix"``).
    :param scalars: Optional scalar argument values (used by Tensix to fill scalar tiles).
    :param name: Optional program name override for Tensix (defaults to ``sdfg.name``).
    :return: Generated SoftHier C++ unit string or Tensix :class:`~alloy.targets.tensix.lower.split.Program`.
    :raises Unsupported: If the target backend cannot lower the SDFG.
    :raises ValueError: If ``target`` names no tile backend.
    """
    # The backends import this module for the front, so they are imported here, at the call
    if target == "softhier":
        from alloy.targets.softhier.lower import program

        return program.generate(sdfg)
    if target == "tensix":
        from alloy.targets.tensix.lower import gate

        return gate.lower(sdfg, scalars or {}, name)
    raise ValueError(f"unknown tile target {target!r}: expected 'softhier' or 'tensix'")


def front(sdfg: SDFG, width: int | tuple[int, ...], fuse_multiply_add: bool) -> None:
    """Run shared tile front-end passes (:func:`fuse` followed by :func:`vectorize`) on ``sdfg``.

    :param sdfg: Specialized SDFG to transform in place.
    :param width: Tile lane width (or tuple of per-dimension widths, innermost last).
    :param fuse_multiply_add: Whether to fuse multiply-add operations into ``TileFMA``.
    :raises Unsupported: If ``width`` does not evenly divide every elementwise extent.
    """
    # A specialized size becomes its value in every shape and range: the vectorizer then proves the tiles divide it,
    # where it would guard a symbol at run time outside every kernel
    sdfg.replace_dict({name: value for name, value in sdfg.constants.items() if name in sdfg.symbols})
    fuse(sdfg)
    try:
        vectorize(sdfg, width, fuse_multiply_add)
    except ValueError as error:  # a remainder tile would be masked, and no backend takes a masked tile
        raise Unsupported(f"the tile width {width} must divide every elementwise extent: {error}") from error
    # An extent below the width passes the vectorizer as one masked tile
    if any(isinstance(node, TileMaskGen) for node, _ in sdfg.all_nodes_recursive()):
        raise Unsupported(f"the tile width {width} must divide every elementwise extent: one would be a masked tile")


def fuse(sdfg: SDFG) -> None:
    """Expand ``numpy.where``, simplify (keeping dead-dataflow elimination off), and fuse elementwise maps in ``sdfg``.

    :param sdfg: SDFG to transform in place.
    """
    for node, state in list(sdfg.all_nodes_recursive()):
        if isinstance(node, MergeLibraryNode):
            node.implementation = "pure"
            node.expand(state)
    # The expansion's state joins its neighbors, so its map can fuse with theirs. Dead-dataflow elimination would drop
    # the copy that fills a rooted collective's output, which the collective writes on the root only
    sdfg.simplify(skip={"DeadDataflowElimination"})
    sdfg.apply_transformations_repeated(MapFusionVertical)
    sdfg.apply_transformations_repeated([RedundantArray, RedundantSecondArray])


def vectorize(sdfg: SDFG, width: int | tuple[int, ...], fuse_multiply_add: bool) -> None:
    """Lower elementwise maps in ``sdfg`` to tile maps of ``width`` lanes via ``VectorizeCPUMultiDim``.

    :param sdfg: SDFG to vectorize in place.
    :param width: Tile width or per-dimension widths (innermost last).
    :param fuse_multiply_add: Whether to form ``TileFMA`` nodes.
    :raises ValueError: If ``width`` does not divide an elementwise extent.
    """
    widths = width if isinstance(width, tuple) else (width,)
    config = VectorizeConfig(widths=widths, target_isa=ISA.SCALAR, assume_even=True,
                             fuse_multiply_add=fuse_multiply_add)  # fmt: skip
    # A program with nothing elementwise (copies, library nodes, collectives) is left untiled; DaCe warns about it
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="VectorizeMultiDim: tiled nothing", category=UserWarning)
        VectorizeCPUMultiDim(config).apply_pass(sdfg, {})
