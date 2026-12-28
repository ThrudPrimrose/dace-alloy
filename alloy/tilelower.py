# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The entry point of both tile backends. :func:`lower` turns an SDFG into code for SoftHier or Tensix.

:func:`front` runs first. It turns a NumPy program into tile nodes of the target's width. The backend
(:mod:`alloy.targets.softhier.lower` or :mod:`alloy.targets.tensix.lower`) then places the arrays and expands the nodes.
"""

import math
import numbers
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, overload

from alloy.flavour import extended_only

extended_only("alloy.tilelower")

from dace import dtypes, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes import Reduce
from dace.libraries.standard.nodes.merge_node import MergeLibraryNode
from dace.libraries.tileops.nodes import TileMaskGen
from dace.sdfg import SDFG, SDFGState, nodes
from dace.transformation.dataflow import MapFusionVertical, RedundantArray, RedundantSecondArray
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

if TYPE_CHECKING:
    from alloy.targets.tensix.lower.split import Program


class Unsupported(ValueError):
    """A backend cannot lower this program or node. The message says why."""


#: The property values of DaCe's whole-array nodes that both backends compute. Any other value is refused by name, as
#: the generated code would ignore it.
PRODUCT = {"alpha": 1, "beta": 0, "transA": False, "transB": False, "alpha_input": False, "beta_input": False,
           "a_split": 0, "b_split": 0, "c_split": 0, "accumulator_type": None}  # fmt: skip
SCAN = {"exclusive": False, "chains": 1, "stride": 1, "segments": 1}
COLLECTIVE = {"fcomm": None, "nonblocking": False}
#: The connectors a collective may have: ``_comm`` and ``_grid`` name other ranks than the whole mesh, ``_request`` a
#: nonblocking call.
COLLECTIVE_CONNECTORS = frozenset({"_inbuffer", "_outbuffer", "_root"})


def require(node: nodes.LibraryNode, supported: Mapping[str, object], refusal: type[Unsupported]) -> None:
    """Raises ``refusal`` for the first property of ``node`` that does not hold its ``supported`` value. A name that
    the node's class does not have is skipped (``MatMul`` has fewer than ``Gemm``)."""
    for prop, value in node.properties():  # pyright: ignore[reportAttributeAccessIssue] -- make_properties adds it
        if prop.attr_name in supported and value != supported[prop.attr_name]:
            raise refusal(f"{node.label}: {prop.attr_name} = {value} has no lowering, only {supported[prop.attr_name]}")


def require_collective(node: nodes.LibraryNode, refusal: type[Unsupported]) -> None:
    """Raises ``refusal`` unless the collective ``node`` blocks and runs over every rank."""
    require(node, COLLECTIVE, refusal)
    if extra := sorted({*node.in_connectors, *node.out_connectors} - COLLECTIVE_CONNECTORS):
        raise refusal(f"{node.label}: a collective with {', '.join(extra)} has no lowering")


def require_neutral_start(node: Reduce, dtype: dtypes.typeclass, refusal: type[Unsupported]) -> None:
    """Raises ``refusal`` unless the reduction ``node`` starts from its operation's identity. Without one it folds onto
    its output, and any other start value (``numpy.max(x, initial=5)``) is part of the result."""
    if node.identity is None:
        raise refusal(f"{node.label}: a reduction onto its output's old value has no lowering")
    # an integer stays exact: through float the int64 maximum is 2^63
    start = node.identity if isinstance(node.identity, numbers.Integral) else float(node.identity)
    reduction = detect_reduction_type(node.wcr)
    neutral = None if reduction is None else dtypes.reduction_identity(dtype, reduction)
    # an infinity of the identity's sign is as neutral as the type's extreme value
    if neutral is None or (start != neutral and not (math.isinf(start) and start * neutral > 0)):
        raise refusal(f"{node.label}: a reduction from the start value {node.identity} has no lowering")


@overload
def lower(sdfg: SDFG, target: Literal["softhier"]) -> str: ...
@overload
def lower(sdfg: SDFG, target: Literal["tensix"], scalars: dict[str, float] | None = None,
          name: str | None = None) -> "Program": ...  # fmt: skip
def lower(sdfg: SDFG, target: Literal["softhier", "tensix"], scalars: dict[str, float] | None = None,
          name: str | None = None) -> "str | Program":  # fmt: skip
    """Lower a specialized ``sdfg`` in place for a tile accelerator target.

    :param sdfg: Input SDFG with all size symbols specialized.
    :param target: Tile backend name (``"softhier"`` or ``"tensix"``).
    :param scalars: Tensix only: the scalar arguments' values, which its fill tiles hold.
    :param name: Tensix only: the program's name (defaults to ``sdfg.name``).
    :return: Generated SoftHier C++ unit string or Tensix :class:`~alloy.targets.tensix.lower.split.Program`.
    :raises Unsupported: If the target backend cannot lower the SDFG.
    :raises ValueError: If ``target`` names no tile backend, or a SoftHier call passes a Tensix argument.
    """
    refuse_accumulation(sdfg)
    # The backends import this module for the front, so they are imported here, at the call
    if target == "softhier":
        if scalars is not None or name is not None:
            raise ValueError("SoftHier takes scalars with the program's inputs (program.write_folder), and no name")
        from alloy.targets.softhier.lower import program

        return program.generate(sdfg)
    if target == "tensix":
        from alloy.targets.tensix.lower import gate

        return gate.lower(sdfg, scalars or {}, name)
    raise ValueError(f"unknown tile target {target!r}: expected 'softhier' or 'tensix'")


def refuse_accumulation(sdfg: SDFG) -> None:
    """Refuse a library node that adds to its output's old value: both backends compute the node and store its result.

    :raises Unsupported: For the first such node.
    """
    for node, state in sdfg.all_nodes_recursive():
        if not isinstance(node, nodes.LibraryNode) or not isinstance(state, SDFGState):
            continue
        for edge in state.out_edges(node):
            if any(step.data.wcr is not None for step in state.memlet_path(edge)):
                raise Unsupported(f"{node.label}: accumulating into {edge.data.data} has no lowering")


def front(sdfg: SDFG, width: int | tuple[int, ...], fuse_multiply_add: bool) -> None:
    """Run shared tile front-end passes (:func:`fuse` followed by :func:`vectorize`) on ``sdfg``.

    :param sdfg: Specialized SDFG to transform in place.
    :param width: Tile lane width (or tuple of per-dimension widths, innermost last).
    :param fuse_multiply_add: Whether to fuse multiply-add operations into ``TileFMA``.
    :raises Unsupported: If the vectorizer refuses ``width``: it must divide every elementwise extent.
    """
    # A specialized size becomes its value in every shape and range: the vectorizer then proves the tiles divide it,
    # where it would guard a symbol at run time outside every kernel
    sdfg.replace_dict({name: value for name, value in sdfg.constants.items() if name in sdfg.symbols})
    fuse(sdfg)
    refuse_short_maps(sdfg, width)
    try:
        vectorize(sdfg, width, fuse_multiply_add)
    except ValueError as error:  # among others a remainder tile, which would be masked: no backend takes one
        raise Unsupported(f"DaCe's vectorizer refuses the tile width {width}: {error}") from error
    if any(isinstance(node, TileMaskGen) for node, _ in sdfg.all_nodes_recursive()):
        raise Unsupported(f"the tile width {width} must divide every elementwise extent: one would be a masked tile")


def refuse_short_maps(sdfg: SDFG, width: int | tuple[int, ...]) -> None:
    """Refuse an elementwise map with an extent below its tile width: the vectorizer leaves it scalar, without an error.

    :raises Unsupported: For the first such map.
    """
    widths = width if isinstance(width, tuple) else (width,)
    for node, state in sdfg.all_nodes_recursive():
        if not isinstance(node, nodes.MapEntry) or not isinstance(state, SDFGState):
            continue
        body = [inner for inner in state.scope_children()[node] if isinstance(inner, nodes.CodeNode | nodes.MapEntry)]
        if not body or not all(isinstance(inner, nodes.Tasklet) for inner in body):
            continue  # library nodes and inner maps: a loop over clusters or blocks takes no tile
        extents = node.map.range.size_exact()
        for extent, lanes in zip(reversed(extents), reversed(widths), strict=False):
            if symbolic.simplify(extent < lanes) == True:
                raise Unsupported(
                    f"the tile width {width} must divide every elementwise extent: {node.label} has {extent}"
                )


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
