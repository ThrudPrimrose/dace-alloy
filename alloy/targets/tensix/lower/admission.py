# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What a Tensix program must be before its kernels are written. The kernels hold one tile body, one matrix product or
one collective over whole float32 arrays, so everything else in the SDFG is refused by name: the kernels would leave it
out."""

import math
from typing import cast

import dace
import sympy
from dace import symbolic
from dace.libraries.standard.nodes import Reduce
from dace.libraries.tileops.nodes import MaskedCopyLibraryNode
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.subsets import Range, Subset

from alloy.targets.tensix.lower.backend import Refused

#: The element types whose every value float32, the host's type, holds.
HELD = (dace.float32, dace.float16)
#: The start value a tile body's fold leaves out, by its operation: the host and the kernels start from the first tile.
NEUTRAL = {"add": 0.0, "max": -math.inf}
#: The vectorizer's run-time check that the tiles divide a symbolic size.
RANGE_CHECK = "tile_range_check"


def refuse_control_flow(sdfg: dace.SDFG) -> None:
    """Refuse loops, branches and conditional edges: a kernel runs its body once per tile."""
    for nested in sdfg.all_sdfgs_recursive():
        for block in nested.nodes():
            if not isinstance(block, dace.SDFGState):
                raise Refused(f"{block.label}: a {type(block).__name__} has no Tensix lowering")
        for edge in nested.edges():
            if not edge.data.is_unconditional():
                raise Refused(f"{edge.src.label} -> {edge.dst.label}: a condition has no Tensix lowering")


def plain_copies(sdfg: dace.SDFG) -> list[tuple[dace.SDFGState, MultiConnectorEdge[dace.Memlet]]]:
    """Every copy written as a memlet from one array to another, with its state."""
    return [
        (state, edge)
        for nested in sdfg.all_sdfgs_recursive()
        for state in nested.states()
        for edge in state.edges()
        if isinstance(edge.src, nodes.AccessNode)
        and isinstance(edge.dst, nodes.AccessNode)
        and not edge.data.is_empty()
    ]


def refuse_plain_copies(sdfg: dace.SDFG, beside: nodes.Node) -> None:
    """Refuse a copy between two arrays, which a kernel written for ``beside`` alone leaves out."""
    for _, edge in plain_copies(sdfg):
        raise Refused(f"{edge.src} -> {edge.dst}: a copy beside {beside.label}")


def whole_array(sdfg: dace.SDFG, name: str, subset: object) -> bool:
    return bool(subset == Range.from_array(sdfg.arrays[name]))


def operand(state: dace.SDFGState, edge: MultiConnectorEdge[dace.Memlet], read: bool) -> str:
    """The array a library node outside every map reads or writes whole through ``edge``."""
    sdfg, end = state.sdfg, edge.src if read else edge.dst
    subset = edge.data.get_src_subset(edge, state) if read else edge.data.get_dst_subset(edge, state)
    node = edge.dst if read else edge.src
    if not isinstance(end, nodes.AccessNode) or sdfg.arrays[end.data].transient:
        raise Refused(f"{node.label}: {end} is not an array of the program")
    if not whole_array(sdfg, end.data, subset):
        raise Refused(f"{node.label}: {end.data}[{subset}] is not the whole array")
    if sdfg.arrays[end.data].dtype not in HELD:
        raise Refused(f"{node.label}: {end.data} is {sdfg.arrays[end.data].dtype}, the host moves float32 tiles")
    return str(end.data)


def relays(tasklet: nodes.Tasklet) -> bool:
    """Whether ``tasklet`` hands its one input on unchanged."""
    if len(tasklet.in_connectors) != 1 or len(tasklet.out_connectors) != 1:
        return False
    (given,), (made,) = tasklet.in_connectors, tasklet.out_connectors
    return bool(tasklet.code.as_string.strip(" ;\n") == f"{made} = {given}")


def constant_of(tasklet: nodes.Tasklet) -> float | None:
    """The number ``tasklet`` writes, None when it does anything else."""
    if tasklet.in_connectors or len(tasklet.out_connectors) != 1:
        return None
    (made,) = tasklet.out_connectors
    target, _, value = tasklet.code.as_string.strip(" ;\n").partition("=")
    try:
        return float(value) if target.strip() == made else None
    except ValueError:
        return None


def enclosing(state: dace.SDFGState) -> list[nodes.Node]:
    """The nested SDFGs and map entries around ``state``."""
    found: list[nodes.Node] = []
    sdfg = state.sdfg
    while sdfg.parent_nsdfg_node is not None:  # pyright: ignore[reportUnnecessaryComparison] -- DaCe types it without None
        node, outer = sdfg.parent_nsdfg_node, sdfg.parent
        found.append(node)
        entry = outer.entry_node(node)
        while entry is not None:
            found.append(entry)
            entry = outer.entry_node(entry)
        sdfg = outer.sdfg
    return found


def starts_fold(node: nodes.Node, fold: str) -> bool:
    """Whether ``node`` writes the start value the fold ``fold`` leaves out."""
    return bool(fold) and isinstance(node, nodes.Tasklet) and constant_of(node) == NEUTRAL[fold]


def refuse_copies_beside(sdfg: dace.SDFG, state: dace.SDFGState, node: Reduce | None) -> None:
    """Refuse a copy between two arrays that is not part of the tile body in ``state`` or of its fold."""
    for holder, edge in plain_copies(sdfg):
        if node is None and holder is state:
            continue  # the body reads its scalars so
        ends = (holder.sdfg.arrays[edge.src.data], holder.sdfg.arrays[edge.dst.data])
        # a fold's running value moves through a private copy of one element
        if edge.data.num_elements() != 1 or not any(desc.transient for desc in ends):
            raise Refused(f"{edge.src} -> {edge.dst}: a copy beside the tile body")


def refuse_other_work(sdfg: dace.SDFG, state: dace.SDFGState, node: Reduce | None, fold: str) -> None:
    """Refuse every computation beside the tile body in ``state``, or beside the whole-array reduction ``node``.
    ``fold`` is the operation a reduction folds with, empty for a map."""
    known = [node, *enclosing(state)]
    beside = [
        (other, holder)
        for other, holder in sdfg.all_nodes_recursive()
        if isinstance(other, nodes.CodeNode | nodes.MapEntry)
        and not any(other is n for n in known)
        and (node is not None or holder is not state)  # body_of takes the body itself node by node
    ]
    for other, _ in beside:
        checks_range = other.label == RANGE_CHECK and not other.out_connectors
        relayed = node is not None and isinstance(other, nodes.Tasklet) and relays(other)
        if not (checks_range or relayed or starts_fold(other, fold)):
            raise Refused(f"{other.label}: a computation beside the tile body")
    refuse_copies_beside(sdfg, state, node)
    started = any(starts_fold(other, fold) and holder.sdfg is sdfg for other, holder in beside)
    if fold and node is None and not started:
        raise Refused(f"{sdfg.name}: a reduction onto its output's old value has no lowering")


def moved(state: dace.SDFGState) -> list[tuple[str, Subset | None]]:
    """Each array of the program the tile body loads or stores, with the tile's subset."""
    found: list[tuple[str, Subset | None]] = []
    for copy in state.nodes():
        if not isinstance(copy, MaskedCopyLibraryNode):
            continue
        for edge in state.all_edges(copy):
            end = edge.src if edge.dst is copy else edge.dst
            if isinstance(end, nodes.AccessNode) and not state.sdfg.arrays[end.data].transient:
                found.append((str(end.data), edge.data.subset))
    return found


def refuse_partial_tiles(state: dace.SDFGState, lanes: int) -> None:
    """Refuse a tile body that does not run once for every tile of each array it loads or stores: the host hands the
    kernels every tile."""
    extent, step = sympy.Integer(1), sympy.Integer(1)
    moving: set[str] = set()
    for entry in (node for node in enclosing(state) if isinstance(node, nodes.MapEntry)):
        for name, bounds in zip(entry.map.params, entry.map.range.ranges, strict=True):
            begin, end, stride = (cast("sympy.Expr", sympy.sympify(bound)) for bound in bounds)
            length = end - begin + 1
            extent, step = extent * length, step * stride
            if symbolic.equal(length, stride) is not True:
                moving.add(name)
    if symbolic.equal(step, sympy.Integer(lanes)) is not True:
        raise Refused(f"{state.label}: the tile body steps by {step} elements, not by one tile of {lanes}")
    for array, subset in moved(state):
        size = state.sdfg.arrays[array].total_size
        if symbolic.equal(extent, size) is not True or not moving <= outer_names(state, subset):
            raise Refused(f"{array}: the tile body covers {extent} of its {size} elements, not each once")


def outer_names(state: dace.SDFGState, subset: Subset | None) -> set[str]:
    """The names in ``subset`` as the outermost SDFG spells them."""
    names, sdfg = set[str]() if subset is None else {str(s) for s in subset.free_symbols}, state.sdfg
    while sdfg.parent_nsdfg_node is not None:  # pyright: ignore[reportUnnecessaryComparison] -- DaCe types it without None
        mapping = sdfg.parent_nsdfg_node.symbol_mapping
        names = {str(s) for n in names for s in symbolic.pystr_to_symbolic(mapping.get(n, n)).free_symbols} | names
        sdfg = sdfg.parent.sdfg
    return names


def refuse_partial_reduction(node: Reduce, state: dace.SDFGState, inputs: list[str]) -> None:
    """Refuse a whole-array ``Reduce`` that does not read all of the program's one input."""
    (edge,) = state.in_edges(node)
    if [operand(state, edge, read=True)] != inputs:
        raise Refused(f"{node.label}: it reduces {edge.data.data}, not the program's input {', '.join(inputs)}")
