# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unified abstract machine ISA query engine.

A :class:`Request` specifies a target, operation, and operands (memory space, element type, shape, layout, swizzle).
:func:`ask` returns :class:`Feasible` (one or more instructions), :class:`Infeasible` (with reason and nearest
supported requests), or :class:`Invalid` (malformed on every target), backed by the vector tables, math kernels,
SIMT rows, Tensix rows, and tile plans.

    python -m alloy.isa ask sm90 mma --a shared:f16:64x64:row_major:b128 --b shared:f16:64x64:col_major:b128 \
        --c register:f32:64x64

:func:`ask_all` checks a multi-step kernel sequence together (for example, a shared-memory copy feeding an MMA).

    python -m alloy.isa ask-all sm90 'copy src=global:f16:64x64 dst=shared:f16:64x64:row_major:b128' \
        'mma a=shared:f16:64x64:row_major:b128 b=shared:f16:64x64:col_major:b128 c=register:f32:64x64'
"""

import dataclasses
import difflib
import enum
import math
import pathlib
import re
from collections.abc import Iterable, Sequence
from typing import Literal, get_args

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from alloy.isa import OPS, composed, layouts, load, tile
from alloy.isa.composed import IDENTITY, LAST_LANE, REDUCTIONS, SCANS
from alloy.isa.mathkernels import ALIASES as FUNCTION_NAMES
from alloy.isa.mathkernels import cheapest, functions, kernel, ladder, needs_ieee, render, target_of
from alloy.isa.table import ALIASES, GATED, Entry, Table, gate
from alloy.isa.validate import HEADERS, c_flags
from alloy.machine import WARP_LANES
from alloy.targets.simt import isa as simt
from alloy.targets.softhier import isa as softhier
from alloy.targets.tensix import harness as tensix_harness
from alloy.targets.tensix import isa as tensix

__all__ = [
    "TARGETS",
    "UNITS",
    "Answer",
    "Check",
    "Combined",
    "Feasible",
    "Infeasible",
    "Invalid",
    "Operand",
    "Request",
    "Step",
    "Why",
    "ask",
    "ask_all",
]

STRICT = ConfigDict(extra="forbid", strict=True, frozen=True)
Space = Literal["register", "vector", "tile_register", "shared", "remote", "global", "constant"]
Layout = Literal["row_major", "col_major"]
Swizzle = Literal["none", "b32", "b64", "b128", "xor:8"]
SPACES, LAYOUTS, SWIZZLES = get_args(Space), get_args(Layout), get_args(Swizzle)
#: Each target's own names for a space, as its manual and SDK spell them (SoftHier's TCDM, CUDA's smem, CDNA's LDS, the
#: Tensix circular buffers); an operand may use either. Per target, since one word differs: CUDA's local memory is
#: thread-private global memory, while SoftHier's ``local`` and CDNA's local data share are the shared scratchpad.
GPU_SPACES = {"smem": "shared", "shmem": "shared", "gmem": "global", "hbm": "global", "dram": "global",
              "reg": "register", "registers": "register", "const": "constant", "cmem": "constant", "dsmem": "remote",
              "distributed_shared": "remote"}  # fmt: skip
CPU_SPACES = {"memory": "global", "mem": "global", "ram": "global", "dram": "global", "reg": "register",
              "registers": "register", "simd": "vector", "vreg": "vector"}  # fmt: skip
SPACE_NAMES: dict[str, dict[str, str]] = {
    **dict.fromkeys(("avx2", "avx512", "avx512_fp16"), CPU_SPACES | dict.fromkeys(("xmm", "ymm", "zmm"), "vector")),
    "neon": CPU_SPACES | {"v": "vector", "q": "vector"},
    "sve": CPU_SPACES | {"z": "vector", "zreg": "vector"},
    "rvv": CPU_SPACES | {"v": "vector"},
    "sme": CPU_SPACES | {"z": "vector", "za": "tile_register"},
    "sm90": GPU_SPACES | {"rmem": "register", "fragment": "tile_register"},
    **dict.fromkeys(tile.CDNA, GPU_SPACES | {"lds": "shared", "local": "shared", "vgpr": "register", "sgpr": "register",
                                             "agpr": "tile_register", "acc": "tile_register", "vram": "global"}),
    "tensix": {"cb": "shared", "circular_buffer": "shared", "l1": "shared", "sram": "shared", "dram": "global",
               "remote_l1": "remote", "remote_cb": "remote",
               "dst": "tile_register", "dest": "tile_register", "srca": "tile_register", "srcb": "tile_register"},
    "softhier": {"tcdm": "shared", "local": "shared", "l1": "shared", "spm": "shared", "hbm": "global",
                 "remote_tcdm": "remote",
                 "dram": "global", "l2": "global", "vreg": "vector"},
}  # fmt: skip

#: The targets and the units (implementations) each has.
UNITS: dict[str, tuple[str, ...]] = {
    "avx2": ("vector", "scalar"),
    "avx512": ("vector", "scalar"),
    "avx512_fp16": ("vector", "scalar"),
    "neon": ("vector", "scalar"),
    "sve": ("vector", "scalar"),
    "rvv": ("vector", "scalar"),
    "sme": ("streaming_vector", "za"),
    "sm90": ("thread", "warp", "warpgroup", "tma", "tma_store", "cp_async"),
    "gfx942": ("thread", "wave", "mfma", "lds_dma", "lds"),
    "gfx90a": ("thread", "wave", "mfma", "lds_dma", "lds"),
    "tensix": ("sfpu", "fpu", "noc"),
    "softhier": ("spatz", "idma", "redmule", "cluster"),
}
TARGETS = tuple(UNITS)
CPU = ("avx2", "avx512", "avx512_fp16", "neon", "sve", "rvv")
#: The dialect of a GPU target's per-thread rows (simt.toml).
DIALECT = {"sm90": "cuda"} | dict.fromkeys(tile.CDNA, "hip")
#: Per tile target, what its mma kernel reads, exactly: the space of the inputs (a, b), their swizzle, the space of the
#: accumulator (c), and the layout of a, b, and c. A request that names anything else is infeasible, so an answer never
#: computes on a tile laid out differently from the one the caller holds. The GPU kernels read B with K contiguous
#: (col_major, that is Bt as N rows of K), and SME's outer products read A with K leading (col_major, At as K rows of M).
#: sm90 and CDNA also read an f16 or bf16 B as K rows of N (row_major, ``b_rows``): wgmma's transpose-B form on sm90,
#: a gather of each lane's K values from LDS rows on CDNA.
MMA_OPERANDS: dict[str, tuple[tuple[str, ...], Swizzle, tuple[str, ...], tuple[str, str, str]]] = {
    "cpu": (("global",), "none", ("global",), ("row_major", "row_major", "row_major")),
    **dict.fromkeys(tile.SIMD, (("global",), "none", ("global",), ("row_major", "row_major", "row_major"))),
    "sme": (("global",), "none", ("tile_register", "global"), ("col_major", "row_major", "row_major")),
    "sm90": (("shared",), "b128", ("register", "tile_register"), ("row_major", "col_major", "row_major")),
    "gfx942": (("shared",), "xor:8", ("register", "tile_register"), ("row_major", "col_major", "row_major")),
    "gfx90a": (("shared",), "xor:8", ("register", "tile_register"), ("row_major", "col_major", "row_major")),
    "tensix": (("tile_register",), "none", ("tile_register",), ("row_major", "row_major", "row_major")),
}  # fmt: skip
#: What a layout of an mma operand means in memory, for the refusal's reason.
MMA_LAYOUT = {
    ("a", "row_major"): "M rows of K", ("a", "col_major"): "At, K rows of M",
    ("b", "row_major"): "K rows of N", ("b", "col_major"): "Bt, N rows of K",
    ("c", "row_major"): "M rows of N", ("c", "col_major"): "Ct, N rows of M",
}  # fmt: skip


class Why(enum.StrEnum):
    """Why a request has no answer. The first group makes a request :class:`Invalid` (wrong on every target); the
    second makes it :class:`Infeasible` (well formed, and this target or unit cannot carry it out)."""

    TARGET = "unknown_target"
    UNIT_NAME = "unknown_unit"
    OPERATION = "unknown_operation"
    OPERANDS = "missing_operand"
    MALFORMED = "malformed_operand"
    CHAIN = "shapes_do_not_chain"
    MIXED_TYPES = "mixed_element_types"
    BOUND = "bound_not_applicable"
    FLAG = "flag_not_applicable"
    MIXED_TARGETS = "mixed_targets"

    UNIT = "unit_does_not_run_it"
    NO_ROW = "no_row"
    ELEMENT_TYPE = "element_type"
    SHAPE = "shape"
    SPACE = "space"
    SWIZZLE = "swizzle"
    LAYOUT = "layout"
    NO_RUNG = "no_rung_within_bound"
    NOT_COVERED = "not_covered"
    CHECK_FAILED = "check_failed"
    COMBINE = "answers_do_not_combine"
    ORDER = "order"


#: The reasons of an invalid request; every other reason is an infeasible one.
INVALID = frozenset({Why.TARGET, Why.UNIT_NAME, Why.OPERATION, Why.OPERANDS, Why.MALFORMED, Why.CHAIN,
                     Why.MIXED_TYPES, Why.BOUND, Why.FLAG, Why.MIXED_TARGETS})  # fmt: skip


def space_named(word: str, target: str, text: str) -> str:
    """The space ``word`` names on ``target``, in its own name or Alloy's; an unknown word raises :class:`KeyError` that
    lists each space with the target's names for it."""
    names = SPACE_NAMES.get(target, {})
    space = names.get(word, word)
    if space not in SPACES:
        spaces = ", ".join(
            f"{s} ({', '.join(n for n, t in names.items() if t == s)})" if s in names.values() else s for s in SPACES
        )
        raise KeyError(f"{text!r}: no space {word!r}; one of {spaces}")
    return space


@dataclass(config=STRICT)
class Operand:
    """One operand: where it lives, its element type, its shape (``()`` a scalar, ``(lanes,)`` a vector, ``(rows,
    cols)`` a tile), its layout, and its swizzle. The alignment a tile needs belongs to the answer's setup."""

    space: Space
    dtype: str
    shape: tuple[int, ...] = ()
    layout: Layout = "row_major"
    swizzle: Swizzle = "none"
    #: A layout given as relayout operations on array ``x`` (JSON, ``--a-layout``); it replaces layout and swizzle.
    relayout: str = ""

    @classmethod
    def parse(cls, text: str, target: str = "") -> "Operand":
        """``space:dtype[:RxC or N][:layout][:swizzle]``, as the CLI spells it (``shared:f16:64x64:row_major:b128``);
        the space may be ``target``'s own name for it (:data:`SPACE_NAMES`). A malformed operand raises
        :class:`KeyError` with what is wrong."""
        parts = text.lower().split(":")
        if len(parts) < 2 or not parts[1]:
            raise KeyError(f"{text!r}: an operand is space:dtype[:shape][:layout][:swizzle]")
        parts[0] = space_named(parts[0], target, text)
        try:
            shape = tuple(int(n) for n in parts[2].split("x")) if len(parts) > 2 and parts[2] else ()
        except ValueError:
            raise KeyError(f"{text!r}: a shape is N or RxC, got {parts[2]!r}") from None
        if len(shape) > 2 or any(n <= 0 for n in shape):
            raise KeyError(f"{text!r}: a shape is one or two positive extents, got {parts[2]!r}")
        layout = parts[3] if len(parts) > 3 and parts[3] else "row_major"
        if layout not in LAYOUTS:
            hint = f"; a swizzle follows the layout: ...:row_major:{layout}" if layout in SWIZZLES else ""
            raise KeyError(f"{text!r}: no layout {layout!r}; one of {', '.join(LAYOUTS)}{hint}")
        swizzle = ":".join(parts[4:]) or "none"
        if swizzle not in SWIZZLES:
            raise KeyError(f"{text!r}: no swizzle {swizzle!r}; one of {', '.join(SWIZZLES)}")
        return cls(parts[0], parts[1], shape, layout, swizzle)  # type: ignore[arg-type]

    def spelled(self) -> str:
        """The operand as :meth:`parse` reads it."""
        text = f"{self.space}:{self.dtype}"
        if self.shape:
            text += ":" + "x".join(str(n) for n in self.shape)
        if (self.layout, self.swizzle) != ("row_major", "none"):
            text += f"{'' if self.shape else ':'}:{self.layout}"
        return text if self.swizzle == "none" else f"{text}:{self.swizzle}"


@dataclass(config=STRICT)
class Request:
    """A target, an operation, its operands by name, the unit the caller pins ("" lets Alloy choose), and an error
    bound for an approximated function."""

    target: str
    op: str
    operands: dict[str, Operand] = dataclasses.field(default_factory=dict)
    unit: str = ""
    max_ulp: float | None = None
    #: ``wait``: the completion token waited on; ``fence``: the fence's kind (``proxy``, ``operand``).
    on: str = ""
    kind: str = ""
    #: ``wait`` on a group token: how many groups may stay in flight (0 waits for all).
    depth: int = 0
    #: ``copy`` in an ``ask-all`` list: the shared-memory stage it fills, 0 or 1 (a two-stage pipeline).
    stage: int = 0
    #: A Tensix reduction: ``row`` (one value per row), ``col`` (one per column), or ``all`` (the default, one value).
    dim: str = ""
    #: Maximum absolute error bound for an approximated math function.
    max_abs: float | None = None
    #: The caller's compiler flags, separated by commas or spaces: floating-point flags other than the tested ones make
    #: the answer ``unverified`` (:func:`flag_checked`).
    flags: str = ""

    @property
    def bounded(self) -> bool:
        """Whether the request names an error bound (max_ulp or max_abs)."""
        return self.max_ulp is not None or self.max_abs is not None


@dataclass(config=STRICT)
class Step:
    """One instruction or call of an answer: the unit that runs it, its spelling, and how often a request runs it."""

    unit: str
    spelling: str
    count: int = 1


@dataclass(config=STRICT)
class Check:
    """How the answer was checked: ``run`` (matched a reference here), ``compiled``, or ``unverified``."""

    status: Literal["run", "compiled", "unverified"]
    basis: str = ""


@dataclass(config=STRICT)
class Completion:
    """How asynchronous work completes (design 2.9): the token its issue signals, the ``wait`` request that completes
    it, the ``fence`` requests that must come before its issue, and its static hardware wait-counter weight ``count``
    (1 for PTX committed groups; hardware op count on homogeneous CDNA counter sequences)."""

    token: str
    wait: str
    fences: tuple[str, ...] = ()
    count: int = 1


@dataclass(config=STRICT)
class Feasible:
    """An implementation of the request: the unit chosen, its steps in order, the host-side setup it needs, code to
    copy, its check, and notes."""

    request: Request
    unit: str
    steps: tuple[Step, ...]
    setup: dict[str, str]
    code: str
    check: Check
    notes: tuple[str, ...] = ()
    #: Set when the unit is asynchronous: how its work completes.
    completion: Completion | None = None
    feasible: Literal[True] = True
    status: Literal["feasible"] = "feasible"


@dataclass(config=STRICT)
class Infeasible:
    """A well-formed request that no unit of the target carries out: the reason's code, the reason, and what the
    target does take (operands as ``name space:dtype:shape[:layout[:swizzle]]``, comma-separated, or ``unit <name>``).
    ``fix`` says how the caller gets from what it has to a nearest request (a load that swizzles, a transposed
    store), where Alloy knows one. ``block`` is the extent one instruction of the lowering takes, per dimension (the
    lanes of a register; the rows and columns of a tile; M, N, and K of a product's kernel block): a shape the target
    takes is a whole multiple of it. It is set on every refusal for a shape."""

    request: Request
    why: Why
    reason: str
    nearest: tuple[str, ...] = ()
    fix: str = ""
    block: tuple[int, ...] = ()
    feasible: Literal[False] = False
    status: Literal["infeasible"] = "infeasible"


@dataclass(config=STRICT)
class Invalid:
    """A request that is wrong on every target (an unknown name, a missing or malformed operand, shapes that do not
    chain, mixed element types, a bound on an exact operation): the reason's code, the reason, and what a valid
    request has in its place. ``request`` is None when an operand did not parse."""

    request: Request | None
    why: Why
    reason: str
    expected: tuple[str, ...] = ()
    feasible: Literal[False] = False
    status: Literal["invalid"] = "invalid"


Answer = Feasible | Infeasible | Invalid


@dataclass(config=STRICT)
class Combined:
    """The answers to several requests that run as one kernel, in the order asked: which copy fills which mma input,
    and the check of them together. A copy and the mma it fills carry the check of the one tile program that runs
    both; ``check`` is the weakest check of the answers."""

    answers: tuple[Feasible, ...]
    feeds: tuple[str, ...]
    check: Check
    #: The waits and fences the kernel needs, in order, when the list did not state them (design 2.9).
    order: tuple[str, ...] = ()
    feasible: Literal[True] = True
    status: Literal["feasible"] = "feasible"


def no(
    request: Request, why: Why, reason: str, *nearest: str, fix: str = "", block: tuple[int, ...] = ()
) -> Infeasible:
    assert why not in INVALID, why
    return Infeasible(request, why, reason, tuple(nearest), fix, block)


#: Where a load ends and a store starts; every other space is memory.
REGISTERS = ("register", "vector", "tile_register")


def pad_hint(op: str, target_phrase: str) -> str:
    """Operator-neutral padding advice: neutral element for reductions, discard-on-store for elementwise ops."""
    if op in IDENTITY:
        return f"pad {target_phrase} with {IDENTITY[op]} (neutral for {op})"
    return f"pad {target_phrase} (and mask or discard padded lanes on store)"


def tail_fix(isa: str, op: str, dtype: str, table: Table) -> str:
    """How a caller finishes the elements past the last whole register for ``op``: a masked form where the row has
    one, else a masked load that fills the masked-off lanes so the whole-register op is right."""
    isa = ALIASES.get(isa, isa)  # avx512_fp16 masks like avx512
    if isa == "sve":
        return "run every block under the svwhilelt predicate (ask gen_mask); ask with the whole extent for the loop"
    if isa != "avx512":
        return f"finish them in a scalar remainder loop, or {pad_hint(op, 'the data to the multiple above')}"
    rows = table.isa(isa).entries(dtype)
    entry, load, store = (rows.get(name, Entry()).masked for name in (op, "load", "store"))
    if op in REDUCTIONS:
        fill = rows.get("broadcast", Entry()).intrinsic
        filled = (
            load
            if op == "reduce_add"
            else load.replace("maskz_", "mask_").replace("(k, p)", f"({fill}({IDENTITY[op]}), k, p)")
        )
        return (
            f"ask gen_mask for the last block's mask k, load the block with {filled} so its masked-off lanes hold "
            f"{IDENTITY[op]}, combine it lane-wise like a whole register, and reduce once"
        )
    if op in ("load", "store"):
        return f"ask gen_mask for the last block's mask k, then {op} it with {entry}"
    compute = f"compute with {entry}" if entry else "compute as a whole register"
    return f"ask gen_mask for the last block's mask k, load with {load}, {compute}, store with {store}"


def uneven(request: Request, isa: str, dtype: str, n: int, lanes: int, *names: str, op: str = "") -> Infeasible:
    """The refusal of ``n`` elements that are no whole multiple of a register's ``lanes``: the block, the multiples
    below and above as nearest requests (``names`` are the operands a nearest request spells), and the tail's fix."""
    below = n - n % lanes
    full = n // lanes
    held = (
        f"{full} register{'s' if full > 1 else ''} hold{'' if full > 1 else 's'} {below}, {n % lanes} remain"
        if below
        else "less than one register"
    )
    article = "a" if isa == "neon" else "an"
    reason = f"{n} {dtype} elements are not a whole multiple of the {lanes} {dtype} lanes of {article} {isa} register: {held}"
    if request.op == "broadcast":
        reason += f"; a broadcast's scalar source is --x register:{dtype} (or register:{dtype}:1)"
    sizes = [size for size in (below, below + lanes) if size]
    if names == ("src", "dst"):
        memory = "src" if request.operands["dst"].space in REGISTERS else "dst"
        nearest = [
            spell(**{name: Operand("global" if name == memory else "vector", dtype, (size,)) for name in names})
            for size in sizes
        ]
    else:
        nearest = [spell(x=Operand("vector", dtype, (size,))) for size in sizes]
    fix = tail_fix(isa, op or request.op, dtype, load())
    return no(request, Why.SHAPE, reason, *nearest, fix=fix, block=(lanes,))


def repeated(answer: Answer, request: Request, count: int, table: Table, isa: str, dtype: str) -> Answer:
    """``answer`` for one register, as the answer for ``count`` of them: every step runs ``count`` times; a reduction
    combines the registers lane-wise and reduces once; a scan carries each register's last lane into the next."""
    if not isinstance(answer, Feasible) or count == 1:
        return answer
    if request.op in REDUCTIONS:
        combine = table.entry(isa, REDUCTIONS[request.op], dtype).intrinsic
        steps = (Step("vector", combine, count - 1), *answer.steps)
        note = (
            f"{count} registers: combine them lane-wise with {combine} into one accumulator register, then reduce "
            "it once; the lanes combine in another order than a scalar left fold"
        )
    elif request.op in SCANS:
        carry = (LAST_LANE[ALIASES.get(isa, isa), dtype], table.entry(isa, SCANS[request.op], dtype).intrinsic)
        steps = (*(dataclasses.replace(s, count=count) for s in answer.steps),
                 *(Step("vector", c, count - 1) for c in carry))  # fmt: skip
        note = (
            f"{count} registers: scan each, then from the second on add the carry c, the last lane of the scanned "
            f"register before broadcast to every lane: c = {carry[0]} with t the register before, then "
            f"{carry[1]}(this register, c)"
        )
    else:
        steps = tuple(dataclasses.replace(s, count=s.count * count) for s in answer.steps)
        note = f"{count} registers: a loop of {count} iterations, one register each"
    return dataclasses.replace(answer, steps=steps, notes=(*answer.notes, note))


def bad(request: Request | None, why: Why, reason: str, *expected: str) -> Invalid:
    assert why in INVALID, why
    return Invalid(request, why, reason, tuple(expected))


def holds(operand: Operand, layout: str, swizzle: str) -> bool:
    """Whether ``operand`` is laid out as the named ``layout`` and ``swizzle``: the same index map in relayout's algebra
    (:mod:`alloy.isa.layouts`), so two spellings of one map agree; by name for an operand that is not 2-D."""
    if not operand.relayout and (operand.layout, operand.swizzle) == (layout, swizzle):
        return True
    mine = layouts.index_map(operand.shape, operand.dtype, operand.layout, operand.swizzle, operand.relayout)
    want = layouts.index_map(operand.shape, operand.dtype, layout, swizzle)
    return mine is not None and mine == want


def one_order(operands: Iterable[Operand]) -> bool:
    """Whether the 2-D ``operands`` store their elements in one order: one spelling, or one index map."""
    tiles = [o for o in operands if len(o.shape) >= 2]
    if len({(o.layout, o.swizzle, o.relayout) for o in tiles}) <= 1:
        return True
    maps = {layouts.index_map(o.shape, o.dtype, o.layout, o.swizzle, o.relayout) for o in tiles}
    return len(maps) == 1 and None not in maps


def plainly(request: Request) -> str:
    """The operands of ``request`` as a nearest request names them, each row-major without a swizzle."""
    return spell(**{name: Operand(o.space, o.dtype, o.shape) for name, o in request.operands.items()})


def two_orders(request: Request) -> Infeasible | None:
    """The refusal of 2-D operands that store their elements in different orders, or None."""
    if one_order(request.operands.values()):
        return None
    return no(request, Why.LAYOUT, f"{request.target} {request.op} takes its operands in one layout: it does not "
              "transpose", plainly(request), fix="transpose the data into one layout first")  # fmt: skip


def swizzled(operand: Operand) -> bool:
    """Whether ``operand`` is laid out other than plainly row-major or column-major."""
    return not (holds(operand, "row_major", "none") or holds(operand, "col_major", "none"))


def spell(**operands: Operand) -> str:
    """Operands as a nearest request names them: ``a shared:f16:64x64, b ...``."""
    return ", ".join(f"{name} {operand.spelled()}" for name, operand in operands.items())


def ask(request: Request, verify: bool = True) -> Answer:
    """The answer to ``request``; ``verify`` runs the check the surface has (on the host, ttsim's record, a compile).
    A pinned unit that does not run the operation is infeasible, with the unit that does; ``on`` and ``kind`` on an
    operation other than ``wait`` (``on``) and ``fence`` or ``barrier`` (``kind``) are invalid, so a flag is never silently dropped."""
    for flag, value, owners in (
        ("on", request.on, ("wait",)),
        ("kind", request.kind, ("fence", "barrier")),
        ("depth", request.depth, ("wait",)),
        ("stage", request.stage, ("copy",)),
        ("dim", request.dim, ("reduce_add", "reduce_max")),
    ):
        if value and request.op not in owners:
            return bad(
                request,
                Why.FLAG,
                f"--{flag} applies to {' and '.join(owners)} only; {request.op} has no {flag}",
                f"ask {request.target} {owners[0]} --{flag} ...",
                f"ask {request.target} {request.op} without --{flag}",
            )
    for name, operand in request.operands.items():
        if operand.relayout and (why := layouts.problem(operand.shape, operand.relayout)):
            return bad(request, Why.MALFORMED, f"--{name}-layout: {why}",
                       '[{"action": "permute", "array": "x", "order": ["i1", "i0"]}]')  # fmt: skip
    if request.dim and (request.target != "tensix" or request.dim not in ("all", "row", "col")):
        why = (f"dim={request.dim}: a Tensix reduction takes dim=row, col, or all" if request.target == "tensix" else
               f"--dim applies to Tensix reductions only; a {request.target} reduction gives one value")  # fmt: skip
        return bad(request, Why.FLAG, why, f"ask tensix {request.op} --dim row")
    answer = answered(request, verify)
    if isinstance(answer, Feasible) and request.unit and answer.unit != request.unit:
        reason = f"{request.target} {request.op} runs on {answer.unit}, not {request.unit}"
        return no(request, Why.UNIT, reason, f"unit {answer.unit}")
    return flag_checked(request, answer)


#: Flags of gcc, clang and nvcc that change floating-point results (sign of zero, NaN and Inf handling, subnormals,
#: reassociation, contraction): a test record holds only under the ones it was built with.
FP_FLAG = re.compile(
    r"--?(Ofast|ffast-math|funsafe-math-optimizations|ffinite-math-only|fno-signed-zeros|freciprocal-math"
    r"|fassociative-math|ffp-contract=[\w-]+|ffp-model=\w+|fno-honor-\w+|fcx-limited-range"
    r"|use_fast_math|ftz=\w+|prec-div=\w+|prec-sqrt=\w+|fmad=\w+)"
)
#: The floating-point flags each target's tests were built with (SoftHier: the SDK's own -ffast-math, softhier.FLAGS).
TESTED_FP_FLAGS: dict[str, frozenset[str]] = {"softhier": frozenset(f for f in softhier.FLAGS if FP_FLAG.fullmatch(f))}


def flag_list(flags: frozenset[str]) -> str:
    return " ".join(sorted(flags)) or "none"


def flag_checked(request: Request, answer: Answer) -> Answer:
    """``answer`` under the caller's flags: its test record holds when the floating-point flags match the tested ones
    (or the caller names none), else a feasible answer is ``unverified`` and says which flags differ."""
    asked = frozenset(f for f in re.split(r"[,\s]+", request.flags) if FP_FLAG.fullmatch(f))
    tested = TESTED_FP_FLAGS.get(request.target, frozenset())
    if not isinstance(answer, Feasible) or not request.flags or asked == tested:
        return answer
    basis = (
        f"tested with floating-point flags {flag_list(tested)}, asked with {flag_list(asked)}: these flags may change "
        f"signed zeros, NaN and Inf handling, or rounding (-ffast-math folded a sign mask in atan on SoftHier)"
    )
    return dataclasses.replace(answer, check=Check("unverified", basis))


#: Per target and completion token: the wait's spelling and what it waits for (isa-research/tensor.md 1.5, 3.3, 3.4,
#: 7.4; tensix-primitives.md). The tile programs that run on the hardware issue the sm90 and Tensix ones.
WAITS: dict[str, dict[str, tuple[str, str]]] = {
    "sm90": {
        "mbarrier": ("alloy_mbar_wait(&bar, phase); phase ^= 1;  // mbarrier.try_wait.parity in a loop",
                     "a TMA load's bytes have arrived; the barrier's phase flips with each use"),
        "bulk_group": ('asm volatile("cp.async.bulk.commit_group;"); asm volatile("cp.async.bulk.wait_group.read 0;");',
                       ("a TMA store has read its shared tile, so the tile may be overwritten (without .read: the global "
                       "write is done)")),
        "cp_async_group": (('asm volatile("cp.async.commit_group;"); asm volatile("cp.async.wait_group 0;"); '
                           "__syncthreads();"), "the group's cp.async copies have landed in shared memory"),
        "wgmma_group": (('asm volatile("wgmma.commit_group.sync.aligned;"); asm volatile("wgmma.wait_group.sync.aligned '
                        '0;");'), "the group's wgmma have written their accumulators; reading them earlier is undefined"),
    },
    "tensix": {
        "noc": ("noc_async_read_barrier();", "the NoC reads issued so far have landed in L1"),
        "noc_write": ("noc_async_write_barrier();", "the NoC writes issued so far have left L1 and landed"),
        "cb": ("cb_wait_front(cb, n);", "the producer has pushed n tiles into the circular buffer"),
    },
} | dict.fromkeys(tile.CDNA, {
    "vmcnt": ('asm volatile("s_waitcnt vmcnt(0)" ::: "memory");',
              "the wave's global loads (and LDS DMA) have returned"),
    "lgkmcnt": ('asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); __syncthreads();',
                "the wave's LDS writes have landed, and the barrier lets every wave of the block read them"),
})  # fmt: skip
#: The tokens that count groups of asynchronous work, so a wait may leave the newest ``depth`` of them in flight.
GROUP_TOKENS = frozenset({"bulk_group", "cp_async_group", "wgmma_group", "vmcnt", "lgkmcnt"})
#: The count a group wait spells: ``wait_group[.read|.sync.aligned] 0`` and ``s_waitcnt vmcnt(0)``/``lgkmcnt(0)``.
DEPTH = re.compile(r"((?:wait_group(?:\.read|\.sync\.aligned)? )|(?:(?:vmcnt|lgkmcnt)\())0(;|\))")
#: Per target and fence kind: the fence's spelling and what it orders. Only sm90 splits the generic and the async
#: proxy, and only wgmma reads registers asynchronously.
FENCES: dict[str, dict[str, tuple[str, str]]] = {
    "sm90": {
        "proxy": ('asm volatile("fence.proxy.async.shared::cta;" ::: "memory");',
                  ("generic-proxy writes to shared memory (thread stores, an mbarrier's init) become visible to the "
                  "async proxy (TMA, wgmma)")),
        "operand": ('asm volatile("wgmma.fence.sync.aligned;" ::: "memory");',
                    ("register accesses to a wgmma's accumulators or A fragment come before the next wgmma; none is "
                    "needed between back-to-back wgmma of one shape")),
    },
}  # fmt: skip
#: Why a target needs no fence of a kind.
NO_FENCE = {
    "proxy": "has one memory proxy: a barrier (__syncthreads) orders shared-memory writes before other threads' reads",
    "operand": "orders its matrix unit's operands in hardware: no fence comes before the next mma",
}
#: Why a CPU (SME included) needs no proxy fence: it has no shared memory and no asynchronous copy engine.
NO_PROXY = "issues no asynchronous copies into another memory proxy: its loads and stores are ordered by program order"
#: The completion of each asynchronous unit's work, per target.
#: CDNA alloy_copy_lds unrolls 2 chunks per thread (2 x ds_write_b128 -> lgkmcnt weight 2).
COMPLETIONS = {
    ("sm90", "tma"): Completion("mbarrier", "wait on=mbarrier", ("fence kind=proxy",)),
    ("sm90", "tma_store"): Completion("bulk_group", "wait on=bulk_group", ("fence kind=proxy",)),
    ("sm90", "warpgroup"): Completion("wgmma_group", "wait on=wgmma_group", ("fence kind=operand",)),
} | {(arch, "lds"): Completion("lgkmcnt", "wait on=lgkmcnt", count=2) for arch in tile.CDNA}


#: The waits and fences a tile program that ran on its hardware issues (alloy_tile_sm90.cuh, tensix_harness.py); every
#: other one is from the ISA manuals alone.
ISSUED = {("sm90", "mbarrier"), ("sm90", "wgmma_group"), ("sm90", "proxy"), ("sm90", "operand"), ("tensix", "noc"),
          ("tensix", "noc_write"), ("tensix", "cb")}  # fmt: skip


def known_op(request: Request) -> bool:
    """Whether ``request`` names an op: of the abstract set, a math function, or a Tensix tile op (transpose)."""
    tile_op = request.target == "tensix" and request.op in {r.op for r in tensix.rows()}
    return request.op in OPS or request.op in functions() or tile_op


def manual_check(target: str, name: str) -> Check:
    """The check of a wait or fence: unverified on its own, with whether a checked tile program issues it."""
    if (target, name) in ISSUED:
        return Check("unverified", f"from the ISA manuals; the {target} tile programs that ran issue it")
    return Check("unverified", "from the ISA manuals; no checked program issues it")


def gpu_build(target: str) -> str:
    """The line that compiles a GPU answer's code, saved as alloy.cu (sm90) or alloy.hip (CDNA), with no include path:
    the code carries every helper it calls."""
    if target == "sm90":
        return "nvcc -gencode arch=compute_90a,code=sm_90a -std=c++17 -O2 -c alloy.cu -o alloy.o"
    return f"hipcc --offload-arch={target} -O2 -c alloy.hip -o alloy.o"


def device_code(helpers: str, signature: str, body: str) -> str:
    """One self-contained block: the helpers ``body`` calls, then ``body`` as the device function ``signature``."""
    lines = "".join(f"  {line}\n" for line in body.splitlines())
    return f"{helpers}\n\n__device__ {signature} {{\n{lines}}}\n".lstrip("\n")


def gpu_helpers(target: str) -> str:
    """Alloy's tile helpers of ``target`` without the mma: the barriers, the TMA, the tensor map, the LDS chunk type."""
    if target in DIALECT:
        return tile.inlined(tile.GPU_HEADER[target], frozenset())
    return ""


def wait_answer(request: Request) -> Answer:
    """``wait on=<token>``: the instruction that completes the work a token names."""
    tokens = WAITS.get(request.target, {})
    if not request.on:
        return bad(request, Why.OPERANDS, "wait names the token it waits on", *(f"wait on={t}" for t in tokens))
    if request.on not in tokens:
        reason = (f"{request.target} has no {request.on!r} token" if tokens
                  else f"{request.target} issues no asynchronous work to wait on")  # fmt: skip
        return no(request, Why.NO_ROW, reason, *(f"wait on={t}" for t in tokens))
    spelling, what = tokens[request.on]
    if request.depth:
        if request.on not in GROUP_TOKENS:
            return no(request, Why.NO_ROW, f"{request.on} completes all at once (a barrier phase or a count of one): "
                      "it has no depth; give each pipeline stage its own", f"wait on={request.on}")  # fmt: skip
        spelling = DEPTH.sub(lambda m: f"{m.group(1)}{request.depth}{m.group(2)}", spelling)
        unit_kind = "hardware ops" if request.on in ("vmcnt", "lgkmcnt") else "groups"
        what = f"{what}; up to {request.depth} newer {unit_kind} stay in flight (a {request.depth + 1}-stage pipeline)"
    code, setup = spelling, {}
    if request.target in DIALECT:
        mbarrier = "uint64_t& bar, uint32_t& phase" if "&bar" in spelling else ""
        code = device_code(gpu_helpers(request.target), f"void alloy_wait_{request.on}({mbarrier})", spelling)
        setup = {"build": gpu_build(request.target)}
    return Feasible(request, "thread", (Step("thread", spelling),), setup, code,
                    manual_check(request.target, request.on), (what,))  # fmt: skip


def fence_answer(request: Request) -> Answer:
    """``fence kind=<proxy|operand>``: the fence that orders a kind of access before asynchronous work."""
    if request.kind not in NO_FENCE:
        return bad(request, Why.OPERANDS, "fence names its kind", *(f"fence kind={k}" for k in NO_FENCE))
    fences = FENCES.get(request.target, {})
    if request.kind not in fences:
        why = NO_FENCE[request.kind] if request.target in tile.GPU_TILES or request.kind != "proxy" else NO_PROXY
        return no(request, Why.NO_ROW, f"{request.target} {why}")
    spelling, what = fences[request.kind]
    code = device_code(gpu_helpers(request.target), f"void alloy_fence_{request.kind}()", spelling)
    return Feasible(request, "thread", (Step("thread", spelling),), {"build": gpu_build(request.target)}, code,
                    manual_check(request.target, request.kind), (what,))  # fmt: skip


def bounded_answer(request: Request) -> Answer | None:
    """Validate and route math error-bound fields (``max_ulp`` / ``max_abs``), or None to continue dispatch."""
    if request.max_abs is not None and request.target == "tensix":
        return bad(
            request,
            Why.BOUND,
            "Tensix SFPI rungs are bounded in ulp; ask with max_ulp",
            "the request with max_ulp",
        )
    return tensix_math(request) if request.target == "tensix" else None


#: The operations that never select a math kernel's rung, so an error bound on them is refused.
RUNGLESS = (OPS.keys() | {"mma", "copy", "wait", "fence", "barrier"}) - set(functions())


def misnamed(request: Request) -> Answer | None:
    """The refusal of a request whose target or unit does not exist, else None."""
    if request.target not in UNITS:
        return bad(request, Why.TARGET, f"no target {request.target!r}", *(f"target {t}" for t in TARGETS))
    if request.unit and request.unit not in UNITS[request.target]:
        units = (f"unit {u}" for u in UNITS[request.target])
        return bad(request, Why.UNIT_NAME, f"{request.target} has no unit {request.unit!r}", *units)
    return None


def refused_outright(request: Request) -> Answer | None:
    """The refusal of a request no dispatch can answer: an unknown target or unit, or a bound on a rungless op."""
    if (refused := misnamed(request)) is not None:
        return refused
    if request.bounded and request.op in RUNGLESS:
        return bad(request, Why.BOUND, f"max_ulp/max_abs selects a rung of a math kernel; {request.op} is exact or has "
                   "one accuracy", "the request without max_ulp or max_abs")  # fmt: skip
    return None


def answered(request: Request, verify: bool) -> Answer:
    if (refused := refused_outright(request)) is not None:
        return refused
    if any(o.space == "remote" for o in request.operands.values()):
        return remote_answer(request)
    if request.target == "softhier":
        return softhier_op(request)
    if request.op == "wait":
        return wait_answer(request)
    if request.op == "fence":
        return fence_answer(request)
    if request.op == "mma":
        return with_completion(mma(request, verify))
    if request.op == "copy":
        return with_completion(copy(request, verify))
    if request.op in ("load", "store") and {"src", "dst"} <= request.operands.keys():
        return moved(request, verify)
    if request.target in DIALECT:
        return thread_op(request)
    if not known_op(request):
        return bad(
            request, Why.OPERATION, f"no operation {request.op!r}", "an op of `python -m alloy.isa ops`, mma, or copy"
        )
    if bound_reply := bounded_answer(request):
        return bound_reply
    if request.target in CPU:
        return vector_op(request, verify)
    if request.target == "tensix":
        return tile_call(request)
    nearest = mma_nearest("sme", 32, 32, 32)
    return no(request, Why.NOT_COVERED, "sme answers mma only so far (step 3 of the design)", *nearest)


def with_completion(answer: Answer) -> Answer:
    """``answer`` with the completion of its unit's asynchronous work, where the unit has one."""
    if not isinstance(answer, Feasible):
        return answer
    found = COMPLETIONS.get((answer.request.target, answer.unit))
    return dataclasses.replace(answer, completion=found) if found else answer


def moved(request: Request, verify: bool) -> Answer:
    """A ``load`` (memory to registers or a tile register) or a ``store`` (back), answered by the rows of ``copy``; a
    move between two memories is a copy, and so is one between two registers."""
    src, dst = request.operands["src"], request.operands["dst"]
    inner, outer = (dst, src) if request.op == "load" else (src, dst)
    if inner.space not in REGISTERS or outer.space in REGISTERS:
        ends = (
            "starts in memory and ends in registers"
            if request.op == "load"
            else "starts in registers and ends in memory"
        )
        reason = f"a {request.op} {ends} (register, vector, or tile_register), not {src.space} to {dst.space}"
        return bad(request, Why.MALFORMED, reason, "copy with the same operands, for a move between two memories")
    answer = copy(dataclasses.replace(request, op="copy"), verify)
    return dataclasses.replace(answer, request=request)


def dtype_of(request: Request) -> str:
    """The element type the request computes in: its first operand's, else f64."""
    return next((o.dtype for o in request.operands.values()), "f64")


def mixed(request: Request) -> str:
    """Why the operands of an elementwise request do not agree on one element type, or ""."""
    dtypes = sorted({o.dtype for o in request.operands.values()})
    return (
        f"the operands mix {', '.join(dtypes)}; an elementwise operation computes in one type"
        if len(dtypes) > 1
        else ""
    )


def untyped(request: Request, expected: Operand) -> Invalid | None:
    """The refusal of a request with no operand to name its element type, or with operands of mixed types; None."""
    if not request.operands:
        reason = f"{request.op} needs an operand: it names the element type"
        return bad(request, Why.OPERANDS, reason, spell(x=expected))
    if why := mixed(request):
        return bad(request, Why.MIXED_TYPES, why, spell(x=expected))
    return None


def unchained(request: Request, shapes: set[tuple[int, ...]], expected: Operand) -> Invalid | None:
    """The refusal of operands that do not share one shape, or None."""
    if len(shapes) <= 1:
        return None
    reason = f"the operands of {request.op} share one shape; got {', '.join(str(s) for s in sorted(shapes))}"
    return bad(request, Why.CHAIN, reason, spell(x=expected))


def flattened(request: Request) -> tuple[Request, str] | Infeasible:
    """``request`` with its 2-D operands as one run of their elements, and the note that says so; the request itself
    when no operand is 2-D. Operands of mixed layouts, or a scan over column-major data, have no one run: refused."""
    tiles = {name: o for name, o in request.operands.items() if len(o.shape) >= 2}
    if not tiles:
        return request, ""
    layouts = {o.layout for o in tiles.values()}
    first = next(iter(tiles.values()))
    shape = "x".join(map(str, first.shape))
    if len(layouts) > 1 or (request.op in SCANS and layouts == {"col_major"}):
        why = "mixed layouts" if len(layouts) > 1 else "a scan over column-major data"
        flat = Operand("vector", first.dtype, (math.prod(first.shape),))
        lanes = load().isa(request.target).lanes.get(first.dtype, 0)
        return no(request, Why.SHAPE, f"{request.target} {request.op} on {shape} data with {why} has no one run of "
                  "elements", spell(x=flat), fix="transpose the data into one layout first",
                  block=(lanes,) if lanes else ())  # fmt: skip
    operands = {name: dataclasses.replace(o, shape=(math.prod(o.shape),), layout="row_major") if name in tiles else o
                for name, o in request.operands.items()}  # fmt: skip
    order = "row-major" if layouts == {"row_major"} else "column-major"
    note = f"the {shape} data is answered as its {math.prod(first.shape)} elements in one run ({order} order)"
    return dataclasses.replace(request, operands=operands), note


def vector_op(request: Request, verify: bool) -> Answer:
    """A CPU operation: the table's row, or the math kernel at the cheapest rung that holds ``max_ulp`` (the strict
    rung where the table has the function without an instruction). 2-D data is answered as one run of its elements."""
    flat = flattened(request)
    if not isinstance(flat, tuple):
        return flat
    request, note = flat
    answer = vector_op_1d(request, verify)
    if note and isinstance(answer, Feasible):
        return dataclasses.replace(answer, notes=(note, *answer.notes))
    return answer


def vector_op_1d(request: Request, verify: bool) -> Answer:
    """:func:`vector_op` on 1-D operands."""
    dtype, isa = dtype_of(request), request.target
    table = load()
    lanes = table.isa(isa).lanes.get(dtype, 0)
    register = Operand("vector", dtype, (lanes,) if lanes else ())
    if refusal := untyped(request, register):
        return refusal
    try:
        gate(isa, dtype)
    except KeyError as exc:
        lanes32 = table.isa(isa).lanes["f32"]
        convert = {"load": "load_f16", "store": "store_f16"}.get(request.op)  # f16 storage, f32 arithmetic
        widened = (f"{isa} {convert} --x vector:f32:{lanes32}",) if convert and dtype == "f16" else ()
        return no(request, Why.ELEMENT_TYPE, str(exc.args[0]), *widened, f"target {GATED[isa, dtype]}")
    # a broadcast's source is one scalar: register:<dtype> or register:<dtype>:1
    scalar = request.op == "broadcast" and all(o.shape in ((), (1,)) for o in request.operands.values())
    shapes = set() if scalar else {operand.shape for operand in request.operands.values() if operand.shape}
    if refusal := unchained(request, shapes, register):
        return refusal
    for operand in request.operands.values():
        if operand.space not in ("vector", "register"):
            fix = f"load it first: ask load with src global and dst {register.spelled()}"
            return no(request, Why.SPACE, f"{isa} {request.op} computes on registers, not on {operand.space} memory",
                      spell(x=register), fix=fix)  # fmt: skip
        if swizzled(operand):
            return no(request, Why.SWIZZLE, "a CPU has no swizzle", spell(x=register))
        if lanes and operand.shape and operand.shape[0] % lanes and not scalar:
            return uneven(request, isa, dtype, operand.shape[0], lanes)
    return spanned(one_register(request, isa, dtype, table, verify), request, shapes, table, verify)


def spanned(answer: Answer, request: Request, shapes: set[tuple[int, ...]], table: Table, verify: bool) -> Answer:
    """The one-register ``answer`` over the request's elements: a loop of registers, an SVE predicated loop, or an RVV
    vsetvl loop, joined by :func:`joined` for a reduction or a scan."""
    isa, dtype = request.target, dtype_of(request)
    lanes = table.isa(isa).lanes.get(dtype, 0)
    if not lanes and shapes:  # SVE and RVV: the lane count is known at run time only
        n = math.prod(next(iter(shapes)))
        looped = strip_mined(answer, n, dtype) if isa == "rvv" else scalable(answer, request, n, table, dtype)
        return joined(looped, request, n, table, verify)
    count = next(iter(shapes))[0] // lanes if shapes and lanes else 1
    return joined(repeated(answer, request, count, table, isa, dtype), request, count * lanes, table, verify)


def joined(answer: Answer, request: Request, n: int, table: Table, verify: bool) -> Answer:
    """A reduction or scan over ``n`` elements that spans several registers (any ``n`` on SVE): its code becomes the
    whole ``n``-element program, the combine or carry and the loop included, and ``verify`` runs that program against
    a scalar reference (review R12), not only the one-register row."""
    isa, dtype = request.target, dtype_of(request)
    lanes = table.isa(isa).lanes.get(dtype, 0)
    if not isinstance(answer, Feasible) or request.op not in composed.COMBINE or dtype not in ("f32", "f64"):
        return answer
    if lanes and n <= lanes:
        return answer
    code = composed.program(isa, request.op, dtype, n, table)
    setup = (
        {**answer.setup, "header": f"#include <math.h>\n{answer.setup['header']}"}
        if "INFINITY" in code
        else answer.setup
    )
    if not verify:
        return dataclasses.replace(answer, code=code, setup=setup)
    ok, basis = composed.checked(isa, request.op, dtype, n, table)
    if ok is False:
        return no(request, Why.CHECK_FAILED, basis)
    check = Check("run", basis) if ok else answer.check
    notes = answer.notes if ok else (*answer.notes, f"the {n}-element program was not run: {basis}")
    return dataclasses.replace(answer, code=code, setup=setup, check=check, notes=notes)


#: Per SVE element type: the lanes of one register at run time, the vector and scalar C types, the predicate width.
SVE_TYPES = {
    "f64": ("svcntd()", "svfloat64_t", "double", "b64"),
    "f32": ("svcntw()", "svfloat32_t", "float", "b32"),
    "f16": ("svcnth()", "svfloat16_t", "float16_t", "b16"),
    "i64": ("svcntd()", "svint64_t", "int64_t", "b64"),
    "i32": ("svcntw()", "svint32_t", "int32_t", "b32"),
}


def parameters(source: str, name: str) -> tuple[str, ...]:
    """The parameter names of the function ``name`` in ``source``."""
    found = re.search(rf"\b{name}\(([^)]*)\)", source)
    assert found is not None, name
    return tuple(p.split()[-1] for p in found.group(1).split(","))


def per_block(answer: Feasible) -> tuple[str, str]:
    """What a loop over registers puts before itself, and what it runs per block: a row's statements stay in the loop,
    a math kernel's function goes before it and the loop calls it."""
    if not (answer.notes and answer.notes[0].startswith("rung ")):
        return "", answer.code
    name = answer.steps[0].spelling
    return f"{answer.code}\n", f"v = {name}({', '.join(parameters(answer.code, name))});"


def strip_mined(answer: Answer, n: int, dtype: str) -> Answer:
    """``answer`` for one RVV register, as the loop over ``n`` elements: each pass takes vl = vsetvl(n - i) and every
    intrinsic that vl, so the last pass is the tail; no mask and no remainder loop. A reduction or a scan gets its
    whole program from :func:`joined`."""
    if not isinstance(answer, Feasible):
        return answer
    vsetvl = f"__riscv_vsetvl_e{dtype[1:]}m1((size_t)({n} - i))"
    each = "each pass of vl elements: "
    steps = (Step("vector", f"{each}vl = {vsetvl}"), *(Step("vector", each + s.spelling) for s in answer.steps))
    before, statements = per_block(answer)
    body = "".join(f"    {line}\n" for line in statements.splitlines())
    code = (f"{before}for (int64_t i = 0; i < {n};) {{\n    size_t vl = {vsetvl};\n    // the operands of pass i, loaded with "
            f"vl; then\n{body}    i += (int64_t)vl;\n}}")  # fmt: skip
    loop = f"{n} elements: passes of vl = vsetvl(N - i) elements (at most VLMAX); the last pass is the tail"
    return dataclasses.replace(answer, steps=steps, code=code, notes=(*answer.notes, loop))


def scalable(answer: Answer, request: Request, n: int, table: Table, dtype: str) -> Answer:
    """``answer`` for one SVE register, as the loop over ``n`` elements: blocks of the run-time lane count under the
    svwhilelt predicate, no remainder. A reduction combines the blocks lane-wise into an accumulator (the _m form keeps
    its masked-off lanes) and reduces once; a scan adds the carry of the block before. :func:`joined` writes the code of
    both."""
    if not isinstance(answer, Feasible):
        return answer
    lanes = SVE_TYPES[dtype][0]
    mask = table.entry("sve", "gen_mask", dtype).intrinsic
    each = f"each block of {lanes} lanes: "
    loop = (f"{n} elements: a loop over blocks of {lanes} lanes (the run-time vector length) under pg = {mask}(i, N); "
            "no remainder loop")  # fmt: skip
    if request.op in REDUCTIONS:
        load_ = table.entry("sve", "load", dtype).intrinsic
        combine = table.entry("sve", REDUCTIONS[request.op], dtype).intrinsic.replace("_x", "_m")
        reduce_ = table.entry("sve", request.op, dtype).intrinsic
        reduced = (Step("vector", f"{each}{mask}(i, N)"), Step("vector", f"{each}{load_}"),
                 Step("vector", f"{each}{combine} into the accumulator (_m: its masked-off lanes stay)"),
                 Step("vector", reduce_))  # fmt: skip
        note = f"{loop}; the lanes combine in another order than a scalar left fold"
        return dataclasses.replace(answer, steps=reduced, notes=(*answer.notes, note))
    steps: tuple[Step, ...] = (
        Step("vector", f"{each}{mask}(i, N)"),
        *(Step("vector", each + s.spelling) for s in answer.steps),
    )
    if request.op in SCANS:
        carry = LAST_LANE["sve", dtype].replace(", t)", ", v)")
        add = table.entry("sve", SCANS[request.op], dtype).intrinsic
        steps += (Step("vector", f"{each}{add}(pg, v, c)"), Step("vector", f"{each}{carry}"))
        return dataclasses.replace(answer, steps=steps, notes=(*answer.notes, loop))
    before, statements = per_block(answer)
    body = "".join(f"  {line}\n" for line in statements.splitlines())
    code = (f"{before}for (int64_t i = 0; i < {n}; i += {lanes}) {{\n  svbool_t pg = {mask}(i, {n});\n"
            f"  // the operands of block i, loaded under pg; then\n{body}}}")  # fmt: skip
    return dataclasses.replace(answer, steps=steps, code=code, notes=(*answer.notes, loop))


def one_register(request: Request, isa: str, dtype: str, table: Table, verify: bool) -> Answer:
    """``request`` on one register of ``isa``: the table's row, or the math kernel."""
    if request.op in functions() and (request.op not in OPS or request.bounded):
        return math_kernel(request, isa, dtype, verify)
    try:
        entry = table.entry(isa, request.op, dtype)
    except KeyError as exc:
        others = (Operand("vector", d, (n,) if n else ()) for d, n in table.isa(isa).lanes.items() if d != dtype)
        return no(request, Why.NO_ROW, str(exc.args[0]), *(spell(x=o) for o in others))
    if not entry.intrinsic and not entry.recipe:
        if request.op in functions():
            return math_kernel(request, isa, dtype, verify)
        return no(request, Why.NO_ROW, f"{isa} has no instruction or recipe for {request.op} on {dtype}")
    steps = (Step("vector", entry.intrinsic),) if entry.intrinsic else tuple(Step("vector", s) for s in entry.recipe)
    check = Check("unverified")
    if verify:
        from alloy.isa.validate import validate

        verdict = validate(isa, request.op, dtype, table)
        if verdict.ok is False:
            return no(request, Why.CHECK_FAILED, f"the row failed its check: {verdict.detail}")
        check = Check("run" if verdict.ok else "unverified", verdict.basis)
    notes = (entry.note,) if entry.note else ()
    return Feasible(request, "vector", steps, cpu_setup(isa, dtype, table, entry), statement(entry), check, notes)


def statement(entry: Entry) -> str:
    """The row as C on the operand names of its signature, ending in its result: ``v = _mm512_add_pd(a, b);``."""
    operands, _, result = entry.signature.partition("->")
    if not entry.code and not entry.intrinsic:
        return f"/* {' then '.join(entry.recipe)} on {entry.signature} */"
    *lines, last = entry.code or (f"{entry.intrinsic}{operands.strip()}",)
    done = last if result.strip() in ("", "void") else f"{result.strip()} = {last}"
    return "".join(f"{line};\n" for line in lines) + f"{done};"


def cpu_setup(isa: str, dtype: str, table: Table, entry: Entry | None = None) -> dict[str, str]:
    """What a CPU answer needs around its code: the header and the compiler flags, and on AVX-512 the row's masked
    form for the last block with the mask it takes."""
    flags = " ".join(c_flags(isa, dtype)) or f"none: {isa} is in the target's baseline"
    compiler = {"neon": "aarch64-linux-gnu-gcc", "sve": "aarch64-linux-gnu-gcc", "rvv": "riscv64-linux-gnu-gcc"}.get(
        isa, "gcc"
    )
    setup = {"header": f"#include <{HEADERS[isa]}>", "flags": flags,
             "build": " ".join([compiler, "-O2", *c_flags(isa, dtype), "-c", "alloy.c", "-o", "alloy.o"])}  # fmt: skip
    if isa in ("neon", "sve"):
        setup["tune"] = "-mcpu=neoverse-v2 for Grace (GH200), on a native compiler"
    mask = table.isa(isa).entries(dtype).get("gen_mask")
    if entry is not None and mask is not None and (entry.masked or entry is mask):
        if entry.masked:
            setup["masked"] = f"{entry.masked}: the last block, under the mask k"
        setup["mask"] = f"k = {mask.intrinsic}{mask.signature.partition('->')[0].strip()}: {mask.semantics}"
    return setup


def math_kernel(request: Request, isa: str, dtype: str, verify: bool) -> Answer:
    """The rung of the function with the fewest intrinsics within ``max_ulp`` / ``max_abs`` (the strict rung without a
    bound); ``verify`` runs the kernel gate (``mathcheck.validate_kernel``) on it."""
    target = target_of(isa)
    try:
        if request.max_ulp is None and request.max_abs is None:
            spelled = render(kernel(request.op, dtype, "strict"), target)
        else:
            spelled = cheapest(request.op, dtype, target, max_ulp=request.max_ulp, max_abs=request.max_abs)
    except KeyError as exc:
        return no(request, Why.NO_RUNG, str(exc.args[0]))
    k = spelled.kernel
    others = [f"{r.level} {r.error_ulp:.4g} ulp" for r in ladder(k.fn, dtype) if r.level != k.level]
    notes = (
        f"rung {k.level}: {k.error_ulp:.4g} ulp, {spelled.intrinsics} intrinsics, contract: {k.contract}",
        # an agent whose own bound is tighter or looser sees the other rungs and asks again with --max-ulp
        (
            f"other rungs (a more accurate rung costs more instructions): {', '.join(others) or 'none'}; "
            "ask again with --max-ulp to get one"
        ),
    )
    check = Check("unverified", "not checked (verify off)")
    if verify:
        from alloy.isa.mathcheck import validate_kernel

        verdict = validate_kernel(k.fn, dtype, k.level, target)
        if verdict.ok is False:
            return no(request, Why.CHECK_FAILED, f"the {k.level} kernel failed its check: {verdict.detail}")
        status: Literal["run", "compiled", "unverified"] = (
            "run" if verdict.ok else "compiled" if verdict.detail == "builds" else "unverified"
        )
        check = Check(status, f"{verdict.basis}: {verdict.detail}" if verdict.detail else verdict.basis)
    setup = cpu_setup(isa, dtype, load()) | {"header": f"#include <{HEADERS[isa]}> and <math.h>"}
    code = f"#include <{HEADERS[isa]}>\n#include <math.h>\n{spelled.source}"  # standalone with its build line
    return Feasible(request, "vector", (Step("vector", k.name),), setup, code, check, notes)


#: Bytes per element of the SIMT rows' element types.
SIMT_BYTES = {"f32": 4, "f16": 2, "bf16": 2}


def per_thread(row: simt.Row) -> int:
    """Elements one thread moves with a load or store row: 16 bytes for a wide row, two for a pair, else one."""
    if row.kind == "thread" and row.answers().endswith("_wide"):  # the f32 load_wide row reads one float
        return 16 // SIMT_BYTES[row.dtype]
    return 2 if row.answers().endswith("_x2") else 1


def moves(row: simt.Row) -> bool:
    return row.answers().split("_")[0] in ("load", "store")


#: Instruction names an agent asks for that the lookup answers under an operation instead.
INSTRUCTION_OP = {
    **dict.fromkeys(("wgmma", "mma_sync", "ldmatrix", "mfma", "wmma", "smstart", "fmopa"), "mma"),
    **dict.fromkeys(("tma", "tma_load", "tma_store", "cp_async", "cp_async_bulk", "buffer_load", "ds_read_b128",
                     "ds_write_b128", "lds_dma", "global_load_dwordx4"), "copy"),
    **dict.fromkeys(("s_waitcnt", "mbarrier", "wait_group", "commit_group"), "wait"),
    **dict.fromkeys(("sched_barrier", "s_barrier", "syncthreads", "__syncthreads"), "barrier"),
}  # fmt: skip


def no_thread_row(request: Request, rows: tuple[simt.Row, ...], dialect: str) -> Answer:
    """A GPU op with no SIMT row: an instruction names its operation, a math function is the device library call, and
    anything else is refused with the nearest rows."""
    if request.op in INSTRUCTION_OP:
        op = INSTRUCTION_OP[request.op]
        return no(request, Why.NO_ROW, f"{request.op} is an instruction of the {op} operation: ask {op} with its "
                  "operands", f"{request.target} {op}")  # fmt: skip
    if request.op in functions():
        return device_math(request, dialect)
    if request.op in SCALAR_FORM:
        return device_scalar(request, dialect)
    names = list(dict.fromkeys(r.answers() for r in rows))
    nearest = [op for op in names if request.op in op] or difflib.get_close_matches(request.op, names, n=3)
    tail = "a GPU loop tail is a per-thread bounds check (if (i < n)); ballot_count counts the lanes of a predicate"
    fix = tail if request.op == "gen_mask" else ""
    return no(request, Why.NO_ROW, f"no {dialect} row for {request.op}",
              *(f"{request.target} {op}" for op in nearest), fix=fix)  # fmt: skip


def thread_op(request: Request) -> Answer:
    """A GPU operation of one thread or one warp: its SIMT row at the request's element type, with the recorded check.
    A load or store of N elements in global memory takes the widest row whose elements per thread divide N."""
    dialect = DIALECT[request.target]
    rows = simt.rows()
    named = [r for r in rows if request.op in (r.op, r.answers())]
    if request.op in ("load", "store"):  # the family: scalar, pair, and 16-byte rows
        named = [r for r in rows if moves(r) and r.answers().startswith(request.op)]
    if not named:
        return no_thread_row(request, rows, dialect)
    dtype = dtype_of(request) if request.operands else named[0].dtype
    typed = [r for r in named if r.dtype == dtype]
    space: Space = "global" if moves(named[0]) else "register"
    if not typed:
        dtypes = sorted({r.dtype for r in named})
        return no(request, Why.ELEMENT_TYPE, f"the {request.op} row computes in {', '.join(dtypes)}, not {dtype}",
                  *(spell(x=Operand(space, d)) for d in dtypes))  # fmt: skip
    if why := mixed(request):
        return bad(request, Why.MIXED_TYPES, why, spell(x=Operand(space, dtype)))
    row, count = typed[0], 1
    if moves(row):
        found = memory_row(request, typed, dtype)
        if not isinstance(found, tuple):
            return found
        row, count = found
    elif refused := off_register(request, row, dialect):
        return refused
    if request.bounded:
        return bad(request, Why.BOUND, "max_ulp/max_abs selects a rung of a math kernel; a device row has one accuracy",
                  "the request without max_ulp")  # fmt: skip
    verdict = simt.verdicts().get((row.op, dialect))
    if verdict is not None and verdict.ok is False:
        return no(request, Why.CHECK_FAILED, f"the row failed its check: {verdict.error or verdict.basis}")
    spelling = row.spelled(dialect)
    check = Check("unverified") if verdict is None else Check("run" if verdict.ok else "compiled", verdict.basis)
    unit = ("wave" if dialect == "hip" else "warp") if row.kind == "warp" else "thread"  # a CDNA warp is a wavefront
    laid = thread_steps(request, row, dialect, Step(unit, spelling, count))
    if isinstance(laid, Infeasible):
        return laid
    steps, spread = laid
    notes = (*((row.note,) if row.note else ()), *spread, simt.bindings(dialect))
    setup = {"build": gpu_build(request.target)}
    return Feasible(request, unit, steps, setup, row_code(row, dialect), check, notes)


#: The fast intrinsic each device library function becomes under -use_fast_math / -ffast-math, where the table has
#: its row.
FAST_FORM = {"exp": "exp_fast", "log": "log_fast", "sin": "sin_fast", "cos": "cos_fast", "pow": "pow_fast"}


def device_steps(
    request: Request, dialect: str, dtype: str, call: str
) -> tuple[tuple[Step, ...], tuple[str, ...]] | Answer:
    """The steps of a plain call on GPU threads and the note on how they spread, or the refusal of its operands. The
    call takes the operands of a lane row and spreads over a warp like one."""
    if request.bounded:
        return bad(request, Why.BOUND, f"max_ulp/max_abs selects a rung of a math kernel; the device's {request.op} "
                   "has the one accuracy its vendor states", "the request without max_ulp or max_abs")  # fmt: skip
    if why := mixed(request):
        return bad(request, Why.MIXED_TYPES, why, spell(x=Operand("register", dtype)))
    row = simt.Row(op=request.op, kind="lane", cuda=call, hip=call, ref="", tol=0.0, dtype=dtype)
    return off_register(request, row, dialect) or over_warp(request, row, dialect, Step("thread", call))


def device_math(request: Request, dialect: str) -> Answer:
    """A math function on a GPU thread: the vendor's device math library call (CUDA's libdevice, ROCm's OCML), which
    the table does not restate; its accuracy is the vendor's documented one."""
    dtype = dtype_of(request) if request.operands else "f32"
    if dtype not in ("f32", "f64"):
        return no(request, Why.ELEMENT_TYPE, f"the device math library computes {request.op} in f32 or f64; convert "
                  f"{dtype} to f32 first", spell(x=Operand("register", "f32")))  # fmt: skip
    name = FUNCTION_NAMES.get(request.op, request.op)
    call = f"{name}{'f' if dtype == 'f32' else ''}"
    library = "CUDA Math API (libdevice)" if dialect == "cuda" else "ROCm device math (OCML)"
    fast = FAST_FORM.get(request.op, "")
    rows = {r.answers() for r in simt.rows()}
    notes = (
        f"{call} is the {library} function, accurate to the vendor's documented ulp bound; Alloy's table has no row for it",
        "-use_fast_math (nvcc) or -ffast-math (hipcc) replaces it with a faster, less accurate intrinsic"
        + (f": ask {request.target} {fast} for that row" if fast in rows else ""),
    )
    arguments = ", ".join(("x", "y")[: 2 if request.op in ("pow", "atan2", "hypot", "fmod") else 1])
    found = device_steps(request, dialect, dtype, f"{call}({arguments})")
    if not isinstance(found, tuple):
        return found
    steps, spread = found
    return Feasible(request, "thread", steps, {"build": gpu_build(request.target)}, f"y = {call}({arguments});",
                    Check("unverified", f"the {library} call, not a table row"), (*notes, *spread))  # fmt: skip


#: Elementwise ops a GPU thread writes as plain C, in their f32 form (f64 drops the f of sqrtf, fabsf, fmaxf, fminf).
SCALAR_FORM = {"add": "x + y", "sub": "x - y", "mul": "x * y", "div": "x / y", "neg": "-x", "abs": "fabsf(x)",
               "sqrt": "sqrtf(x)", "max": "fmaxf(x, y)", "min": "fminf(x, y)"}  # fmt: skip


def device_scalar(request: Request, dialect: str) -> Answer:
    """An elementwise op on one GPU thread: plain C, which the compiler turns into the instruction itself."""
    dtype = dtype_of(request) if request.operands else "f32"
    if dtype not in ("f32", "f64"):
        return no(request, Why.ELEMENT_TYPE, f"plain C computes {request.op} in f32 or f64; convert {dtype} to f32 "
                  "first (the half2 rows, such as add_half2, work on pairs)", spell(x=Operand("register", "f32")))  # fmt: skip
    form = SCALAR_FORM[request.op] if dtype == "f32" else SCALAR_FORM[request.op].replace("f(", "(")
    compiler = "nvcc" if dialect == "cuda" else "hipcc"
    notes = (
        (
            f"plain {dialect.upper()} C on one thread; {compiler} emits the instruction, rounded as IEEE 754 requires "
            "unless the build passes fast-math flags"
        ),
        f"a warp-wide form is a row: ask {request.target} reduce_{request.op}"
        if request.op in ("add", "max", "min")
        else "Alloy's table has no row for it",
    )
    found = device_steps(request, dialect, dtype, form)
    if not isinstance(found, tuple):
        return found
    steps, spread = found
    return Feasible(request, "thread", steps, {"build": gpu_build(request.target)}, f"y = {form};",
                    Check("unverified", "plain C, not a table row"), (*notes, *spread))  # fmt: skip


def block_reduction_fix(op: str) -> str:
    """Operator-aware multi-warp / multi-block reduction advice with neutral-element tail initialization."""
    neutral = IDENTITY.get(op, "0")
    across = "atomicAdd the block results or launch a second pass" if op == "reduce_add" else "launch a second pass"
    return (
        f"reduce each warp with this row (initialize inactive tail lanes with {neutral}), write lane 0's result to "
        f"shared memory, __syncthreads, and reduce those partials with the row again in the first warp; across blocks, "
        f"{across}"
    )


#: How a scan longer than one warp finishes: each warp scans its values, then carries its last lane into the next.
WARP_SCAN_CARRY = ("scan each warp's values with this row, then add the previous warps' totals: broadcast each warp's "
                   "last lane (__shfl_sync from lane lanes - 1), keep a running carry, and add it to every lane of the "
                   "next warp")  # fmt: skip


def warp_shape(request: Request, row: simt.Row, dialect: str) -> Infeasible | None:
    """The refusal of a warp row's 1-D register operand that is not one warp, or (for a reduction) a whole multiple of
    one; None."""
    lanes = WARP_LANES[dialect]
    reduction = row.answers() in REDUCTIONS
    lengths = [o.shape[0] for o in request.operands.values() if o.space == "register" and len(o.shape) == 1]
    wrong = [n for n in lengths if n != lanes and not (reduction and n % lanes == 0)]
    if not wrong:
        return None
    n, group = wrong[0], "wavefront" if dialect == "hip" else "warp"
    multiples = around(n, lanes) if reduction else (lanes,)
    taken = " or a whole multiple" if reduction else ""
    return no(request, Why.SHAPE, f"the {request.op} row combines one register per lane of a {group}: {lanes} values "
              f"on {request.target}{taken}, not {n}", *(spell(x=Operand("register", row.dtype, (m,))) for m in multiples),
              spell(x=Operand("register", row.dtype)),
              fix=block_reduction_fix(row.answers()) if reduction else WARP_SCAN_CARRY,
              block=(lanes,) if reduction else ())  # fmt: skip


def off_register(request: Request, row: simt.Row, dialect: str) -> Infeasible | None:
    """The refusal of an operand that is no scalar in a register, for a SIMT row that computes on registers, or of a
    warp row's operand longer or shorter than one warp; None."""
    scalar = Operand("register", row.dtype)
    if row.kind == "warp" and (refused := warp_shape(request, row, dialect)):
        return refused
    for operand in request.operands.values():
        if len(operand.shape) >= 2 or operand.swizzle != "none":
            return no(request, Why.SHAPE, f"{request.op} is a row of one thread on scalars; a tile is an mma or "
                      "copy operand", spell(x=scalar), block=(1,))  # fmt: skip
        if operand.space != "register":
            group = "wavefront" if dialect == "hip" else "warp"
            held = f"one register per lane of a {group}" if row.kind == "warp" else "one thread's registers"
            return no(request, Why.SPACE, f"the {request.op} row computes on {held}, not on {operand.space} "
                      "memory", spell(x=scalar), fix="load the value into a register first")  # fmt: skip
    return None


#: How one lane folds its next value ``x[i]`` into its register ``v`` before a warp reduction.
LANE_COMBINE = {"reduce_add": "v += x[i]", "reduce_min": "v = fminf(v, x[i])", "reduce_max": "v = fmaxf(v, x[i])"}


def around(n: int, block: int) -> tuple[int, ...]:
    """The whole multiples of ``block`` next to ``n``: the one below (when there is one) and the one above."""
    below = n - n % block
    return tuple(m for m in (below, below + block) if m)


def thread_steps(
    request: Request, row: simt.Row, dialect: str, step: Step
) -> tuple[tuple[Step, ...], tuple[str, ...]] | Infeasible:
    """The steps of a SIMT row and the note on how they spread: a move over ``step.count`` threads, or a register row
    over the warp (:func:`over_warp`)."""
    if moves(row):
        count = step.count
        return (step,), (
            (f"{count * per_thread(row)} elements: {count} threads, {per_thread(row)} each",) if count > 1 else ()
        )
    return over_warp(request, row, dialect, step)


def over_warp(
    request: Request, row: simt.Row, dialect: str, step: Step
) -> tuple[tuple[Step, ...], tuple[str, ...]] | Infeasible:
    """A register row over N elements (design T3): the elements spread over one warp's lanes, lane ``l`` taking
    ``i = l + j * lanes`` so the warp's accesses coalesce. A lane row runs N / lanes times on each lane; a warp
    reduction first folds each lane's N / lanes values in its register, then runs once. N must be a whole multiple of
    the warp (32 on CUDA, 64 on CDNA); one element, or none named, is one thread's scalar."""
    shapes = {o.shape for o in request.operands.values() if o.shape}
    if not shapes:
        return (step,), ()
    if len(shapes) > 1:
        return no(request, Why.SHAPE, f"the operands of {request.op} share one shape; got "
                  f"{', '.join(str(s) for s in sorted(shapes))}", spell(x=Operand("register", row.dtype)))  # fmt: skip
    n = math.prod(next(iter(shapes)))
    lanes = WARP_LANES[dialect]
    group = "wavefront" if dialect == "hip" else "warp"
    if n == 1 or (row.kind == "warp" and n == lanes):
        return (step,), ()
    if n % lanes:
        return no(request, Why.SHAPE, f"{n} {row.dtype} elements are not a whole multiple of the {lanes} lanes of a "
                  f"{group} on {request.target}",
                  *(spell(x=Operand("register", row.dtype, (m,))) for m in around(n, lanes)), block=(lanes,),
                  fix=f"guard the last {group}'s lanes with a bounds check (if (i < n)), or {pad_hint(request.op, 'the data')}")  # fmt: skip
    k = n // lanes
    spread = f"lane l takes i = l + j * {lanes} for j < {k}, so each {group} access coalesces"
    if row.kind == "warp":
        note = (f"{n} elements over one {group}: each lane folds its {k} values ({spread}) in its register, then the "
                "row runs once; the values combine in another order than a scalar left fold")  # fmt: skip
        fold = LANE_COMBINE[row.answers()]
        fold = fold.replace("fminf", "fmin").replace("fmaxf", "fmax") if row.dtype == "f64" else fold
        return (Step(step.unit, fold, k - 1), step), (note,)
    note = f"{n} elements over one {group}: each lane runs the row {k} times ({spread})"
    return (Step(step.unit, step.spelling, k),), (note,)


def row_code(row: simt.Row, dialect: str) -> str:
    """A SIMT row as one device function that compiles on its own: the names its code uses are the parameters and the
    locals ``bindings`` describes, and it returns ``out``."""
    headers = [*(["hip/hip_runtime.h"] if dialect == "hip" else []), *simt.table()["target"][dialect]["headers"]]
    preamble = "\n".join(f"#include <{h}>" for h in headers) + f"\ntypedef {simt.ELEMENTS[dialect, row.dtype][0]} elem;"
    body = f"out = {row.spelled(dialect)};" if row.kind == "lane" else f"{row.spelled(dialect)}\n{row.read}".rstrip()
    real = simt.real_type(row)
    signature = (f"{real} alloy_{row.op}({real} v, {real} a, {real} b, {real} c, const elem* x, elem* y, "
                 "const float* wide, float* total)")  # fmt: skip
    locals_ = ("const int lanes = warpSize, lane = threadIdx.x % warpSize, i = blockIdx.x * blockDim.x + threadIdx.x;"
               f"\n{real} out = 0;")  # fmt: skip
    return device_code(preamble, signature, f"{locals_}\n{body}\nreturn out;")


def memory_row(request: Request, typed: list[simt.Row], dtype: str) -> tuple[simt.Row, int] | Answer:
    """The load or store row for the request's global data and how many threads run it: the widest row whose
    elements per thread divide the extent."""
    if not request.operands:  # the row itself: one thread's move
        return typed[0], 1
    shapes = {o.shape for o in request.operands.values()}
    for operand in request.operands.values():
        if operand.space != "global":
            return no(request, Why.SPACE, f"a {request.op} row moves {dtype} between global memory and registers; "
                      f"name the data in memory, not {operand.space}", spell(x=Operand("global", dtype, (1024,))))  # fmt: skip
        if len(operand.shape) >= 2 or operand.swizzle != "none":
            return no(request, Why.SHAPE, f"{request.op} moves a run of elements; a tile is a copy operand",
                      spell(x=Operand("global", dtype, (math.prod(operand.shape),))), block=(1,))  # fmt: skip
    if refusal := unchained(request, shapes, Operand("global", dtype, (1024,))):
        return refusal
    n = math.prod(next(iter(shapes), ()))
    widest = sorted(typed, key=per_thread, reverse=True)
    for row in widest:
        if n % per_thread(row) == 0:
            return row, n // per_thread(row)
    width = per_thread(widest[-1])
    sizes = [size for size in (n - n % width, n - n % width + width) if size]
    return no(request, Why.SHAPE, f"the {request.op} row moves {width} {dtype} per thread; {n} is no whole multiple",
              *(spell(x=Operand("global", dtype, (size,))) for size in sizes), block=(width,),
              fix="guard the last thread's elements with a bounds check (if (i < n)), or pad the data")  # fmt: skip


def ttsim_check(row: tensix.Row, dtype: str) -> Check | str:
    """A Tensix row's check from its current ttsim record, or why it is refused: a pending row, or one without a
    current record, is unverified (a stale failure never refuses it); a failed run refuses it. The run with the card's
    tt-metal 0.63 (ttsim-0.63) decides over the 0.8x one: the card runs that spelling."""
    card063 = tensix.ttsim063_verdicts().get((row.op, dtype, row.unit))  # current by digest, pending or not
    if card063 is not None:
        if not card063.ok:
            return "the row's tt-metal 0.63 spelling (the card's) failed its check on ttsim: " + (
                card063.error or f"max rel error {card063.rel:.3g}, outside its error bound"
            )
        return Check("run", "ttsim")
    verdict = None if row.pending else tensix.verdicts().get((row.op, dtype, row.unit))
    if verdict is None:
        return Check("unverified", "pending a ttsim run (the tensix CI job runs it)")
    if not verdict.ok:
        return f"the row failed its check on ttsim: {verdict.error or 'outside its error bound'}"
    return Check("run", "ttsim")


def tensix_rows(request: Request, dtype: str) -> list[tensix.Row] | Infeasible:
    """The Tensix rows of the request's operation on the unit it asks (any unit if none), the SFPU first for f32."""
    op = f"{request.op}_{request.dim}" if request.dim in ("row", "col") else request.op
    rows = [r for r in tensix.rows() if r.op == op and r.unit != "noc"]  # NoC rows answer remote operands only
    if not rows and request.op == "reduce_min":
        return no(request, Why.NO_ROW, "Tensix reduce_tile pools SUM, AVG, and MAX; it has no MIN", "tensix neg",
                  "tensix reduce_max",
                  fix="negate the tiles (negative_tile), reduce_max, and negate the result "
                  "(finite normal domain; Tensix flushes subnormals and -max(-x) may flip -0.0)")  # fmt: skip
    if not rows:
        return no(
            request, Why.NO_ROW, f"no Tensix row for {request.op}", *sorted({f"tensix {r.op}" for r in tensix.rows()})
        )
    found = [r for r in rows if not request.unit or r.unit.lower() == request.unit]
    if dtype == "f32":  # the SFPU keeps f32 in DST; the FPU reads its sources at TF32 (19 bits)
        found.sort(key=lambda r: r.unit.lower() != "sfpu")
    if not found:
        units = sorted({r.unit.lower() for r in rows})
        return no(
            request,
            Why.UNIT,
            f"tensix {request.op} runs on {', '.join(units)}, not {request.unit}",
            *(f"unit {u}" for u in units),
        )
    return found


def rung_hint(rung: tensix.Rung) -> str:
    return (f"{rung.name}, an SFPI kernel of {rung.op} at {rung.error_ulp:.3g} ulp on the card: ask with --max-ulp "
            f"{math.ceil(rung.error_ulp)}")  # fmt: skip


def tile_notes(row: tensix.Row, dtype: str, tiling: str) -> tuple[str, ...]:
    """The notes of a tile answer: the row's, its ttsim-0.63 and card records, the tiling, TF32 and the SFPI kernel."""
    return (
        *((row.note,) if row.note else ()),
        *((line.strip(),) if (line := tensix.ttsim063_line(row, dtype)) else ()),
        *((card.strip(),) if (card := tensix.card_line(row, dtype)) else ()),
        *((tiling,) if tiling else ()),
        *(("the FPU reads its sources at TF32 (19 bits): about 1e-3 relative error in f32; unit sfpu keeps f32",)
          if row.unit.lower() == "fpu" and dtype == "f32" else ()),
        *(rung_hint(r) for r in tensix.rungs(row.op, dtype)[:1]),
    )  # fmt: skip


def tile_call(request: Request) -> Answer:
    """A Tensix operation on one 32 x 32 tile: its tile calls on the unit that has the operation, with ttsim's
    recorded check."""
    dtype = dtype_of(request)
    found = tensix_rows(request, dtype)
    if not isinstance(found, list):
        return found
    one = Operand("tile_register", dtype if dtype in tensix.dtypes() else "f32", (32, 32))
    if refusal := untyped(request, one):
        return refusal
    if dtype not in tensix.dtypes():
        return no(request, Why.ELEMENT_TYPE, f"Tensix computes {', '.join(tensix.dtypes())}, not {dtype}", spell(x=one))
    if any(o.space != "tile_register" for o in request.operands.values()):
        return no(request, Why.SPACE, "a Tensix tile call computes on the unit's tile registers", spell(x=one),
                  fix=INTO_SPACE["tensix"])  # fmt: skip
    shapes = {o.shape for o in request.operands.values() if o.shape}
    if refusal := unchained(request, shapes, one):
        return refusal
    shape = next(iter(shapes), (32, 32))
    row = found[0]
    if refused := untileable(request, row, shape, dtype):
        return refused
    tiles = (shape[0] // 32) * (shape[1] // 32)
    if row.kind == "scan" and shape[1] > 32:  # first = (i == 0) restarts the total only at the top of one column
        return no(request, Why.SHAPE, "the checked scan runs down one column of tiles (cumsum_tile with first set "
                  "on its top tile); a wider shape needs first set at the top of every column, which is not checked",
                  spell(x=Operand("tile_register", dtype, (shape[0], 32))), fix="ask one 32-wide column at a time",
                  block=(32, 32))  # fmt: skip
    check = ttsim_check(row, dtype)
    if isinstance(check, str):  # a card-measured SFPI kernel of the op is the way out
        return no(request, Why.CHECK_FAILED, check, fix="".join(rung_hint(r) for r in tensix.rungs(row.op, dtype)[:1]))
    init, call = tensix.card_spelled(row, "init"), tensix.card_spelled(row, "call")
    unit = row.unit.lower()
    once = row.kind in ("scan", "reduction", "layout")  # one init: the unit keeps its state from tile to tile
    each = "one init, then one call per tile" if once else "the init before each tile's call, as the checked program"
    notes = tile_notes(row, dtype, f"{tiles} tiles: {each}" if tiles > 1 else "")
    steps: tuple[Step, ...] = (Step(unit, init, 1 if once else tiles), Step(unit, call, tiles))
    if row.kind == "reduction":  # every tile into one DST tile, packed once; the harness runs it so
        steps += (Step(unit, "pack_tile(0, c16)"),)
    return Feasible(request, unit, steps, tensix_setup(row, dtype), f"{init};\n{call};", check, notes)


def untiled(request: Request, shape: tuple[int, ...], dtype: str) -> Infeasible | None:
    """The refusal of a Tensix ``shape`` that is no whole number of 32x32 tiles, with the sizes below and above;
    None."""
    if len(shape) == 2 and not shape[0] % 32 and not shape[1] % 32:
        return None
    sizes = {tuple(max(32, e - e % 32) for e in shape[:2]), tuple(-(-e // 32) * 32 for e in shape[:2])}
    near = (spell(x=Operand("tile_register", dtype, s)) for s in sorted(sizes) if len(s) == 2)
    reason = (
        f"a Tensix tile call computes one 32x32 tile at a time; {'x'.join(map(str, shape))} is no whole number of tiles"
    )
    return no(request, Why.SHAPE, reason, *near, fix=pad_hint(request.op, "the data to whole 32x32 tiles"),
              block=(32, 32))  # fmt: skip


def untileable(request: Request, row: tensix.Row, shape: tuple[int, ...], dtype: str) -> Infeasible | None:
    """The refusal of operands the tile call of ``row`` cannot take: a partial tile, another layout than row-major, or
    a reduction per row or column over more than one strip of tiles; None."""
    return untiled(request, shape, dtype) or not_row_major(request) or mixed_strips(request, row, shape, dtype)


def mixed_strips(request: Request, row: tensix.Row, shape: tuple[int, ...], dtype: str) -> Infeasible | None:
    """The refusal of a reduction per row (column) over more than 32 rows (columns), or None: every tile reduces into
    one DST tile, which holds 32 values."""
    across = {"reduce_add_row": 0, "reduce_max_row": 0, "reduce_add_col": 1, "reduce_max_col": 1}.get(row.op)
    if across is None or shape[across] <= 32:
        return None
    kept, strip = ("row", (32, shape[1])) if across == 0 else ("column", (shape[0], 32))
    return no(request, Why.SHAPE, f"the checked {row.op} gives 32 values, one per {kept} of one tile: it adds or "
              f"compares {kept} i of every tile, so {shape[across]} {kept}s mix",
              spell(x=Operand("tile_register", dtype, strip)), fix=f"ask one strip of 32 {kept}s at a time",
              block=(32, 32))  # fmt: skip


def not_row_major(request: Request) -> Infeasible | None:
    """The refusal of a Tensix tile operand that is not plainly row-major, or None."""
    for name, o in request.operands.items():
        if len(o.shape) == 2 and not holds(o, "row_major", "none"):
            return no(request, Why.LAYOUT, f"a Tensix tile call reads {name} row_major, without a swizzle",
                      plainly(request), fix=f"hold {name} row_major")  # fmt: skip
    return None


def tensix_compute_scaffolding(kind: str) -> str:
    """The tt-metal 0.63 compute-kernel entry scaffolding and hardware startup for ``kind``."""
    prefix = ""
    if kind == "reduction":
        prefix = '#define REDUCE_OP ...; #define REDUCE_DIM ... before #include "compute_kernel_api/reduce.h"; '
    starts = {
        "matmul": "mm_init(c0, c1, c16)",
        "reduction": "compute_kernel_hw_startup(c0, c1, c16); reduce_init<...>(c0, c1, c16)",
        "binary": "binary_op_init_common(c0, c1, c16)",
        "transpose": "transpose_wh_init(c0, c16)",
    }
    start = starts.get(kind, "init_sfpu(c0, c16)")
    return (
        f"compute kernel (TRISC): {prefix}namespace NAMESPACE {{ void MAIN {{ {start}; ... }} }} "
        "(not kernel_main(); no api/compute/ prefix on tt-metal 0.63)"
    )


def tensix_setup(row: tensix.Row, dtype: str) -> dict[str, str]:
    """What the host sets for Tensix ``row`` at ``dtype``: its tt-metal 0.63 includes, scaffolding, compute config, and
    a reduction's scaler."""
    headers = tensix_harness.compute_headers({"op": row.op, "kind": row.kind, "header": row.header}, False)
    setup = {
        "header": " ".join(f'#include "{header}"' for header in headers),
        "scaffolding": tensix_compute_scaffolding(row.kind),
    }
    fidelity = f"math_fidelity = {tensix.fidelity(row, dtype)}"
    if dtype == "f32" or row.kind in ("matmul", "reduction"):  # without these, f32 passes DST at bf16 precision
        unpack = (
            "; unpack_to_dest_mode UnpackToDestFp32 for the CBs copied into DST"
            if dtype == "f32" and row.kind not in ("binary", "matmul", "reduction")
            else ""
        )
        setup["compute config"] = f"fp32_dest_acc_en = true, {fidelity}{unpack}"
    else:
        setup["compute config"] = fidelity
    setup["fidelity"] = tensix.fidelity_line(row, dtype).strip()
    if row.kind == "reduction":
        setup["scaler"] = "one tile in CB c1: 1 in the first row of each 16x16 face"
    return setup


def stock_ulp(op: str, dtype: str) -> float | None:
    """The tile call's error in ulp (max relative error times 2^24, as the rungs count it) from its card and ttsim-0.63
    records, or None without one or when one failed (log_tile on 0.63: never offered)."""
    keys = [(op, dtype, r.unit) for r in tensix.rows() if r.op == op]
    records = [v for v in (*map(tensix.card_verdicts().get, keys), *map(tensix.ttsim063_verdicts().get, keys)) if v]
    rels = [v.rel for v in records if v.rel is not None]
    return max(rels) * 2**24 if rels and all(v.ok for v in records) else None


def tensix_math(request: Request) -> Answer | None:
    """Resolve a Tensix math request using SFPI rungs, stock tile calls when ``max_ulp`` allows them, or composed ``pow``."""
    dtype = dtype_of(request)
    if request.op == "pow" and request.max_ulp is None:
        return tensix_pow(request, dtype)
    if not tensix.rungs(request.op, dtype):
        return sfpi_rung(request) if request.max_ulp is not None else None
    stock = stock_ulp(request.op, dtype)
    checked = tile_call(dataclasses.replace(request, max_ulp=None))  # the tile call's operand, shape and unit checks
    if request.max_ulp is not None and stock is not None and request.max_ulp >= stock:
        return checked
    if isinstance(checked, Feasible) or checked.why is Why.CHECK_FAILED:  # the rung replaces a bf16 or failed call
        shape = next(iter(request.operands.values())).shape
        return sfpi_rung(request, (shape[0] // 32) * (shape[1] // 32) if len(shape) == 2 else 1)
    return checked


#: Tensix pow (x > 0) as exp(y log x): the rungs' calls on DST tile 0 around one SFPU multiply by y in DST tile 1.
POW_STEPS = ("copy x to DST tile 0 (copy_tile_to_dst_init_short(cb_x); copy_tile(cb_x, 0, 0))",
             "log rung on DST tile 0", "copy y to DST tile 1 (copy_tile_to_dst_init_short(cb_y); copy_tile(cb_y, 0, 1))",
             "mul_binary_tile_init(); mul_binary_tile(0, 1, 0): y log x in DST tile 0", "exp rung on DST tile 0")  # fmt: skip
POW_SCALAR = (
    "binop_with_scalar_tile_init(); mul_unary_tile(0, <y's f32 bits as uint32_t, 0x3F2E147B for 0.68>): "
    "y log x in DST tile 0"
)


def tensix_pow(request: Request, dtype: str) -> Answer:
    """pow(x, y) for x > 0 on Tensix: exp(y log x) from the log and exp SFPI rungs with the SFPU multiply between."""
    rung_log, rung_exp = tensix.rungs("log", dtype)[:1], tensix.rungs("exp", dtype)[:1]
    one = Operand("tile_register", "f32", (32, 32))
    if not rung_log or not rung_exp:
        return no(request, Why.ELEMENT_TYPE, f"Tensix pow is composed from the f32 SFPI rungs, not {dtype}",
                  spell(x=one, y=one))  # fmt: skip
    if "x" not in request.operands:
        return bad(request, Why.OPERANDS, "Tensix pow takes the base x and the exponent y", spell(x=one, y=one))
    if why := mixed(request):
        return bad(request, Why.MIXED_TYPES, why, spell(x=one, y=one))
    y = request.operands.get("y")
    scalar_y = y is not None and y.space == "register" and y.shape in ((), (1,))
    if y is None or any(o.space != "tile_register" for n, o in request.operands.items() if not (n == "y" and scalar_y)):
        return no(request, Why.SPACE, "Tensix pow takes x as a tile and y as a tile or one f32 (--y 0.68)",
                  spell(x=one, y=one), fix=INTO_SPACE["tensix"])  # fmt: skip
    shapes = {o.shape for o in request.operands.values() if o.space == "tile_register" and o.shape}
    if refusal := unchained(request, shapes, one):
        return refusal
    shape = next(iter(shapes), (32, 32))
    if refused := untiled(request, shape, one.dtype) or not_row_major(request):
        return refused
    tiles = (shape[0] // 32) * (shape[1] // 32)
    log_, exp_ = rung_log[0], rung_exp[0]
    times_y = (("sfpu", POW_SCALAR),) if scalar_y else (("unpack", POW_STEPS[2]), ("sfpu", POW_STEPS[3]))
    calls = (("unpack", POW_STEPS[0]), ("sfpu", log_.init), ("sfpu", log_.call), *times_y, ("sfpu", exp_.init),
             ("sfpu", exp_.call))  # fmt: skip
    steps = tuple(Step(unit, call, tiles) for unit, call in calls)
    setup = sfpi_setup()
    setup["header"] += (
        ' #include "compute_kernel_api/eltwise_unary/binop_with_scalar.h" (mul_unary_tile)'
        if scalar_y
        else ' #include "compute_kernel_api/eltwise_binary_sfpu.h" (mul_binary_tile)'
    )
    notes = (
        (
            f"composed: pow(x, y) = exp(y log x) for finite x > 0 from {log_.name} and {exp_.name}; untested on ttsim as "
            "one kernel (each rung passed ttsim v1.9.6 with tt-metal 0.63 on 2026-12-07)"
        ),
        (
            "y as one number (--y 0.68): binop_with_scalar_tile_init(); mul_unary_tile(0, <y's f32 bits as uint32_t>) "
            "in place of copying y and mul_binary_tile "
            "(mul_unary_tile(0, 0x3F2E147B) for y = 0.68); x <= 0 needs its own branch (log gives NaN or -inf)"
        ),
        (
            "error: the log rung's absolute error (3.05e-07) times |y| plus the exp rung's (1e-07 relative) becomes the "
            "relative error of pow: about 4e-07 for |y| <= 1"
        ),
    )
    return Feasible(request, "sfpu", steps, setup, log_.code + exp_.code,
                    Check("unverified", "composed from two ttsim-checked rungs; the composition did not run"), notes)  # fmt: skip


def sfpi_setup() -> dict[str, str]:
    """The includes, scaffolding, and compute config of a kernel that inlines an SFPI rung."""
    sfpi_headers = ("common.h", "tile_move_copy.h", "eltwise_unary/eltwise_unary.h", "compute_kernel_api.h")
    includes = " ".join(f'#include "{tensix_harness.compute_include(header, False)}"' for header in sfpi_headers)
    return {
        "header": f"{includes} (compute_kernel_api.h under TRISC_MATH brings sfpi and the llk SFPU helpers)",
        "scaffolding": "compute kernel (TRISC): define the SFPI helper above namespace NAMESPACE { void MAIN { "
        "init_sfpu(c0, c16); ... } }",
        "compute config": "fp32_dest_acc_en = true, math_fidelity = HiFi2 (the SFPU reads the same at any fidelity); "
        "unpack_to_dest_mode UnpackToDestFp32 for the CBs copied into DST",
    }


def sfpi_rung(request: Request, tiles: int = 1) -> Answer:
    """The most accurate Tensix math kernel on SFPU lanes (tensix.toml's rungs) within ``max_ulp`` (the most accurate
    without one), checked on a Blackhole: its full source, which the compute kernel inlines, and the calls that run it
    on DST tile 0."""
    dtype = dtype_of(request)
    found = tensix.rungs(request.op, dtype)
    if not found:
        reason = f"no SFPI rung for {request.op} on {dtype}; a Tensix tile call has one accuracy"
        return bad(request, Why.BOUND, reason, "the request without max_ulp")
    within = [r for r in found if request.max_ulp is None or r.error_ulp <= request.max_ulp]
    if not within:
        best = found[0]
        return no(request, Why.NO_RUNG, f"the most accurate {request.op} rung, {best.name}, holds "
                  f"{best.error_ulp:.3g} ulp on the card", f"max_ulp {best.error_ulp:.3g}")  # fmt: skip
    rung = within[0] if request.max_ulp is None else within[-1]  # rungs are sorted most accurate first
    steps = (Step("sfpu", rung.init, tiles), Step("sfpu", rung.call, tiles))
    stock = stock_ulp(request.op, dtype)
    fast = (f"fast option: the tile call {request.op}_tile, {stock:.3g} ulp ({stock / 2**24:.3g} max relative error "
            f"on the card or ttsim): ask with --max-ulp {math.ceil(stock)}" if stock is not None else "")  # fmt: skip
    notes = (f"rung {rung.name}: {rung.error_ulp:.3g} ulp, measured on the card ({rung.card})",
             *((f"ttsim: {rung.ttsim}",) if rung.ttsim else ()), rung.note, *((fast,) if fast else ()))  # fmt: skip
    return Feasible(request, "sfpu", steps, sfpi_setup(), rung.code, Check("run", f"card: {rung.card}"), notes)


def mma_nearest(target: str, m: int, n: int, k: int, in_type: str = "f16") -> tuple[str, ...]:
    """The mma requests ``target`` takes that are closest to an ``m`` x ``n`` x ``k`` product: of ``in_type`` when the
    target takes it, else of every input type it takes."""
    inputs, swizzle, outputs, layouts = MMA_OPERANDS[target]

    def tile_(space: str, dtype: str, rows: int, cols: int, layout: str, swizzle: str = "none") -> Operand:
        return Operand(space, dtype, (rows, cols), layout, swizzle)  # type: ignore[arg-type]

    def request(in_type: str, acc_type: str, m_: int, n_: int, k_: int) -> str:
        a = tile_(inputs[0], in_type, m_, k_, layouts[0], swizzle)
        b = tile_(inputs[0], in_type, k_, n_, layouts[1], swizzle)
        return spell(a=a, b=b, c=tile_(outputs[0], acc_type, m_, n_, layouts[2]))

    if target == "cpu":
        return tuple(request(i, o, m, n, k) for i, o in tile.CPU_TYPES)
    if target in tile.SIMD:
        rows = -(-m // tile.CPU_MR) * tile.CPU_MR
        return tuple(request(d, d, rows, -(-n // tile.simd_lanes(target, d)) * tile.simd_lanes(target, d), k)
                     for d in ("f32", "f64"))  # fmt: skip
    if target == "sme":
        return tuple(request(i, o, m, n, k) for i, o in tile.TYPES["sme"])
    if target == "tensix":
        up = [max(32, -(-extent // 32) * 32) for extent in (m, n, k)]
        return tuple(request(d, d, *up) for d in tensix.dtypes())
    types = [t for t in tile.TYPES[target] if t[0] == in_type] or list(tile.TYPES[target])
    return tuple(request(i, o, bm, bn, tile.k_block(i)) for i, o in types for bm, bn in tile.GPU_TILES[target])


#: How a caller moves an mma input into the space its target reads, by target.
INTO_SPACE = {
    "sm90": "load it into shared memory first: ask copy with src global and dst shared:<type>:<rows>x<128 bytes of "
    "the type: 64 f16 or bf16, 128 e4m3 or e5m2>:row_major:b128 (TMA)",
    "gfx942": "load it into LDS first: ask copy with src global and dst shared:<type>:<rows>x<128 bytes of the type: "
    "64 f16 or bf16, 128 e4m3 or e5m2>:row_major:xor:8",
    "cpu": "the fallback reads memory through pointers: pass the arrays as global",
    **dict.fromkeys(tile.SIMD, "the FMA tile reads memory through pointers: pass the arrays as global"),
    "sme": "FMOPA reads its vectors from memory: pass the arrays as global",
    "tensix": "the reader kernel sends each tile into a circular buffer: pass tiles as tile_register",
}
INTO_SPACE["gfx90a"] = INTO_SPACE["gfx942"]
#: How a caller gives an mma input the swizzle its target reads.
INTO_SWIZZLE = {
    "sm90": "the kernel's wgmma descriptor reads 128B-swizzled rows: fill the tile with the TMA copy (dst swizzle "
    "b128, tensor map SWIZZLE_128B), and ask the mma with that swizzle",
    "gfx942": "the kernel reads LDS chunk c of row r at slot c ^ (r % 8): fill the tile with the LDS copy (dst swizzle "
    "xor:8), and ask the mma with that swizzle",
}
INTO_SWIZZLE["gfx90a"] = INTO_SWIZZLE["gfx942"]
#: How a caller gives an mma operand the layout its target reads.
INTO_LAYOUT = {
    ("sm90", "b"): "FP8 wgmma reads B K-contiguous only, so an e4m3 or e5m2 B is held transposed: keep Bt (N rows of "
    "K) in global memory and load it with the same TMA copy as A (tensor map over Bt), or transpose once on the host "
    "before the launch. An f16 or bf16 B may stay K rows of N: ask b row_major (wgmma's transpose-B form).",
    ("gfx942", "b"): "MFMA reads both inputs K-contiguous, so an e4m3 or e5m2 B is held transposed: keep Bt (N rows "
    "of K) in global memory and load it with the same LDS copy as A. An f16 or bf16 B may stay K rows of N: ask b "
    "row_major (each lane gathers its K values from LDS rows).",
    ("sme", "a"): "FMOPA takes one column of A per outer product, so A is held transposed. Keep At (K rows of M) in "
    "memory, or copy A into At once before the loop. Streaming mode has no gather to read a column in place.",
}
INTO_LAYOUT["gfx90a", "b"] = INTO_LAYOUT["gfx942", "b"]


def misplaced_input(target: str, name: str, operand: Operand) -> tuple[Why, str, str] | None:
    """Why the target's mma cannot read the input ``name`` from where, or with the swizzle, the request has it."""
    inputs, swizzle, _, _ = MMA_OPERANDS[target]
    if operand.space not in inputs:
        reason = f"{target} mma reads {name} from {' or '.join(inputs)}, not {operand.space}"
        return Why.SPACE, reason, INTO_SPACE[target]
    if not operand.relayout and not holds(operand, operand.layout, swizzle):
        legal = "no swizzle" if swizzle == "none" else f"swizzle {swizzle}"
        fix = INTO_SWIZZLE.get(target, f"{target} has no swizzle: ask with swizzle none")
        return Why.SWIZZLE, f"{target} mma reads {name} with {legal}, not {operand.swizzle}", fix
    return None


def b_rows(target: str, b: Operand) -> bool:
    """Whether the mma reads ``b`` as K rows of N, f16 and bf16 only: sm90's wgmma transpose-B form, CDNA's gather of
    each lane's K values from LDS rows."""
    return target in ("sm90", *tile.CDNA) and b.dtype in ("f16", "bf16") and b.layout == "row_major" and not b.relayout


def mma_layouts(target: str, b: Operand) -> tuple[str, str, str]:
    """The layouts of a, b, and c the target's mma reads for this ``b``."""
    a_layout, b_layout, c_layout = MMA_OPERANDS[target][3]
    return a_layout, "row_major" if b_rows(target, b) else b_layout, c_layout


def misplaced(target: str, a: Operand, b: Operand, c: Operand) -> tuple[Why, str, str] | None:
    """Why the target's mma cannot take its operands where and how the request has them: the reason's code, the
    reason, and the fix."""
    _, swizzle, outputs, _ = MMA_OPERANDS[target]
    layouts = mma_layouts(target, b)
    found = misplaced_input(target, "a", a) or misplaced_input(target, "b", b)
    if found:
        return found
    if c.space not in outputs:
        fix = f"accumulate in {outputs[0]} and store the result to {c.space} after the last K block"
        return Why.SPACE, f"{target} mma accumulates c in {' or '.join(outputs)}, not {c.space}", fix
    if not c.relayout and swizzled(c):
        return Why.SWIZZLE, f"{target} mma accumulates c without a swizzle, not {c.swizzle}", "ask c with swizzle none"
    for name, operand, layout in zip("abc", (a, b, c), layouts, strict=True):
        if not holds(operand, layout, swizzle if name != "c" else "none"):
            given = "the given relayout layout" if operand.relayout else operand.layout
            reason = f"{target} mma takes {name} {layout} ({MMA_LAYOUT[name, layout]}), not {given}"
            return Why.LAYOUT, reason, INTO_LAYOUT.get((target, name), f"hold {name} {layout}")
    return None


def renamed(target: str, a: Operand, b: Operand, c: Operand) -> tuple[str, ...]:
    """A note per operand the request spells otherwise than the target names its layout, but whose index map is the
    target's (``xor:8`` for sm90's ``b128`` on 128-byte rows, or relayout operations)."""
    swizzle, layouts_ = MMA_OPERANDS[target][1], mma_layouts(target, b)
    notes = []
    for name, operand, layout in zip("abc", (a, b, c), layouts_, strict=True):
        want = swizzle if name != "c" else "none"
        if operand.relayout or (operand.layout, operand.swizzle) != (layout, want):
            given = "the relayout operations given" if operand.relayout else f"{operand.layout}:{operand.swizzle}"
            notes.append(f"{name}: {given} is the same index map as {layout}:{want}, the layout {target} reads")
    return tuple(notes)


#: How a caller finishes an mma whose extents are not whole blocks: zeros add nothing to D = A x B + C.
PAD = ("pad A and B with zeros to the nearest multiple (K too) and C to its rows and columns, run the tile, and read "
       "back the m x n corner")  # fmt: skip


def cpu_target(isa: str) -> str:
    """The tile target of an mma asked on ``isa``: a vector ISA's own FMA tile, the compiler-vectorized fallback for the
    other CPU names (avx512_fp16), the ISA itself elsewhere."""
    return isa if isa in tile.SIMD or isa not in CPU else "cpu"


def mma(request: Request, verify: bool) -> Answer:
    """D = A x B + C on tiles, from the tile plans: the CPU fallback, SME's FMOPA, sm_90's wgmma, gfx942's MFMA, or
    Tensix's matmul_tiles. The inputs share one element type and sit where the target's instruction reads them."""
    ops = request.operands
    if not {"a", "b", "c"} <= ops.keys():
        target = cpu_target(request.target)
        return bad(request, Why.OPERANDS, "mma takes operands a (M x K), b (K x N), and c (M x N)",
                   *mma_nearest(target, 64, 64, 64, next(iter(ops.values())).dtype if ops else "f16"))  # fmt: skip
    a, b, c = ops["a"], ops["b"], ops["c"]
    target = cpu_target(request.target)
    if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[0] or c.shape != (a.shape[0], b.shape[1]):
        reason = f"shapes do not chain: a {a.shape}, b {b.shape}, c {c.shape}; a is M x K, b K x N, c M x N"
        return bad(request, Why.CHAIN, reason, *mma_nearest(target, 64, 64, 64, a.dtype))
    m, k, n = a.shape[0], a.shape[1], b.shape[1]
    nearest = mma_nearest(target, m, n, k, a.dtype)
    if a.dtype != b.dtype:
        return bad(
            request,
            Why.MIXED_TYPES,
            f"a is {a.dtype} and b is {b.dtype}; an mma multiplies inputs of one element type",
            *nearest,
        )
    if target == "tensix":
        return tensix_mma(request, m, n, k, nearest)
    try:
        found = tile.plan(target, m, n, k, a.dtype, c.dtype, b_rows(target, b))
    except KeyError as exc:
        code = Why.SHAPE if (a.dtype, c.dtype) in tile.TYPES[target] else Why.ELEMENT_TYPE
        gpu_shape = code is Why.SHAPE and target in tile.GPU_TILES
        block = (*next(iter(tile.GPU_TILES[target])), tile.k_block(a.dtype)) if gpu_shape else ()
        fix = PAD if code is Why.SHAPE else ""
        return no(request, code, str(exc.args[0]), *nearest, fix=fix, block=block)
    if misplaced_ := misplaced(target, a, b, c):
        return no(request, *misplaced_[:2], *nearest, fix=misplaced_[2])
    if verify:
        found = tile.verify(found)
        if found.verified == "failed":
            return no(request, Why.CHECK_FAILED, f"the tile program failed its check: {found.detail}")
    unit = (
        {"cpu": "vector", "sme": "za", "sm90": "warpgroup"}
        | dict.fromkeys(tile.CDNA, "mfma")
        | dict.fromkeys(tile.SIMD, "vector")
    )[target]
    check = Check(found.verified, found.detail)  # type: ignore[arg-type]
    steps = tuple(Step(unit, s) for s in found.steps)
    if target in tile.GPU_TILES and (grid := block_grid(target, m, n, k, a.dtype)):
        steps = (Step(unit, grid), *steps)
    notes: tuple[str, ...] = (found.layout, *renamed(target, a, b, c))
    if target == "sm90":  # two kernels: say which ranks first and why, derived from the shapes
        rank = tile.ranked(target, m, n, k, a.dtype)
        notes += ("ranked, derived from the instruction shapes (not measured): "
                  + "; ".join(f"{i + 1}. {r.spelled()}" for i, r in enumerate(rank)),)  # fmt: skip
    return Feasible(request, unit, steps, dict(found.descriptors), found.program, check, notes)


def block_grid(target: str, m: int, n: int, k: int, dtype: str, stages: int = 1) -> str:
    """The first step of a GPU mma whose C is larger than one thread block's tile, so the answer never passes a grid
    of blocks off as one block holding all of C; ``""`` when one block covers C."""
    bm, bn = tile.gpu_block(target, m, n, k, dtype, stages)
    if m <= bm and n <= bn:
        return ""
    return (
        f"C {m}x{n} is a grid of {-(-m // bm)} x {-(-n // bn)} thread blocks, each computing a {bm}x{bn} tile; no checked "
        f"kernel holds all of C in one block's registers"
    )


def tensix_mma(request: Request, m: int, n: int, k: int, nearest: tuple[str, ...]) -> Answer:
    """A Tensix matrix product: ``matmul_tiles`` on the FPU, one call per K tile, accumulated in DST, for every
    32 x 32 output tile; f32 operands are read at TF32."""
    a, b, c = (request.operands[name] for name in "abc")
    if m % 32 or n % 32 or k % 32:
        return no(request, Why.SHAPE, f"Tensix multiplies 32x32 tiles; got {m}x{n}x{k}", *nearest, block=(32, 32, 32))
    if a.dtype not in tensix.dtypes() or c.dtype not in tensix.dtypes():
        return no(
            request,
            Why.ELEMENT_TYPE,
            f"Tensix computes {', '.join(tensix.dtypes())}, not {a.dtype} into {c.dtype}",
            *nearest,
        )
    if c.dtype != a.dtype:
        return no(request, Why.ELEMENT_TYPE, f"the checked Tensix product packs c in the type of its inputs, "
                  f"{a.dtype}, not {c.dtype}", *nearest)  # fmt: skip
    if misplaced_ := misplaced("tensix", a, b, c):
        return no(request, *misplaced_[:2], *nearest, fix=misplaced_[2])
    row = next(r for r in tensix.rows() if r.op == "mma")
    check = ttsim_check(row, a.dtype)
    if isinstance(check, str):
        return no(request, Why.CHECK_FAILED, check)
    tiles = (m // 32) * (n // 32)
    init = tensix.card_spelled(row, "init")
    call = tensix.card_spelled(row, "call")
    steps = (Step("fpu", init), Step("fpu", call, tiles * (k // 32)), Step("fpu", "pack_tile(0, c16)", tiles))
    reader = (
        'dataflow kernel (void kernel_main(), #include "dataflow_api.h"): per output tile (mt, nt), for kt: '
        "A tile mt*Kt+kt into CB 0, B tile kt*Nt+nt into CB 1"
    )
    setup = tensix_setup(row, a.dtype) | {"reader": reader}
    code = f"{init};\n// per output tile: tile_regs_acquire(); for kt: {call}; ..."
    notes = (
        (
            "f32 operands reach the FPU as TF32 (A 10 mantissa bits, B 9), of which math_fidelity sets how many "
            "each product keeps; tt-metal 0.63 matmul_tiles takes "
            "6 arguments (including the trailing transpose flag)"
        ),
    )
    return Feasible(request, "fpu", steps, setup, code, check, notes)


def copy_check(target: str, verify: bool, dtype: str, rows: int = 64) -> Check | None:
    """The check of a GPU copy of a ``rows``-row box: the copy has no program of its own, so it is the check of the
    smallest tile program that runs it (None when that program failed)."""
    if not verify:
        return Check("unverified", f"runs inside the {target} tile program; not checked (verify off)")
    k = tile.k_block(dtype)
    found = tile.verify(tile.plan(target, rows, rows, k, dtype, "f64" if dtype == "f64" else "f32"))
    if found.verified == "failed":
        return None
    basis = f"the {target} {rows}x{rows}x{k} {dtype} tile program that runs this copy: {found.detail}"
    return Check(found.verified, basis)  # type: ignore[arg-type]


def covering(src: Operand, box: tuple[int, ...], width: int, dtype: str) -> tuple[int, int]:
    """The global tile a nearest request names: ``src``'s extents grown to hold one box (rows) and one K block
    (columns, whole K blocks), so the request it names is itself feasible."""
    rows, cols = src.shape if len(src.shape) == 2 and src.dtype == dtype else (256, 256)
    return max(rows, box[0]), -(-max(cols, width) // width) * width


def copy(request: Request, verify: bool) -> Answer:
    """A copy between two spaces: a CPU's vector load or store, sm_90's TMA into a 128B-swizzled shared tile, or
    CDNA's XOR-swizzled LDS stores. A copy converts nothing, so both sides share one element type."""
    ops = request.operands
    if not {"src", "dst"} <= ops.keys():
        return bad(request, Why.OPERANDS, "copy takes operands src and dst")
    src, dst = ops["src"], ops["dst"]
    if request.target in CPU:
        return cpu_copy(request, src, dst)
    if request.target == "tensix":
        return tensix_copy(request, src, dst)
    if request.target not in tile.GPU_TILES:  # sme: no copy row yet
        return no(request, Why.NOT_COVERED, f"no checked row covers a {request.target} copy from {src.space} to "
                  f"{dst.space}")  # fmt: skip
    taken = list(dict.fromkeys(i for i, _ in tile.TYPES[request.target]))
    dtype = dst.dtype if dst.dtype in taken else "f16"  # the type of the nearest requests
    width = tile.k_block(dtype)
    box = dst.shape if len(dst.shape) == 2 and dst.shape[0] in (64, 128) else (64, width)
    source = Operand("global", dtype, covering(src, box, width, dtype))
    if request.target == "sm90" and src.space == "global":
        return tma_copy(request, src, dst, source, verify)
    if request.target == "sm90" and (src.space, dst.space) == ("shared", "global"):
        return tma_store(request, src, dst, verify)
    if request.target in tile.CDNA and (src.space, dst.space) == ("global", "shared"):
        return lds_copy(request, src, dst, Operand("shared", dtype, (64, width), "row_major", "xor:8"), source,
                        verify)  # fmt: skip
    return no(
        request,
        Why.NOT_COVERED,
        f"no checked row covers a {request.target} copy from {src.space} to {dst.space}",
        fix="write it as plain device code, each thread moving its own elements, and check it with score",
    )


#: A Tensix tile: 32 x 32 elements, one page of a DRAM buffer and one slot of a circular buffer.
TENSIX_TILE = 32


def cb_dst_move(request: Request, op: str, tiles: int) -> Answer:
    """A tile between a circular buffer and DST (design T5): copy_tile unpacks it into DST (``load``), pack_tile packs
    DST into the CB (``store``), as the row ran on ttsim, bit for bit."""
    dtype = request.operands["dst"].dtype
    row = next(r for r in tensix.rows() if r.op == op)
    check = ttsim_check(row, dtype)
    if isinstance(check, str):  # a card-measured SFPI kernel of the op is the way out
        return no(request, Why.CHECK_FAILED, check, fix="".join(rung_hint(r) for r in tensix.rungs(row.op, dtype)[:1]))
    init, call = tensix.card_spelled(row, "init"), tensix.card_spelled(row, "call")
    unit = row.unit.lower()
    steps = (Step(unit, init), Step(unit, call, tiles))
    notes = (row.note, f"{tiles} tile(s): dst counts DST tiles from 0, at most 8 (4 with fp32_dest_acc_en) per acquire")
    return Feasible(request, unit, steps, tensix_setup(row, dtype), f"{init};\n{call};", check, notes)


def tensix_copy(request: Request, src: Operand, dst: Operand) -> Answer:
    """Whole tiles between DRAM (``global``, an interleaved buffer read through a ``TensorAccessor``) and a circular
    buffer in the core's L1 (``shared``), in the spelling of the Tensix backend's reader and writer kernels: the reader reserves
    CB slots, reads tile pages over the NoC, waits on the read barrier, then pushes; the writer waits for the tiles,
    writes them, waits on the write barrier, then pops. No multicast and no core-to-core copy: an agent adds those."""
    nearest = (spell(src=Operand("global", "f32", (32, 32)), dst=Operand("shared", "f32", (32, 32))),
               spell(src=Operand("shared", "f32", (32, 32)), dst=Operand("global", "f32", (32, 32))))  # fmt: skip
    if src.dtype != dst.dtype:
        return bad(request, Why.MIXED_TYPES, f"a copy converts nothing: src is {src.dtype}, dst is {dst.dtype}",
                   *nearest)  # fmt: skip
    if src.shape != dst.shape or len(dst.shape) != 2 or any(e % TENSIX_TILE for e in dst.shape):
        return no(request, Why.SHAPE, "a Tensix copy moves whole 32 x 32 tiles, the same box on both sides", *nearest)
    if refused := two_orders(request):
        return refused
    tiles = dst.shape[0] * dst.shape[1] // TENSIX_TILE**2
    if {src.space, dst.space} == {"shared", "tile_register"}:
        if dst.dtype not in tensix.dtypes():
            return no(request, Why.ELEMENT_TYPE, f"Tensix moves {', '.join(tensix.dtypes())} tiles", *nearest)
        return cb_dst_move(request, "load" if src.space == "shared" else "store", tiles)
    if dst.dtype != "f32":
        return no(request, Why.ELEMENT_TYPE, "the Tensix programs that ran move float32 tiles", *nearest)
    if (src.space, dst.space) == ("global", "shared"):
        steps = (Step("noc", "cb_reserve_back(cb, n)"),
                 Step("noc", "noc_async_read_tile(first + t, accessor, get_write_ptr(cb) + t * tile_bytes)", tiles),
                 Step("noc", "noc_async_read_barrier()"), Step("noc", "cb_push_back(cb, n)"))  # fmt: skip
        body = (
            "cb_reserve_back(cb, n);\nuint32_t w = get_write_ptr(cb);\n"
            "for (uint32_t t = 0; t < n; ++t) noc_async_read_tile(first + t, accessor, w + t * tile_bytes);\n"
            "noc_async_read_barrier();  // wait on=noc\ncb_push_back(cb, n);"
        )
        completion, what = (
            Completion("noc", "wait on=noc"),
            "the reader kernel's side: compute takes the tiles with cb_wait_front",
        )
    elif (src.space, dst.space) == ("shared", "global"):
        steps = (Step("noc", "cb_wait_front(cb, n)"),
                 Step("noc", "noc_async_write_tile(first + t, accessor, get_read_ptr(cb) + t * tile_bytes)", tiles),
                 Step("noc", "noc_async_write_barrier()"), Step("noc", "cb_pop_front(cb, n)"))  # fmt: skip
        body = (
            "cb_wait_front(cb, n);\nuint32_t r = get_read_ptr(cb);\n"
            "for (uint32_t t = 0; t < n; ++t) noc_async_write_tile(first + t, accessor, r + t * tile_bytes);\n"
            "noc_async_write_barrier();  // wait on=noc_write\ncb_pop_front(cb, n);"
        )
        completion, what = (
            Completion("noc_write", "wait on=noc_write"),
            "the writer kernel's side: compute fills the tiles with cb_push_back",
        )
    else:
        return no(request, Why.NOT_COVERED, f"no checked row covers a tensix copy from {src.space} to {dst.space}: "
                  "DRAM (global), a core's circular buffer (shared), and DST (tile_register) only",
                  *nearest)  # fmt: skip
    signature = "// n tiles; accessor = TensorAccessor(TensorAccessorArgs<0>(), addr, tile_bytes), tile_bytes = get_tile_size(cb)"
    setup = {
        "header": f'#include "{tensix_harness.dataflow_include(False)}" (declares TensorAccessor, TensorAccessorArgs, '
        'cb_*, noc_async_*; never #include "tensor_accessor.h")',
        "scaffolding": "reader/writer dataflow kernel: void kernel_main() { ... } (not namespace NAMESPACE / void MAIN)",
    }
    return Feasible(request, "noc", steps, setup, f"{signature}\n{body}\n",
                    manual_check("tensix", completion.token),
                    (what, f"{tiles} tile(s) of {TENSIX_TILE} x {TENSIX_TILE}; the NoC moves pages of one tile each",
                     "no handle per transfer: the barrier completes every read (write) the core issued"),
                    completion)  # fmt: skip


def converting(request: Request, src: Operand, dst: Operand, nearest: tuple[str, ...]) -> Answer | None:
    """The refusal of a copy that would convert the element type or transpose, or None."""
    if src.dtype != dst.dtype:
        return bad(
            request, Why.MIXED_TYPES, f"a copy converts nothing: src is {src.dtype}, dst is {dst.dtype}", *nearest
        )
    return two_orders(request)


def cpu_copy(request: Request, src: Operand, dst: Operand) -> Answer:
    """A CPU copy is a vector load (memory to a register) or a store (a register to memory) of one register."""
    in_register = {"vector", "register"}
    memory, register = (src, dst) if dst.space in in_register else (dst, src)
    lanes = load().isa(request.target).lanes.get(register.dtype, 0)
    one = Operand("vector", register.dtype, (lanes,) if lanes else ())
    nearest = (spell(src=Operand("global", one.dtype, one.shape), dst=one),
               spell(src=one, dst=Operand("global", one.dtype, one.shape)))  # fmt: skip
    if swizzled(src) or swizzled(dst):
        return no(request, Why.SWIZZLE, "a CPU has no swizzle", *nearest)
    if register.space not in in_register or memory.space != "global":
        return no(request, Why.SPACE, f"a CPU copy loads global memory into a register or stores it back, not {src.space} to "
                  f"{dst.space}", *nearest)  # fmt: skip
    if refused := converting(request, src, dst, nearest):
        return refused
    op = "load" if dst is register else "store"
    moved_, held = math.prod(register.shape), math.prod(memory.shape)
    if register.shape and memory.shape and held < moved_:
        side = "src" if memory is src else "dst"
        return no(request, Why.SHAPE, f"{side} holds {held} elements, fewer than the {moved_} the {op} moves", *nearest)
    if lanes and register.shape and register.shape[-1] % lanes:  # rows of a tile are whole registers
        return uneven(request, request.target, register.dtype, register.shape[-1], lanes, "src", "dst", op=op)
    whole = Operand("vector", register.dtype, (moved_,) if register.shape else one.shape)
    answer = vector_op(Request(request.target, op, {"x": whole}), verify=False)
    if isinstance(answer, Feasible) and register.shape and memory.shape and held > moved_:
        block = f"a block of {moved_} of the {held} elements: offset the pointer by the block's start"
        answer = dataclasses.replace(answer, notes=(*answer.notes, block))
    return dataclasses.replace(answer, request=request)


def tma_refusal(request: Request, src: Operand, dst: Operand, nearest: str, dtype: str) -> Answer | None:
    """Why the checked TMA load cannot copy ``src`` into ``dst`` (space, element type, swizzle, box, layout, the
    source's extent), or None; ``dtype`` is the element type of the ``nearest`` request."""
    taken = [i for i, _ in tile.TYPES["sm90"]]
    width = tile.k_block(dtype)
    if dst.space != "shared":
        return no(request, Why.SPACE, f"TMA writes shared memory only, not {dst.space}", nearest)
    if dst.dtype not in taken:
        return no(request, Why.ELEMENT_TYPE, f"the checked TMA load fills {', '.join(taken)} tiles with the 128B "
                  f"swizzle, not {dst.dtype}", nearest)  # fmt: skip
    if not holds(dst, "row_major", "b128"):
        return no(request, Why.SWIZZLE, f"the checked TMA load fills a {dtype} tile with the 128B swizzle", nearest)
    if dst.shape not in ((64, width), (128, width)):
        return no(request, Why.SHAPE, f"a TMA box here is 128 bytes wide ({width} {dtype}) and 64 or 128 rows",
                  nearest)  # fmt: skip
    if src.dtype != dst.dtype:
        return bad(request, Why.MIXED_TYPES, f"TMA converts nothing: src is {src.dtype}, dst is {dst.dtype}", nearest)
    if (
        len(src.shape) != 2
        or src.shape[0] < dst.shape[0]
        or src.shape[1] < dst.shape[1]
        or (
            src.shape[1] * tile.GPU_BYTES[dtype] % 16  # the tensor map's row stride is a multiple of 16 bytes
        )
    ):
        return no(
            request,
            Why.SHAPE,
            f"the tensor map describes a two-dimensional global tile at least the box {dst.shape}, whose rows are a "
            "whole multiple of 16 bytes",
            nearest,
        )
    if swizzled(src):
        return no(request, Why.SWIZZLE, "TMA reads an unswizzled global tile", nearest)
    if not holds(src, "row_major", "none"):
        return no(request, Why.LAYOUT, "the checked TMA load copies row-major tiles", nearest)
    return None


def tma_setup(dtype: str, rows: int) -> dict[str, str]:
    """What a TMA load of a ``rows``-row box of ``dtype`` needs set up: the tensor map, the aligned shared tile and
    its barrier, the type note of an FP8 type, and the launch."""
    width = tile.k_block(dtype)
    map_type, size = {"f16": "FLOAT16", "bf16": "BFLOAT16"}.get(dtype, "UINT8"), tile.GPU_BYTES[dtype]
    setup = {"tensor map": f"alloy_make_tmap<{tile.ELEM[dtype]}>(&map, global, rows, K, {rows}): {map_type}, box "
             f"{{{width}, {rows}}}, SWIZZLE_128B; the global address 16-byte aligned, K * {size} a multiple of 16",
             "shared tile": f"__shared__ alignas(1024) uint8_t tile[{rows} * 128] (the 128B swizzle needs 1024-byte "
             "alignment)", "barrier": "__shared__ alignas(8) uint64_t bar, initialized by one thread, then "
             "fence.proxy.async.shared::cta"}  # fmt: skip
    if dtype in tile.FP8_NAMES["sm90"]:
        setup["type"] = tile.type_note("sm90", dtype)
    setup["launch"] = (
        f"as the tile program: grid dim3(N / BN, M / BM), {tile.GPU_THREADS['sm90', rows]} threads per block (one "
        f"warpgroup per 64 rows); one elected thread (threadIdx.x == 0) issues the TMA, and every thread then waits"
    )
    return setup


def tma_copy(request: Request, src: Operand, dst: Operand, source: Operand, verify: bool) -> Answer:
    """sm_90's TMA: one box of a row-major global tile (f16, bf16, e4m3, or e5m2) into a 128B-swizzled shared tile."""
    dtype = source.dtype
    width = tile.k_block(dtype)
    rows = dst.shape[0] if len(dst.shape) == 2 and dst.shape[0] in (64, 128) else 64
    nearest = spell(src=source, dst=Operand("shared", dtype, (rows, width), "row_major", "b128"))
    if refused := tma_refusal(request, src, dst, nearest, dtype):
        return refused
    setup = tma_setup(dtype, rows)
    # the wait is the completion's own request (wait on=mbarrier): the copy only issues
    steps = (Step("tma", f"mbarrier.arrive.expect_tx with {rows * 128} bytes"),
             Step("tma", "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"))  # fmt: skip
    issue = (f"if (threadIdx.x == 0) {{ alloy_mbar_arrive_expect_tx(bar, {rows * 128}); "
             "alloy_tma_load_2d(tile, map, bar, k0, row0); }")  # fmt: skip
    signature = "void alloy_copy_tma(void* tile, const CUtensorMap* map, uint64_t* bar, int k0, int row0)"
    code = device_code(gpu_helpers("sm90"), signature, issue)
    setup["build"] = gpu_build("sm90")
    if (check := copy_check("sm90", verify, dtype, rows)) is None:
        return no(request, Why.CHECK_FAILED, "the sm90 tile program that runs this copy failed its check")
    return Feasible(request, "tma", steps, setup, code, check)


def tma_store(request: Request, src: Operand, dst: Operand, verify: bool) -> Answer:
    """sm_90's TMA store: one 128B-swizzled shared box (64 or 128 rows of 128 bytes) into a row-major global tile, the
    reverse of the TMA load through the same tensor map. A box crossing the global edge writes its inside only."""
    taken = [i for i, _ in tile.TYPES["sm90"] if i in tile.F32_ACC]
    dtype = src.dtype if src.dtype in taken else "f16"
    width = tile.k_block(dtype)
    rows = src.shape[0] if len(src.shape) == 2 and src.shape[0] in (64, 128) else 64
    box = Operand("shared", dtype, (rows, width), "row_major", "b128")
    nearest = spell(src=box, dst=Operand("global", dtype, (256, 256)))
    if src.dtype != dst.dtype:
        return bad(request, Why.MIXED_TYPES, f"TMA converts nothing: src is {src.dtype}, dst is {dst.dtype}", nearest)
    if src.dtype not in taken:
        return no(request, Why.ELEMENT_TYPE, f"the checked TMA store moves {', '.join(taken)} boxes, not {src.dtype}",
                  nearest)  # fmt: skip
    if not holds(src, "row_major", "b128") or src.shape != (rows, width):
        return no(request, Why.SHAPE, f"a TMA box here is 64 or 128 rows of 128 bytes ({width} {dtype}) with the 128B "
                  "swizzle", nearest)  # fmt: skip
    if len(dst.shape) != 2 or dst.shape[1] * tile.GPU_BYTES[dtype] % 16 or not holds(dst, "row_major", "none"):
        return no(request, Why.SHAPE, "the tensor map describes a row-major two-dimensional global tile whose rows "
                  "are a whole multiple of 16 bytes", nearest)  # fmt: skip
    setup = tma_setup(dtype, rows) | {"build": gpu_build("sm90")}
    del setup["barrier"]  # a store completes through its bulk group, not an mbarrier
    setup["launch"] = (
        "one elected thread (threadIdx.x == 0) issues the store, after the block's writes to the tile and a __syncthreads"
    )
    steps = (Step("tma_store", "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group"),)
    issue = "if (threadIdx.x == 0) alloy_tma_store_2d(map, tile, k0, row0);"
    code = device_code(gpu_helpers("sm90"), "void alloy_store_tma(const CUtensorMap* map, const void* tile, int k0, "
                       "int row0)", issue)  # fmt: skip
    if verify:
        found = tile.verify(tile.tma_store_plan(dtype))
        if found.verified == "failed":
            return no(request, Why.CHECK_FAILED, f"the sm90 TMA store program failed its check: {found.detail}")
        check = Check(found.verified, f"the sm90 TMA load-and-store program of {dtype} boxes: {found.detail}")  # type: ignore[arg-type]
    else:
        check = Check("unverified", "the sm90 TMA load-and-store program; not checked (verify off)")
    notes = (("a box crossing the global edge writes its inside only; the shared tile is free again after wait "
              "on=bulk_group (cp.async.bulk.wait_group.read 0)"),)  # fmt: skip
    return Feasible(request, "tma_store", steps, setup, code, check, notes)


#: Check statuses from the weakest.
STRENGTH = {"unverified": 0, "compiled": 1, "run": 2}


def lds_copy(request: Request, src: Operand, dst: Operand, tile_: Operand, source: Operand, verify: bool) -> Answer:
    """CDNA's copy of one 64-row K block from global memory into an LDS tile, each 16-byte chunk at the XOR-swizzled
    slot the mma reads; ``tile_`` and ``source`` are the nearest request's operands."""
    taken = list(dict.fromkeys(i for i, _ in tile.TYPES[request.target]))
    dtype = tile_.dtype
    width = tile.k_block(dtype)
    nearest = spell(src=source, dst=tile_)
    if src.dtype != dst.dtype:
        return bad(request, Why.MIXED_TYPES, f"a copy converts nothing: src is {src.dtype}, dst is {dst.dtype}",
                   nearest)  # fmt: skip
    if dst.dtype not in taken:
        return no(request, Why.ELEMENT_TYPE, f"the checked LDS load copies {', '.join(taken)} tiles on "
                  f"{request.target}, not {dst.dtype}", nearest)  # fmt: skip
    if len(dst.shape) != 2 or dst.shape != (64, width):
        return no(request, Why.SHAPE, f"the checked LDS load fills a tile of 64 rows of 128 bytes ({width} "
                  f"{dtype}, 8 chunks of 16 bytes)", nearest)  # fmt: skip
    row_bytes = src.shape[1] * tile.GPU_BYTES[dtype] if len(src.shape) == 2 else 0
    if len(src.shape) != 2 or src.shape[0] < 64 or src.shape[1] < width or row_bytes % 16:
        return no(request, Why.SHAPE, f"the LDS load reads one 64 x {width} box of a row-major global tile whose "
                  "rows are whole 16-byte chunks: the source must hold the box", nearest)  # fmt: skip
    if not holds(dst, "row_major", "xor:8") or swizzled(src):
        return no(request, Why.SWIZZLE, "the checked LDS load stores each chunk at slot chunk ^ (row % 8) (dst "
                  "swizzle xor:8) from an unswizzled global tile", nearest)  # fmt: skip
    if not holds(src, "row_major", "none"):
        return no(request, Why.LAYOUT, "the checked LDS load copies row-major tiles", nearest)
    steps = (Step("lds", "global_load_dwordx4"), Step("lds", "ds_write_b128 at slot chunk ^ (row % 8)"))
    spelled = "sA[r * 8 + (c ^ (r & 7))] = *reinterpret_cast<const alloy_long2*>(a + r * row_bytes + 16 * c);"
    loop = ("for (int it = 0; it < 2; ++it) {  // 512 chunks of 16 bytes per 64-row tile, 256 threads\n"
            "  const int idx = threadIdx.x + 256 * it, r = idx / 8, c = idx % 8;\n"
            f"  {spelled}\n}}")  # fmt: skip
    signature = "void alloy_copy_lds(alloy_long2* sA, const char* a, long row_bytes)"
    code = device_code(gpu_helpers(request.target), signature, loop)
    if (check := copy_check(request.target, verify, dtype)) is None:
        return no(request, Why.CHECK_FAILED, f"the {request.target} tile program that runs this copy failed its check")
    notes = ("16 bytes per lane; a points at the block's first element (row 0, column k0)",)
    return Feasible(request, "lds", steps, {"build": gpu_build(request.target)}, code, check, notes)


def asked(
    requests: Sequence[Request], verify: bool, kept: dict[int, Feasible]
) -> list[Feasible] | Infeasible | Invalid:
    """``ask`` of each request but the ``kept`` answers, or the first refusal, naming the request's index."""
    answers: list[Feasible] = []
    for i, request in enumerate(requests):
        answer = kept[i] if i in kept else ask(request, verify=verify)
        if not isinstance(answer, Feasible):
            return dataclasses.replace(answer, reason=f"request {i} ({request.op}): {answer.reason}")
        answers.append(answer)
    return answers


def ask_all(requests: Sequence[Request], verify: bool = True) -> Combined | Infeasible | Invalid:
    """The answers to ``requests`` as one kernel on one target. On a GPU, a copy into shared memory must write one K
    block that the list's mma loads, from the global matrix it loads; the copy and the mma then carry the check of the
    tile program that runs both. The tile programs run one mma each, so a list holds at most one; copies with
    ``stage=1`` make it the double-buffered tile program. A refused request is refused with its index."""
    if not requests:
        return bad(None, Why.OPERANDS, "a kernel names at least one request", "a list of requests")
    targets = sorted({r.target for r in requests})
    if len(targets) > 1:
        return bad(requests[0], Why.MIXED_TARGETS, f"one kernel runs on one target, not {', '.join(targets)}",
                   *(f"target {t}" for t in targets))  # fmt: skip
    mmas = [i for i, r in enumerate(requests) if r.op == "mma"]
    if len(mmas) > 1:
        return no(requests[mmas[1]], Why.COMBINE, f"requests {mmas[0]} and {mmas[1]} are both mma; a tile program "
                  "runs one mma, so no program checks them together", fix="ask each mma with its copies alone")  # fmt: skip
    answers = asked(requests, False, {})
    if not isinstance(answers, list):
        return answers
    fed = feeds(requests, mmas[0]) if mmas and requests[0].target in DIALECT else {}
    if isinstance(fed, Infeasible):
        return fed
    if verify:
        answers = asked(requests, True, {i: answers[i] for i in fed})
        if not isinstance(answers, list):
            return answers
    if any(requests[i].stage for i in fed):
        staged = two_stage(requests[mmas[0]], answers[mmas[0]], verify)
        if not isinstance(staged, Feasible):
            return staged
        answers[mmas[0]] = staged
    for i in fed:
        answers[i] = carried(answers[i], answers[mmas[0]].check, mmas[0])
    order = checked_order(requests, answers, fed, mmas)
    if isinstance(order, Infeasible):
        return order
    weakest = min((a.check for a in answers), key=lambda c: STRENGTH[c.status])
    basis = combined_basis(requests, answers, fed, mmas)
    return Combined(tuple(answers), tuple(f"copy {i} fills {name} of mma {mmas[0]}" for i, name in fed.items()),
                    Check(weakest.status, basis), order)  # fmt: skip


def two_stage(request: Request, answer: Feasible, verify: bool) -> Answer:
    """The mma of a list whose copies fill two shared-memory stages: the double-buffered tile kernel's program and
    check in place of the one-stage kernel's."""
    a, b, c = (request.operands[name] for name in "abc")
    m, k, n = a.shape[0], a.shape[1], c.shape[1]
    try:
        found = tile.gpu_plan(request.target, m, n, k, a.dtype, c.dtype, stages=2, b_rows=b_rows(request.target, b))
    except KeyError as exc:
        return no(request, Why.COMBINE, str(exc.args[0]), *mma_nearest(request.target, 64, 64, 64, a.dtype))
    if verify:
        found = tile.verify(found)
        if found.verified == "failed":
            return no(request, Why.CHECK_FAILED, f"the two-stage tile program failed its check: {found.detail}")
    grid = block_grid(request.target, m, n, k, a.dtype, stages=2)
    steps = tuple(Step(answer.unit, s) for s in ((grid, *found.steps) if grid else found.steps))
    return dataclasses.replace(answer, steps=steps, setup=dict(found.descriptors), code=found.program,
                               check=Check(found.verified, found.detail))  # type: ignore[arg-type]  # fmt: skip


def carried(copy: Feasible, mma_check: Check, mma: int) -> Feasible:
    """A copy that feeds the mma of request ``mma``, with that mma's tile-program check."""
    basis = f"the tile program of request {mma} (mma), which runs this copy" + (
        f": {mma_check.basis}" if mma_check.basis else ""
    )
    return dataclasses.replace(copy, check=Check(mma_check.status, basis))


def combined_basis(requests: Sequence[Request], answers: list[Feasible], fed: dict[int, str], mmas: list[int]) -> str:
    """Which of the kernel's requests one program checks together (the mma, the copies it is fed by, the waits and
    fences), and which alone: without an mma no program runs them together."""
    waits = {i for i, r in enumerate(requests) if r.op in ("wait", "fence")}
    together: set[int] = set(fed) | set(mmas) | waits if mmas else set()
    if len(requests) == 1:
        return answers[0].check.basis
    if len(together) == len(requests):
        one = answers[mmas[0]].check.basis
        return f"one program runs all {len(requests)} requests" + (f": {one}" if one else "")
    alone = ", ".join(str(i) for i in range(len(requests)) if i not in together)
    return f"requests {alone} are checked alone, not in one program with the others"


def retired_by(
    answers: Sequence[Feasible], requests: Sequence[Request], producer: int, wait_at: int, token: str
) -> bool:
    """Whether wait ``wait_at`` on ``token`` retires ``producer``: at least ``depth`` younger counter increments lie
    strictly between ``producer`` and ``wait_at`` (so leaving at most ``depth`` younger ops in flight retires it)."""
    younger = 0
    for k in range(producer + 1, wait_at):
        comp = answers[k].completion
        if comp is not None and comp.token == token:
            younger += comp.count
    return younger >= requests[wait_at].depth


def async_readers(requests: Sequence[Request], fed: dict[int, str], mmas: Sequence[int], producer: int) -> list[int]:
    """Indices of requests that consume the operand written by async request ``producer``."""
    if producer in fed:
        return [] if requests[producer].stage else [mmas[0]]
    source = requests[producer]
    if source.target not in ("softhier", "tensix"):
        return []
    dst = source.operands.get("dst")
    if source.op == "copy" and dst is not None and dst.space == "shared" and source.stage:
        return []  # a later stage's buffer: the next iteration reads it; the list's requests read stage 0
    if source.op == "copy" and dst is not None and dst.space == "shared":
        return [
            j
            for j in range(producer + 1, len(requests))
            if requests[j].op not in ("wait", "fence", "barrier")
            and not (
                requests[j].op == "copy"
                and (other_dst := requests[j].operands.get("dst")) is not None
                and other_dst.space == "shared"
            )
            and any(
                opnd.space == "shared"
                for name, opnd in requests[j].operands.items()
                if not (requests[j].op == "copy" and name == "dst")
            )
        ]
    if source.target == "softhier" and source.op == "mma":
        return [
            j
            for j in range(producer + 1, len(requests))
            if requests[j].op == "copy"
            and (src := requests[j].operands.get("src")) is not None
            and src.space == "shared"
        ]
    return []


def early_fix(requests: Sequence[Request], i: int, reader: int, wait: str) -> str:
    """The fix of an early read: the wait before the reader, and for a copy the stage tag of a prefetch."""
    prefetch = f", or give request {i} stage=1 if it prefetches the next tile" if requests[i].op == "copy" else ""
    return f"put `{wait}` between requests {i} and {reader}{prefetch}"


def checked_order(
    requests: Sequence[Request], answers: Sequence[Feasible], fed: dict[int, str], mmas: Sequence[int]
) -> tuple[str, ...] | Infeasible:
    """:func:`ordering`, after refusing the first copy of an explicit list that writes a shared buffer an asynchronous
    request still reads (a write after read)."""
    explicit = any(r.op in ("wait", "fence") for r in requests)
    found = [
        (i, k)
        for i in range(len(requests))
        if explicit and (k := overwritten_in_flight(requests, answers, i)) is not None
    ]
    if not found:
        return ordering(requests, answers, fed, mmas)
    i, busy = found[0]
    token = answers[busy].completion.token  # type: ignore[union-attr]
    return no(
        requests[i],
        Why.ORDER,
        f"request {i} (copy) overwrites shared memory that request {busy} "
        f"({requests[busy].op}) still reads: no `wait on={token}` between them",
        f"wait on={token}",
        fix=f"put `wait on={token}` before request {i}, or give request {i} stage=1 to fill the other buffer",
    )


def overwritten_in_flight(requests: Sequence[Request], answers: Sequence[Feasible], i: int) -> int | None:
    """The asynchronous request that still reads the shared buffer copy ``i`` writes (a write after read), or None.
    SoftHier and Tensix only; a buffer is the copy's stage (0 unless tagged), and a reader reads stage 0. A reader is
    retired by a wait on its token between it and the copy."""
    copy = requests[i]
    dst = copy.operands.get("dst")
    if copy.target not in ("softhier", "tensix") or copy.op != "copy" or dst is None or dst.space != "shared":
        return None
    for k in range(i):
        done, reader = answers[k].completion, requests[k]
        reads_shared = any(
            o.space == "shared" for name, o in reader.operands.items() if not (reader.op == "copy" and name == "dst")
        )
        if done is None or not reads_shared or reader.stage != copy.stage:
            continue
        if not any(r.op == "wait" and r.on == done.token and retired_by(answers, requests, k, j, done.token)
                   for j, r in enumerate(requests[k + 1:i], k + 1)):  # fmt: skip
            return k
    return None


def same_tile(dst: Operand, block: Operand) -> bool:
    """Whether ``dst`` matches ``block`` in space, type, shape, and bijective index map (``layouts.same``)."""
    return (dst.space, dst.dtype, dst.shape) == (block.space, block.dtype, block.shape) and holds(
        dst, block.layout, block.swizzle
    )


def ordering(
    requests: Sequence[Request], answers: Sequence[Feasible], fed: dict[int, str], mmas: Sequence[int]
) -> tuple[str, ...] | Infeasible:
    """The waits and fences a kernel needs between its asynchronous work and the requests that read it (design 2.9).
    A list that states any ``wait`` or ``fence`` must state every one, in an order that reads nothing early: else it
    is refused with the missing request and where it goes. A list that states none gets them, in order, as the
    answer's ``order``."""
    explicit = any(r.op in ("wait", "fence") for r in requests)
    needed: list[str] = []
    fenced: set[str] = set()  # a fence orders every later request, so each kind goes before the first that needs it
    for i, answer in enumerate(answers):
        readers = async_readers(requests, fed, mmas, i)
        if readers and readers[0] < i:
            return no(requests[readers[0]], Why.ORDER, f"request {readers[0]} (mma) comes before request {i} (copy), "
                      "which fills its input", fix=f"move request {i} before request {readers[0]}")  # fmt: skip
        done = answer.completion
        if done is None:
            continue
        for fence in done.fences:
            kind = fence.split("=", 1)[1]
            if explicit and not any(r.op == "fence" and r.kind == kind for r in requests[:i]):
                return no(requests[i], Why.ORDER, f"request {i} ({requests[i].op} on {answer.unit}) needs `{fence}` "
                          "before it", fence, fix=f"put `{fence}` before request {i}")  # fmt: skip
            if kind not in fenced:
                needed.append(f"{fence} before request {i}")
                fenced.add(kind)
        waits = [
            j
            for j in range(i + 1, len(requests))
            if requests[j].op == "wait"
            and requests[j].on == done.token
            and retired_by(answers, requests, i, j, done.token)
        ]
        if explicit and not waits:
            return no(requests[i], Why.ORDER, f"request {i} ({requests[i].op} on {answer.unit}) is never completed: "
                      f"`{done.wait}` must follow it", done.wait, fix=f"put `{done.wait}` after request {i}")  # fmt: skip
        early = [j for j in readers if explicit and j < waits[0]]
        if early:
            return no(requests[early[0]], Why.ORDER, f"request {early[0]} reads what request {i} ({requests[i].op}) "
                      f"writes before `{done.wait}`", done.wait, fix=early_fix(requests, i, early[0], done.wait))  # fmt: skip
        needed.append(f"{done.wait} after request {i}" + (f", before request {readers[0]}" if readers else ""))
    return () if explicit else tuple(needed)


def b_source(target: str, b: Operand, bn: int) -> tuple[str, tuple[int, int], tuple[int, int]]:
    """What the tile program of an mma with the input ``b`` (K x N) loads for it: B or its transpose, the shape of that
    matrix, and the box of one load. ``bn`` are the columns of C per thread block."""
    (k, n), kb = b.shape, tile.k_block(b.dtype)
    return ("B", (k, n), (kb, kb)) if b_rows(target, b) else ("Bt", (n, k), (bn, kb))


def stages_of(requests: Sequence[Request]) -> int:
    """The shared-memory stages of the tile kernel a list runs: two when a copy names a stage other than 0."""
    return 2 if any(r.stage for r in requests) else 1


def feeds(requests: Sequence[Request], j: int) -> dict[int, str] | Infeasible:
    """Which mma input each copy into shared memory fills, by the copy's index: the tile program of mma ``j`` loads
    A as BM rows of 64 from the M x K matrix and Bt as BN rows of 64 from the N x K one, or B as boxes of one K block
    by 64 columns from the K x N one where the mma reads B as K rows of N (:func:`b_rows`). A copy that writes anything
    else is not in that program, so it is infeasible with the copies the program runs."""
    target, mma_ = requests[j].target, requests[j]
    a, b = mma_.operands["a"], mma_.operands["b"]
    m, k, n = a.shape[0], a.shape[1], b.shape[1]
    bm, bn = tile.gpu_block(target, m, n, k, a.dtype, stages_of(requests))
    kb = tile.k_block(a.dtype)
    swizzle = MMA_OPERANDS[target][1]
    b_name, b_whole, b_box = b_source(target, b, bn)
    blocks = {
        "a": (Operand("global", a.dtype, (m, k)), Operand("shared", a.dtype, (bm, kb), "row_major", swizzle)),
        "b": (Operand("global", b.dtype, b_whole), Operand("shared", b.dtype, b_box, "row_major", swizzle)),
    }
    nearest = tuple(dict.fromkeys(f"copy {spell(src=src, dst=dst)}" for src, dst in blocks.values()))
    fed: dict[int, str] = {}
    filled: set[tuple[str, int]] = set()
    for i, request in enumerate(requests):
        src, dst = request.operands.get("src"), request.operands.get("dst")
        if request.op != "copy" or src is None or dst is None or dst.space != "shared":
            continue
        names = [name for name, (whole, block) in blocks.items() if same_tile(dst, block) and src.shape == whole.shape]
        if not names:
            reason = (f"request {i} copies {src.spelled()} into {dst.spelled()}, which the tile program of request {j} "
                      f"(mma) does not load: it loads A as {blocks['a'][1].spelled()} from {m}x{k} and "
                      f"{b_name} as {blocks['b'][1].spelled()} from {b_whole[0]}x{b_whole[1]}")  # fmt: skip
            fix = (f"copy one K block of {kb} per step: A from the {m} x {k} matrix, and {b_name} from the "
                   f"{b_whole[0]} x {b_whole[1]} one in global memory, the form this mma reads")  # fmt: skip
            return no(request, Why.COMBINE, reason, *nearest, fix=fix)
        if request.stage > 1:
            return no(request, Why.COMBINE, f"request {i} fills stage {request.stage}; the two-stage tile program "
                      "has stages 0 and 1", *nearest, fix=f"give request {i} stage=0 or stage=1")  # fmt: skip
        free = [name for name in names if (name, request.stage) not in filled]
        if not free:  # every input of this stage already has its copy: this one fills nothing the mma reads
            return no(request, Why.COMBINE, f"request {i} is a second copy of {' and '.join(names)} into stage "
                      f"{request.stage}; the tile program of request {j} (mma) loads A and {b_name} once per stage",
                      *nearest, fix=f"drop request {i}, or give it the other stage")  # fmt: skip
        filled.add((free[0], request.stage))
        fed[i] = free[0] + (f" (stage {request.stage})" if request.stage else "")
    if any(stage for _, stage in filled):
        missing = [f"{name} (stage {s})" for name in blocks for s in (0, 1) if (name, s) not in filled]
        if missing:
            return no(requests[j], Why.COMBINE, f"a two-stage list copies A and {b_name} into both stages; "
                      f"{', '.join(missing)} has no copy", *nearest, fix="add a copy per input and stage")  # fmt: skip
    return fed


#: Bytes of an element a SoftHier copy moves.
SOFTHIER_BYTES = {"f64": 8, "f32": 4, "i32": 4, "f16": 2, "bf16": 2, "i16": 2, "i8": 1, "e4m3": 1, "e5m2": 1}
#: SoftHier's completion tokens: the wait row's name and what the wait completes.
SOFTHIER_WAITS = {"idma": ("wait_idma", "the iDMA transfers the cluster's DMA core issued have landed"),
                  "redmule": ("wait_redmule", "RedMulE has written the product into c")}  # fmt: skip
#: The operand names a Spatz row takes, per kind: one operand that names the type and length, or all of them.
SOFTHIER_OPERANDS = {"move": ({"x"}, {"src", "dst"}), "binary": ({"x"}, {"a", "b"}, {"x", "y"}),
                     "fma": ({"x"}, {"a", "b", "c"}), "reduction": ({"x"},), "unary": ({"x"},)}  # fmt: skip
SOFTHIER_INTO_TCDM = ("copy it into the cluster's TCDM first: ask softhier copy --src global:<type>:<shape> --dst "
                      "shared:<type>:<shape> (iDMA), then wait on=idma")  # fmt: skip


def softhier_row(name: str) -> softhier.Row:
    return next(r for r in softhier.rows() if r.key() == name)


def softhier_check(row: softhier.Row, dtype: str) -> Check | str:
    """A SoftHier row's check from its current GVSoC record, or why it is refused: a failed run refuses it, a missing
    or stale record leaves it unverified."""
    verdict = softhier.verdict_of(row, dtype)
    if verdict is None:
        return Check("unverified", "no current GVSoC run recorded (python -m alloy.targets.softhier.isa verify)")
    if not verdict.ok:
        return f"the row failed its check on GVSoC: {verdict.error or 'outside its error bound'}"
    inside = f" inside the {row.checked_by} program" if row.checked_by else ""
    error = f", max rel error {verdict.rel:.2g}" if verdict.rel else ""
    return Check("run", f"GVSoC {softhier.TARGET}, SoftHier v1{inside}{error}")


def softhier_setup() -> dict[str, str]:
    """What every SoftHier answer needs around its code: the v1 configuration, the headers, and the lines that build
    and run it."""
    return {
        "arch": f"{softhier.ARCH_HEADER}  (the SDK headers include flex_cluster_arch.h from their own folder, so the "
        "v1 header replaces the SDK's there)",
        "headers": "riscv_vector.h from the GCC 14 toolchain; flex_*.h from $SOFTHIER_SDK/runtime/runtime/include ("
        f"{softhier.pins()['sdk']})",
        "build": softhier.build_line(),
        "program": "the SDK headers define their functions (not static): put the code in the file with main (the SDK "
        f"frame: flex_barrier_xy_init(); flex_global_barrier_xy(); ...; flex_eoc(0)), then {softhier.link_line()}",
        "run": softhier.run_line(),
    }


def softhier_feasible(request: Request, row: softhier.Row, dtype: str, steps: tuple[Step, ...],
                      notes: tuple[str, ...] = (), completion: Completion | None = None) -> Answer:  # fmt: skip
    check = softhier_check(row, dtype)
    if isinstance(check, str):
        return no(request, Why.CHECK_FAILED, check)
    return Feasible(request, row.unit, steps, softhier_setup(), softhier.code(row, dtype), check,
                    (*notes, *((row.note,) if row.note else ())), completion)  # fmt: skip


def softhier_op(request: Request) -> Answer:
    """A SoftHier v1 request, answered from softhier.toml with the GVSoC record of the row."""
    if request.op == "wait":
        return softhier_wait(request)
    if request.op == "fence":
        if request.kind not in NO_FENCE:
            return bad(request, Why.OPERANDS, "fence names its kind", *(f"fence kind={k}" for k in NO_FENCE))
        return no(request, Why.NO_ROW, "softhier has no fence: flex_dma_async_wait_all and flex_redmule_wait complete "
                  "the work, and flex_intra_cluster_sync makes TCDM writes visible to the cluster's cores",
                  "wait on=idma", "wait on=redmule", "barrier kind=cluster")  # fmt: skip
    if request.op == "barrier":
        return softhier_barrier(request)
    if request.op == "mma":
        return softhier_mma(request)
    if request.op == "copy":
        return softhier_copy(request)
    return softhier_vector(request)


#: A call of a scalar libm function in a kernel's source (its own name, alloy_<fn>_..., never matches).
LIBM_CALL = re.compile(r"(?<![\w])(?:" + "|".join(sorted(functions(), key=len, reverse=True)) + r")f?\s*\(")


def softhier_math(request: Request) -> Answer:
    """A math function on the Spatz unit: the RVV kernel of the ladder, restricted to the rungs that build under the
    SoftHier flags (-ffast-math: no rung that needs IEEE semantics) and make no scalar libm call (a newlib call halts
    GVSoC); the most accurate of them, or the cheapest within max_ulp / max_abs."""
    dtype = dtype_of(request) if request.operands else "f32"
    if why := mixed(request):
        return bad(request, Why.MIXED_TYPES, why, spell(x=Operand("shared", dtype)))
    if dtype not in ("f32", "f16"):
        return no(request, Why.ELEMENT_TYPE, f"the checked SoftHier math kernels compute f32 and f16, not {dtype}",
                  *(spell(**{name: dataclasses.replace(o, dtype=d) for name, o in request.operands.items()})
                    for d in ("f32", "f16")))  # fmt: skip
    if refused := two_orders(request):
        return refused
    n = max((math.prod(o.shape) for o in request.operands.values()), default=1)
    if refused := outside_tcdm(request, dtype, n):
        return refused
    rungs = [  # f16 data: the f32 kernel on widened elements (softhier_f16_math)
        k for k in ladder(request.op, "f32") if not needs_ieee(k) and not LIBM_CALL.search(render(k, "rvv").source)
    ]
    if not rungs:
        return no(request, Why.NO_RUNG, f"no {request.op} {dtype} kernel builds under -ffast-math without a libm call, "
                  "which SoftHier needs")  # fmt: skip
    holds = [
        k
        for k in rungs
        if (request.max_ulp is None or k.error_ulp <= request.max_ulp)
        and (request.max_abs is None or k.error_abs <= request.max_abs)
    ]
    if not holds:
        best = min(rungs, key=lambda k: k.error_ulp)
        return no(request, Why.NO_RUNG, f"{request.op} {dtype}: no libm-free kernel within the bound; the most accurate "
                  f"is {best.level} at {best.error_ulp:.4g} ulp")  # fmt: skip
    spelled = (
        min((render(k, "rvv") for k in holds), key=lambda s: s.intrinsics)
        if request.bounded
        else render(min(holds, key=lambda k: k.error_ulp), "rvv")
    )
    k = spelled.kernel
    others = [f"{r.level} {r.error_ulp:.4g} ulp" for r in rungs if r.level != k.level]
    notes = (
        f"rung {k.level}: {k.error_ulp:.4g} ulp, {spelled.intrinsics} intrinsics, contract: {k.contract}",
        (
            "left out: the rungs that fall back to scalar libm (a newlib call halts a SoftHier core) or need IEEE "
            "semantics (the SoftHier build passes -ffast-math)"
        ),
        f"other libm-free rungs: {', '.join(others) or 'none'}; ask again with --max-ulp to get one",
        "the kernel works on one register (vsetvl e32m1 per strip); call it per strip of TCDM data",
    )
    code = f"#include <riscv_vector.h>\n#include <math.h>\n{spelled.source}"
    check = Check(
        "compiled", "RISC-V GCC 14 with the SoftHier flags, no undefined symbols; error checked under qemu (rvv)"
    )
    if dtype == "f16":
        name, wrapper = softhier_f16_math(request.op, k.name, spelled.source)
        f16_note = (f"f16 data: no f16 kernel builds without libm, and GVSoC Spatz halts on vfwcvt/vfncvt, so {name} "
                    f"widens each element with the scalar Zfh conversion into the lanes of {k.name} and narrows the "
                    "result back (round to nearest even): the f32 rung's error, then one f16 rounding")  # fmt: skip
        return Feasible(request, "spatz", (Step("spatz", name),), softhier_setup(), f"{code}\n{wrapper}", check,
                        (f16_note, *notes[:-1]))  # fmt: skip
    strips = -(-n // (softhier.vlmax(dtype) // 8))  # vlmax counts the lanes of an LMUL 8 group
    return Feasible(request, "spatz", (Step("spatz", k.name, strips),), softhier_setup(), code, check, notes)


def outside_tcdm(request: Request, dtype: str, n: int) -> Infeasible | None:
    """The refusal of a math kernel's operand that is not in the cluster's TCDM or does not fit there; None."""
    for operand in request.operands.values():
        if operand.space not in ("shared", *REGISTERS):
            return no(request, Why.SPACE, f"a Spatz kernel reads the cluster's TCDM (shared), not {operand.space}",
                      spell(x=dataclasses.replace(operand, space="shared")), fix=SOFTHIER_INTO_TCDM)  # fmt: skip
    return past_tcdm(request, dtype, n) if dtype in SOFTHIER_BYTES else None


def softhier_f16_math(op: str, kernel: str, source: str) -> tuple[str, str]:
    """``alloy_<op>_f16(d, x[, y], n)`` over f16 arrays around the f32 ``kernel``. The elements move between the
    scalar core and the vector registers with vfslide1down and vfmv.f.s, so no TCDM buffer is read by the scalar core
    right after an (asynchronous) Spatz store."""
    names = parameters(source, kernel)
    params = ", ".join(f"const _Float16* {v}" for v in names)
    widen = "".join(f"            {v}v = __riscv_vfslide1down_vf_f32m1({v}v, (float){v}[i + j], vl);\n" for v in names)
    name = f"alloy_{op}_f16"
    return name, (
        f"// f16 data: each element widened by the scalar core (fcvt.s.h), {kernel} on the f32 lanes, narrowed back\n"
        f"void {name}(_Float16* d, {params}, int n) {{\n"
        "    for (int i = 0; i < n;) {\n"
        "        size_t vl = __riscv_vsetvl_e32m1(n - i);\n"
        + "".join(f"        vfloat32m1_t {v}v = __riscv_vfmv_v_f_f32m1(0.0f, vl);\n" for v in names)
        + f"        for (size_t j = 0; j < vl; ++j) {{\n{widen}        }}\n"
        f"        vfloat32m1_t r = {kernel}({', '.join(f'{v}v' for v in names)});\n"
        "        for (size_t j = 0; j < vl; ++j) {\n"
        "            d[i + j] = (_Float16)__riscv_vfmv_f_s_f32m1_f32(r);\n"
        "            r = __riscv_vslidedown_vx_f32m1(r, 1, vl);\n"
        "        }\n"
        "        i += vl;\n"
        "    }\n"
        "}\n"
    )


def softhier_wait(request: Request) -> Answer:
    if request.on not in SOFTHIER_WAITS:
        reason = f"softhier has no {request.on!r} token" if request.on else "wait names the token it waits on"
        nearest = tuple(f"wait on={t}" for t in SOFTHIER_WAITS)
        return no(request, Why.NO_ROW, reason, *nearest) if request.on else bad(request, Why.OPERANDS, reason, *nearest)
    name, what = SOFTHIER_WAITS[request.on]
    row = softhier_row(name)
    # the engine's wait alone: a core that did not issue the work reads it after `barrier kind=cluster`
    then = (
        "the wait completes the engine's work only: before another core of the cluster reads it, barrier kind=cluster"
    )
    return softhier_feasible(request, row, row.dtypes[0], (Step(row.unit, row.call),), (what, then))


def softhier_barrier(request: Request) -> Answer:
    kinds = {"cluster": "barrier_cluster", "global": "barrier_global"}
    if request.kind not in kinds:
        return bad(request, Why.OPERANDS, "barrier names its kind: the cores of one cluster, or every cluster",
                   *(f"barrier kind={k}" for k in kinds))  # fmt: skip
    row = softhier_row(kinds[request.kind])
    return softhier_feasible(request, row, "none", (Step(row.unit, row.call),))


def softhier_vector(request: Request) -> Answer:
    """An elementwise operation, a reduction, a load, or a store on the Spatz unit: a strip-mined RVV loop over TCDM
    whose last strip is the tail (vsetvl gives min(n - i, VLMAX))."""
    spatz = [r for r in softhier.rows() if r.unit == "spatz"]
    rows = [r for r in spatz if r.op == request.op]
    if not rows:
        if request.op not in OPS and request.op not in functions():
            return bad(request, Why.OPERATION, f"no operation {request.op!r}",
                       "an op of `python -m alloy.isa ops`, mma, copy, wait, or barrier")  # fmt: skip
        if request.op in functions():
            return softhier_math(request)
        related = [r.op for r in spatz if r.op.split("_")[0] == request.op.split("_")[0]]
        return no(request, Why.NO_ROW, f"no SoftHier row for {request.op}",
                  *(f"softhier {op}" for op in dict.fromkeys(related or [r.op for r in spatz])))  # fmt: skip
    row = rows[0]
    if request.bounded:  # also covers the rows that are no catalog op, which the central refusal does not see
        return bad(request, Why.BOUND, "max_ulp/max_abs selects a rung of a math kernel; a SoftHier row has one accuracy",
                   "the request without max_ulp")  # fmt: skip
    found = spatz_extent(request, row)
    if not isinstance(found, int):
        return found
    dtype, n = dtype_of(request), found
    lanes = softhier.vlmax(dtype)
    strips = -(-n // lanes)
    setvl = f"__riscv_vsetvl_e{dtype[1:]}m8(n - i)"
    steps = (Step("spatz", setvl, strips), Step("spatz", softhier.spelled(row.call, dtype), strips))
    tail = (f"{n} elements: {strips} strips of vl = min(n - i, {lanes}) (VLMAX of e{dtype[1:]}m8 at VLEN 256); the "
            f"last strip, {n - (strips - 1) * lanes} elements, is the tail: no mask, no scalar epilogue")  # fmt: skip
    return softhier_feasible(request, row, dtype, steps, (tail,))


def spatz_extent(request: Request, row: softhier.Row) -> int | Answer:
    """The elements per operand the Spatz ``row`` loops over, or why the request's operands do not fit it: their
    names, one element type the row computes, TCDM, one shape, and the cluster's TCDM size."""
    one = Operand("shared", "f32", (1024,))
    if not request.operands:
        return bad(request, Why.OPERANDS, f"{request.op} needs an operand: it names the element type and the length",
                   spell(x=one))  # fmt: skip
    taken = SOFTHIER_OPERANDS[row.kind]
    if set(request.operands) not in taken:
        named = ", ".join(sorted(request.operands))
        return bad(request, Why.OPERANDS, f"softhier {request.op} takes operands {' or '.join(', '.join(sorted(t)) for t in taken)}, "
                   f"not {named}", spell(x=one))  # fmt: skip
    if why := mixed(request):
        return bad(request, Why.MIXED_TYPES, why, spell(x=one))
    dtype = dtype_of(request)
    if dtype not in row.dtypes:
        return no(request, Why.ELEMENT_TYPE, f"the SoftHier {request.op} row computes {', '.join(row.dtypes)}, not "
                  f"{dtype}", *(spell(x=Operand("shared", d, (1024,))) for d in row.dtypes))  # fmt: skip
    for operand in request.operands.values():
        if operand.space != "shared":
            fix = SOFTHIER_INTO_TCDM if operand.space == "global" else "name the data in TCDM: the row loops over it"
            return no(request, Why.SPACE, f"the Spatz row loads and stores the cluster's TCDM (shared), not "
                      f"{operand.space}", spell(x=Operand("shared", dtype, operand.shape or (1024,))), fix=fix)  # fmt: skip
    shapes = {o.shape for o in request.operands.values()}
    if refusal := unchained(request, shapes, Operand("shared", dtype, (1024,))) or two_orders(request):
        return refusal
    n = max(math.prod(s) for s in shapes)
    if n < 1:
        return bad(request, Why.MALFORMED, f"{request.op} needs at least one element", spell(x=one))
    return past_tcdm(request, dtype, n) or n


def past_tcdm(request: Request, dtype: str, n: int) -> Infeasible | None:
    """The refusal of ``n`` elements per operand and in the result that do not fit the cluster's TCDM together; None."""
    tcdm = softhier.config()["cluster_tcdm_size"]
    if n * SOFTHIER_BYTES[dtype] * (1 + len(request.operands)) <= tcdm:
        return None
    return no(request, Why.SHAPE, f"{n} {dtype} per operand do not fit the cluster's TCDM ({tcdm // 1024} KiB)",
              spell(x=Operand("shared", dtype, (16384,))),
              fix="split the data into blocks that fit, and stream them in with iDMA")  # fmt: skip


def softhier_copy_refusal(request: Request, near: str) -> Answer | None:
    """The refusal of a SoftHier copy the iDMA rows cannot do (types, spaces, swizzles, TCDM size), else None."""
    src, dst = request.operands["src"], request.operands["dst"]
    if src.dtype != dst.dtype:
        return bad(request, Why.MIXED_TYPES, f"a copy converts nothing: src is {src.dtype}, dst is {dst.dtype}", near)
    if {src.space, dst.space} not in ({"global", "shared"}, {"shared", "remote"}):
        return no(request, Why.SPACE, f"the checked iDMA rows copy between HBM (global) and TCDM (shared), or between "
                  f"this cluster's TCDM and another's (remote), not {src.space} to {dst.space}", near,
                  spell(src=Operand("shared", src.dtype, (4096,)), dst=Operand("remote", src.dtype, (4096,))))  # fmt: skip
    if src.dtype not in SOFTHIER_BYTES:
        return no(request, Why.ELEMENT_TYPE, f"no element size for {src.dtype}", near)
    if swizzled(src) or swizzled(dst) or not one_order((src, dst)):
        return no(request, Why.SWIZZLE if swizzled(src) or swizzled(dst) else Why.LAYOUT,
                  "iDMA copies bytes in order: no swizzle, no transpose", near)  # fmt: skip
    size = SOFTHIER_BYTES[src.dtype]
    tcdm = dst if dst.space != "global" else src
    if math.prod(tcdm.shape or (1,)) * size > softhier.config()["cluster_tcdm_size"]:
        return no(request, Why.SHAPE, f"{tcdm.spelled()} does not fit the cluster's TCDM "
                  f"({softhier.config()['cluster_tcdm_size'] // 1024} KiB)", near)  # fmt: skip
    return None


def no_block_of_rows(request: Request, small: Operand, large: Operand, near: str) -> Infeasible | None:
    """The refusal of a partial copy whose ``small`` side is no block of rows of the row-major matrix ``large``, or
    None."""
    block, matrix = small.shape, large.shape
    if len(block) != 2 or len(matrix) != 2 or block[0] > matrix[0] or block[1] > matrix[1]:
        return no(request, Why.SHAPE, f"a copy of a part moves a block of rows of a row-major matrix, both named "
                  f"rows x cols: {small.spelled()} is no block of {large.spelled()}", near)  # fmt: skip
    if not all(holds(o, "row_major", "none") for o in (small, large)):
        return no(request, Why.LAYOUT, "the checked copy of a part strides over the rows of a row-major matrix",
                  near, fix="name both sides row_major with their extents swapped")  # fmt: skip
    return None


def softhier_copy(request: Request) -> Answer:
    """A copy between HBM (global) and the cluster's TCDM (shared) on the iDMA: one contiguous run (1D), or a block of
    rows of a larger row-major matrix (2D, a stride on each side). Asynchronous: wait on=idma completes it."""
    ops = request.operands
    if not {"src", "dst"} <= ops.keys():
        return bad(request, Why.OPERANDS, "copy takes operands src and dst")
    src, dst = ops["src"], ops["dst"]
    near = spell(src=Operand("global", src.dtype, (64, 64)), dst=Operand("shared", src.dtype, (32, 64)))
    if (refused := softhier_copy_refusal(request, near)) is not None:
        return refused
    size = SOFTHIER_BYTES[src.dtype]
    hbm = "hbm_west(node, offset)"
    where = {"global": hbm, "shared": "local(offset)", "remote": "remote_cid(cid, offset)"}
    remote = "remote" in (src.space, dst.space)
    if math.prod(src.shape or (1,)) == math.prod(dst.shape or (1,)):  # the whole operand, packed on both sides: one run
        nbytes = math.prod(src.shape or (1,)) * size
        row = softhier_row("copy_remote" if remote else "copy_1d")
        call = f"alloy_copy_1d({where[dst.space]}, {where[src.space]}, {nbytes})"
        notes: tuple[str, ...] = (f"{nbytes} bytes in one transfer",)
    else:
        small, large = sorted((src, dst), key=lambda o: math.prod(o.shape or (1,)))
        block, matrix = tuple(small.shape), tuple(large.shape)
        if (refused := no_block_of_rows(request, small, large, near)) is not None:
            return refused
        if remote:
            return no(request, Why.SHAPE, "the checked copy between clusters moves the whole operand in one run",
                      spell(src=Operand(src.space, src.dtype, large.shape), dst=Operand(dst.space, src.dtype, large.shape)))  # fmt: skip
        rows_, row_bytes, strided = block[0], block[1] * size, matrix[1] * size
        if block[1] == matrix[1]:  # whole rows: one run that starts at row row0
            row = softhier_row("copy_1d")
            start = f" + row0 * {strided}"
            src_at = where[src.space] + (start if src is large else "")
            dst_at = where[dst.space] + (start if dst is large else "")
            call = f"alloy_copy_1d({dst_at}, {src_at}, {rows_ * row_bytes})"
            notes = (f"{rows_} whole rows from row row0 of the {matrix[0]} x {matrix[1]} matrix: one run",)
        else:
            dst_stride, src_stride = (row_bytes, strided) if dst is small else (strided, row_bytes)
            row = softhier_row("copy_2d")
            corner = f" + (row0 * {matrix[1]} + col0) * {size}"
            src_at = where[src.space] + (corner if src is large else "")
            dst_at = where[dst.space] + (corner if dst is large else "")
            call = f"alloy_copy_2d({dst_at}, {src_at}, {row_bytes}, {dst_stride}, {src_stride}, {rows_})"
            notes = ((f"{rows_} rows of {row_bytes} bytes; the block's corner (row0, col0) in the {matrix[0]} x "
                     f"{matrix[1]} matrix"),)  # fmt: skip
    if remote:
        notes += ((f"cid is the other cluster's id (flex_get_cluster_id(), cid = y * {softhier.config()['num_cluster_x']} "
                  "+ x); every core of this cluster calls the function, its DMA core issues; before: barrier "
                  "kind=global if the other cluster writes what is copied; after the wait: barrier kind=global before "
                  "it reads what landed"),)  # fmt: skip
    else:
        notes += ((f"HBM of v1: {hbm} or hbm_south(node, offset), node 0 or 1; every core calls the function, the DMA "
                  "core (flex_is_dm_core(), the last) issues"),)  # fmt: skip
    steps = (Step("idma", call),)
    return softhier_feasible(request, row, "bytes", steps, notes, Completion("idma", "wait on=idma"))


#: Where the targets without a checked remote row reach another block's scratchpad: the reason, and how instead.
REMOTE_ELSEWHERE: dict[str, tuple[str, str]] = {
    "sm90": (
        "Alloy has no checked row for Hopper's distributed shared memory yet",
        (
            "launch the kernel as thread block clusters (__cluster_dims__, or cudaLaunchKernelEx with a cluster "
            "dimension); cooperative_groups::this_cluster().map_shared_rank(ptr, rank) gives another block's shared "
            "memory (PTX mapa, then ld/st.shared::cluster), after cluster.sync(); TMA copies one tile into every block "
            "of the cluster with cp.async.bulk.tensor .multicast::cluster"
        ),
    ),
    **dict.fromkeys(
        tile.CDNA,
        (
            "a CDNA workgroup cannot address another workgroup's LDS",
            "exchange through global memory, ordered by separate kernel launches",
        ),
    ),
}
CPU_REMOTE = (
    "a CPU has no scratchpad: its cores share data through coherent caches and global memory",
    "name the data in global memory",
)


def remote_answer(request: Request) -> Answer:
    """A request with an operand in another core's, block's, or cluster's scratchpad (``remote``), reached over the
    network on chip: iDMA between SoftHier cluster TCDMs, NoC writes between Tensix cores' L1."""
    if request.target == "softhier":
        return softhier_remote(request)
    if request.target == "tensix":
        return tensix_remote(request)
    reason, fix = REMOTE_ELSEWHERE.get(request.target, CPU_REMOTE)
    return no(request, Why.SPACE, reason, fix=fix)


def collective_operands(request: Request, src_space: str, dst_space: str, near: str) -> tuple[Operand, int] | Answer:
    """A collective's src and dst: the spaces it moves between, one element type, one shape. The operand in this
    cluster's or core's scratchpad and its element count."""
    ops = request.operands
    if not {"src", "dst"} <= ops.keys():
        return bad(request, Why.OPERANDS, f"{request.op} over the network takes operands src and dst", near)
    src, dst = ops["src"], ops["dst"]
    if src.dtype != dst.dtype:
        return bad(request, Why.MIXED_TYPES, f"src is {src.dtype}, dst is {dst.dtype}", near)
    if (src.space, dst.space) != (src_space, dst_space):
        return no(request, Why.SPACE, f"{request.target} {request.op} over the network goes from {src_space} to "
                  f"{dst_space}, not {src.space} to {dst.space}", near)  # fmt: skip
    if src.shape != dst.shape:
        return no(request, Why.SHAPE, f"src and dst hold one shape, not {src.spelled()} and {dst.spelled()}", near)
    if refused := two_orders(request):
        return refused
    return (src if src_space == "shared" else dst), math.prod(src.shape or (1,))


def softhier_remote(request: Request) -> Answer:
    """SoftHier's network on chip: a copy to or from another cluster's TCDM, a broadcast from this cluster's TCDM to
    the mesh, and an elementwise f16 sum over the mesh into this cluster's TCDM, all on the iDMA."""
    if request.op == "copy":
        return softhier_copy(request)
    if request.op not in ("broadcast", "reduce_add"):
        reason = {
            "reduce_max": "GVSoC's iDMA max reduction (COLLECTIVE_REDMAX_FP_16) starts from 0: elements negative in "
            "every cluster give 0 (measured 12-04)",
            "reduce_min": "the iDMA reduces with add and max only",
        }.get(request.op, f"the network on chip copies, broadcasts, and sums; it does not {request.op}")
        dtype = next(iter(request.operands.values())).dtype
        return no(request, Why.NO_ROW, reason,
                  spell(src=Operand("remote", "f16", (4096,)), dst=Operand("shared", "f16", (4096,))),
                  spell(src=Operand("remote", dtype, (4096,)), dst=Operand("shared", dtype, (4096,))),
                  fix="copy each cluster's elements into one TCDM (copy --src remote --dst shared), then reduce them "
                  "there on Spatz")  # fmt: skip
    dtype = next(iter(request.operands.values())).dtype
    if request.op == "broadcast":
        near = spell(src=Operand("shared", dtype, (4096,)), dst=Operand("remote", dtype, (4096,)))
        found = collective_operands(request, "shared", "remote", near)
        if not isinstance(found, tuple):
            return found
        local_, count = found
        if dtype not in SOFTHIER_BYTES:
            return no(request, Why.ELEMENT_TYPE, f"no element size for {dtype}", near)
        nbytes, row = count * SOFTHIER_BYTES[dtype], softhier_row("broadcast_noc")
        call = f"alloy_broadcast_noc(dst_offset, src_offset, {nbytes}, 0, 0)"
        what = f"{nbytes} bytes from this cluster's TCDM to the same TCDM offset dst_offset in every cluster"
        kind = "bytes"
    else:
        near = spell(src=Operand("remote", "f16", (4096,)), dst=Operand("shared", "f16", (4096,)))
        found = collective_operands(request, "remote", "shared", near)
        if not isinstance(found, tuple):
            return found
        local_, count = found
        if dtype != "f16":
            return no(request, Why.ELEMENT_TYPE, "the iDMA sums 16-bit elements: f16 (COLLECTIVE_REDADD_FP_16)", near)
        row, kind = softhier_row("reduce_add_noc"), "f16"
        call = f"alloy_reduce_add_noc(dst_offset, src_offset, {count}, 0, 0)"
        what = f"dst[i] = the sum of every cluster's src[i] (TCDM offset src_offset), {count} f16 elements"
    if math.prod(local_.shape or (1,)) * SOFTHIER_BYTES.get(dtype, 1) > softhier.config()["cluster_tcdm_size"]:
        return no(request, Why.SHAPE, f"{local_.spelled()} does not fit the cluster's TCDM", near)
    notes = (what, ("masks 0, 0 select the whole mesh; 0, num_cluster_y - 1 this cluster's mesh row; num_cluster_x - 1, "
             "0 its column"), ("one cluster calls it (if (flex_get_cluster_id() == root)); before it, barrier kind=global "
             "so the source data is written; after wait on=idma, barrier kind=global before the other clusters read"))  # fmt: skip
    return softhier_feasible(request, row, kind, (Step("idma", call),), notes, Completion("idma", "wait on=idma"))


def tensix_remote(request: Request) -> Answer:
    """Tensix's network on chip: a write of whole tiles from this core's L1 into another core's (copy), or into every
    core of a rectangle (broadcast, a multicast)."""
    ops = request.operands
    if request.op not in ("copy", "broadcast"):
        return no(request, Why.NO_ROW, f"the Tensix NoC writes and multicasts; it has no {request.op}",
                  spell(src=Operand("shared", "f32", (32, 32)), dst=Operand("remote", "f32", (32, 32))), fix="gather the tiles in one core (copy --src shared --dst remote from "
                  "each core), then combine them there with the FPU (add_tiles) or the SFPU")  # fmt: skip
    dtype = next(iter(ops.values())).dtype
    tile_ = Operand("shared", dtype if dtype in tensix.dtypes() else "f32", (32, 32))
    near = spell(src=tile_, dst=dataclasses.replace(tile_, space="remote"))
    found = collective_operands(request, "shared", "remote", near)
    if not isinstance(found, tuple):
        if isinstance(found, Infeasible) and found.why == Why.SPACE and ops["src"].space == "remote":
            return no(request, Why.NOT_COVERED, "the checked Tensix NoC rows write from the core that holds the tiles",
                      near, fix="send from that core (copy --src shared --dst remote); a pull is noc_async_read("
                      "get_noc_addr(x, y, l1_addr), dst_l1, bytes), then noc_async_read_barrier(), unchecked")  # fmt: skip
        return found
    local_, _ = found
    if dtype not in tensix.dtypes():
        return no(request, Why.ELEMENT_TYPE, f"Tensix moves {', '.join(tensix.dtypes())} tiles", near)
    if len(local_.shape) != 2 or any(e % TENSIX_TILE for e in local_.shape):
        return no(request, Why.SHAPE, "the NoC moves whole 32 x 32 tiles", near, block=(TENSIX_TILE, TENSIX_TILE))
    row = next(r for r in tensix.rows() if r.op == request.op and r.unit == "noc")
    check = ttsim_check(row, dtype)
    if isinstance(check, str):
        return no(request, Why.CHECK_FAILED, check)
    tiles = local_.shape[0] * local_.shape[1] // TENSIX_TILE**2
    if request.op == "copy":
        to = "uint64_t dst = get_noc_addr(x, y, l1);  // core (x, y), NoC coordinates"
        send = "noc_async_write(l1, dst, bytes);"
        tell = (
            "noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(sem)), 1);  // the receiver may read\n"
            "noc_async_atomic_barrier();"
        )
    else:
        to = (
            "uint64_t dst = get_noc_multicast_addr(x_start, y_start, x_end, y_end, l1);  // a rectangle of cores, "
            "NoC coordinates"
        )
        send = "noc_async_write_multicast(l1, dst, bytes, cores);"
        tell = (
            "volatile tt_l1_ptr uint32_t* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem));\n"
            "*flag = 1;\nnoc_semaphore_set_multicast(get_semaphore(sem), get_noc_multicast_addr(x_start, y_start, "
            "x_end, y_end, get_semaphore(sem)), cores);  // the receivers may read\nnoc_async_write_barrier();"
        )
    code = (
        f"// sender, a dataflow kernel: {tiles} tile(s) in its CB cb land at the same L1 address on the receiver(s)\n"
        "uint32_t l1 = get_read_ptr(cb), bytes = n * get_tile_size(cb);\n"
        f"{to}\n{send}\nnoc_async_write_barrier();  // wait on=noc_write\n{tell}\n"
        "// receiver, a dataflow kernel on each receiving core: the tiles are in its CB cb after\n"
        "noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem)), 1);\n"
    )
    setup = {
        "header": f'#include "{tensix_harness.dataflow_include(False)}"',
        "scaffolding": "reader/writer dataflow kernels: void kernel_main() { ... }",
        "host": "the CB at one index and size on the sender and the receivers (so its address matches); "
        "CreateSemaphore(program, cores, 0) over them, its id passed as sem; NoC coordinates from "
        "device->worker_core_from_logical_core(CoreCoord(x, y)) as runtime arguments",
    }
    steps = (
        Step("noc", spelled_call)
        for spelled_call in (
            tensix.spelled(row.init, "v06"),
            tensix.spelled(row.call, "v06"),
            "noc_async_write_barrier()",
        )
    )
    return Feasible(
        request, "noc", tuple(steps), setup, code, check, (row.note,), Completion("noc_write", "wait on=noc_write")
    )


def softhier_mma(request: Request) -> Answer:
    """c (M x N) += a (M x K) b (K x N) on RedMulE: f16, all three row-major in the cluster's TCDM. Asynchronous: wait
    on=redmule completes it."""
    ops = request.operands
    near = spell(a=Operand("shared", "f16", (64, 64)), b=Operand("shared", "f16", (64, 64)),
                 c=Operand("shared", "f16", (64, 64)))  # fmt: skip
    if not {"a", "b", "c"} <= ops.keys():
        return bad(request, Why.OPERANDS, "mma takes operands a (M x K), b (K x N), and c (M x N)", near)
    a, b, c = ops["a"], ops["b"], ops["c"]
    if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[0] or c.shape != (a.shape[0], b.shape[1]):
        reason = f"shapes do not chain: a {a.shape}, b {b.shape}, c {c.shape}; a is M x K, b K x N, c M x N"
        return bad(request, Why.CHAIN, reason, near)
    if a.dtype != b.dtype:
        return bad(request, Why.MIXED_TYPES, f"a is {a.dtype} and b is {b.dtype}; an mma multiplies inputs of one "
                   "element type", near)  # fmt: skip
    m, k, n = a.shape[0], a.shape[1], b.shape[1]
    near = spell(
        a=Operand("shared", "f16", (m, k)), b=Operand("shared", "f16", (k, n)), c=Operand("shared", "f16", (m, n))
    )
    if (a.dtype, c.dtype) != ("f16", "f16"):
        return no(request, Why.ELEMENT_TYPE, f"the checked RedMulE row multiplies f16 into f16 (REDMULE_FP_16), not "
                  f"{a.dtype} into {c.dtype}", near)  # fmt: skip
    for name, operand in (("a", a), ("b", b), ("c", c)):
        if operand.space != "shared":
            return no(request, Why.SPACE, f"RedMulE reads and writes the cluster's TCDM, not {name} in {operand.space}",
                      near, fix=SOFTHIER_INTO_TCDM)  # fmt: skip
        if not holds(operand, "row_major", "none"):
            return no(request, Why.LAYOUT, f"RedMulE takes {name} packed row-major, without a swizzle", near,
                      fix=f"hold {name} row_major; a 2D iDMA copy packs a block of a larger matrix")  # fmt: skip
    if 2 * (m * k + k * n + m * n) > softhier.config()["cluster_tcdm_size"] or max(m, n, k) > 0xFFFF:
        return no(request, Why.SHAPE, f"a, b, and c ({2 * (m * k + k * n + m * n)} bytes) must fit the cluster's TCDM "
                  f"({softhier.config()['cluster_tcdm_size'] // 1024} KiB)", spell(a=Operand("shared", "f16", (256, 256)),
                  b=Operand("shared", "f16", (256, 256)), c=Operand("shared", "f16", (256, 256))),
                  fix="tile the product and accumulate the tiles of K into one c")  # fmt: skip
    row = softhier_row("mma")
    steps = (Step("redmule", f"flex_redmule_config({m}, {k}, {n})"),
             Step("redmule", "flex_redmule_trigger(a_off, b_off, c_off, REDMULE_FP_16)"))  # fmt: skip
    notes = ((f"call alloy_mma_f16(a_off, b_off, c_off, {m}, {n}, {k}) on every core of the cluster; RedMulE names the "
             f"extents M, N (inner), K, so its config is ({m}, {k}, {n}); offsets are bytes into the TCDM"),
             "c is the accumulator and the result: load it (zero it for c = a b) before the call")  # fmt: skip
    return softhier_feasible(request, row, "f16", steps, notes, Completion("redmule", "wait on=redmule"))


#: The numeric fields of an ``ask-all`` request, and what each must be.
NUMBERS = {
    "depth": "depth is a count of groups, 0 or more",
    "stage": "stage is the shared-memory stage a copy fills, 0 or 1",
    "max_ulp": "max_ulp is a number",
    "max_abs": "max_abs is a number",
}


def request_number(name: str, value: str, where: str) -> float:
    """The value of the numeric field ``name``: a count for depth and stage, any number for max_ulp/max_abs."""
    if name not in ("max_ulp", "max_abs") and not value.isdigit():
        raise KeyError(f"{where}: {NUMBERS[name]}")
    try:
        return float(value)
    except ValueError:
        raise KeyError(f"{where}: {NUMBERS[name]}") from None


def parsed_request(target: str, text: str) -> Request:
    """One request of ``ask-all``: ``op name=operand ... [unit=U] [max_ulp=X]``; a malformed one raises
    :class:`KeyError` with what is wrong."""
    if not text.split():
        raise KeyError("an empty request: op name=operand ...")
    op, *fields = text.split()
    operands: dict[str, Operand] = {}
    words = dict.fromkeys(("unit", "on", "kind", "dim", "flags"), "")  # the fields that are a lowercase word
    # compiler flags keep their case; the last flags= wins, as for every other field
    flags = next((f.partition("=")[2] for f in reversed(fields) if f.partition("=")[0] == "flags"), "")
    given: dict[str, str] = {}  # name_layout=JSON or @file: an operand's layout as relayout operations
    numbers: dict[str, float] = {}  # depth, stage, max_ulp
    for field in fields:
        name, sep, value = field.partition("=")
        if not sep or not value:
            raise KeyError(
                f"{field!r} in {text!r}: a field is name=operand, unit=U, max_ulp=X, on=TOKEN, kind=K, "
                "depth=N, stage=S, dim=row|col|all, flags=F1,F2, or name_layout=JSON|@file"
            )
        if name in words:
            words[name] = value.lower()
        elif name.endswith("_layout"):
            given[name.removesuffix("_layout")] = pathlib.Path(value[1:]).read_text() if value[0] == "@" else value
        elif name in NUMBERS:
            numbers[name] = request_number(name, value, f"{field!r} in {text!r}")
        else:
            operands[name] = Operand.parse(value, target)
    for name, layout in given.items():
        if name not in operands:
            raise KeyError(f"{name}_layout in {text!r}: no operand {name}")
        operands[name] = dataclasses.replace(operands[name], relayout=layout)
    return Request(target, op.lower(), operands, words["unit"], numbers.get("max_ulp"), words["on"], words["kind"],
                   int(numbers.get("depth", 0)), int(numbers.get("stage", 0)), words["dim"],
                   numbers.get("max_abs"), flags)  # fmt: skip
