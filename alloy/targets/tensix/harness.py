# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs Tensix table rows on a device ttnn opens (a Blackhole, or ttsim through TT_METAL_SIMULATOR) and prints one JSON
verdict per row. Standalone: it runs inside a tt-metal image (Python 3.10, ttnn, torch) and never imports alloy; the
kernel sources below need neither ttnn nor torch, so alloy's tests read them.

    python3 tensix_harness.py rows.json   # rows: [{"op", "dtype", "kind", "unit", "header", "init", "call", ...}]

Each row runs through a one-core program of inline kernels: a reader, a compute kernel whose body is the row's
``init`` and ``call``, and a writer, so a verdict says the row's spelling compiled for the device and computed the op.
The scaffolding follows the tt-metal version (``new``): 0.8x moved the kernel headers under ``api/``, renamed the
compute entry ``kernel_main`` and the start-up calls."""

import json
import math
import os
import pathlib
import re
import sys
import traceback
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import torch
    import ttnn  # pyright: ignore[reportMissingImports] -- only inside the tt-metal image

TILE = 1024
TILES = 2
#: Where a reduction's largest input sits, flat in the first tile: row 17 (the lower faces), column 4.
MAX_AT = 17 * 32 + 4
#: Output circular buffer; inputs take CBs 0 and 1.
OUT_CB = 16

#: A JSON object as the row files and verdicts hold it.
Json = dict[str, Any]


#: Compute API headers 0.8x renamed: the 0.8x name a row gives, the 0.6x one.
OLD_HEADER = {"transpose.h": "transpose_wh.h"}
#: tt-metal 0.6x call spellings for rows whose table entry is a single 0.8x string.
OLD_CALL = {"select": "where_fp32_tile(0, 1, 2, 0)"}
#: Headers a 0.6x spelling needs beyond the row's: a comparison tests the sign of a difference with comp.h.
OLD_EXTRA_HEADERS = dict.fromkeys(("lt", "gt", "le", "ge"), ("eltwise_unary/comp.h",))


def compute_include(header: str, new: bool) -> str:
    """``header`` of the compute API; 0.6x keeps ``compute_kernel_api.h`` itself at the include root."""
    if new:
        return f"api/compute/{header}"
    header = OLD_HEADER.get(header, header)
    return header if header == "compute_kernel_api.h" else f"compute_kernel_api/{header}"


def compute_headers(row: Json, new: bool) -> list[str]:
    """Every header the compute kernel of ``row`` includes, as include paths of tt-metal 0.8x (``new``) or 0.6x: the
    harness programs include exactly these, and the lookup prints them."""
    if row["kind"] == "matmul":
        names = ["common.h", "tile_move_copy.h", row["header"]]
        names += ["compute_kernel_hw_startup.h", "src_order.h"] if new else []
    elif row["kind"] == "reduction":
        names = ["common.h", row["header"]]
    else:
        names = ["common.h", "tile_move_copy.h", "eltwise_unary/eltwise_unary.h", "eltwise_binary.h", row["header"]]
    names += [] if new else list(OLD_EXTRA_HEADERS.get(row["op"], ()))
    return [compute_include(h, new) for h in dict.fromkeys(names)]


def dataflow_include(new: bool) -> str:
    return "api/dataflow/dataflow_api.h" if new else "dataflow_api.h"


def reader(offsets: list[int], new: bool, once: int = -1) -> str:
    """A reader of ``len(offsets)`` inputs, input ``k`` into CB ``k``; its accessor's compile-time args start at
    ``offsets[k]`` (the host knows each accessor's count). Input ``once`` (a reduction's scaler) is one tile, read
    with the first tile of the others."""
    accessors = "".join(
        f"""
    constexpr auto args{cb} = TensorAccessorArgs<{offset}>();
    const auto s{cb} = TensorAccessor(args{cb}, get_arg_val<uint32_t>({cb + 1}), get_tile_size({cb}));"""
        for cb, offset in enumerate(offsets)
    )
    reads = "".join(
        f"""
        {"if (i == 0) " if cb == once else ""}{{
        cb_reserve_back({cb}, 1);
        noc_async_read_tile(i, s{cb}, get_write_ptr({cb}));
        noc_async_read_barrier();
        cb_push_back({cb}, 1);
        }}"""
        for cb in range(len(offsets))
    )
    return f"""
#include <stdint.h>
#include "{dataflow_include(new)}"
void kernel_main() {{
    uint32_t num_tiles = get_arg_val<uint32_t>(0);{accessors}
    for (uint32_t i = 0; i < num_tiles; ++i) {{{reads}
    }}
}}
"""


def writer(new: bool) -> str:
    return f"""
#include <stdint.h>
#include "{dataflow_include(new)}"
void kernel_main() {{
    uint32_t num_tiles = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb = {OUT_CB};
    constexpr auto args = TensorAccessorArgs<0>();
    const auto s = TensorAccessor(args, get_arg_val<uint32_t>(1), get_tile_size(cb));
    for (uint32_t i = 0; i < num_tiles; ++i) {{
        cb_wait_front(cb, 1);
        noc_async_write_tile(i, s, get_read_ptr(cb));
        noc_async_write_barrier();
        cb_pop_front(cb, 1);
    }}
}}
"""


def spelled(value: "str | Json", new: bool) -> str:
    """A row's ``init`` or ``call``: one spelling, or the one of this tt-metal version (``v06``, ``v08``)."""
    return value if isinstance(value, str) else value["v08" if new else "v06"]


#: How many operands an SFPU row on several tiles copies to DST tiles 0, 1, ... (binary: a, b; ternary: the
#: condition and both arms).
SFPU_OPERANDS = {"binary_sfpu": 2, "ternary_sfpu": 3}


def sfpu_body(count: int, init: str, call: str, new: bool) -> "tuple[str, str, str]":
    """The start-up, body and pops of an SFPU row on ``count`` operands, operand k copied from CB k to DST tile k."""
    start = "compute_kernel_hw_startup(c0, c16);" if new else "init_sfpu(c0, c16);"
    copy = "copy_init" if new else "copy_tile_to_dst_init_short"
    waits = "\n        ".join(f"cb_wait_front(c{k}, 1);" for k in range(count))
    copies = "".join(f"\n        {copy}(c{k});\n        copy_tile(c{k}, 0, {k});" for k in range(count))
    pops = "\n        ".join(f"cb_pop_front(c{k}, 1);" for k in range(count))
    return start, f"{waits}{copies}\n        {init};\n        {call};", pops


def move_body(kind: str, init: str, call: str, new: bool) -> "tuple[str, str, str]":
    """A ``move`` row: the CB-to-DST copy and the pack every program has, nothing between them; a ``transpose`` row:
    the unpacker reads the CB's tile transposed into DST."""
    if kind == "move":
        start = "compute_kernel_hw_startup(c0, c16);\n    copy_init(c0);" if new else "init_sfpu(c0, c16);"
        return start, "cb_wait_front(c0, 1);\n        copy_tile(c0, 0, 0);", "cb_pop_front(c0, 1);"
    start = f"compute_kernel_hw_startup(c0, c16);\n    {init};" if new else f"{init};"
    return start, f"cb_wait_front(c0, 1);\n        {call};", "cb_pop_front(c0, 1);"


def body(row: Json, new: bool) -> "tuple[str, str, str]":
    """The start-up, the per-tile body and the pops of ``row``'s kind: a unary row copies its tile to DST for the
    SFPU; a binary SFPU row copies both operands to DST; a binary FPU row reads both from their CBs."""
    init = spelled(row["init"], new)
    call = OLD_CALL[row["op"]] if (not new and row["op"] in OLD_CALL) else spelled(row["call"], new)
    if row["kind"] == "fill":  # no operand: the input tile is read and dropped, DST tile 0 is written
        start = "compute_kernel_hw_startup(c0, c16);" if new else "init_sfpu(c0, c16);"
        return start, f"cb_wait_front(c0, 1);\n        {init};\n        {call};", "cb_pop_front(c0, 1);"
    if row["kind"] in ("move", "transpose"):
        return move_body(row["kind"], init, call, new)
    if row["kind"] in ("unary", "scan"):
        start = "compute_kernel_hw_startup(c0, c16);\n    copy_init(c0);" if new else "init_sfpu(c0, c16);"
        if row["kind"] == "scan":  # one init: the running totals stay in SFPU registers from tile to tile
            return (
                f"{start}\n    {init};",
                f"cb_wait_front(c0, 1);\n        copy_tile(c0, 0, 0);\n        {call};",
                "cb_pop_front(c0, 1);",
            )
        steps = f"cb_wait_front(c0, 1);\n        copy_tile(c0, 0, 0);\n        {init};\n        {call};"
        return start, steps, "cb_pop_front(c0, 1);"
    if row["kind"] in SFPU_OPERANDS:
        return sfpu_body(SFPU_OPERANDS[row["kind"]], init, call, new)
    pops = "cb_pop_front(c0, 1);\n        cb_pop_front(c1, 1);"
    start = "compute_kernel_hw_startup(c0, c1, c16);" if new else "binary_op_init_common(c0, c1, c16);"
    steps = f"cb_wait_front(c0, 1);\n        cb_wait_front(c1, 1);\n        {init};\n        {call};"
    return start, steps, pops


def matmul_compute(row: Json, new: bool) -> str:
    """The compute kernel of a ``matmul`` row: one output tile accumulated in DST over ``num_tiles`` K tiles (tile
    ``kt`` of A from CB 0 and of B from CB 1), as tt-metal's single-core matmul example does. 0.8x starts the hardware
    with ``SrcOrder::Reverse`` (matmul sends in0 to SrcB) and inits with ``matmul_init``; 0.6x's ``mm_init`` does
    both."""
    includes = "\n".join(f'#include "{h}"' for h in compute_headers(row, new))
    entry = "void kernel_main()" if new else "namespace NAMESPACE {\nvoid MAIN"
    close = "" if new else "}  // namespace NAMESPACE"
    return f"""
#include <cstdint>
{includes}
{entry} {{
    uint32_t num_tiles = get_arg_val<uint32_t>(0);
    constexpr auto c0 = tt::CBIndex::c_0;
    constexpr auto c1 = tt::CBIndex::c_1;
    constexpr auto c2 = tt::CBIndex::c_2;
    constexpr auto c16 = tt::CBIndex::c_{OUT_CB};
    {spelled(row["init"], new)};
    cb_reserve_back(c16, 1);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < num_tiles; ++kt) {{
        cb_wait_front(c0, 1);
        cb_wait_front(c1, 1);
        {spelled(row["call"], new)};
        cb_pop_front(c0, 1);
        cb_pop_front(c1, 1);
    }}
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, c16);
    tile_regs_release();
    cb_push_back(c16, 1);
}}
{close}
"""


def reduce_defines(init: str) -> str:
    """The ``REDUCE_OP`` and ``REDUCE_DIM`` macros a 0.6x reduce kernel defines before reduce.h, from the PoolType and
    ReduceDim its init names."""
    found = re.search(r"<\s*([\w:]+)\s*,\s*([\w:]+)\s*>", init)
    if found is None:
        raise ValueError(f"a reduction's init names its PoolType and ReduceDim: {init}")
    return f"#define REDUCE_OP {found.group(1)} #define REDUCE_DIM {found.group(2)}"


def reduction_compute(row: Json, new: bool) -> str:
    """The compute kernel of a ``reduction`` row: every data tile (CB 0) reduced into one DST tile against the scaler
    tile (CB 1), packed once, as tt-metal's ``reduce_w.cpp`` test kernel does. 0.6x's templates default to the
    ``REDUCE_OP`` and ``REDUCE_DIM`` macros, which its host defines; the kernel defines them from the row's init."""
    init = spelled(row["init"], new)
    defines = reduce_defines(init).replace(" #define", "\n#define")
    entry = "void kernel_main()" if new else "namespace NAMESPACE {\nvoid MAIN"
    close = "" if new else "}  // namespace NAMESPACE"
    return f"""
#include <cstdint>
{defines}
{chr(10).join(f'#include "{h}"' for h in compute_headers(row, new))}
{entry} {{
    uint32_t num_tiles = get_arg_val<uint32_t>(0);
    constexpr auto c0 = tt::CBIndex::c_0;
    constexpr auto c1 = tt::CBIndex::c_1;
    constexpr auto c2 = tt::CBIndex::c_2;
    constexpr auto c16 = tt::CBIndex::c_{OUT_CB};
    compute_kernel_hw_startup(c0, c1, c16);
    {init};
    cb_wait_front(c1, 1);
    cb_reserve_back(c16, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < num_tiles; ++i) {{
        cb_wait_front(c0, 1);
        {spelled(row["call"], new)};
        cb_pop_front(c0, 1);
    }}
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, c16);
    tile_regs_release();
    cb_push_back(c16, 1);
    cb_pop_front(c1, 1);
    reduce_uninit();
}}
{close}
"""


def layout_compute(row: Json, new: bool) -> str:
    """The compute kernel of a ``layout`` row (tilize, untilize): CB 0 to CB 16 a tile at a time; the call acquires DST,
    copies, and packs itself, so the program has no tile_regs_* calls and no pack_tile."""
    includes = "\n".join(f'#include "{h}"' for h in compute_headers(row, new))
    entry = "void kernel_main()" if new else "namespace NAMESPACE {\nvoid MAIN"
    close = "" if new else "}  // namespace NAMESPACE"
    start = "compute_kernel_hw_startup(c0, c16);" if new else "init_sfpu(c0, c16);"
    return f"""
#include <cstdint>
{includes}
{entry} {{
    uint32_t num_tiles = get_arg_val<uint32_t>(0);
    constexpr auto c0 = tt::CBIndex::c_0;
    constexpr auto c16 = tt::CBIndex::c_{OUT_CB};
    {start}
    {spelled(row["init"], new)};
    for (uint32_t i = 0; i < num_tiles; ++i) {{
        cb_wait_front(c0, 1);
        cb_reserve_back(c16, 1);
        {spelled(row["call"], new)};
        cb_push_back(c16, 1);
        cb_pop_front(c0, 1);
    }}
}}
{close}
"""


def compute(row: Json, new: bool) -> str:
    """The compute kernel of ``row`` for tt-metal 0.8x (``new``) or 0.6x."""
    if row["kind"] == "matmul":
        return matmul_compute(row, new)
    if row["kind"] == "layout":
        return layout_compute(row, new)
    if row["kind"] == "reduction":
        return reduction_compute(row, new)
    includes = "\n".join(f'#include "{h}"' for h in compute_headers(row, new))
    entry = "void kernel_main()" if new else "namespace NAMESPACE {\nvoid MAIN"
    close = "" if new else "}  // namespace NAMESPACE"
    start, steps, pops = body(row, new)
    return f"""
#include <cstdint>
{includes}
{entry} {{
    uint32_t num_tiles = get_arg_val<uint32_t>(0);
    constexpr auto c0 = tt::CBIndex::c_0;
    constexpr auto c1 = tt::CBIndex::c_1;
    constexpr auto c2 = tt::CBIndex::c_2;
    constexpr auto c16 = tt::CBIndex::c_{OUT_CB};
    {start}
    for (uint32_t i = 0; i < num_tiles; ++i) {{
        cb_reserve_back(c16, 1);
        tile_regs_acquire();
        {steps}
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c16);
        {pops}
        tile_regs_release();
        cb_push_back(c16, 1);
    }}
}}
{close}
"""


def new_api() -> bool:
    """Whether this tt-metal keeps its kernel API under ``hw/inc/api/`` (0.8x), in the ttnn wheel or ``$TT_METAL_HOME``."""
    import ttnn  # pyright: ignore[reportMissingImports] -- only inside the tt-metal image

    roots = [pathlib.Path(str(ttnn.__file__)).parent / "tt_metal"]
    home = os.environ.get("TT_METAL_HOME")
    if home:
        roots.append(pathlib.Path(home) / "tt_metal")
    return any((root / "hw/inc/api/compute").is_dir() for root in roots)


def unpack_mode(module: ModuleType) -> "type[ttnn.UnpackToDestMode]":
    """``UnpackToDestMode``: tt-metal 0.6x binds it only in the program-descriptor module, 0.8x at the top too."""
    try:
        return cast("type[ttnn.UnpackToDestMode]", module.UnpackToDestMode)
    except AttributeError:
        return cast("type[ttnn.UnpackToDestMode]", module._ttnn.program_descriptor.UnpackToDestMode)


def source_code(module: ModuleType) -> "ttnn.SourceType":
    """The inline-source kernel type: nested in ``KernelDescriptor`` in tt-metal 0.8x, a module enum in 0.6x."""
    try:
        return cast("ttnn.SourceType", module.KernelDescriptor.SourceType.SOURCE_CODE)
    except AttributeError:
        return cast("ttnn.SourceType", module._ttnn.program_descriptor.SourceType.SOURCE_CODE)


def runtime_args(module: ModuleType, values: list[int]) -> object:
    """``values`` as the runtime arguments of core (0, 0): a ``RuntimeArgs`` in tt-metal 0.8x, nested lists
    indexed ``[x][y]`` in 0.6x."""
    try:
        args = module.RuntimeArgs()
    except AttributeError:
        return [[values]]
    args[0][0] = values
    return args


def inputs(row: Json) -> list["torch.Tensor"]:
    """Operands drawn from the row's domain ``[lo, hi]``, every element distinct, shaped as TILES tiles."""
    import torch

    lo, hi = row["domain"]
    count = 1 if row["kind"] in ("unary", "fill", "move", "transpose", "layout") else 2
    base = torch.linspace(lo, hi, TILES * TILE, dtype=torch.float32)
    if row["kind"] == "matmul":  # A is one row of TILES K tiles (32 x 32 TILES), B one column of them
        return [base.reshape(32, TILES * 32), base.roll(97).reshape(TILES * 32, 32)]
    if row["kind"] == "reduction":  # the data tiles and the scaler tile: 1 in the first row of each 16 x 16 face
        scaler = torch.zeros(32, 32)
        scaler[0::16] = 1.0
        # the maximum at row 17, column 4 of the first tile: a program that reduces only the last tile, or only a
        # tile's first face, misses it
        return [base.roll(MAX_AT + 1).reshape(TILES * 32, 32), scaler]
    if row["kind"] == "ternary_sfpu":  # a condition of 0.0 and 1.0 about half true, then two distinct arms
        condition = (base.roll(31) > (lo + hi) / 2).to(torch.float32)
        return [x.reshape(TILES * 32, 32) for x in (condition, base.roll(97), base.roll(194))]
    return [base.roll(k * 97).reshape(TILES * 32, 32) for k in range(count)]


def dest_fp32(row: Json) -> bool:
    """Whether DST accumulates in fp32: for f32 rows, and for every matrix product and reduction, whose sum over
    tiles loses digits in a 16-bit accumulator (bf16 mma measured 7% on ttsim without it). ``ask`` hands out the
    same setting."""
    return row["dtype"] == "f32" or row["kind"] in ("matmul", "reduction")


def filled(call: str) -> float:
    """The value a ``fill_tile(dst, value)`` call writes."""
    found = re.search(r",\s*([-+0-9.eE]+)f?\s*\)", call)
    if found is None:
        raise ValueError(f"a fill call names its value: {call}")
    return float(found.group(1))


#: The references of the rows that move a tile: a copy changes nothing; a transpose swaps each 32 x 32 tile's axes.
#: Tilize reads the CB's tile bytes (faces 0 to 3, each 16 x 16 row-major) as one row-major 32 x 32 block and tiles
#: it; untilize writes a tile's elements row-major, which the harness reads back as tile bytes: two different
#: permutations of the four faces, and a plain copy matches neither.
MOVES = {
    "load": lambda x: x,
    "store": lambda x: x,
    "transpose": lambda x: x.reshape(-1, 32, 32).transpose(1, 2).reshape(x.shape),
    "tilize": lambda x: x.reshape(-1, 2, 16, 2, 16).permute(0, 1, 3, 2, 4).reshape(x.shape),
    "untilize": lambda x: x.reshape(-1, 2, 2, 16, 16).permute(0, 1, 3, 2, 4).reshape(x.shape),
}


def reference(op: str, xs: list["torch.Tensor"], call: str = "") -> "torch.Tensor":
    import torch

    x = xs[0].double()
    if op in MOVES:
        return MOVES[op](x)
    if op == "broadcast":
        return torch.full_like(x, filled(call))
    unary = {
        "exp": torch.exp, "log": torch.log, "sqrt": torch.sqrt, "rsqrt": torch.rsqrt, "recip": torch.reciprocal,
        "abs": torch.abs, "neg": torch.neg, "tanh": torch.tanh, "sin": torch.sin, "cos": torch.cos,
    }  # fmt: skip
    if op in unary:
        return unary[op](x)
    if op == "scan_add":  # down each column, across the tiles of that column
        return torch.cumsum(x, dim=0)
    if op in ("reduce_add", "reduce_max"):  # REDUCE_SCALAR: one value for every element of every tile
        return x.sum() if op == "reduce_add" else x.max()
    if op.startswith(("reduce_add_", "reduce_max_")):  # per row (over every tile's columns) or per column
        rows = x.reshape(-1, 32, 32)  # the tiles, stacked down the rows
        dims = (0, 2) if op.endswith("_row") else (0, 1)
        return rows.sum(dims) if op.startswith("reduce_add") else rows.amax(dims)
    y = xs[1].double()
    if op == "mma":  # apart from the elementwise rows, whose tiles do not chain as a product
        return x @ y
    if op == "select":
        return torch.where(x != 0, y, xs[2].double())
    compares = {"lt": x < y, "gt": x > y, "le": x <= y, "ge": x >= y}
    if op in compares:
        return compares[op].double()
    return {"add": x + y, "sub": x - y, "mul": x * y, "div": x / y, "max": torch.maximum(x, y)}[op]


#: NoC rows (unit noc): the logical cores that receive. A unicast row writes to one core; a multicast row writes to a
#: row of cores, one NoC rectangle, in one transfer.
NOC_RECEIVERS = {"noc_unicast": ((1, 0),), "noc_multicast": ((1, 0), (2, 0), (3, 0))}


def noc_sender(kind: str, new: bool) -> str:
    """The sender of a NoC row: it reads the tiles from DRAM into CB 0, writes CB 0's bytes to the same L1 address on
    the receivers (one core: noc_async_write; a rectangle of cores: noc_async_write_multicast), then raises their
    semaphore 0. Runtime arguments: tiles, the input's address, then the receivers' NoC coordinates (x, y; a
    rectangle's start and end)."""
    if kind == "noc_unicast":
        send = """
    uint32_t x = get_arg_val<uint32_t>(2), y = get_arg_val<uint32_t>(3);
    noc_async_write(l1, get_noc_addr(x, y, l1), bytes);  // the row
    noc_async_write_barrier();  // wait on=noc_write
    noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(0)), 1);  // the receiver may read
    noc_async_atomic_barrier();"""
    else:
        send = """
    uint32_t x0 = get_arg_val<uint32_t>(2), y0 = get_arg_val<uint32_t>(3);
    uint32_t x1 = get_arg_val<uint32_t>(4), y1 = get_arg_val<uint32_t>(5), cores = get_arg_val<uint32_t>(6);
    noc_async_write_multicast(l1, get_noc_multicast_addr(x0, y0, x1, y1, l1), bytes, cores);  // the row
    noc_async_write_barrier();  // wait on=noc_write
    volatile tt_l1_ptr uint32_t* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    *flag = 1;
    noc_semaphore_set_multicast(get_semaphore(0), get_noc_multicast_addr(x0, y0, x1, y1, get_semaphore(0)), cores);
    noc_async_write_barrier();  // the receivers may read"""
    return f"""
#include <stdint.h>
#include "{dataflow_include(new)}"
void kernel_main() {{
    uint32_t num_tiles = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb = 0;
    const uint32_t tile = get_tile_size(cb), bytes = num_tiles * tile;
    const auto s = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(1), tile);
    cb_reserve_back(cb, num_tiles);
    uint32_t l1 = get_write_ptr(cb);
    for (uint32_t t = 0; t < num_tiles; ++t) noc_async_read_tile(t, s, l1 + t * tile);
    noc_async_read_barrier();{send}
}}
"""


def noc_receiver(new: bool) -> str:
    """A receiver of a NoC row: it waits on its semaphore 0, then writes the bytes that landed in its CB 0 to its slot
    of the DRAM output. Runtime arguments: tiles, the output's address, the slot."""
    return f"""
#include <stdint.h>
#include "{dataflow_include(new)}"
void kernel_main() {{
    uint32_t num_tiles = get_arg_val<uint32_t>(0), slot = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb = 0;
    const uint32_t tile = get_tile_size(cb);
    const auto s = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(1), tile);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), 1);
    uint32_t l1 = get_write_ptr(cb);
    for (uint32_t t = 0; t < num_tiles; ++t) noc_async_write_tile(slot * num_tiles + t, s, l1 + t * tile);
    noc_async_write_barrier();
}}
"""


def per_core(module: ModuleType, values: dict[tuple[int, int], list[int]]) -> object:
    """Runtime arguments of several cores: ``values`` by logical (x, y)."""
    try:
        args = module.RuntimeArgs()
    except AttributeError:
        width = max(x for x, _ in values) + 1
        height = max(y for _, y in values) + 1
        return [[values.get((x, y), []) for y in range(height)] for x in range(width)]
    for (x, y), v in values.items():
        args[x][y] = v
    return args


def noc_xy(dev: "ttnn.MeshDevice", x: int, y: int) -> tuple[int, int]:
    """The NoC coordinates of logical worker core (x, y): the device's translation in tt-metal 0.8x; 0.63's Python
    binds none, so there the Blackhole p150 rule that 0.8x gives for the harness's cores."""
    try:
        core = dev.worker_core_from_logical_core(ttnn_core(x, y))
    except AttributeError:
        # shortcut: logical columns 0-6 are NoC x 1-7 and rows are NoC y 2-11 on an unharvested p150 (0.8x on ttsim,
        # 12-04); a harvested card or a column past 6 needs the C++ worker_core_from_logical_core
        return x + 1, y + 2
    return core.x, core.y


def ttnn_core(x: int, y: int) -> object:
    import ttnn  # pyright: ignore[reportMissingImports] -- only inside the tt-metal image

    return ttnn.CoreCoord(x, y)


def semaphore(module: ModuleType, cores: object) -> object:
    """Semaphore 0 on ``cores``, starting at 0: 0.8x numbers semaphores by ``id``, 0.63 by their order."""
    try:
        return module.SemaphoreDescriptor(id=0, core_ranges=cores, initial_value=0)
    except TypeError:
        return module.SemaphoreDescriptor(core_ranges=cores, initial_value=0)


def run_noc(dev: "ttnn.MeshDevice", row: Json, new: bool) -> Json:
    """A NoC row: core (0, 0) sends TILES tiles from DRAM to the receivers' L1; each receiver writes what landed to its
    own slot of the output, which must hold the input once per receiver, bit for bit."""
    import torch
    import ttnn  # pyright: ignore[reportMissingImports] -- only inside the tt-metal image

    tt_dtype, torch_dtype, page = {
        "f32": (ttnn.float32, torch.float32, 4096),
        "bf16": (ttnn.bfloat16, torch.bfloat16, 2048),
    }[row["dtype"]]
    receivers = NOC_RECEIVERS[row["kind"]]
    x = torch.linspace(-8, 8, TILES * TILE, dtype=torch.float32).to(torch_dtype).reshape(TILES * 32, 32)
    memory = ttnn.DRAM_MEMORY_CONFIG
    src = ttnn.from_torch(x, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=memory)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([len(receivers) * TILES * 32, 32]), tt_dtype, ttnn.TILE_LAYOUT,
                                         dev, memory)  # fmt: skip
    every = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(max(r[0] for r in receivers), 0))])
    sender = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    receiving = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*r), ttnn.CoreCoord(*r)) for r in receivers])
    noc = [noc_xy(dev, *r) for r in receivers]
    if row["kind"] == "noc_unicast":
        where = [*noc[0]]
    else:  # the larger corner first: ttsim refuses the smaller one first (UnsupportedFunctionality noc_cmd_ctrl)
        where = [*noc[-1], *noc[0], len(receivers)]
    cbs = [ttnn.CBDescriptor(total_size=TILES * page, core_ranges=every,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=tt_dtype,
                                                                         page_size=page)])]  # fmt: skip
    source = source_code(ttnn)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=noc_sender(row["kind"], new), source_type=source, core_ranges=sender,
            compile_time_args=ttnn.TensorAccessorArgs(src).get_compile_time_args(),
            runtime_args=per_core(ttnn, {(0, 0): [TILES, src.buffer_address(), *where]}),
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=noc_receiver(new), source_type=source, core_ranges=receiving,
            compile_time_args=ttnn.TensorAccessorArgs(out).get_compile_time_args(),
            runtime_args=per_core(ttnn, {r: [TILES, out.buffer_address(), k] for k, r in enumerate(receivers)}),
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]  # fmt: skip
    semaphores = [semaphore(ttnn, every)]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)
    got = ttnn.to_torch(ttnn.generic_op([src, out], program))
    want = x.repeat(len(receivers), 1)
    wrong = int((got.reshape(want.shape) != want).sum().item())
    return {
        "ok": wrong == 0,
        "rel": 0.0 if wrong == 0 else 1.0,
        **({"error": f"{wrong} elements differ"} if wrong else {}),
    }


def run(dev: "ttnn.MeshDevice", row: Json, new: bool) -> Json:
    if row["kind"] in NOC_RECEIVERS:
        return run_noc(dev, row, new)
    import torch
    import ttnn  # pyright: ignore[reportMissingImports] -- only inside the tt-metal image

    tt_dtype, torch_dtype, page = {
        "f32": (ttnn.float32, torch.float32, 4096),
        "bf16": (ttnn.bfloat16, torch.bfloat16, 2048),
    }[row["dtype"]]
    xs = [x.to(torch_dtype) for x in inputs(row)]
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    memory = ttnn.DRAM_MEMORY_CONFIG
    tensors = [
        ttnn.from_torch(x, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=memory) for x in xs
    ]
    matmul = row["kind"] == "matmul"
    one_tile = matmul or row["kind"] == "reduction"  # the output is one tile
    shape = [32, 32] if one_tile else list(xs[0].shape)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), tt_dtype, ttnn.TILE_LAYOUT, dev, memory)
    cbs = [
        ttnn.CBDescriptor(
            total_size=2 * page,
            core_ranges=core,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=tt_dtype, page_size=page)],
        )
        for i in [*range(len(xs)), OUT_CB]
    ]
    reader_args = runtime_args(ttnn, [TILES, *(t.buffer_address() for t in tensors)])
    writer_args = runtime_args(ttnn, [1 if one_tile else TILES, out.buffer_address()])
    compute_args = runtime_args(ttnn, [TILES])
    per_input = [list(ttnn.TensorAccessorArgs(t).get_compile_time_args()) for t in tensors]
    offsets = [sum(len(a) for a in per_input[:k]) for k in range(len(per_input))]
    config = ttnn.ComputeConfigDescriptor()
    config.fp32_dest_acc_en = dest_fp32(row)
    config.math_approx_mode = False
    config.math_fidelity = getattr(ttnn.MathFidelity, row["fidelity"])  # alloy.isa.tensix.fidelity; LoFi is the default
    if row["dtype"] == "f32" and row["kind"] not in (
        "binary",
        "matmul",
        "reduction",
    ):  # FPU operands unpack to SrcA/SrcB (TF32): only DST takes FP32
        # one mode per circular buffer: tt-metal 0.6x has 32 of them, 0.8x has 64
        config.unpack_to_dest_mode = [unpack_mode(ttnn).UnpackToDestFp32] * (64 if new else 32)
    source = source_code(ttnn)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=reader(offsets, new, 1 if row["kind"] == "reduction" else -1), source_type=source, core_ranges=core,
            compile_time_args=[a for args in per_input for a in args], runtime_args=reader_args,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=writer(new), source_type=source, core_ranges=core,
            compile_time_args=ttnn.TensorAccessorArgs(out).get_compile_time_args(), runtime_args=writer_args,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=compute(row, new), source_type=source, core_ranges=core, compile_time_args=[],
            runtime_args=compute_args, config=config,
        ),
    ]  # fmt: skip
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    got = ttnn.to_torch(ttnn.generic_op([*tensors, out], program))
    want = reference(row["op"], [x.float() for x in xs], spelled(row["call"], new))
    if row["kind"] == "reduction":
        got, want = reduced(row["op"], got), want.reshape(-1)
    if matmul:  # a sum of products: its error is relative to the result's scale, not to each element
        rel = ((got.double() - want).abs().max() / want.abs().max()).item()
    else:
        rel = ((got.double() - want).abs() / want.abs().clamp_min(1e-30)).max().item()
    return {"ok": bool(math.isfinite(rel) and rel <= row["tol"]), "rel": rel}


def reduced(op: str, got: "torch.Tensor") -> "torch.Tensor":
    """Where a reduction's packed tile holds its result: REDUCE_ROW in column 0, REDUCE_COL in row 0, REDUCE_SCALAR at
    [0, 0]."""
    ends = op.rsplit("_", 1)[-1]
    return got[:, 0] if ends == "row" else got[0, :] if ends == "col" else got[0, 0].reshape(1)


def main() -> int:
    import ttnn  # pyright: ignore[reportMissingImports] -- only inside the tt-metal image

    with open(sys.argv[1]) as handle:
        rows = json.load(handle)
    new = new_api()
    dev = ttnn.open_device(device_id=0)
    try:
        for row in rows:
            key = {k: row[k] for k in ("op", "dtype", "unit")}
            try:
                verdict = run(dev, row, new)
            except Exception as err:
                verdict = {"ok": False, "rel": None, "error": f"{type(err).__name__}: {str(err)[-600:]}"}
            print("TENSIX-VERDICT " + json.dumps({**key, **verdict}), flush=True)
    finally:
        ttnn.close_device(dev)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
