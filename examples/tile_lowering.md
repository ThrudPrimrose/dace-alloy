<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Lowering Tile Library Nodes with Alloy

A DaCe transformation that tiles a kernel emits tile library nodes: a `CopyLibraryNode` that moves a tile between
memories and a `TileMMA` that computes `C = A @ B + C` on tiles. This page lowers both nodes of one SDFG, the
2D-blocked float16 GEMM of [blocked_gemm.py](blocked_gemm.py), on each target Alloy knows.

```
map blocks (i, j):                      # one C block per iteration
    c = TileGather(0)                   # zero the C tile
    for p in K panels:                  # sequential map
        a = CopyLibraryNode(A[i, p])    # load_a
        b = CopyLibraryNode(B[p, j])    # load_b
        c = TileMMA(a, b, c)            # mma, 64 x 64 x 64
    C[i, j] = CopyLibraryNode(c)        # store_c
```

Alloy lowers in two ways: `tilelower.lower` rewrites an SDFG into target code, and `isa.ask` answers one tile node at a time.

| Target | How | Copy | MMA |
| --- | --- | --- | --- |
| SoftHier v1 | `tilelower.lower` rewrites the SDFG and emits C++ | iDMA | RedMulE |
| NVIDIA sm90 (GH200) | `isa.ask_all` answers the nodes as one kernel | TMA | `wgmma` |
| AMD gfx942 (MI300A), gfx90a (MI250X) | `isa.ask_all` | `global_load` + LDS store | MFMA |
| Tenstorrent Tensix | `tilelower.lower` on a NumPy program, or `isa.ask` | reader kernel into a circular buffer | `matmul_tiles` |
| Arm SME, AVX-512, AVX2, NEON, SVE | `isa.ask` | vector loads | `svmopa` / FMA |

`tilelower.lower` changes the SDFG. `ask` and `ask_all` change nothing: they return the instructions, the host
setup, the code to paste, and how that code was checked (`run` against a reference, `compiled`, or `unverified`).
A request a target cannot take comes back `infeasible` with the reason and the nearest request it can take.

## 1. SoftHier: lower the SDFG

```python
from alloy import tilelower
from blocked_gemm import SHAPE, blocked_gemm

unit = tilelower.lower(blocked_gemm(**SHAPE), "softhier")   # C++ source
```

Each node of the K loop becomes one engine call, followed by its wait and a cluster barrier:

```cpp
for (int __it = __cid; __it < 16; __it += 4) {               // the 16 C blocks over 4 clusters
    dsh_rvv_fill_f16(c, (dace::float16)(0), 4096);           // TileGather 0
    for (int p = 0; p < 4; p += 1) {
        dsh_dma_2d(dsh_addr(a), dsh_addr(A + ...), 128, 128, 512, 64);   // load_a: iDMA
        dsh_dma_2d(dsh_addr(b), dsh_addr(B + ...), 128, 128, 512, 64);   // load_b: iDMA
        dsh_redmule_mma(a, b, c, 64, 64, 64);                             // mma: RedMulE
    }
    dsh_dma_2d(dsh_addr(C + ...), dsh_addr(c), 128, 512, 128, 64);       // store_c: iDMA
}
```

Run it on GVSoC:

```bash
python examples/blocked_gemm.py out/gemm         # write the program folder
out/gemm/build_run.sh                            # build and simulate
python examples/blocked_gemm.py out/gemm check   # compare C with A @ B
```

On SoftHier v1 the check prints `C matches A @ B; 27355 cycles`.

## 2. GPUs: ask for each node

On a GPU Alloy answers each tile node with a checked instruction sequence. A node becomes a `Request`: its memlet
gives the operand's element type and tile shape, and the caller says where the tile lives (`global`, `shared`,
`register`) and the layout and swizzle the target reads.
[tile_isa.py](tile_isa.py) builds the requests from the SDFG's memlets:

```python
from alloy.isa.ask import Operand, Request, ask_all

tile = Operand("shared", "f16", (64, 64), "row_major", "b128")   # 128-byte swizzle, as TMA writes it
answer = ask_all([
    Request("sm90", "copy", {"src": Operand("global", "f16", (64, 64)), "dst": tile}),
    Request("sm90", "mma", {"a": tile, "b": tile, "c": Operand("register", "f32", (64, 64))}),
])
for found in answer.answers:
    print(found.unit, [step.spelling for step in found.steps])
```

`ask_all` checks the requests as one kernel: the copy fills the MMA's `a`, and the answer lists the waits and fences
between them.

### NVIDIA sm90: TMA and wgmma

```
$ python examples/tile_isa.py sm90
== sm90: copy 0 fills a of mma 1
copy on tma:
  mbarrier.arrive.expect_tx with 8192 bytes
  cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
mma on warpgroup:
  thread 0: mbarrier.init (count 1), then fence.proxy.async.shared::cta; __syncthreads
  for each of the 1 K blocks of 64 (f16, 128 bytes of a row):
    thread 0: mbarrier.arrive.expect_tx with 16384 bytes, then two cp.async.bulk.tensor.2d loads ...
    every thread: mbarrier.try_wait.parity on the phase, then flips it
    wgmma.fence; 4 x wgmma.mma_async.m64n64k16.f32.f16.f16 ...; wgmma.commit_group; wgmma.wait_group 0
  store: each thread writes its 32 accumulators as float2 pairs
```

The answer's setup names the host side: the tensor map (`cuTensorMapEncodeTiled`, box `{64, 64}`, `SWIZZLE_128B`),
a 1024-byte-aligned shared tile, the mbarrier, and the build line (`nvcc -gencode arch=compute_90a,code=sm_90a`).
Its code is Alloy's `alloy_tma_load_2d`, `alloy_tma_store_2d` and `alloy_wgmma` functions
([alloy_tile_sm90.cuh](../alloy/isa/alloy_tile_sm90.cuh)).

### AMD CDNA: LDS and MFMA

The same requests with target `gfx942` (MI300A) or `gfx90a` (MI250X) and an XOR swizzle on the shared tile
(`row_major:xor:8`):

```
$ python examples/tile_isa.py gfx942
== gfx942: copy 0 fills a of mma 1
copy on lds:
  global_load_dwordx4
  ds_write_b128 at slot chunk ^ (row % 8)
mma on mfma:
  for each of the 1 K blocks of 64 (f16, 128 bytes of a row):
    each of 256 threads: two global_load_dwordx4 per operand and ds_write_b128 into LDS ...; __syncthreads
    each wave64 owns a 32 x 32 sub-tile: 4 ds_read_b128 per operand and 8 x v_mfma_f32_32x32x8_f16 ...
  store: accumulator g of a lane is D[8 * (g / 4) + 4 * (lane / 32) + g % 4][lane % 32], 16 per lane
```

The code is in [alloy_tile_cdna.hip.h](../alloy/isa/alloy_tile_cdna.hip.h), built with
`hipcc --offload-arch=gfx942`. Element types: f16, bf16, FP8 (gfx942 only) and f64.

### Other targets

The same `mma` request on the other targets, from the command line:

```bash
python -m alloy.isa ask tensix mma --a tile_register:bf16:64x64 --b tile_register:bf16:64x64 --c tile_register:bf16:64x64
python -m alloy.isa ask sme mma --a global:f32:64x64:col_major --b global:f32:64x64 --c tile_register:f32:64x64
python -m alloy.isa ask avx512 mma --a global:f32:64x64 --b global:f32:64x64 --c global:f32:64x64
```

Tensix answers `matmul_tiles` per 32 x 32 tile (checked on `ttsim`), SME `svmopa` outer products into ZA, AVX-512
broadcast FMAs. A request in the wrong space or type is refused with the fix, for example
`tensix mma reads a from tile_register, not shared`.

## 3. Tensix: lower a NumPy program

Tensix takes no tile nodes placed by hand. `tilelower.lower` takes the whole program and returns its reader,
compute and writer kernels:

```python
import pathlib

import dace
from alloy import tilelower

@dace.program
def matmul(A: dace.float32[64, 96], B: dace.float32[96, 32], C: dace.float32[64, 32]) -> None:
    C[:] = A @ B

program = tilelower.lower(matmul.to_sdfg(simplify=True), "tensix")
program.write(pathlib.Path("out/matmul"))   # reader.cpp, compute.cpp, writer.cpp, config and descriptor
```

The reader streams A's row of tiles and B's column of tiles into two circular buffers. The compute kernel accumulates
each 32 x 32 tile of C in DST:

```cpp
for (uint32_t t = 0; t < num_tiles; ++t) {          // this core's tiles of C
    for (uint32_t kt = 0; kt < 3; ++kt) {           // K = 96: three tiles
        matmul_tiles(c0, c1, 0, 0, 0);
    }
    pack_tile(0, c16);                              // to the writer's buffer
}
```

The CI job runs this program on `ttsim` as a case of the shared gate.

## Shapes and checks

- GPU tiles are 64 x 64 per thread block (sm90 also 128 x 128). A larger C is a grid of blocks, and the answer says
  so. K runs in blocks of 128 bytes of a row (64 f16 or 128 FP8 values).
- A shape that is not a whole number of blocks is refused with the nearest shapes and the padding fix.
- Without `verify=False`, `ask` and `ask_all` compile the tile program and run it against a reference when the host
  has the device. Otherwise the check reads `compiled` or `unverified`.
