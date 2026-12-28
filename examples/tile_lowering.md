<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Lowering Tile Library Nodes with Alloy

DaCe describes tiled kernels with tile library nodes. This page shows how Alloy turns two of them into code:

- A `CopyLibraryNode` moves a tile between two memories.
- A `TileMMA` computes `C = A @ B + C` on tiles.

[blocked_gemm.py](blocked_gemm.py) uses both nodes in a blocked float16 matrix product:

```
map blocks (i, j):                      # one C block per iteration
    c = TileGather(0)                   # zero the C tile
    for p in K panels:                  # sequential map
        a = CopyLibraryNode(A[i, p])    # load_a
        b = CopyLibraryNode(B[p, j])    # load_b
        c = TileMMA(a, b, c)            # mma, 64 x 64 x 64
    C[i, j] = CopyLibraryNode(c)        # store_c
```

Alloy offers two ways:

- **`tilelower.lower` rewrites the SDFG.** It returns the finished code of the whole program.
- **`isa.ask` and `isa.ask_all` answer one node or a few.** They return the instructions, the host setup and code to
  paste. They leave the SDFG alone.

| Target | Call | Copy | MMA |
| --- | --- | --- | --- |
| SoftHier v1 | `tilelower.lower` | iDMA | RedMulE |
| NVIDIA sm90 (GH200) | `isa.ask_all` | TMA | `wgmma` |
| AMD gfx942 (MI300A), gfx90a (MI250X) | `isa.ask_all` | `global_load` + LDS store | MFMA |
| Tenstorrent Tensix | `tilelower.lower` on a NumPy program, or `isa.ask` | reader kernel into a circular buffer | `matmul_tiles` |
| Arm SME, AVX-512, AVX2, NEON, SVE | `isa.ask` | vector loads | `svmopa` / FMA |

Every answer says how Alloy checked it: `run` against a reference, `compiled`, or `unverified`. An `infeasible` answer
gives the reason and the nearest request that works.

## 1. SoftHier: Lower the SDFG

```python
from alloy import tilelower
from blocked_gemm import SHAPE, blocked_gemm

unit = tilelower.lower(blocked_gemm(**SHAPE), "softhier")   # C++ source
```

Each node in the K loop becomes one engine call. Alloy adds a wait and a cluster barrier after each call. The listing
leaves them out:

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

Run the program on GVSoC:

```bash
python examples/blocked_gemm.py out/gemm         # write the program folder
out/gemm/build_run.sh                            # build and simulate
python examples/blocked_gemm.py out/gemm check   # compare C with A @ B
```

The check prints `C matches A @ B; 27355 cycles`.

## 2. GPUs: Ask for Each Node

Describe each node as a `Request`:

- The node's memlet gives the element type and the tile shape.
- You choose where the tile lives: `global`, `shared` or `register`.
- You choose the layout and the swizzle.

[tile_isa.py](tile_isa.py) builds these requests from the SDFG:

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

`ask_all` treats the requests as one kernel. Here the copy fills the `a` of the MMA. The answer lists the waits and
fences between the two.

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

The answer also tells you what to set up:

- Create a tensor map with `cuTensorMapEncodeTiled`, box `{64, 64}` and `SWIZZLE_128B`.
- Align the shared tile to 1024 bytes.
- Initialize the mbarrier.
- Build with `nvcc -gencode arch=compute_90a,code=sm_90a`.

The code calls `alloy_tma_load_2d`, `alloy_tma_store_2d` and `alloy_wgmma`.
[alloy_tile_sm90.cuh](../alloy/isa/alloy_tile_sm90.cuh) defines them.

### AMD CDNA: LDS and MFMA

Change two things in the requests. Set the target to `gfx942` (MI300A) or `gfx90a` (MI250X). Give the shared tile an XOR
swizzle (`row_major:xor:8`):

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

[alloy_tile_cdna.hip.h](../alloy/isa/alloy_tile_cdna.hip.h) holds the code. Build it with
`hipcc --offload-arch=gfx942`. It supports f16, bf16 and f64. The gfx942 also supports FP8.

### Other Targets

You can ask from the command line too:

```bash
python -m alloy.isa ask tensix mma --a tile_register:bf16:64x64 --b tile_register:bf16:64x64 --c tile_register:bf16:64x64
python -m alloy.isa ask sme mma --a global:f32:64x64:col_major --b global:f32:64x64 --c tile_register:f32:64x64
python -m alloy.isa ask avx512 mma --a global:f32:64x64 --b global:f32:64x64 --c global:f32:64x64
```

- Tensix answers with `matmul_tiles` on 32 x 32 tiles.
- SME answers with `svmopa` outer products into ZA.
- AVX-512 answers with broadcast FMAs.

Alloy refuses a wrong space or type and names the fix, for example `tensix mma reads a from tile_register, not shared`.

## 3. Tensix: Lower a NumPy Program

Tensix accepts no tile nodes that you placed. Pass the whole program to `tilelower.lower` instead. It returns three
kernels: a reader, a compute kernel and a writer.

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

The reader streams a row of A's tiles and a column of B's tiles into two circular buffers. The compute kernel adds up
each tile of C in the DST registers:

```cpp
for (uint32_t t = 0; t < num_tiles; ++t) {          // this core's tiles of C
    for (uint32_t kt = 0; kt < 3; ++kt) {           // K = 96: three tiles
        matmul_tiles(c0, c1, 0, 0, 0);
    }
    pack_tile(0, c16);                              // to the writer's buffer
}
```

CI runs this program on the `ttsim` simulator.

## Shapes and Checks

- **Tile size.** One GPU thread block computes a 64 x 64 tile. The sm90 also supports 128 x 128. Use a grid of blocks for
  a larger C.
- **K size.** K runs in blocks of 128 bytes. One block holds 64 f16 values or 128 FP8 values.
- **Other shapes.** Alloy refuses a shape that needs a partial block. It names the nearest shapes and the padding that
  fixes it.
- **Checks.** `ask` and `ask_all` compile and run the code when your machine has the device. Pass `verify=False` to skip
  this.
