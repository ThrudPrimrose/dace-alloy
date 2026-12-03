<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->
## The abstract machine, its operations, and each target's spelling

Every target is one machine: global memory, an on-chip scratchpad the kernel manages (`shared`), and a core whose
vector and matrix units read registers (`register`, `vector`) and tile registers (`tile_register`). Operands name
these spaces (`--x global:f32:4096`). Copies from global memory into the scratchpad are asynchronous: issue, then
`ask <target> wait --on <token>`. Each entry is what the target's answer spells; ask it for the code.

| Level or operation | `sm90` (GH200) | `gfx942`, `gfx90a` (MI300A, MI250X) | `tensix` (Blackhole) | `softhier` | CPUs (`avx512`, `sve`, ...) |
|---|---|---|---|---|---|
| global memory (`global`) | HBM | HBM | DRAM (`dram`): interleaved tiles | HBM (`hbm`) | DRAM |
| scratchpad (`shared`) | shared memory (`smem`) | LDS (`lds`) | L1 circular buffers (`cb`) | TCDM (`tcdm`, `local`) | none: caches only |
| its budget (`limits`) | 48 KB static, 227 KB opt-in | 64 KB per workgroup | L1 per core (1.5 MB less firmware), 32 CBs | 1 MB per cluster | none |
| `copy` global to `shared` | TMA (`cp.async.bulk.tensor`), `cp.async` | `global_load_dwordx4` + `ds_write_b128` | `noc_async_read_tile` + `cb_push_back` (reader kernel) | iDMA `flex_dma_async_1d` | none |
| `wait` on that copy (`--on`) | `mbarrier`, `bulk_group`, `cp_async_group` | `vmcnt`, `lgkmcnt` | `noc`, `cb` (`cb_wait_front`) | `idma` | none |
| `shared` to registers | plain device code; `wgmma` reads `shared` itself | `ds_read`; MFMA reads registers | `copy_tile` into DST (`tile_register`) | Spatz `vle` | `load` intrinsics from `global` |
| vector unit: elementwise, math, `reduce_*`, `scan_add` | SIMT lanes (warp of 32) | lanes of a wave64 | SFPU on DST tiles | Spatz (RVV) strips | SIMD intrinsics |
| matrix unit: `mma` | `wgmma`, asynchronous (`wait --on wgmma_group`) | `v_mfma` | FPU `matmul_tiles` into DST | RedMulE, asynchronous (`wait --on redmule`) | SME `fmopa`; else an FMA tile |
| registers to `global` (`store`, `copy`) | TMA store, `st.global` | `global_store` | `pack_tile` + `noc_async_write_tile` (writer kernel), `wait --on noc_write` | iDMA back to HBM | `store` intrinsics |
