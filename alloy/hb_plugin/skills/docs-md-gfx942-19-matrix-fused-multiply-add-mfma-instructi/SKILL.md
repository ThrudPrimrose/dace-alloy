---
name: docs-md-gfx942-19-matrix-fused-multiply-add-mfma-instructi
description: "AMD Matrix Core Programming on CDNA3: Matrix fused-multiply-add (MFMA) Instructions (vendor documentation for AMD gfx942 (CDNA3))."
when: "when you need AMD Matrix Core Programming on CDNA3: Matrix fused-multiply-add (MFMA) Instructions while writing a kernel for AMD gfx942 (CDNA3)."
---

## Matrix fused-multiply-add (MFMA) Instructions

The AMD CDNA™3 and CDNA™4 architectures support a variety of MFMA operations, which are characterized by the matrix dimensions `M`, `N`, `K` and the data type of input/output matrices. The following table lists all available floating-point MFMA instructions for the AMD CDNA™3 and CDNA™4 architectures. As can be seen from the table, the AMD CDNA™4 architecture extends the set of available MFMA instructions by adding new FP16/BF16 instructions with larger matrix dimensions. Furthermore, it introduces FP6/FP4 data types and provides a completely new set of FP8/FP6/FP4 instructions where the types can be independently used for the matrices `A` and `B`. Finally, the AMD CDNA™4 architecture enables MFMA with block exponent scaling.

<p align="center">

| Type (C,D) ← (A,B) | MxNxK (CDNA™3) | MxNxK (CDNA™4) | Cycles | Note |
| :--------: | :------: | :-------: | :-----: | ----- |
| FP64 ← FP64  | 16x16x4  | 16x16x4 | 64 |
| FP32 ← FP32  | 32x32x2  | 32x32x2 | 64 |
| | 16x16x4 | 16x16x4 | 32 |
| FP32 ← FP16 (BF16) | 32x32x8 | 32x32x8 | 32 | Both A and B are either FP16 or BF16
| | 16x16x16 | 16x16x16 | 16
| | - | 16x16x32 |  16
| | - | 32x32x16 |  32
| FP32 ← FP8 | 16x16x32 | 16x16x32 | 16 | FP8 (E4M3) or BF8 (E5M2) can be used independently for A and B
| | 32x32x16 | 32x32x16 | 32
| FP32 ← FP8/FP6/FP4 | - | 16x16x128 | 16 or 32 | FP4, FP6 or FP8 can be used independently for A and B. Larger cycle count if either matrix A or B is FP8
| | - | 32x32x64 | 32 or 64
|FP32 ← MXFP8/MXFP6/MXFP4 | - | 16x16x128 | 16 or 32 | FP4, FP6 or FP8 can be used independently for A and B. Larger cycle count if either matrix A or B is FP8
| | - | 32x32x64 | 32 or 64

</p>

Please note that the table lists only floating-point type MFMA instructions with batch size = 1. In addition to them, the AMD CDNA™3 and CDNA™4 architectures support batched MFMA operations, where multiple output matrices are computed in parallel. These instructions are not covered in this article. See the Chapter 7 "Matrix Arithmetic Instructions" in the [AMD CDNA™3](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf) and [AMD CDNA™4](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf) ISA reference guides for the full list of available MFMA instructions.

The table above specifies cycle count for each MFMA operation. Given a known cycle count, one can estimate theoretical peak performance in TFLOP/s of corresponding MFMA operation using the formula below:

``
2*M*N*K * num_matrix_cores * (max_engine_clock / cycle_count) / 10^6,
``

where

1. `num_matrix_cores` is total number of matrix cores in a GPU (specified in white paper)
2. `max_engine_clock` is max engine clock (peak) in MHz (specified in white paper)
3. `cycle_count` is cycle count of corresponding MFMA instruction
4. `M, N, K` are matrix dimensions

Using this formula and the MFMA instruction `32x32x8 FP16` as an example, we can estimate theoretical peak FP16 Matrix Core performance on the AMD Instinct™ MI325X:

`2*32*32*8 * 1216 * (2100 / 32) / 10^6 = 1307.4 TFLOP/s`.
