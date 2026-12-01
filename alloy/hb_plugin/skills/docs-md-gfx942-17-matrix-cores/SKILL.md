---
name: docs-md-gfx942-17-matrix-cores
description: "AMD Matrix Core Programming on CDNA3: Matrix Cores (vendor documentation for AMD gfx942 (CDNA3))."
when: "when you need AMD Matrix Core Programming on CDNA3: Matrix Cores while writing a kernel for AMD gfx942 (CDNA3)."
---

## Matrix Cores

Matrix multiplication is an essential part of AI and HPC workloads. The AMD CDNA™ architecture features special-purpose hardware, the Matrix Cores, to accelerate matrix fused-multiply-add (MFMA) operations defined as `D:=A*B+C`. Please note that MFMA instructions are often used to update a matrix in-place (=accumulation) so that `D=C` and `C:=A*B+C`. The matrices `A` and `B` are called input matrices, while the matrix `D` is referred to as the output matrix or accumulator.

The performance gains from using Matrix Cores are especially significant in mixed-precision mode, where the input matrices use lower-precision data types instead of FP32. The output matrix, however, is stored in FP32 to minimize accuracy loss during accumulation. The tables below show the theoretical peak performance of Matrix Cores with different input data types on both AMD CDNA™3 and AMD CDNA™4 architectures. On the AMD Instinct™ MI325X, using FP16 input matrices delivers nearly an 8x performance increase compared to single-precision, with only minimal accuracy loss. Switching to FP8 further doubles the performance providing a 16x increase when compared to FP32. The AMD CDNA™4 architecture further improves Matrix Core performance, delivering up to 2x higher throughput for FP16 and FP8 compared to the AMD CDNA™3 architecture. In addition, AMD CDNA™4 introduces new low-precision data types such as FP6 and FP4, enabling up to 64x performance gain relative to FP32. Please refer to the [AMD CDNA™3](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf) and [AMD CDNA™4](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf) white papers for detailed architecture specifications.

<p align="center">

| Type | AMD Instinct™ MI325X (CDNA™3)  | Speedup vs. FP32 |
| -------- | ------ |  ------- |
| Matrix FP64 | 163.4 TF  | 1x |
| Matrix FP32 | 163.4 TF |  1x |
| Matrix FP16 | 1307.4 TF | ~8x |
| Matrix FP8 | 2614.9 TF | ~16x |

| Type | AMD Instinct™ MI355X (CDNA™4) | Speedup vs. FP32 |
| -------- | ------ | ------- |
| Matrix FP64  | 78.6 TF  | ~0.5x
| Matrix FP32  | 157.3 TF | 1x
| Matrix FP16  | 2.5 PF   | ~16x
| Matrix FP8   | 5 PF     | ~32x
| Matrix FP6   | 10 PF    | ~64x
| Matrix FP4   | 10 PF    | ~64x

</p>
