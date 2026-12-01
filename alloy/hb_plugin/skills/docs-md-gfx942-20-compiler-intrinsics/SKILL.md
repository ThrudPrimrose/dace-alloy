---
name: docs-md-gfx942-20-compiler-intrinsics
description: "AMD Matrix Core Programming on CDNA3: Compiler Intrinsics (vendor documentation for AMD gfx942 (CDNA3))."
when: "when you need AMD Matrix Core Programming on CDNA3: Compiler Intrinsics while writing a kernel for AMD gfx942 (CDNA3)."
---

## Compiler Intrinsics

To use Matrix Core instructions in HIP kernels, LLVM provides built-in compiler intrinsic functions. The list of all available compiler intrinsics can be found in the [LLVM Github repository](https://github.com/llvm/llvm-project/blob/main/clang/include/clang/Basic/BuiltinsAMDGPU.def). The syntax of the MFMA intrinsics has the following format:

`d_reg = __builtin_amdgcn_mfma_ODType_MxNxKInDType(a_reg, b_reg, c_reg, cbsz, abid, blgp)`,

where

1. `MxNxK` specifies the shapes of the matrices `A`, `B`, `C`, `D`,
2. `ODType` is data type of the matrices `C` and `D`,
3. `InDType` is data type of the input matrices `A` and `B`,
4. `a_reg` is a scalar/vector containing a portion of the matrix `A`,
5. `b_reg` is a scalar/vector containing a portion of the matrix `B`,
6. `c_reg` is a vector containing a portion of the matrix `C`,
7. `d_reg` is a vector containing a portion of the matrix `D`,
8. `cbsz`, `abid`, `blgp` are broadcast flags. For the following discussion, these flags are irrelevant and are, therefore, set to 0 by default, unless specified otherwise. Please refer to the ISA reference guide for detailed information on the broadcast flags.

For example,

1. `__builtin_amdgcn_mfma_f32_16x16x16f16` performs `16x16x16` MFMA, where both input matrices `A` and `B` have type `FP16` and the output matrix has type `FP32`
2. `__builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8` performs `32x32x16` MFMA, where both input matrices `A` and `B` have type `FP8(E4M3)` and the output matrix is stored in `FP32`
3. `__builtin_amdgcn_mfma_f32_32x32x16_fp8_bf8` performs `32x32x16` MFMA, where the matrix `A` has type `FP8(E4M3)` and the matrix `B` has type `BF8(E5M2)`.

The MFMA instructions are wavefront-level (warp-level) instructions, where all work-items (threads) within a wavefront collectively perform a single MFMA operation and the operands `A`, `B`, `C`, `D` are distributed across work-items so that each work-item in the wavefront holds a portion of the operands. In order to use the MFMA instructions, it's required to understand how the operands are distributed across threads within a wavefront. The ISA reference guide fully specifies the data layout for all available MFMA instructions. For illustrative purposes, the next chapter explains a subset of the MFMA instructions and the corresponding data layouts.
