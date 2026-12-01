---
name: docs-md-gfx942-21-examples
description: "AMD Matrix Core Programming on CDNA3: Examples (vendor documentation for AMD gfx942 (CDNA3))."
when: "when you need AMD Matrix Core Programming on CDNA3: Examples while writing a kernel for AMD gfx942 (CDNA3)."
---

## Examples

> **Important note:** In the following discussion we assume the matrices are stored in row-major order. The wavefront size on the AMD CDNA™ architecture is 64. The shapes of the matrices `A`, `B`, `C`, `D` are `MxK`, `KxN`, `MxN`, and `MxN`, respectively. The first dimension denotes the number of rows and the second dimension the number of columns in a matrix. For example, the matrix `A` has `M` rows and `K` columns.

### __builtin_amdgcn_mfma_f32_32x32x2f32

In this example we will multiply matrix `A` of size `32x2` with matrix `B` of size `2x32` using single wavefront (64 threads) and single MFMA instruction. The output matrix `C` has shape `32x32`. The input and output matrices are FP32. Since threads within a wavefront collectively perform single MFMA instruction, the operands are distributed across the threads. Each thread stores

1. `M * K / wavefront_size = 32 * 2 / 64 = 1` entries of the matrix `A`
2. `K * N / wavefront_size = 2 * 32 / 64 = 1` entries of the matrix `B`
3. `M * N / wavefront_size = 32 * 32 / 64 = 16` entries of the matrix `C`

The operands are distributed according to the scheme below. The matrix elements highlighted in light red are those stored by the thread with index `0` within the wavefront.

```{image} ./images/mfma_fp32_32x32x2_fp32.png
:label: mfma_fp32_32x32x2_fp32
:alt: mfma_fp32_32x32x2_fp32
:width: 80%
:align: center
:max-width: 1000px
```

<p style="text-align:center">
<em>Figure 5: Data layout for `__builtin_amdgcn_mfma_f32_32x32x2f32`. The operands are stored in row-major order.</em>
</p>

The code example below demonstrates how this operation can be implemented as a HIP kernel:

```cpp
#include <hip/hip_runtime.h>

using fp32x16_t = __attribute__((vector_size(16 * sizeof(float)))) float;

__global__ void
mfma_fp32_32x32x2_fp32(const float* A, const float* B, float* C) {
    float a_reg;
    float b_reg;
    fp32x16_t c_reg {};

    const float* ldg_a_ptr = A + threadIdx.x / 32 + 2 * (threadIdx.x % 32);
    const float* ldg_b_ptr = B + threadIdx.x % 32 + (threadIdx.x / 32) * 32;

    a_reg = *ldg_a_ptr;
    b_reg = *ldg_b_ptr;

    c_reg = __builtin_amdgcn_mfma_f32_32x32x2f32(a_reg, b_reg, c_reg, 0, 0, 0);

    for (int i = 0; i < 4; i++) {
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + i * 32 * 8]          = c_reg[i * 4];
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + 32 * 1 + i * 32 * 8] = c_reg[i * 4 + 1];
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + 32 * 2 + i * 32 * 8] = c_reg[i * 4 + 2];
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + 32 * 3 + i * 32 * 8] = c_reg[i * 4 + 3];
    }
}
```

The GPU kernel can then be invoked on the host using a single wavefront:

```cpp
mfma_fp32_32x32x2_fp32<<<1, 64>>>(A_device, B_device, C_device);
```

Please note that we use the vector data type `fp32x16_t` to store the entries of the matrix `C` in registers. Additionally, we zero-initialize `c`, since we compute `C = A * B` without accumulation.

### __builtin_amdgcn_mfma_f32_16x16x16f16

This example demonstrates how to multiply matrix `A` of size `16x16` with matrix `B` of size `16x16` using single wavefront (64 threads) and single MFMA instruction. The output matrix `C` has shape `16x16`. The input matrices are stored in FP16 and the output matrix stored in FP32. In this case, each thread stores `4` entries of the matrix `A`, `4` entries of the matrix `B` and `4` entries of the matrix `C`. The data layout for this instruction is shown below. For illustrative purposes, the elements stored by the first thread within the wavefront are highlighted in red.

```{image} ./images/mfma_fp32_16x16x16_fp16.png
:label: mfma_fp32_16x16x16_fp16
:alt: mfma_fp32_16x16x16_fp16
:width: 80%
:align: center
:max-width: 1000px
```

<p style="text-align:center">
<em>Figure 6: Data layout for __builtin_amdgcn_mfma_f32_16x16x16f16. The operands are stored in row-major order.</em>
</p>

Corresponding HIP kernel is implemented below:

```cpp
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

using fp16_t = _Float16;
using fp16x4_t = __attribute__((vector_size(4 * sizeof(fp16_t)))) fp16_t;
using fp32x4_t = __attribute__((vector_size(4 * sizeof(float)))) float;

__global__ void
mfma_fp32_16x16x16_fp16(const fp16_t* A, const fp16_t* B, float* C) {

    fp16x4_t a_reg;
    fp16x4_t b_reg;
    fp32x4_t c_reg {};

    a_reg = *reinterpret_cast<const fp16x4_t*>(A + 4 * (threadIdx.x / 16) + 16 * (threadIdx.x % 16));

    for (int i = 0; i < 4; i++) {
        b_reg[i] = *(B + i * 16 + threadIdx.x % 16 + (threadIdx.x / 16) * 64);
    }

    c_reg = __builtin_amdgcn_mfma_f32_16x16x16f16(a_reg, b_reg, c_reg, 0, 0, 0);

    for (int i = 0; i < 4; i++) {
        *(C + i * 16 + threadIdx.x % 16 + (threadIdx.x / 16) * 64) = c_reg[i];
    }
}
```

Please note that both `__half` and `_Float16` types can be used in device code. However, the host supports only `_Float16` type for arithmetic operations. As in the previous example, we use vector data types to store the matrix elements in registers.

### __builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8

In this example we will multiply matrix `A` of size `32x16` with matrix `B` of size `16x32` using single wavefront (64 threads) and single MFMA instruction. The output matrix `C` has shape `32x32`. The input matrices are stored in FP8 and the output matrix is stored in FP32. In this scenario, each thread stores `8` elements of the matrix `A`, `8` elements of the matrix `B` and `16` elements of the matrix `C`. The operands are distributed according to the scheme below. For illustrative purposes, the elements stored by the first thread within the wavefront are highlighted in red.

```{image} ./images/mfma_fp32_32x32x16_fp8_fp8.png
:label: mfma_fp32_32x32x16_fp8_fp8
:alt: mfma_fp32_32x32x16_fp8_fp8
:width: 90%
:align: center
:max-width: 1100px
```

<p style="text-align:center">
<em>Figure 7: Data layout for __builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8. The operands are stored in row-major order.</em>
</p>

The code example below implements this operation as a HIP kernel:

```cpp
#include <hip/hip_runtime.h>
#include <hip/hip_fp8.h>

using fp8_t = __hip_fp8_storage_t;
using fp8x8_t = __attribute__((vector_size(8 * sizeof(fp8_t)))) fp8_t;
using fp32x16_t = __attribute__((vector_size(16 * sizeof(float)))) float;

__global__ void
mfma_fp32_32x32x16_fp8_fp8(const fp8_t* A, const fp8_t* B, float* C) {
    fp8x8_t a_reg;
    fp8x8_t b_reg;
    fp32x16_t c_reg {};

    a_reg = *reinterpret_cast<const fp8x8_t*>(A + (threadIdx.x / 32) * 8 + (threadIdx.x % 32) * 16);

    for (int i = 0; i < 8; i++) {
        b_reg[i] = *(B + i * 32 + threadIdx.x % 32 + (threadIdx.x / 32) * 8 * 32);
    }

    c_reg = __builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8((long)a_reg, (long)b_reg, c_reg, 0, 0, 0);

    for (int i = 0; i < 4; i++) {
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + i * 32 * 8]          = c_reg[i * 4];
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + 32 * 1 + i * 32 * 8] = c_reg[i * 4 + 1];
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + 32 * 2 + i * 32 * 8] = c_reg[i * 4 + 2];
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + 32 * 3 + i * 32 * 8] = c_reg[i * 4 + 3];
    }
}
```

To define FP8, we use `__hip_fp8_storage_t` type from `hip_fp8.h`. Note that the intrinsic function expects its first two operands to be of type `long`. To compile the code, the operands `a` and `b` are, therefore, converted to `long`.

### __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f8

> **Important note:** the MFMA instruction discussed in this example is supported only on AMD CDNA™4 GPUs (gfx950). Please make sure to install AMD ROCm™ version 7.0 or later.

The AMD CDNA™4 architecture introduces a new family of MFMA instructions with block exponent scaling. The syntax of these instructions differs from the classic MFMA compiler intrinsics:

`d_reg = __builtin_amdgcn_mfma_scale_f32_MxNxK_f8f6f4(a_reg, b_reg, c_reg, Atype, Btype, OPSEL_A, scale_a, OPSEL_B, scale_b)`

1. `MxNxK` specifies shapes of the matrices `A`, `B`, `C`, `D`
2. `a_reg` is a vector containing elements of the matrix `A`,
3. `b_reg` is a vector containing elements of the matrix `B`,
4. `c_reg` is a vector containing elements of the matrix `C`,
5. `d_reg` is a vector containing elements of the matrix `D`,
6. `Atype` is an integer that specifies the data type of the matrix `A`. The following values are possible: `0 = E4M3 (fp8), 1 = E5M2(bf8), 2 = E2M3(fp6), 3 = E3M2(bf6), 4 = E2M1(fp4)`,
7. `Btype` is an integer that specifies the data type of the matrix `B`. The following values are possible: `0 = E4M3 (fp8), 1 = E5M2(bf8), 2 = E2M3(fp6), 3 = E3M2(bf6), 4 = E2M1(fp4)`,
8. `OPSEL_A`, `OPSEL_B` are OPSEL codes. These arguments are not relevant for the discussion and therefore will be set to `0`,
9. `scale_a`, `scale_b` are scalars / vectors containing scale factors of type `E8M0`.

As an example, let's take a closer look at the instruction `__builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4`. The inputs to this instruction are

1. Matrix `A` of size `32x64`
2. Matrix `Ax` of size `32x2`
3. Matrix `B` of size `64x32`
4. Matrix `Bx` of size `2x32`

The output matrix `C` has shape `32x32`. Specifically, this instruction performs the following operation using single wavefront (64 threads):

```{image} ./images/block_scale_fp8.png
:label: block_scale_fp8
:alt: block_scale_fp8
:width: 80%
:align: center
:max-width: 800px
```

<p style="text-align:center">
<em>Figure 8: Block-scaled matrix multiplication via __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4.</em>
</p>

During dot product operations, the scales `Ax`, `Bx` are applied after the normal dot product and prior to output/accumulation.

In this example, we will multiply two FP8 matrices using the `__builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4` intrinsic function. The input matrices `A`, `B` are stored in FP8 format, while the output matrix is stored in FP32. The scale matrices `Ax`, `Bx` contain elements of type `E8M0`. Each thread stores `32` entries from the matrix `A`, `1` entry from the matrix `Ax`, `32` entries from the matrix `B`, `1` entry from the matrix `Bx` and `16` entries from the matrix `C`. The operands are distributed according to the scheme below. Please note that this scheme is valid only if both input matrices `A` and `B` have FP8 type. For illustrative purposes, the matrix elements stored by the thread with `threadIdx.x = 0` are highlighted in light red, while the elements stored by the thread with `threadIdx.x = 32` within the wavefront are highlighted in light green.

```{image} ./images/mfma_scale_fp32_32x32x64_fp8_fp8.png
:label: mfma_scale_fp32_32x32x64_fp8_fp8
:alt: mfma_scale_fp32_32x32x64_fp8_fp8
:width: 100%
:align: center
:max-width: 1400px
```

<p style="text-align:center">
<em>Figure 9: Data layout for __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4 with FP8 input matrices. The operands are stored in row-major order.</em>
</p>

The following code example shows how this operation can be implemented as a HIP kernel:

```cpp
#include <hip/hip_runtime.h>
#include <hip/hip_ext_ocp.h>

using fp8_t = __amd_fp8_storage_t;
using fp8x32_t = __attribute__((vector_size(32 * sizeof(fp8_t)))) fp8_t;
using fp32x16_t = __attribute__((vector_size(16 * sizeof(float)))) float;

__global__ void
mfma_fp32_32x32x64_fp8_fp8(const fp8_t* A, const fp8_t* B, float* C) {
    fp8x32_t a_reg;
    fp8x32_t b_reg;
    fp32x16_t c_reg {};

    const fp8_t* ldg_a = A + (threadIdx.x % 32) * 64 + (threadIdx.x / 32) * 16;
    for (int i=0; i < 2; i++) {
        for (int j=0; j < 16; j++) {
            a_reg[i*16 + j] = *(ldg_a + i * 32 + j);
        }
    }

    const fp8_t* ldg_b = B + threadIdx.x % 32 + 32 * 16 * (threadIdx.x / 32);

    for (int i=0; i<2; i++) {
        for (int j=0; j < 16; j++) {
            b_reg[i*16 + j] = *(ldg_b + 32 * j + i * 32 * 32);
        }
    }

    uint8_t scale_a = 127;
    uint8_t scale_b = 127;

    c_reg = __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(a_reg, b_reg, c_reg, 0, 0, 0, scale_a, 0, scale_b);

    for (int i = 0; i < 4; i++) {
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + i * 32 * 8]          = c_reg[i * 4];
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + 32 * 1 + i * 32 * 8] = c_reg[i * 4 + 1];
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + 32 * 2 + i * 32 * 8] = c_reg[i * 4 + 2];
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + 32 * 3 + i * 32 * 8] = c_reg[i * 4 + 3];
    }
}
```

Please note that in this example we use `__amd_fp8_storage_t` type defined in `hip_ext_ocp.h` to represent FP8. This library provides extensions APIs for low-precision and micro-scaling formats, and compared to `hip_fp8.h`, exposes a wider capability set. `gfx950` provides hardware acceleration for these APIs. Most of the APIs are 1 to 1 mapping of hardware instruction. Additionally, we use `uint8_t` type to represent `E8M0` scale factors. Since `scale_a` and `scale_b` encode exponent values, the corresponding actual scale factors are `2^(scale_a - 127)` and `2^(scale_b - 127)`. If `scale_a = scale_b = 127`, the actual scale factors are equal to `1` and no scaling is applied.

### __builtin_amdgcn_mfma_scale_f32_32x32x64_f4f4

In our last example, we demonstrate how to multiply two FP4 matrices using the `__builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4` intrinsic function. As in the previous example, each thread stores `32` entries from the matrix `A`, `1` entry from the matrix `Ax`, `32` entries from the matrix `B`, `1` entry from the matrix `Bx` and `16` entries from the matrix `C`. The data layout for the output matrix remains the same as in the FP8 case. However, the data layout for the input matrices is different and depicted below. For illustrative purposes, the matrix elements stored by the thread with `threadIdx.x = 0` are highlighted in light red, while the elements stored by the thread with `threadIdx.x = 32` within the wavefront are highlighted in light green.

```{image} ./images/mfma_scale_fp32_32x32x64_fp4_fp4.png
:label: mfma_scale_fp32_32x32x64_fp4_fp4
:alt: mfma_scale_fp32_32x32x64_fp4_fp4
:width: 100%
:align: center
:max-width: 1400px
```

<p style="text-align:center">
<em>Figure 10: Data layout for __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4 with FP4 input matrices. The operands are stored in row-major order.</em>
</p>

The code snippet below demonstrates how to implement this operation as a HIP kernel:

```cpp
#include <hip/hip_runtime.h>
#include <hip/hip_ext_ocp.h>

using fp4x2_t = __amd_fp4x2_storage_t;
using fp4x64_t  = fp4x2_t __attribute__((ext_vector_type(32)));
using fp32x16_t = __attribute__((vector_size(16 * sizeof(float)))) float;

__global__ void
mfma_fp32_32x32x64_fp4_fp4(const fp4x2_t* A, const fp4x2_t* B, float* C) {

    fp4x64_t a_reg {};
    fp4x64_t b_reg {};
    fp32x16_t c_reg {};

    const fp4x2_t* ldg_a = A + (threadIdx.x % 32) * 32 + (threadIdx.x / 32) * 16;

    for (int i = 0; i < 16; i++) {
        a_reg[i] = *(ldg_a + i);
    }

    const fp4x2_t* ldg_b = B + (threadIdx.x % 32) / 2 + 16 * 32 * (threadIdx.x / 32);
    int b_extract_idx = threadIdx.x % 2;

    for (int i = 0; i < 16; i++) {
        uint8_t tmp0 = __amd_extract_fp4(*(ldg_b + 16 * 2 * i), b_extract_idx);
        uint8_t tmp1 = __amd_extract_fp4(*(ldg_b + 16 * (2 * i + 1)), b_extract_idx);
        b_reg[i] = __amd_create_fp4x2(tmp0, tmp1);
    }

    uint8_t scale_a = 127;
    uint8_t scale_b = 127;

    c_reg = __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(a_reg, b_reg, c_reg, 4, 4, 0, scale_a, 0, scale_b);

    for (int i = 0; i < 4; i++) {
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + i * 32 * 8]          = c_reg[i * 4];
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + 32 * 1 + i * 32 * 8] = c_reg[i * 4 + 1];
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + 32 * 2 + i * 32 * 8] = c_reg[i * 4 + 2];
        C[threadIdx.x % 32 + (threadIdx.x / 32) * 4 * 32 + 32 * 3 + i * 32 * 8] = c_reg[i * 4 + 3];
    }
}
```

Since memory addressing is not allowed at a granularity smaller than 8 bits, we use `__amd_fp4x2_storage_t` (an alias for `uint8_t`) to store the input matrices and enable pointer operations. Note that the FP4 elements that need to be loaded from the matrix `B` are not contiguous in memory. To extract a single FP4 element, we use the `__amd_extract_fp4` function provided in `hip_ext_ocp.h`. This function returns one FP4 element (of type `uint8_t`) from a fp4x2 vector, based on the index passed as the second argument:

```cpp
uint8_t __amd_extract_fp4(const __amd_fp4x2_storage_t x, const size_t index) {
    if (index == 0) return (x & 0xFu);
    return (x >> 4);
}
```

Two FP4 values are then combined into `__amd_fp4x2_storage_t` using `__amd_create_fp4x2`:

```cpp
__amd_fp4x2_storage_t __amd_create_fp4x2(const uint8_t x, const uint8_t y) {
    __amd_fp4x2_storage_t ret = 0;
    ret = x | (y << 4);
    return ret;
}
```

The compiler intrinsic function `__builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4` requires its first two arguments to be 256 bits wide. Since 32 FP4 elements occupy only 128 bits, we define `fp4x64_t`, which is 256 bits wide. In this type, 128 bits contain data, while the remaining 128 bits are zero. This allows us to pass `a_reg` and `b_reg` to the intrinsic function and compile the code successfully.
