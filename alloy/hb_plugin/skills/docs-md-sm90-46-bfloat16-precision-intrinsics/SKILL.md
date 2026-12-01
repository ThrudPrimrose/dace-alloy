---
name: docs-md-sm90-46-bfloat16-precision-intrinsics
description: "CUDA Math API: Bfloat16 Precision Intrinsics (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA Math API: Bfloat16 Precision Intrinsics while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 5. Bfloat16 Precision Intrinsics

This section describes nv_bfloat16 precision intrinsic functions.

To use these functions, include the header file cuda_bf16.h in your program. All of the functions defined here are available in SIMT device code. Some of the functions are also available to host compilers, please refer to respective functions’ documentation for details. The functions which are annotated with __tile__ are available in tile code. For information about tile programming with CUDA Tile C++, please see the CUDA Programming Guide.

NOTE: Aggressive floating-point optimizations performed by host or device compilers may affect numeric behavior of the functions implemented in this header. Specific examples are:

- _hsin(__nv_bfloat16)_ ;

- _hcos(__nv_bfloat16)_ ;

- _h2sin(__nv_bfloat162)_ ;

- _h2cos(__nv_bfloat162)_ ;

The following macros are available to help users selectively enable/disable various definitions present in the header file:

- CUDA_NO_BFLOAT16 - If defined, this macro will prevent the definition of additional type aliases in the global namespace, helping to avoid potential conflicts with symbols defined in the user program.

- __CUDA_NO_BFLOAT16_CONVERSIONS__ - If defined, this macro will prevent the use of the C++ type conversions (converting constructors and conversion operators) that are common for builtin floating-point types, but may be undesirable for ___nv_bfloat16_ which is essentially a userdefined type.

- __CUDA_NO_BFLOAT16_OPERATORS__ and __CUDA_NO_BFLOAT162_OPERATORS__ - If defined, these macros will prevent the inadvertent use of usual arithmetic and comparison operators. This enforces the storage-only type semantics and prevents C++ style computations on ___nv_bfloat16_ and ___nv_bfloat162_ types.

**147**

**CUDA Math API Reference Manual, Release 13.5**

## 5.1. Bfloat16 Arithmetic Constants

To use these constants, include the header file cuda_bf16.h in your program.

#### **Macros**

#### **_CUDART_INF_BF16_**

Defines floating-point positive infinity value for the nv_bfloat16 data type.

#### **_CUDART_MAX_NORMAL_BF16_**

Defines a maximum representable value for the nv_bfloat16 data type.

#### **_CUDART_MIN_DENORM_BF16_**

Defines a minimum representable (denormalized) value for the nv_bfloat16 data type.

#### **_CUDART_NAN_BF16_**

Defines canonical NaN value for the nv_bfloat16 data type.

#### **_CUDART_NEG_ZERO_BF16_**

Defines a negative zero value for the nv_bfloat16 data type.

#### **_CUDART_ONE_BF16_**

Defines a value of 1.0 for the nv_bfloat16 data type.

#### **_CUDART_ZERO_BF16_**

Defines a positive zero value for the nv_bfloat16 data type.

### 5.1.1. Macros

**CUDART_INF_BF16** ___ushort_as_bfloat16_ ((unsigned short)0x7F80U)

Defines floating-point positive infinity value for the nv_bfloat16 data type.

- **CUDART_MAX_NORMAL_BF16** ___ushort_as_bfloat16_ ((unsigned short)0x7F7FU)

   - Defines a maximum representable value for the nv_bfloat16 data type.

- **CUDART_MIN_DENORM_BF16** ___ushort_as_bfloat16_ ((unsigned short)0x0001U)

   - Defines a minimum representable (denormalized) value for the nv_bfloat16 data type.

- **CUDART_NAN_BF16** ___ushort_as_bfloat16_ ((unsigned short)0x7FFFU) Defines canonical NaN value for the nv_bfloat16 data type.

- **CUDART_NEG_ZERO_BF16** ___ushort_as_bfloat16_ ((unsigned short)0x8000U) Defines a negative zero value for the nv_bfloat16 data type.

- **CUDART_ONE_BF16** ___ushort_as_bfloat16_ ((unsigned short)0x3F80U) Defines a value of 1.0 for the nv_bfloat16 data type.

- **CUDART_ZERO_BF16** ___ushort_as_bfloat16_ ((unsigned short)0x0000U)

   - Defines a positive zero value for the nv_bfloat16 data type.

**Chapter 5. Bfloat16 Precision Intrinsics**

**148**

**CUDA Math API Reference Manual, Release 13.5**

## 5.2. Bfloat16 Arithmetic Functions

To use these functions, include the header file cuda_bf16.h in your program.

#### **Functions**

- **__host__ __device__ __tile__ __nv_bfloat16** **___habs_ (const __nv_bfloat16 a)** Calculates the absolute value of input nv_bfloat16 number and returns the result.

- **__host__ __device__ __tile__ __nv_bfloat16** **___hadd_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 addition in round-to-nearest-even mode.

- **__host__ __device__ __tile__ __nv_bfloat16** **___hadd_rn_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 addition in round-to-nearest-even mode.

- **__host__ __device__ __tile__ __nv_bfloat16** **___hadd_sat_ (const __nv_bfloat16 a, const __nv_bfloat16 b)**

Performs nv_bfloat16 addition in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__host__ __device__ __tile__ __nv_bfloat16** **___hdiv_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 division in round-to-nearest-even mode.

**__device__ __tile__ __nv_bfloat16** **___hfma_ (const __nv_bfloat16 a, const __nv_bfloat16 b, const __nv_bfloat16 c)**

Performs nv_bfloat16 fused multiply-add in round-to-nearest-even mode.

- **__device__ __tile__ __nv_bfloat16** **___hfma_relu_ (const __nv_bfloat16 a, const __nv_bfloat16 b, const __nv_bfloat16 c)**

Performs nv_bfloat16 fused multiply-add in round-to-nearest-even mode with relu saturation.

- **__device__ __tile__ __nv_bfloat16** **___hfma_sat_ (const __nv_bfloat16 a, const __nv_bfloat16 b, const __nv_bfloat16 c)** Performs nv_bfloat16 fused multiply-add in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__host__ __device__ __tile__ __nv_bfloat16** **___hmul_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 multiplication in round-to-nearest-even mode.

- **__host__ __device__ __tile__ __nv_bfloat16** **___hmul_rn_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 multiplication in round-to-nearest-even mode.

- **__host__ __device__ __tile__ __nv_bfloat16** **___hmul_sat_ (const __nv_bfloat16 a, const __nv_bfloat16 b)**

Performs nv_bfloat16 multiplication in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__host__ __device__ __tile__ __nv_bfloat16** **___hneg_ (const __nv_bfloat16 a)** Negates input nv_bfloat16 number and returns the result.

- **__host__ __device__ __tile__ __nv_bfloat16** **___hsub_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 subtraction in round-to-nearest-even mode.

- **__host__ __device__ __tile__ __nv_bfloat16** **___hsub_rn_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 subtraction in round-to-nearest-even mode.

- **__host__ __device__ __tile__ __nv_bfloat16** **___hsub_sat_ (const __nv_bfloat16 a, const __nv_bfloat16 b)**

Performs nv_bfloat16 subtraction in round-to-nearest-even mode, with saturation to [0.0, 1.0].

**5.2. Bfloat16 Arithmetic Functions**

**149**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ __nv_bfloat16** **_atomicAdd_ (__nv_bfloat16 *const address, const __nv_bfloat16 val)** Adds val to the value stored at address in global or shared memory, and writes this value back to address .

**__host__ __device__ __tile__ __nv_bfloat16** **_operator*_ (const __nv_bfloat16 &lh, const __nv_bfloat16 &rh)** Performs nv_bfloat16 multiplication operation.

- **__host__ __device__ __tile__ __nv_bfloat16 &** **_operator*=_ (__nv_bfloat16 &lh, const __nv_bfloat16 &rh)**

Performs nv_bfloat16 compound assignment with multiplication operation.

**__host__ __device__ __tile__ __nv_bfloat16** **_operator+_ (const __nv_bfloat16 &h)**

Implements nv_bfloat16 unary plus operator, returns input value.

- **__host__ __device__ __tile__ __nv_bfloat16** **_operator+_ (const __nv_bfloat16 &lh, const __nv_bfloat16 &rh)**

Performs nv_bfloat16 addition operation.

**__host__ __device__ __tile__ __nv_bfloat16 &** **_operator++_ (__nv_bfloat16 &h)**

Performs nv_bfloat16 prefix increment operation.

**__host__ __device__ __tile__ __nv_bfloat16** **_operator++_ (__nv_bfloat16 &h, const int ignored)** Performs nv_bfloat16 postfix increment operation.

- **__host__ __device__ __tile__ __nv_bfloat16 &** **_operator+=_ (__nv_bfloat16 &lh, const __nv_bfloat16 &rh)**

Performs nv_bfloat16 compound assignment with addition operation.

- **__host__ __device__ __tile__ __nv_bfloat16** **_operator-_ (const __nv_bfloat16 &lh, const __nv_bfloat16 &rh)**

Performs nv_bfloat16 subtraction operation.

**__host__ __device__ __tile__ __nv_bfloat16** **_operator-_ (const __nv_bfloat16 &h)** Implements nv_bfloat16 unary minus operator.

**__host__ __device__ __tile__ __nv_bfloat16 &** **_operator–_ (__nv_bfloat16 &h)** Performs nv_bfloat16 prefix decrement operation.

**__host__ __device__ __tile__ __nv_bfloat16** **_operator–_ (__nv_bfloat16 &h, const int ignored)** Performs nv_bfloat16 postfix decrement operation.

- **__host__ __device__ __tile__ __nv_bfloat16 &** **_operator-=_ (__nv_bfloat16 &lh, const __nv_bfloat16 &rh)**

Performs nv_bfloat16 compound assignment with subtraction operation.

- **__host__ __device__ __tile__ __nv_bfloat16** **_operator/_ (const __nv_bfloat16 &lh, const __nv_bfloat16 &rh)**

Performs nv_bfloat16 division operation.

- **__host__ __device__ __tile__ __nv_bfloat16 &** **_operator/=_ (__nv_bfloat16 &lh, const __nv_bfloat16 &rh)**

Performs nv_bfloat16 compound assignment with division operation.

**Chapter 5. Bfloat16 Precision Intrinsics**

**150**

**CUDA Math API Reference Manual, Release 13.5**

### 5.2.1. Functions

__host__ __device__ __tile_ __nv_bfloat16_ **__habs** ( const ___nv_bfloat16_ a )

Calculates the absolute value of input nv_bfloat16 number and returns the result.

Calculates the absolute value of input nv_bfloat16 number and returns the result.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The absolute value of a.

__host__ __device__ __tile_ __nv_bfloat16_ **__hadd** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 addition in round-to-nearest-even mode.

Performs nv_bfloat16 addition of inputs a and b , in round-to-nearest-even mode.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat16

▶ The sum of a and b .

__host__ __device__ __tile_ __nv_bfloat16_ **__hadd_rn** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b )

Performs nv_bfloat16 addition in round-to-nearest-even mode.

Performs nv_bfloat16 addition of inputs a and b , in round-to-nearest-even mode. Prevents floating-point contractions of mul+add into fma.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat16

▶ The sum of a and b .

__host__ __device__ __tile_ __nv_bfloat16_ **__hadd_sat** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b )

Performs nv_bfloat16 addition in round-to-nearest-even mode, with saturation to [0.0, 1.0].

Performs nv_bfloat16 add of inputs a and b , in round-to-nearest-even mode, and clamps the result to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

**5.2. Bfloat16 Arithmetic Functions**

**151**

**CUDA Math API Reference Manual, Release 13.5**

▶ **b** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The sum of a and b , with respect to saturation.

__host__ __device__ __tile_ __nv_bfloat16_ **__hdiv** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 division in round-to-nearest-even mode.

Divides nv_bfloat16 input a by input b in round-to-nearest-even mode.

#### **Parameters**

▶ **a** – **[in]** - nv_bfloat16. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat16

▶ The result of dividing a by b .

__device__ __tile_ __nv_bfloat16_ **__hfma** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b, const ___nv_bfloat16_ c )

Performs nv_bfloat16 fused multiply-add in round-to-nearest-even mode.

Performs nv_bfloat16 multiply on inputs a and b , then performs a nv_bfloat16 add of the result with c , rounding the result once in round-to-nearest-even mode.

#### **Parameters**

- **a** – **[in]** - nv_bfloat16. Is only being read.

- **b** – **[in]** - nv_bfloat16. Is only being read.

- **c** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The result of fused multiply-add operation on a , b , and c .

__device__ __tile_ __nv_bfloat16_ **__hfma_relu** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b, const ___nv_bfloat16_ c )

Performs nv_bfloat16 fused multiply-add in round-to-nearest-even mode with relu saturation.

Performs nv_bfloat16 multiply on inputs a and b , then performs a nv_bfloat16 add of the result with c , rounding the result once in round-to-nearest-even mode. Then negative result is clamped to 0. NaN result is converted to canonical NaN.

#### **Parameters**

- **a** – **[in]** - nv_bfloat16. Is only being read.

- **b** – **[in]** - nv_bfloat16. Is only being read.

- **c** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

- The result of fused multiply-add operation on a , b , and c with relu saturation.

**Chapter 5. Bfloat16 Precision Intrinsics**

**152**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ __tile_ __nv_bfloat16_ **__hfma_sat** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b, const ___nv_bfloat16_ c )

Performs nv_bfloat16 fused multiply-add in round-to-nearest-even mode, with saturation to [0.0, 1.0].

Performs nv_bfloat16 multiply on inputs a and b , then performs a nv_bfloat16 add of the result with c , rounding the result once in round-to-nearest-even mode, and clamps the result to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**

- **a** – **[in]** - nv_bfloat16. Is only being read.

- **b** – **[in]** - nv_bfloat16. Is only being read.

- **c** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

- The result of fused multiply-add operation on a , b , and c , with respect to saturation.

__host__ __device__ __tile_ __nv_bfloat16_ **__hmul** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 multiplication in round-to-nearest-even mode.

Performs nv_bfloat16 multiplication of inputs a and b , in round-to-nearest-even mode.

#### **Parameters**

- **a** – **[in]** - nv_bfloat16. Is only being read.

▶ **b** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The result of multiplying a and b .

__host__ __device__ __tile_ __nv_bfloat16_ **__hmul_rn** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b )

Performs nv_bfloat16 multiplication in round-to-nearest-even mode.

Performs nv_bfloat16 multiplication of inputs a and b , in round-to-nearest-even mode. Prevents floating-point contractions of mul+add or sub into fma.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat16

▶ The result of multiplying a and b .

- __host__ __device__ __tile_ __nv_bfloat16_ **__hmul_sat** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b )

Performs nv_bfloat16 multiplication in round-to-nearest-even mode, with saturation to [0.0, 1.0].

**5.2. Bfloat16 Arithmetic Functions**

**153**

**CUDA Math API Reference Manual, Release 13.5**

Performs nv_bfloat16 multiplication of inputs a and b , in round-to-nearest-even mode, and clamps the result to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**

- **a** – **[in]** - nv_bfloat16. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat16

- The result of multiplying a and b , with respect to saturation.

__host__ __device__ __tile_ __nv_bfloat16_ **__hneg** ( const ___nv_bfloat16_ a )

Negates input nv_bfloat16 number and returns the result.

Negates input nv_bfloat16 number and returns the result.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ minus a

__host__ __device__ __tile_ __nv_bfloat16_ **__hsub** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 subtraction in round-to-nearest-even mode.

Subtracts nv_bfloat16 input b from input a in round-to-nearest-even mode.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat16

▶ The result of subtracting b from a .

__host__ __device__ __tile_ __nv_bfloat16_ **__hsub_rn** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b )

Performs nv_bfloat16 subtraction in round-to-nearest-even mode.

Subtracts nv_bfloat16 input b from input a in round-to-nearest-even mode. Prevents floatingpoint contractions of mul+sub into fma.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat16

▶ The result of subtracting b from a .

**Chapter 5. Bfloat16 Precision Intrinsics**

**154**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ __tile_ __nv_bfloat16_ **__hsub_sat** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b )

Performs nv_bfloat16 subtraction in round-to-nearest-even mode, with saturation to [0.0, 1.0]. Subtracts nv_bfloat16 input b from input a in round-to-nearest-even mode, and clamps the result to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**

- **a** – **[in]** - nv_bfloat16. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat16

   - The result of subtraction of b from a , with respect to saturation.

- __device_ __nv_bfloat16_ **atomicAdd** ( ___nv_bfloat16_ *const address, const ___nv_bfloat16_ val ) Adds val to the value stored at address in global or shared memory, and writes this value back to address .

This operation is performed in one atomic operation.

The location of address must be in global or shared memory. This operation has undefined behavior otherwise. This operation is natively supported by devices of compute capability 9.x and higher, older devices of compute capability 7.x and 8.x use emulation path.

**Note:** For more details about this function, see the Atomic Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **address** – **[in]** - __nv_bfloat16*. An address in global or shared memory.

- **val** – **[in]** - ___nv_bfloat16_ . The value to be added.

#### **Returns**

___nv_bfloat16_

- The old value read from address .

__host__ __device__ __tile_ __nv_bfloat16_ **operator*** ( const ___nv_bfloat16_ &lh, const ___nv_bfloat16_ &rh )

Performs nv_bfloat16 multiplication operation.

See also ___hmul(__nv_bfloat16, __nv_bfloat16)_

__host__ __device__ __tile_ __nv_bfloat16_ & **operator*=** ( ___nv_bfloat16_ &lh, const ___nv_bfloat16_ &rh )

Performs nv_bfloat16 compound assignment with multiplication operation.

__host__ __device__ __tile_ __nv_bfloat16_ **operator+** ( const ___nv_bfloat16_ &h )

Implements nv_bfloat16 unary plus operator, returns input value.

**5.2. Bfloat16 Arithmetic Functions**

**155**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device__ __tile_ __nv_bfloat16_ **operator+** ( const ___nv_bfloat16_ &lh, const ___nv_bfloat16_ &rh )

Performs nv_bfloat16 addition operation.

See also ___hadd(__nv_bfloat16, __nv_bfloat16)_

__host__ __device__ __tile_ __nv_bfloat16_ & **operator++** ( ___nv_bfloat16_ &h ) Performs nv_bfloat16 prefix increment operation.

__host__ __device__ __tile_ __nv_bfloat16_ **operator++** ( ___nv_bfloat16_ &h, const int ignored ) Performs nv_bfloat16 postfix increment operation.

__host__ __device__ __tile_ __nv_bfloat16_ & **operator+=** ( ___nv_bfloat16_ &lh, const ___nv_bfloat16_ &rh )

Performs nv_bfloat16 compound assignment with addition operation.

- __host__ __device__ __tile_ __nv_bfloat16_ **operator-** ( const ___nv_bfloat16_ &lh, const ___nv_bfloat16_ &rh )

Performs nv_bfloat16 subtraction operation.

See also ___hsub(__nv_bfloat16, __nv_bfloat16)_

__host__ __device__ __tile_ __nv_bfloat16_ **operator-** ( const ___nv_bfloat16_ &h ) Implements nv_bfloat16 unary minus operator.

See also ___hneg(__nv_bfloat16)_

__host__ __device__ __tile_ __nv_bfloat16_ & **operator--** ( ___nv_bfloat16_ &h ) Performs nv_bfloat16 prefix decrement operation.

__host__ __device__ __tile_ __nv_bfloat16_ **operator--** ( ___nv_bfloat16_ &h, const int ignored ) Performs nv_bfloat16 postfix decrement operation.

__host__ __device__ __tile_ __nv_bfloat16_ & **operator-=** ( ___nv_bfloat16_ &lh, const ___nv_bfloat16_ &rh )

Performs nv_bfloat16 compound assignment with subtraction operation.

__host__ __device__ __tile_ __nv_bfloat16_ **operator∕** ( const ___nv_bfloat16_ &lh, const ___nv_bfloat16_ &rh )

Performs nv_bfloat16 division operation.

See also ___hdiv(__nv_bfloat16, __nv_bfloat16)_

__host__ __device__ __tile_ __nv_bfloat16_ & **operator∕=** ( ___nv_bfloat16_ &lh, const ___nv_bfloat16_ &rh )

Performs nv_bfloat16 compound assignment with division operation.

## 5.3. Bfloat16 Comparison Functions

To use these functions, include the header file cuda_bf16.h in your program.

**Chapter 5. Bfloat16 Precision Intrinsics**

**156**

**CUDA Math API Reference Manual, Release 13.5**

#### **Functions**

- **__host__ __device__ __tile__ bool** **___heq_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 if-equal comparison.

- **__host__ __device__ __tile__ bool** **___hequ_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 unordered if-equal comparison.

- **__host__ __device__ __tile__ bool** **___hge_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 greater-equal comparison.

- **__host__ __device__ __tile__ bool** **___hgeu_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 unordered greater-equal comparison.

- **__host__ __device__ __tile__ bool** **___hgt_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 greater-than comparison.

- **__host__ __device__ __tile__ bool** **___hgtu_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 unordered greater-than comparison.

- **__host__ __device__ __tile__ int** **___hisinf_ (const __nv_bfloat16 a)** Checks if the input nv_bfloat16 number is infinite.

- **__host__ __device__ __tile__ bool** **___hisnan_ (const __nv_bfloat16 a)** Determine whether nv_bfloat16 argument is a NaN.

- **__host__ __device__ __tile__ bool** **___hle_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 less-equal comparison.

- **__host__ __device__ __tile__ bool** **___hleu_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 unordered less-equal comparison.

- **__host__ __device__ __tile__ bool** **___hlt_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 less-than comparison.

- **__host__ __device__ __tile__ bool** **___hltu_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 unordered less-than comparison.

- **__host__ __device__ __tile__ __nv_bfloat16** **___hmax_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Calculates nv_bfloat16 maximum of two input values.

- **__host__ __device__ __tile__ __nv_bfloat16** **___hmax_nan_ (const __nv_bfloat16 a, const __nv_bfloat16 b)**

Calculates nv_bfloat16 maximum of two input values, NaNs pass through.

- **__host__ __device__ __tile__ __nv_bfloat16** **___hmin_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Calculates nv_bfloat16 minimum of two input values.

- **__host__ __device__ __tile__ __nv_bfloat16** **___hmin_nan_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Calculates nv_bfloat16 minimum of two input values, NaNs pass through.

- **__host__ __device__ __tile__ bool** **___hne_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 not-equal comparison.

- **__host__ __device__ __tile__ bool** **___hneu_ (const __nv_bfloat16 a, const __nv_bfloat16 b)** Performs nv_bfloat16 unordered not-equal comparison.

- **__host__ __device__ __tile__ bool** **_operator!=_ (const __nv_bfloat16 &lh, const __nv_bfloat16 &rh)** Performs nv_bfloat16 unordered compare not-equal operation.

- **__host__ __device__ __tile__ bool** **_operator<_ (const __nv_bfloat16 &lh, const __nv_bfloat16 &rh)** Performs nv_bfloat16 ordered less-than compare operation.

**5.3. Bfloat16 Comparison Functions**

**157**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __tile__ bool** **_operator<=_ (const __nv_bfloat16 &lh, const __nv_bfloat16 &rh)** Performs nv_bfloat16 ordered less-or-equal compare operation.

- **__host__ __device__ __tile__ bool** **_operator==_ (const __nv_bfloat16 &lh, const __nv_bfloat16 &rh)** Performs nv_bfloat16 ordered compare equal operation.

- **__host__ __device__ __tile__ bool** **_operator>_ (const __nv_bfloat16 &lh, const __nv_bfloat16 &rh)** Performs nv_bfloat16 ordered greater-than compare operation.

- **__host__ __device__ __tile__ bool** **_operator>=_ (const __nv_bfloat16 &lh, const __nv_bfloat16 &rh)** Performs nv_bfloat16 ordered greater-or-equal compare operation.

### 5.3.1. Functions

- __host__ __device__ __tile__ bool **__heq** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 if-equal comparison.

Performs nv_bfloat16 if-equal comparison of inputs a and b . NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat16. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

   - The boolean result of if-equal comparison of a and b .

- __host__ __device__ __tile__ bool **__hequ** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 unordered if-equal comparison.

Performs nv_bfloat16 if-equal comparison of inputs a and b . NaN inputs generate true results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

   - The boolean result of unordered if-equal comparison of a and b .

- __host__ __device__ __tile__ bool **__hge** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 greater-equal comparison.

Performs nv_bfloat16 greater-equal comparison of inputs a and b . NaN inputs generate false results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

**Chapter 5. Bfloat16 Precision Intrinsics**

**158**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

bool

   - The boolean result of greater-equal comparison of a and b .

- __host__ __device__ __tile__ bool **__hgeu** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 unordered greater-equal comparison.

Performs nv_bfloat16 greater-equal comparison of inputs a and b . NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat16. Is only being read.

▶ **b** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

bool

- The boolean result of unordered greater-equal comparison of a and b .

__host__ __device__ __tile__ bool **__hgt** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 greater-than comparison.

Performs nv_bfloat16 greater-than comparison of inputs a and b . NaN inputs generate false results.

#### **Parameters**

▶ **a** – **[in]** - nv_bfloat16. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

- The boolean result of greater-than comparison of a and b .

__host__ __device__ __tile__ bool **__hgtu** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 unordered greater-than comparison.

Performs nv_bfloat16 greater-than comparison of inputs a and b . NaN inputs generate true results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

▶ The boolean result of unordered greater-than comparison of a and b .

__host__ __device__ __tile__ int **__hisinf** ( const ___nv_bfloat16_ a )

Checks if the input nv_bfloat16 number is infinite.

Checks if the input nv_bfloat16 number a is infinite.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

**5.3. Bfloat16 Comparison Functions**

**159**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

int

▶ -1 if a is equal to negative infinity,

▶ 1 if a is equal to positive infinity,

▶ 0 otherwise.

__host__ __device__ __tile__ bool **__hisnan** ( const ___nv_bfloat16_ a ) Determine whether nv_bfloat16 argument is a NaN.

Determine whether nv_bfloat16 value a is a NaN.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

bool

▶ true if argument is NaN.

__host__ __device__ __tile__ bool **__hle** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 less-equal comparison.

Performs nv_bfloat16 less-equal comparison of inputs a and b . NaN inputs generate false results.

#### **Parameters**

▶ **a** – **[in]** - nv_bfloat16. Is only being read.

▶ **b** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

bool

▶ The boolean result of less-equal comparison of a and b .

__host__ __device__ __tile__ bool **__hleu** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 unordered less-equal comparison.

Performs nv_bfloat16 less-equal comparison of inputs a and b . NaN inputs generate true results.

#### **Parameters**

▶ **a** – **[in]** - nv_bfloat16. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

▶ The boolean result of unordered less-equal comparison of a and b .

__host__ __device__ __tile__ bool **__hlt** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 less-than comparison.

Performs nv_bfloat16 less-than comparison of inputs a and b . NaN inputs generate false results.

#### **Parameters**

**Chapter 5. Bfloat16 Precision Intrinsics**

**160**

**CUDA Math API Reference Manual, Release 13.5**

- **a** – **[in]** - nv_bfloat16. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat16. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

▶ The boolean result of less-than comparison of a and b .

__host__ __device__ __tile__ bool **__hltu** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b )

Performs nv_bfloat16 unordered less-than comparison.

Performs nv_bfloat16 less-than comparison of inputs a and b . NaN inputs generate true results.

#### **Parameters**

▶ **a** – **[in]** - nv_bfloat16. Is only being read. ▶ **b** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

bool

▶ The boolean result of unordered less-than comparison of a and b .

- __host__ __device__ __tile_ __nv_bfloat16_ **__hmax** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Calculates nv_bfloat16 maximum of two input values.

Calculates nv_bfloat16 max( a , b ) defined as ( a > b ) ? a : b .

- If either of inputs is NaN, the other input is returned.

- If both inputs are NaNs, then canonical NaN is returned.

- If values of both inputs are 0.0, then +0.0 > -0.0

#### **Parameters**

▶ **a** – **[in]** - nv_bfloat16. Is only being read.

▶ **b** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

__host__ __device__ __tile_ __nv_bfloat16_ **__hmax_nan** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b )

Calculates nv_bfloat16 maximum of two input values, NaNs pass through.

Calculates nv_bfloat16 max( a , b ) defined as ( a > b ) ? a : b .

- If either of inputs is NaN, then canonical NaN is returned.

- If values of both inputs are 0.0, then +0.0 > -0.0

#### **Parameters**

- **a** – **[in]** - nv_bfloat16. Is only being read.

▶ **b** – **[in]** - nv_bfloat16. Is only being read.

**5.3. Bfloat16 Comparison Functions**

**161**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

nv_bfloat16

- __host__ __device__ __tile_ __nv_bfloat16_ **__hmin** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Calculates nv_bfloat16 minimum of two input values.

Calculates nv_bfloat16 min( a , b ) defined as ( a < b ) ? a : b .

- If either of inputs is NaN, the other input is returned.

- If both inputs are NaNs, then canonical NaN is returned.

- If values of both inputs are 0.0, then +0.0 > -0.0

#### **Parameters**

- **a** – **[in]** - nv_bfloat16. Is only being read.

- **b** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

- __host__ __device__ __tile_ __nv_bfloat16_ **__hmin_nan** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b )

Calculates nv_bfloat16 minimum of two input values, NaNs pass through.

Calculates nv_bfloat16 min( a , b ) defined as ( a < b ) ? a : b .

- If either of inputs is NaN, then canonical NaN is returned.

- If values of both inputs are 0.0, then +0.0 > -0.0

#### **Parameters**

- **a** – **[in]** - nv_bfloat16. Is only being read.

- **b** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

- __host__ __device__ __tile__ bool **__hne** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 not-equal comparison.

Performs nv_bfloat16 not-equal comparison of inputs a and b . NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat16. Is only being read.

- **b** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

bool

- The boolean result of not-equal comparison of a and b .

**Chapter 5. Bfloat16 Precision Intrinsics**

**162**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ __tile__ bool **__hneu** ( const ___nv_bfloat16_ a, const ___nv_bfloat16_ b ) Performs nv_bfloat16 unordered not-equal comparison.

Performs nv_bfloat16 not-equal comparison of inputs a and b . NaN inputs generate true results.

#### **Parameters**

▶ **a** – **[in]** - nv_bfloat16. Is only being read. ▶ **b** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

bool

▶ The boolean result of unordered not-equal comparison of a and b .

- __host__ __device__ __tile__ bool **operator!=** ( const ___nv_bfloat16_ &lh, const ___nv_bfloat16_ &rh ) Performs nv_bfloat16 unordered compare not-equal operation.

See also ___hneu(__nv_bfloat16, __nv_bfloat16)_

- __host__ __device__ __tile__ bool **operator<** ( const ___nv_bfloat16_ &lh, const ___nv_bfloat16_ &rh ) Performs nv_bfloat16 ordered less-than compare operation.

See also ___hlt(__nv_bfloat16, __nv_bfloat16)_

- __host__ __device__ __tile__ bool **operator<=** ( const ___nv_bfloat16_ &lh, const ___nv_bfloat16_ &rh ) Performs nv_bfloat16 ordered less-or-equal compare operation.

See also ___hle(__nv_bfloat16, __nv_bfloat16)_

- __host__ __device__ __tile__ bool **operator==** ( const ___nv_bfloat16_ &lh, const ___nv_bfloat16_ &rh ) Performs nv_bfloat16 ordered compare equal operation.

See also ___heq(__nv_bfloat16, __nv_bfloat16)_

- __host__ __device__ __tile__ bool **operator>** ( const ___nv_bfloat16_ &lh, const ___nv_bfloat16_ &rh ) Performs nv_bfloat16 ordered greater-than compare operation.

See also ___hgt(__nv_bfloat16, __nv_bfloat16)_

- __host__ __device__ __tile__ bool **operator>=** ( const ___nv_bfloat16_ &lh, const ___nv_bfloat16_ &rh ) Performs nv_bfloat16 ordered greater-or-equal compare operation.

See also ___hge(__nv_bfloat16, __nv_bfloat16)_

## 5.4. Bfloat16 Math Functions

To use these functions, include the header file cuda_bf16.h in your program.

**5.4. Bfloat16 Math Functions**

**163**

**CUDA Math API Reference Manual, Release 13.5**

#### **Functions**

- **__device__ __tile__ __nv_bfloat16** **_hceil_ (const __nv_bfloat16 h)** Calculate ceiling of the input argument.

- **__device__ __tile__ __nv_bfloat16** **_hcos_ (const __nv_bfloat16 a)** Calculates nv_bfloat16 cosine in round-to-nearest-even mode.

- **__device__ __tile__ __nv_bfloat16** **_hexp_ (const __nv_bfloat16 a)** Calculates nv_bfloat16 natural exponential function in round-to-nearest-even mode.

- **__device__ __nv_bfloat16** **_hexp10_ (const __nv_bfloat16 a)** Calculates nv_bfloat16 decimal exponential function in round-to-nearest-even mode.

- **__device__ __tile__ __nv_bfloat16** **_hexp2_ (const __nv_bfloat16 a)** Calculates nv_bfloat16 binary exponential function in round-to-nearest-even mode.

- **__device__ __tile__ __nv_bfloat16** **_hfloor_ (const __nv_bfloat16 h)** Calculate the largest integer less than or equal to h .

- **__device__ __tile__ __nv_bfloat16** **_hlog_ (const __nv_bfloat16 a)** Calculates nv_bfloat16 natural logarithm in round-to-nearest-even mode.

- **__device__ __nv_bfloat16** **_hlog10_ (const __nv_bfloat16 a)** Calculates nv_bfloat16 decimal logarithm in round-to-nearest-even mode.

- **__device__ __tile__ __nv_bfloat16** **_hlog2_ (const __nv_bfloat16 a)** Calculates nv_bfloat16 binary logarithm in round-to-nearest-even mode.

- **__device__ __tile__ __nv_bfloat16** **_hrcp_ (const __nv_bfloat16 a)** Calculates nv_bfloat16 reciprocal in round-to-nearest-even mode.

- **__device__ __nv_bfloat16** **_hrint_ (const __nv_bfloat16 h)** Round input to nearest integer value in nv_bfloat16 floating-point number.

- **__device__ __tile__ __nv_bfloat16** **_hrsqrt_ (const __nv_bfloat16 a)** Calculates nv_bfloat16 reciprocal square root in round-to-nearest-even mode.

- **__device__ __tile__ __nv_bfloat16** **_hsin_ (const __nv_bfloat16 a)** Calculates nv_bfloat16 sine in round-to-nearest-even mode.

- **__device__ __tile__ __nv_bfloat16** **_hsqrt_ (const __nv_bfloat16 a)** Calculates nv_bfloat16 square root in round-to-nearest-even mode.

- **__device__ __tile__ __nv_bfloat16** **_htanh_ (const __nv_bfloat16 a)** Calculates nv_bfloat16 hyperbolic tangent function in round-to-nearest-even mode.

- **__device__ __tile__ __nv_bfloat16** **_htanh_approx_ (const __nv_bfloat16 a)** Calculates approximate nv_bfloat16 hyperbolic tangent function.

- **__device__ __nv_bfloat16** **_htrunc_ (const __nv_bfloat16 h)** Truncate input argument to the integral part.

**Chapter 5. Bfloat16 Precision Intrinsics**

**164**

**CUDA Math API Reference Manual, Release 13.5**

### 5.4.1. Functions

__device__ __tile_ __nv_bfloat16_ **hceil** ( const ___nv_bfloat16_ h )

Calculate ceiling of the input argument.

Compute the smallest integer value not less than h .

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The smallest integer value not less than h .

__device__ __tile_ __nv_bfloat16_ **hcos** ( const ___nv_bfloat16_ a )

Calculates nv_bfloat16 cosine in round-to-nearest-even mode.

Calculates nv_bfloat16 cosine of input a in round-to-nearest-even mode.

NOTE: this function’s implementation calls _cosf(float)_ function and is exposed to compiler optimizations. Specifically, --use_fast_math flag changes _cosf(float)_ into an intrinsic ___cosf(float)_ , which has less accurate numeric behavior.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The cosine of a .

__device__ __tile_ __nv_bfloat16_ **hexp** ( const ___nv_bfloat16_ a )

Calculates nv_bfloat16 natural exponential function in round-to-nearest-even mode.

Calculates nv_bfloat16 natural exponential function of input a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The natural exponential function on a .

__device_ __nv_bfloat16_ **hexp10** ( const ___nv_bfloat16_ a )

Calculates nv_bfloat16 decimal exponential function in round-to-nearest-even mode.

Calculates nv_bfloat16 decimal exponential function of input a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The decimal exponential function on a .

__device__ __tile_ __nv_bfloat16_ **hexp2** ( const ___nv_bfloat16_ a )

Calculates nv_bfloat16 binary exponential function in round-to-nearest-even mode.

Calculates nv_bfloat16 binary exponential function of input a in round-to-nearest-even mode.

**5.4. Bfloat16 Math Functions**

**165**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The binary exponential function on a .

__device__ __tile_ __nv_bfloat16_ **hfloor** ( const ___nv_bfloat16_ h )

Calculate the largest integer less than or equal to h .

Calculate the largest integer value which is less than or equal to h .

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The largest integer value which is less than or equal to h .

__device__ __tile_ __nv_bfloat16_ **hlog** ( const ___nv_bfloat16_ a )

Calculates nv_bfloat16 natural logarithm in round-to-nearest-even mode.

Calculates nv_bfloat16 natural logarithm of input a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The natural logarithm of a .

__device_ __nv_bfloat16_ **hlog10** ( const ___nv_bfloat16_ a )

Calculates nv_bfloat16 decimal logarithm in round-to-nearest-even mode.

Calculates nv_bfloat16 decimal logarithm of input a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The decimal logarithm of a .

__device__ __tile_ __nv_bfloat16_ **hlog2** ( const ___nv_bfloat16_ a )

Calculates nv_bfloat16 binary logarithm in round-to-nearest-even mode.

Calculates nv_bfloat16 binary logarithm of input a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

- The binary logarithm of a .

__device__ __tile_ __nv_bfloat16_ **hrcp** ( const ___nv_bfloat16_ a )

Calculates nv_bfloat16 reciprocal in round-to-nearest-even mode.

Calculates nv_bfloat16 reciprocal of input a in round-to-nearest-even mode.

**Chapter 5. Bfloat16 Precision Intrinsics**

**166**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The reciprocal of a .

__device_ __nv_bfloat16_ **hrint** ( const ___nv_bfloat16_ h )

Round input to nearest integer value in nv_bfloat16 floating-point number.

Round h to the nearest integer value in nv_bfloat16 floating-point format, with halfway cases rounded to the nearest even integer value.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The nearest integer to h .

__device__ __tile_ __nv_bfloat16_ **hrsqrt** ( const ___nv_bfloat16_ a )

Calculates nv_bfloat16 reciprocal square root in round-to-nearest-even mode.

Calculates nv_bfloat16 reciprocal square root of input a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The reciprocal square root of a .

__device__ __tile_ __nv_bfloat16_ **hsin** ( const ___nv_bfloat16_ a )

Calculates nv_bfloat16 sine in round-to-nearest-even mode.

Calculates nv_bfloat16 sine of input a in round-to-nearest-even mode.

NOTE: this function’s implementation calls _sinf(float)_ function and is exposed to compiler optimizations. Specifically, --use_fast_math flag changes _sinf(float)_ into an intrinsic ___sinf(float)_ , which has less accurate numeric behavior.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

- The sine of a .

__device__ __tile_ __nv_bfloat16_ **hsqrt** ( const ___nv_bfloat16_ a )

Calculates nv_bfloat16 square root in round-to-nearest-even mode.

Calculates nv_bfloat16 square root of input a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

- The square root of a .

**5.4. Bfloat16 Math Functions**

**167**

**CUDA Math API Reference Manual, Release 13.5**

__device__ __tile_ __nv_bfloat16_ **htanh** ( const ___nv_bfloat16_ a )

Calculates nv_bfloat16 hyperbolic tangent function in round-to-nearest-even mode.

Calculates nv_bfloat16 hyperbolic tangent function: tanh ( _a_ ) in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The hyperbolic tangent function of a .

- htanh ( _±_ 0) returns ( _±_ 0) .

- htanh ( _±∞_ ) returns ( _±_ 1) .

- htanh(NaN) returns NaN.

__device__ __tile_ __nv_bfloat16_ **htanh_approx** ( const ___nv_bfloat16_ a )

Calculates approximate nv_bfloat16 hyperbolic tangent function.

Calculates approximate nv_bfloat16 hyperbolic tangent function: tanh ( _a_ ) . This operation uses HW acceleration on devices of compute capability 9.x and higher.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

- The approximate hyperbolic tangent function of a .

- htanh_approx ( _±_ 0) returns ( _±_ 0) .

- htanh_approx ( _±∞_ ) returns ( _±_ 1) .

- htanh_approx(NaN) returns NaN.

__device_ __nv_bfloat16_ **htrunc** ( const ___nv_bfloat16_ h )

Truncate input argument to the integral part.

Round h to the nearest integer value that does not exceed h in magnitude.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat16

▶ The truncated integer value.

## 5.5. Bfloat16 Precision Conversion and Data Movement

To use these functions, include the header file cuda_bf16.h in your program.

**Chapter 5. Bfloat16 Precision Intrinsics**

**168**

**CUDA Math API Reference Manual, Release 13.5**

#### **Functions**

- **__host__ __device__ float2** **___bfloat1622float2_ (const __nv_bfloat162 a)** Converts both halves of nv_bfloat162 to float2 and returns the result.

- **__host__ __device__ __nv_bfloat162** **___bfloat162bfloat162_ (const __nv_bfloat16 a)** Returns nv_bfloat162 with both halves equal to the input value.

- **__host__ __device__ __tile__ signed char** **___bfloat162char_rz_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to a signed char in round-towards-zero mode.

- **__host__ __device__ __tile__ float** **___bfloat162float_ (const __nv_bfloat16 a)** Converts nv_bfloat16 number to float.

- **__device__ int** **___bfloat162int_rd_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to a signed integer in round-down mode.

- **__device__ int** **___bfloat162int_rn_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to a signed integer in round-to-nearest-even mode.

- **__device__ int** **___bfloat162int_ru_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to a signed integer in round-up mode.

- **__host__ __device__ __tile__ int** **___bfloat162int_rz_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to a signed integer in round-towards-zero mode.

- **__device__ long long int** **___bfloat162ll_rd_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to a signed 64-bit integer in round-down mode.

- **__device__ long long int** **___bfloat162ll_rn_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to a signed 64-bit integer in round-to-nearest-even mode.

- **__device__ long long int** **___bfloat162ll_ru_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to a signed 64-bit integer in round-up mode.

- **__host__ __device__ __tile__ long long int** **___bfloat162ll_rz_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to a signed 64-bit integer in round-towards-zero mode.

- **__device__ short int** **___bfloat162short_rd_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to a signed short integer in round-down mode.

- **__device__ short int** **___bfloat162short_rn_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to a signed short integer in round-to-nearest-even mode.

- **__device__ short int** **___bfloat162short_ru_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to a signed short integer in round-up mode.

- **__host__ __device__ __tile__ short int** **___bfloat162short_rz_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to a signed short integer in round-towards-zero mode.

- **__host__ __device__ __tile__ unsigned char** **___bfloat162uchar_rz_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to an unsigned char in round-towards-zero mode.

- **__device__ unsigned int** **___bfloat162uint_rd_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to an unsigned integer in round-down mode.

- **__device__ unsigned int** **___bfloat162uint_rn_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to an unsigned integer in round-to-nearest-even mode.

- **__device__ unsigned int** **___bfloat162uint_ru_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to an unsigned integer in round-up mode.

- **__host__ __device__ __tile__ unsigned int** **___bfloat162uint_rz_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to an unsigned integer in round-towards-zero mode.

**5.5. Bfloat16 Precision Conversion and Data Movement**

**169**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ unsigned long long int** **___bfloat162ull_rd_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to an unsigned 64-bit integer in round-down mode.

- **__device__ unsigned long long int** **___bfloat162ull_rn_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to an unsigned 64-bit integer in round-to-nearest-even mode.

- **__device__ unsigned long long int** **___bfloat162ull_ru_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to an unsigned 64-bit integer in round-up mode.

- **__host__ __device__ __tile__ unsigned long long int** **___bfloat162ull_rz_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to an unsigned 64-bit integer in round-towards-zero mode.

- **__device__ unsigned short int** **___bfloat162ushort_rd_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to an unsigned short integer in round-down mode.

- **__device__ unsigned short int** **___bfloat162ushort_rn_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to an unsigned short integer in round-to-nearest-even mode.

- **__device__ unsigned short int** **___bfloat162ushort_ru_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to an unsigned short integer in round-up mode.

- **__host__ __device__ __tile__ unsigned short int** **___bfloat162ushort_rz_ (const __nv_bfloat16 h)** Convert a nv_bfloat16 to an unsigned short integer in round-towards-zero mode.

- **__host__ __device__ __tile__ short int** **___bfloat16_as_short_ (const __nv_bfloat16 h)** Reinterprets bits in a nv_bfloat16 as a signed short integer.

- **__host__ __device__ __tile__ unsigned short int** **___bfloat16_as_ushort_ (const __nv_bfloat16 h)** Reinterprets bits in a nv_bfloat16 as an unsigned short integer.

- **__host__ __device__ __tile__ __nv_bfloat16** **___double2bfloat16_ (const double a)** Converts double number to nv_bfloat16 precision in round-to-nearest-even mode and returns nv_bfloat16 with converted value.

- **__host__ __device__ __nv_bfloat162** **___float22bfloat162_rn_ (const float2 a)** Converts both components of float2 number to nv_bfloat16 precision in round-to-nearest-even mode and returns nv_bfloat162 with converted values.

- **__host__ __device__ __tile__ __nv_bfloat16** **___float2bfloat16_ (const float a)** Converts float number to nv_bfloat16 precision in round-to-nearest-even mode and returns nv_bfloat16 with converted value.

- **__host__ __device__ __nv_bfloat162** **___float2bfloat162_rn_ (const float a)** Converts input to nv_bfloat16 precision in round-to-nearest-even mode and populates both halves of nv_bfloat162 with converted value.

- **__host__ __device__ __nv_bfloat16** **___float2bfloat16_rd_ (const float a)** Converts float number to nv_bfloat16 precision in round-down mode and returns nv_bfloat16 with converted value.

- **__host__ __device__ __tile__ __nv_bfloat16** **___float2bfloat16_rn_ (const float a)** Converts float number to nv_bfloat16 precision in round-to-nearest-even mode and returns nv_bfloat16 with converted value.

- **__host__ __device__ __nv_bfloat16** **___float2bfloat16_ru_ (const float a)** Converts float number to nv_bfloat16 precision in round-up mode and returns nv_bfloat16 with converted value.

- **__host__ __device__ __nv_bfloat16** **___float2bfloat16_rz_ (const float a)** Converts float number to nv_bfloat16 precision in round-towards-zero mode and returns nv_bfloat16 with converted value.

**Chapter 5. Bfloat16 Precision Intrinsics**

**170**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __nv_bfloat162** **___floats2bfloat162_rn_ (const float a, const float b)** Converts both input floats to nv_bfloat16 precision in round-to-nearest-even mode and returns nv_bfloat162 with converted values.

- **__host__ __device__ __nv_bfloat162** **___halves2bfloat162_ (const __nv_bfloat16 a, const __nv_bfloat16 b)**

Combines two nv_bfloat16 numbers into one nv_bfloat162 number.

- **__host__ __device__ __nv_bfloat16** **___high2bfloat16_ (const __nv_bfloat162 a)** Returns high 16 bits of nv_bfloat162 input.

- **__host__ __device__ __nv_bfloat162** **___high2bfloat162_ (const __nv_bfloat162 a)** Extracts high 16 bits from nv_bfloat162 input.

- **__host__ __device__ float** **___high2float_ (const __nv_bfloat162 a)** Converts high 16 bits of nv_bfloat162 to float and returns the result.

- **__host__ __device__ __nv_bfloat162** **___highs2bfloat162_ (const __nv_bfloat162 a, const __nv_bfloat162 b)**

Extracts high 16 bits from each of the two nv_bfloat162 inputs and combines into one nv_bfloat162 number.

- **__device__ __nv_bfloat16** **___int2bfloat16_rd_ (const int i)**

Convert a signed integer to a nv_bfloat16 in round-down mode.

- **__host__ __device__ __tile__ __nv_bfloat16** **___int2bfloat16_rn_ (const int i)** Convert a signed integer to a nv_bfloat16 in round-to-nearest-even mode.

- **__device__ __nv_bfloat16** **___int2bfloat16_ru_ (const int i)** Convert a signed integer to a nv_bfloat16 in round-up mode.

- **__device__ __nv_bfloat16** **___int2bfloat16_rz_ (const int i)** Convert a signed integer to a nv_bfloat16 in round-towards-zero mode.

- **__device__ __nv_bfloat162** **___ldca_ (const __nv_bfloat162 *const ptr)** Generates a ld.global.ca load instruction.

- **__device__ __nv_bfloat16** **___ldca_ (const __nv_bfloat16 *const ptr)** Generates a ld.global.ca load instruction.

- **__device__ __nv_bfloat16** **___ldcg_ (const __nv_bfloat16 *const ptr)** Generates a ld.global.cg load instruction.

- **__device__ __nv_bfloat162** **___ldcg_ (const __nv_bfloat162 *const ptr)** Generates a ld.global.cg load instruction.

- **__device__ __nv_bfloat162** **___ldcs_ (const __nv_bfloat162 *const ptr)** Generates a ld.global.cs load instruction.

- **__device__ __nv_bfloat16** **___ldcs_ (const __nv_bfloat16 *const ptr)** Generates a ld.global.cs load instruction.

- **__device__ __nv_bfloat16** **___ldcv_ (const __nv_bfloat16 *const ptr)** Generates a ld.global.cv load instruction.

- **__device__ __nv_bfloat162** **___ldcv_ (const __nv_bfloat162 *const ptr)** Generates a ld.global.cv load instruction.

- **__device__ __nv_bfloat162** **___ldg_ (const __nv_bfloat162 *const ptr)** Generates a ld.global.nc load instruction.

- **__device__ __nv_bfloat16** **___ldg_ (const __nv_bfloat16 *const ptr)** Generates a ld.global.nc load instruction.

**5.5. Bfloat16 Precision Conversion and Data Movement**

**171**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ __nv_bfloat162** **___ldlu_ (const __nv_bfloat162 *const ptr)** Generates a ld.global.lu load instruction.

- **__device__ __nv_bfloat16** **___ldlu_ (const __nv_bfloat16 *const ptr)** Generates a ld.global.lu load instruction.

- **__device__ __nv_bfloat16** **___ll2bfloat16_rd_ (const long long int i)** Convert a signed 64-bit integer to a nv_bfloat16 in round-down mode.

- **__host__ __device__ __tile__ __nv_bfloat16** **___ll2bfloat16_rn_ (const long long int i)** Convert a signed 64-bit integer to a nv_bfloat16 in round-to-nearest-even mode.

- **__device__ __nv_bfloat16** **___ll2bfloat16_ru_ (const long long int i)** Convert a signed 64-bit integer to a nv_bfloat16 in round-up mode.

- **__device__ __nv_bfloat16** **___ll2bfloat16_rz_ (const long long int i)** Convert a signed 64-bit integer to a nv_bfloat16 in round-towards-zero mode.

- **__host__ __device__ __nv_bfloat16** **___low2bfloat16_ (const __nv_bfloat162 a)** Returns low 16 bits of nv_bfloat162 input.

- **__host__ __device__ __nv_bfloat162** **___low2bfloat162_ (const __nv_bfloat162 a)** Extracts low 16 bits from nv_bfloat162 input.

- **__host__ __device__ float** **___low2float_ (const __nv_bfloat162 a)** Converts low 16 bits of nv_bfloat162 to float and returns the result.

- **__host__ __device__ __nv_bfloat162** **___lowhigh2highlow_ (const __nv_bfloat162 a)** Swaps both halves of the nv_bfloat162 input.

- **__host__ __device__ __nv_bfloat162** **___lows2bfloat162_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Extracts low 16 bits from each of the two nv_bfloat162 inputs and combines into one nv_bfloat162 number.

- **___nv_bfloat162::__nv_bfloat162_ ()=default** Constructor by default.

- **__host__ __device__ constexpr** **___nv_bfloat162::__nv_bfloat162_ (const __nv_bfloat16 &a, const __nv_bfloat16 &b)** Constructor from two __nv_bfloat16 variables.

- **__host__ __device_ __nv_bfloat162::__nv_bfloat162_ (__nv_bfloat162 &&src)** Move constructor, available for C++11 and later dialects.

- **__host__ __device_ __nv_bfloat162::__nv_bfloat162_ (const __nv_bfloat162_raw &h2r)** Constructor from __nv_bfloat162_raw .

- **__host__ __device_ __nv_bfloat162::__nv_bfloat162_ (const __nv_bfloat162 &src)** Copy constructor.

- **__host__ __device_ __nv_bfloat162::operator __nv_bfloat162_raw_ () const** Conversion operator to __nv_bfloat162_raw .

- **__host__ __device__ __nv_bfloat162 &** **___nv_bfloat162::operator=_ (const __nv_bfloat162 &src)** Copy assignment operator.

- **__host__ __device__ __nv_bfloat162 &** **___nv_bfloat162::operator=_ (const __nv_bfloat162_raw &h2r)** Assignment operator from __nv_bfloat162_raw .

- **__host__ __device__ __nv_bfloat162 &** **___nv_bfloat162::operator=_ (__nv_bfloat162 &&src)** Move assignment operator, available for C++11 and later dialects.

**Chapter 5. Bfloat16 Precision Intrinsics**

**172**

**CUDA Math API Reference Manual, Release 13.5**

**__host__ __device__ __tile_ __nv_bfloat16::__nv_bfloat16_ (const long val)**

Construct __nv_bfloat16 from long input using default round-to-nearest-even rounding mode.

**__host__ __device__ __tile_ __nv_bfloat16::__nv_bfloat16_ (long long val)**

Construct __nv_bfloat16 from long long input using default round-to-nearest-even rounding mode.

**__host__ __device__ __tile_ __nv_bfloat16::__nv_bfloat16_ (const float f)**

Construct __nv_bfloat16 from float input using default round-to-nearest-even rounding mode.

**___nv_bfloat16::__nv_bfloat16_ ()=default** Constructor by default.

**__host__ __device__ __tile_ __nv_bfloat16::__nv_bfloat16_ (const double f)**

Construct __nv_bfloat16 from double input using default round-to-nearest-even rounding mode.

**__host__ __device__ constexpr** **___nv_bfloat16::__nv_bfloat16_ (const __nv_bfloat16_raw &hr)**

Constructor from __nv_bfloat16_raw .

**__host__ __device__ __tile_ __nv_bfloat16::__nv_bfloat16_ (unsigned int val)**

Construct __nv_bfloat16 from unsigned int input using default round-to-nearest-even rounding mode.

**__host__ __device__ __tile_ __nv_bfloat16::__nv_bfloat16_ (int val)**

Construct __nv_bfloat16 from int input using default round-to-nearest-even rounding mode.

**__host__ __device__ __tile_ __nv_bfloat16::__nv_bfloat16_ (unsigned short val)**

Construct __nv_bfloat16 from unsigned short integer input using default round-to-nearesteven rounding mode.

**__host__ __device__ __tile_ __nv_bfloat16::__nv_bfloat16_ (unsigned long long val)**

Construct __nv_bfloat16 from unsigned long long input using default round-to-nearesteven rounding mode.

**__host__ __device__ __tile_ __nv_bfloat16::__nv_bfloat16_ (const __half f)**

Construct __nv_bfloat16 from __half input using default round-to-nearest-even rounding mode.

**__host__ __device__ __tile_ __nv_bfloat16::__nv_bfloat16_ (short val)**

Construct __nv_bfloat16 from short integer input using default round-to-nearest-even rounding mode.

**__host__ __device__ __tile_ __nv_bfloat16::__nv_bfloat16_ (const unsigned long val)** Construct __nv_bfloat16 from unsigned long input using default round-to-nearest-even rounding mode.

- **__host__ __device_ __nv_bfloat16::operator __nv_bfloat16_raw_ () const** Type cast to __nv_bfloat16_raw operator.

- **__host__ __device_ __nv_bfloat16::operator __nv_bfloat16_raw_ () const volatile** Type cast to __nv_bfloat16_raw operator with volatile input.

- **__host__ __device__ __tile_ __nv_bfloat16::operator bool_ () const** Conversion operator to bool data type.

- **__host__ __device__ __tile_ __nv_bfloat16::operator char_ () const** Conversion operator to an implementation defined char data type.

**5.5. Bfloat16 Precision Conversion and Data Movement**

**173**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __tile_ __nv_bfloat16::operator float_ () const** Type cast to float operator.

- **__host__ __device__ __tile_ __nv_bfloat16::operator int_ () const** Conversion operator to int data type.

- **__host__ __device__ __tile_ __nv_bfloat16::operator long_ () const** Conversion operator to long data type.

- **__host__ __device__ __tile_ __nv_bfloat16::operator long long_ () const** Conversion operator to long long data type.

- **__host__ __device__ __tile_ __nv_bfloat16::operator short_ () const** Conversion operator to short data type.

- **__host__ __device__ __tile_ __nv_bfloat16::operator signed char_ () const** Conversion operator to signed char data type.

- **__host__ __device__ __tile_ __nv_bfloat16::operator unsigned char_ () const** Conversion operator to unsigned char data type.

- **__host__ __device__ __tile_ __nv_bfloat16::operator unsigned int_ () const** Conversion operator to unsigned int data type.

- **__host__ __device__ __tile_ __nv_bfloat16::operator unsigned long_ () const** Conversion operator to unsigned long data type.

- **__host__ __device__ __tile_ __nv_bfloat16::operator unsigned long long_ () const** Conversion operator to unsigned long long data type.

- **__host__ __device__ __tile_ __nv_bfloat16::operator unsigned short_ () const** Conversion operator to unsigned short data type.

- **__host__ __device__ __nv_bfloat16 &** **___nv_bfloat16::operator=_ (const __nv_bfloat16_raw &hr)** Assignment operator from __nv_bfloat16_raw .

- **__host__ __device__ __tile__ __nv_bfloat16 &** **___nv_bfloat16::operator=_ (long long val)** Type cast from long long assignment operator, using default round-to-nearest-even rounding mode.

- **__host__ __device__ __tile__ __nv_bfloat16 &** **___nv_bfloat16::operator=_ (unsigned int val)** Type cast from unsigned int assignment operator, using default round-to-nearest-even rounding mode.

- **__host__ __device__ volatile __nv_bfloat16 &** **___nv_bfloat16::operator=_ (const __nv_bfloat16_raw &hr) volatile** Assignment operator from __nv_bfloat16_raw to volatile __nv_bfloat16 .

- **__host__ __device__ __tile__ __nv_bfloat16 &** **___nv_bfloat16::operator=_ (unsigned short val)** Type cast from unsigned short assignment operator, using default round-to-nearest-even rounding mode.

- **__host__ __device__ __tile__ __nv_bfloat16 &** **___nv_bfloat16::operator=_ (const float f)** Type cast to __nv_bfloat16 assignment operator from float input using default round-tonearest-even rounding mode.

- **__host__ __device__ __tile__ __nv_bfloat16 &** **___nv_bfloat16::operator=_ (unsigned long long val)** Type cast from unsigned long long assignment operator, using default round-to-nearest-even rounding mode.

- **__host__ __device__ __tile__ __nv_bfloat16 &** **___nv_bfloat16::operator=_ (const double f)** Type cast to __nv_bfloat16 assignment operator from double input using default round-tonearest-even rounding mode.

**Chapter 5. Bfloat16 Precision Intrinsics**

**174**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ volatile __nv_bfloat16 &** **___nv_bfloat16::operator=_ (const volatile __nv_bfloat16_raw &hr) volatile**

Assignment operator from volatile __nv_bfloat16_raw to volatile __nv_bfloat16 .

- **__host__ __device__ __tile__ __nv_bfloat16 &** **___nv_bfloat16::operator=_ (short val)** Type cast from short assignment operator, using default round-to-nearest-even rounding mode.

- **__host__ __device__ __tile__ __nv_bfloat16 &** **___nv_bfloat16::operator=_ (int val)** Type cast from int assignment operator, using default round-to-nearest-even rounding mode.

- **__device__ __nv_bfloat162** **___shfl_down_sync_ (const unsigned int mask, const __nv_bfloat162 var, const unsigned int delta, const int width=warpSize)**

Exchange a variable between threads within a warp.

- **__device__ __nv_bfloat16** **___shfl_down_sync_ (const unsigned int mask, const __nv_bfloat16 var, const unsigned int delta, const int width=warpSize)**

Exchange a variable between threads within a warp.

- **__device__ __nv_bfloat162** **___shfl_sync_ (const unsigned int mask, const __nv_bfloat162 var, const int srcLane, const int width=warpSize)**

Exchange a variable between threads within a warp.

- **__device__ __nv_bfloat16** **___shfl_sync_ (const unsigned int mask, const __nv_bfloat16 var, const int srcLane, const int width=warpSize)**

Exchange a variable between threads within a warp.

- **__device__ __nv_bfloat16** **___shfl_up_sync_ (const unsigned int mask, const __nv_bfloat16 var, const unsigned int delta, const int width=warpSize)**

   - Exchange a variable between threads within a warp.

- **__device__ __nv_bfloat162** **___shfl_up_sync_ (const unsigned int mask, const __nv_bfloat162 var, const unsigned int delta, const int width=warpSize)** Exchange a variable between threads within a warp.

- **__device__ __nv_bfloat16** **___shfl_xor_sync_ (const unsigned int mask, const __nv_bfloat16 var, const int laneMask, const int width=warpSize)** Exchange a variable between threads within a warp.

- **__device__ __nv_bfloat162** **___shfl_xor_sync_ (const unsigned int mask, const __nv_bfloat162 var, const int laneMask, const int width=warpSize)** Exchange a variable between threads within a warp.

- **__device__ __nv_bfloat16** **___short2bfloat16_rd_ (const short int i)** Convert a signed short integer to a nv_bfloat16 in round-down mode.

- **__host__ __device__ __tile__ __nv_bfloat16** **___short2bfloat16_rn_ (const short int i)** Convert a signed short integer to a nv_bfloat16 in round-to-nearest-even mode.

- **__device__ __nv_bfloat16** **___short2bfloat16_ru_ (const short int i)** Convert a signed short integer to a nv_bfloat16 in round-up mode.

- **__device__ __nv_bfloat16** **___short2bfloat16_rz_ (const short int i)** Convert a signed short integer to a nv_bfloat16 in round-towards-zero mode.

- **__host__ __device__ __tile__ __nv_bfloat16** **___short_as_bfloat16_ (const short int i)** Reinterprets bits in a signed short integer as a nv_bfloat16 .

- **__device__ void** **___stcg_ (__nv_bfloat16 *const ptr, const __nv_bfloat16 value)** Generates a st.global.cg store instruction.

- **__device__ void** **___stcg_ (__nv_bfloat162 *const ptr, const __nv_bfloat162 value)** Generates a st.global.cg store instruction.

**5.5. Bfloat16 Precision Conversion and Data Movement**

**175**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ void** **___stcs_ (__nv_bfloat16 *const ptr, const __nv_bfloat16 value)** Generates a st.global.cs store instruction.

- **__device__ void** **___stcs_ (__nv_bfloat162 *const ptr, const __nv_bfloat162 value)** Generates a st.global.cs store instruction.

- **__device__ void** **___stwb_ (__nv_bfloat16 *const ptr, const __nv_bfloat16 value)** Generates a st.global.wb store instruction.

- **__device__ void** **___stwb_ (__nv_bfloat162 *const ptr, const __nv_bfloat162 value)** Generates a st.global.wb store instruction.

- **__device__ void** **___stwt_ (__nv_bfloat162 *const ptr, const __nv_bfloat162 value)** Generates a st.global.wt store instruction.

- **__device__ void** **___stwt_ (__nv_bfloat16 *const ptr, const __nv_bfloat16 value)** Generates a st.global.wt store instruction.

- **__device__ __nv_bfloat16** **___uint2bfloat16_rd_ (const unsigned int i)** Convert an unsigned integer to a nv_bfloat16 in round-down mode.

- **__host__ __device__ __tile__ __nv_bfloat16** **___uint2bfloat16_rn_ (const unsigned int i)** Convert an unsigned integer to a nv_bfloat16 in round-to-nearest-even mode.

- **__device__ __nv_bfloat16** **___uint2bfloat16_ru_ (const unsigned int i)** Convert an unsigned integer to a nv_bfloat16 in round-up mode.

- **__device__ __nv_bfloat16** **___uint2bfloat16_rz_ (const unsigned int i)** Convert an unsigned integer to a nv_bfloat16 in round-towards-zero mode.

- **__device__ __nv_bfloat16** **___ull2bfloat16_rd_ (const unsigned long long int i)** Convert an unsigned 64-bit integer to a nv_bfloat16 in round-down mode.

- **__host__ __device__ __tile__ __nv_bfloat16** **___ull2bfloat16_rn_ (const unsigned long long int i)** Convert an unsigned 64-bit integer to a nv_bfloat16 in round-to-nearest-even mode.

- **__device__ __nv_bfloat16** **___ull2bfloat16_ru_ (const unsigned long long int i)** Convert an unsigned 64-bit integer to a nv_bfloat16 in round-up mode.

- **__device__ __nv_bfloat16** **___ull2bfloat16_rz_ (const unsigned long long int i)** Convert an unsigned 64-bit integer to a nv_bfloat16 in round-towards-zero mode.

- **__device__ __nv_bfloat16** **___ushort2bfloat16_rd_ (const unsigned short int i)** Convert an unsigned short integer to a nv_bfloat16 in round-down mode.

- **__host__ __device__ __tile__ __nv_bfloat16** **___ushort2bfloat16_rn_ (const unsigned short int i)** Convert an unsigned short integer to a nv_bfloat16 in round-to-nearest-even mode.

- **__device__ __nv_bfloat16** **___ushort2bfloat16_ru_ (const unsigned short int i)** Convert an unsigned short integer to a nv_bfloat16 in round-up mode.

- **__device__ __nv_bfloat16** **___ushort2bfloat16_rz_ (const unsigned short int i)** Convert an unsigned short integer to a nv_bfloat16 in round-towards-zero mode.

- **__host__ __device__ __tile__ __nv_bfloat16** **___ushort_as_bfloat16_ (const unsigned short int i)** Reinterprets bits in an unsigned short integer as a nv_bfloat16 .

- **__host__ __device__ __nv_bfloat162** **_make_bfloat162_ (const __nv_bfloat16 x, const __nv_bfloat16 y)** Vector function, combines two nv_bfloat16 numbers into one nv_bfloat162 number.

**Chapter 5. Bfloat16 Precision Intrinsics**

**176**

**CUDA Math API Reference Manual, Release 13.5**

### 5.5.1. Functions

__host__ __device__ float2 **__bfloat1622float2** ( const ___nv_bfloat162_ a )

Converts both halves of nv_bfloat162 to float2 and returns the result.

Converts both halves of nv_bfloat162 input a to float and returns the result as a float2 packed value.

#### **See also:**

___bfloat162float(__nv_bfloat16)_ for further details.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

float2

▶ a converted to float2.

__host__ __device_ __nv_bfloat162_ **__bfloat162bfloat162** ( const ___nv_bfloat16_ a )

Returns nv_bfloat162 with both halves equal to the input value.

Returns nv_bfloat162 number with both halves equal to the input a nv_bfloat16 number.

#### **Parameters**

**a** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat162

▶ The vector which has both its halves equal to the input a .

__host__ __device__ __tile__ signed char **__bfloat162char_rz** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to a signed char in round-towards-zero mode.

Convert the nv_bfloat16 floating-point value h to a signed char in round-towards-zero mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

signed char

▶ h converted to a signed char using round-towards-zero mode.

▶ __bfloat162char_rz ( _±_ 0) returns 0.

▶ __bfloat162char_rz ( _x_ ) _, x >_ 127 returns SCHAR_MAX = 0x7F .

▶ __bfloat162char_rz ( _x_ ) _, x < −_ 128 returns SCHAR_MIN = 0x80 .

▶ __bfloat162char_rz(NaN) returns 0.

__host__ __device__ __tile__ float **__bfloat162float** ( const ___nv_bfloat16_ a ) Converts nv_bfloat16 number to float.

Converts nv_bfloat16 number a to float.

#### **Parameters**

**a** – **[in]** - float. Is only being read.

**5.5. Bfloat16 Precision Conversion and Data Movement**

**177**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

float

- a converted to float.

- __bfloat162float ( _±_ 0) returns _±_ 0 .

- __bfloat162float ( _±∞_ ) returns _±∞_ .

- __bfloat162float(NaN) returns NaN.

__device__ int **__bfloat162int_rd** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to a signed integer in round-down mode.

Convert the nv_bfloat16 floating-point value h to a signed integer in round-down mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

int

- h converted to a signed integer using round-down mode.

- __bfloat162int_rd ( _±_ 0) returns 0.

- __bfloat162int_rd ( _x_ ) _, x > INTM AX_ returns INT_MAX = 0x7FFFFFFF .

- __bfloat162int_rd ( _x_ ) _, x < INTM IN_ returns INT_MIN = 0x80000000 .

- __bfloat162int_rd(NaN) returns 0.*

__device__ int **__bfloat162int_rn** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to a signed integer in round-to-nearest-even mode.

Convert the nv_bfloat16 floating-point value h to a signed integer in round-to-nearest-even mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

int

- h converted to a signed integer using round-to-nearest-even mode.

- __bfloat162int_rn ( _±_ 0) returns 0.

- __bfloat162int_rn ( _x_ ) _, x > INTM AX_ returns INT_MAX = 0x7FFFFFFF .

- __bfloat162int_rn ( _x_ ) _, x < INTM IN_ returns INT_MIN = 0x80000000 .

- __bfloat162int_rn(NaN) returns 0.

__device__ int **__bfloat162int_ru** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to a signed integer in round-up mode.

Convert the nv_bfloat16 floating-point value h to a signed integer in round-up mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

int

**Chapter 5. Bfloat16 Precision Intrinsics**

**178**

**CUDA Math API Reference Manual, Release 13.5**

- h converted to a signed integer using round-up mode.

- __bfloat162int_ru ( _±_ 0) returns 0.

- __bfloat162int_ru ( _x_ ) _, x > INTM AX_ returns INT_MAX = 0x7FFFFFFF .

- __bfloat162int_ru ( _x_ ) _, x < INTM IN_ returns INT_MIN = 0x80000000 .

- __bfloat162int_ru(NaN) returns 0.

__host__ __device__ __tile__ int **__bfloat162int_rz** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to a signed integer in round-towards-zero mode.

Convert the nv_bfloat16 floating-point value h to a signed integer in round-towards-zero mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

int

- h converted to a signed integer using round-towards-zero mode.

- __bfloat162int_rz ( _±_ 0) returns 0.

- __bfloat162int_rz ( _x_ ) _, x > INTM AX_ returns INT_MAX = 0x7FFFFFFF .

- __bfloat162int_rz ( _x_ ) _, x < INTM IN_ returns INT_MIN = 0x80000000 .

- __bfloat162int_rz(NaN) returns 0.

__device__ long long int **__bfloat162ll_rd** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to a signed 64-bit integer in round-down mode.

Convert the nv_bfloat16 floating-point value h to a signed 64-bit integer in round-down mode. NaN inputs return a long long int with hex value of 0x8000000000000000.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

long long int

   - h converted to a signed 64-bit integer.

- __device__ long long int **__bfloat162ll_rn** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to a signed 64-bit integer in round-to-nearest-even mode.

Convert the nv_bfloat16 floating-point value h to a signed 64-bit integer in round-to-nearesteven mode. NaN inputs return a long long int with hex value of 0x8000000000000000.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

long long int

   - h converted to a signed 64-bit integer.

- __device__ long long int **__bfloat162ll_ru** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to a signed 64-bit integer in round-up mode.

Convert the nv_bfloat16 floating-point value h to a signed 64-bit integer in round-up mode. NaN inputs return a long long int with hex value of 0x8000000000000000.

**5.5. Bfloat16 Precision Conversion and Data Movement**

**179**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

long long int

   - h converted to a signed 64-bit integer.

- __host__ __device__ __tile__ long long int **__bfloat162ll_rz** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to a signed 64-bit integer in round-towards-zero mode.

Convert the nv_bfloat16 floating-point value h to a signed 64-bit integer in round-towards-zero mode. NaN inputs return a long long int with hex value of 0x8000000000000000.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

long long int

- h converted to a signed 64-bit integer.

__device__ short int **__bfloat162short_rd** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to a signed short integer in round-down mode.

Convert the nv_bfloat16 floating-point value h to a signed short integer in round-down mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

short int

- h converted to a signed short integer using round-down mode.

- __bfloat162short_rd ( _±_ 0) returns 0.

- __bfloat162short_rd ( _x_ ) _, x >_ 32767 returns SHRT_MAX = 0x7FFF .

- __bfloat162short_rd ( _x_ ) _, x < −_ 32768 returns SHRT_MIN = 0x8000 .

- __bfloat162short_rd(NaN) returns 0.

__device__ short int **__bfloat162short_rn** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to a signed short integer in round-to-nearest-even mode.

Convert the nv_bfloat16 floating-point value h to a signed short integer in round-to-nearest-even mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

short int

- h converted to a signed short integer using round-to-nearest-even mode.

- __bfloat162short_rn ( _±_ 0) returns 0.

- __bfloat162short_rn ( _x_ ) _, x >_ 32767 returns SHRT_MAX = 0x7FFF .

- __bfloat162short_rn ( _x_ ) _, x < −_ 32768 returns SHRT_MIN = 0x8000 .

- __bfloat162short_rn(NaN) returns 0.

**Chapter 5. Bfloat16 Precision Intrinsics**

**180**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ short int **__bfloat162short_ru** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to a signed short integer in round-up mode.

Convert the nv_bfloat16 floating-point value h to a signed short integer in round-up mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

short int

▶ h converted to a signed short integer using round-up mode.

▶ __bfloat162short_ru ( _±_ 0) returns 0.

- __bfloat162short_ru ( _x_ ) _, x >_ 32767 returns SHRT_MAX = 0x7FFF .

- __bfloat162short_ru ( _x_ ) _, x < −_ 32768 returns SHRT_MIN = 0x8000 .

- __bfloat162short_ru(NaN) returns 0.

__host__ __device__ __tile__ short int **__bfloat162short_rz** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to a signed short integer in round-towards-zero mode.

Convert the nv_bfloat16 floating-point value h to a signed short integer in round-towards-zero mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

short int

- h converted to a signed short integer using round-towards-zero mode.

▶ __bfloat162short_rz ( _±_ 0) returns 0.

- __bfloat162short_rz ( _x_ ) _, x >_ 32767 returns SHRT_MAX = 0x7FFF .

- __bfloat162short_rz ( _x_ ) _, x < −_ 32768 returns SHRT_MIN = 0x8000 .

- __bfloat162short_rz(NaN) returns 0.

__host__ __device__ __tile__ unsigned char **__bfloat162uchar_rz** ( const ___nv_bfloat16_ h ) Convert a nv_bfloat16 to an unsigned char in round-towards-zero mode.

Convert the nv_bfloat16 floating-point value h to an unsigned char in round-towards-zero mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

unsigned char

- h converted to an unsigned char using round-towards-zero mode.

- __bfloat162uchar_rz ( _±_ 0) returns 0.

- __bfloat162uchar_rz ( _x_ ) _, x >_ 255 returns UCHAR_MAX = 0xFF .

- __bfloat162uchar_rz ( _x_ ) _, x <_ 0 _._ 0 returns 0.

- __bfloat162uchar_rz(NaN) returns 0.

**5.5. Bfloat16 Precision Conversion and Data Movement**

**181**

**CUDA Math API Reference Manual, Release 13.5**

__device__ unsigned int **__bfloat162uint_rd** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to an unsigned integer in round-down mode.

Convert the nv_bfloat16 floating-point value h to an unsigned integer in round-down mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

unsigned int

▶ h converted to an unsigned integer.

__device__ unsigned int **__bfloat162uint_rn** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to an unsigned integer in round-to-nearest-even mode.

Convert the nv_bfloat16 floating-point value h to an unsigned integer in round-to-nearest-even mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

unsigned int

▶ h converted to an unsigned integer.

__device__ unsigned int **__bfloat162uint_ru** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to an unsigned integer in round-up mode.

Convert the nv_bfloat16 floating-point value h to an unsigned integer in round-up mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

unsigned int

▶ h converted to an unsigned integer.

__host__ __device__ __tile__ unsigned int **__bfloat162uint_rz** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to an unsigned integer in round-towards-zero mode.

Convert the nv_bfloat16 floating-point value h to an unsigned integer in round-towards-zero mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

unsigned int

▶ h converted to an unsigned integer.

__device__ unsigned long long int **__bfloat162ull_rd** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to an unsigned 64-bit integer in round-down mode.

Convert the nv_bfloat16 floating-point value h to an unsigned 64-bit integer in round-down mode. NaN inputs return 0x8000000000000000.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

**Chapter 5. Bfloat16 Precision Intrinsics**

**182**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

unsigned long long int

   - h converted to an unsigned 64-bit integer.

- __device__ unsigned long long int **__bfloat162ull_rn** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to an unsigned 64-bit integer in round-to-nearest-even mode.

Convert the nv_bfloat16 floating-point value h to an unsigned 64-bit integer in round-to-nearesteven mode. NaN inputs return 0x8000000000000000.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

unsigned long long int

   - h converted to an unsigned 64-bit integer.

- __device__ unsigned long long int **__bfloat162ull_ru** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to an unsigned 64-bit integer in round-up mode.

Convert the nv_bfloat16 floating-point value h to an unsigned 64-bit integer in round-up mode. NaN inputs return 0x8000000000000000.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

unsigned long long int

   - h converted to an unsigned 64-bit integer.

- __host__ __device__ __tile__ unsigned long long int **__bfloat162ull_rz** ( const ___nv_bfloat16_ h ) Convert a nv_bfloat16 to an unsigned 64-bit integer in round-towards-zero mode.

Convert the nv_bfloat16 floating-point value h to an unsigned 64-bit integer in round-towardszero mode. NaN inputs return 0x8000000000000000.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

unsigned long long int

   - h converted to an unsigned 64-bit integer.

- __device__ unsigned short int **__bfloat162ushort_rd** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to an unsigned short integer in round-down mode.

Convert the nv_bfloat16 floating-point value h to an unsigned short integer in round-down mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

unsigned short int

- h converted to an unsigned short integer.

**5.5. Bfloat16 Precision Conversion and Data Movement**

**183**

**CUDA Math API Reference Manual, Release 13.5**

__device__ unsigned short int **__bfloat162ushort_rn** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to an unsigned short integer in round-to-nearest-even mode.

Convert the nv_bfloat16 floating-point value h to an unsigned short integer in round-to-nearesteven mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

unsigned short int

- h converted to an unsigned short integer.

__device__ unsigned short int **__bfloat162ushort_ru** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to an unsigned short integer in round-up mode.

Convert the nv_bfloat16 floating-point value h to an unsigned short integer in round-up mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

unsigned short int

- h converted to an unsigned short integer.

__host__ __device__ __tile__ unsigned short int **__bfloat162ushort_rz** ( const ___nv_bfloat16_ h )

Convert a nv_bfloat16 to an unsigned short integer in round-towards-zero mode.

Convert the nv_bfloat16 floating-point value h to an unsigned short integer in round-towardszero mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

unsigned short int

▶ h converted to an unsigned short integer.

__host__ __device__ __tile__ short int **__bfloat16_as_short** ( const ___nv_bfloat16_ h )

Reinterprets bits in a nv_bfloat16 as a signed short integer.

Reinterprets the bits in the nv_bfloat16 floating-point number h as a signed short integer.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

#### short int

▶ The reinterpreted value.

- __host__ __device__ __tile__ unsigned short int **__bfloat16_as_ushort** ( const ___nv_bfloat16_ h ) Reinterprets bits in a nv_bfloat16 as an unsigned short integer.

Reinterprets the bits in the nv_bfloat16 floating-point h as an unsigned short number.

#### **Parameters**

**h** – **[in]** - nv_bfloat16. Is only being read.

**Chapter 5. Bfloat16 Precision Intrinsics**

**184**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

unsigned short int

▶ The reinterpreted value.

- __host__ __device__ __tile_ __nv_bfloat16_ **__double2bfloat16** ( const double a )

Converts double number to nv_bfloat16 precision in round-to-nearest-even mode and returns nv_bfloat16 with converted value.

Converts double number a to nv_bfloat16 precision in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - double. Is only being read.

#### **Returns**

nv_bfloat16

   - a converted to nv_bfloat16 using round-to-nearest-even mode.

   - __double2bfloat16 ( _±_ 0) returns _±_ 0 .

   - __double2bfloat16 ( _±∞_ ) returns _±∞_ .

   - __double2bfloat16(NaN) returns NaN.

- __host__ __device_ __nv_bfloat162_ **__float22bfloat162_rn** ( const float2 a )

Converts both components of float2 number to nv_bfloat16 precision in round-to-nearest-even mode and returns nv_bfloat162 with converted values.

Converts both components of float2 to nv_bfloat16 precision in round-to-nearest-even mode and combines the results into one nv_bfloat162 number. Low 16 bits of the return value correspond to a.x and high 16 bits of the return value correspond to a.y .

#### **See also:**

___float2bfloat16_rn(float)_ for further details.

#### **Parameters**

**a** – **[in]** - float2. Is only being read.

#### **Returns**

nv_bfloat162

      - The nv_bfloat162 which has corresponding halves equal to the converted float2 components.

- __host__ __device__ __tile_ __nv_bfloat16_ **__float2bfloat16** ( const float a )

   - Converts float number to nv_bfloat16 precision in round-to-nearest-even mode and returns nv_bfloat16 with converted value.

Converts float number a to nv_bfloat16 precision in round-to-nearest-even mode.

#### **See also:**

___float2bfloat16_rn(float)_ for further details.

#### **Parameters**

**a** – **[in]** - float. Is only being read.

#### **Returns**

nv_bfloat16

- a converted to nv_bfloat16 using round-to-nearest-even mode.

**5.5. Bfloat16 Precision Conversion and Data Movement**

**185**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device_ __nv_bfloat162_ **__float2bfloat162_rn** ( const float a )

Converts input to nv_bfloat16 precision in round-to-nearest-even mode and populates both halves of nv_bfloat162 with converted value.

Converts input a to nv_bfloat16 precision in round-to-nearest-even mode and populates both halves of nv_bfloat162 with converted value.

#### **See also:**

___float2bfloat16_rn(float)_ for further details.

#### **Parameters**

**a** – **[in]** - float. Is only being read.

#### **Returns**

nv_bfloat162

- The nv_bfloat162 value with both halves equal to the converted nv_bfloat16 precision number.

__host__ __device_ __nv_bfloat16_ **__float2bfloat16_rd** ( const float a )

Converts float number to nv_bfloat16 precision in round-down mode and returns nv_bfloat16 with converted value.

Converts float number a to nv_bfloat16 precision in round-down mode.

#### **Parameters**

**a** – **[in]** - float. Is only being read.

#### **Returns**

nv_bfloat16

   - a converted to nv_bfloat16 using round-down mode.

   - __float2bfloat16_rd ( _±_ 0) returns _±_ 0 .

   - __float2bfloat16_rd ( _±∞_ ) returns _±∞_ .

   - __float2bfloat16_rd(NaN) returns NaN.

- __host__ __device__ __tile_ __nv_bfloat16_ **__float2bfloat16_rn** ( const float a )

Converts float number to nv_bfloat16 precision in round-to-nearest-even mode and returns nv_bfloat16 with converted value.

Converts float number a to nv_bfloat16 precision in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - float. Is only being read.

#### **Returns**

nv_bfloat16

- a converted to nv_bfloat16 using round-to-nearest-even mode.

- __float2bfloat16_rn ( _±_ 0) returns _±_ 0 .

- __float2bfloat16_rn ( _±∞_ ) returns _±∞_ .

- __float2bfloat16_rn(NaN) returns NaN.

**Chapter 5. Bfloat16 Precision Intrinsics**

**186**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device_ __nv_bfloat16_ **__float2bfloat16_ru** ( const float a )

Converts float number to nv_bfloat16 precision in round-up mode and returns nv_bfloat16 with converted value.

Converts float number a to nv_bfloat16 precision in round-up mode.

#### **Parameters**

**a** – **[in]** - float. Is only being read.

#### **Returns**

nv_bfloat16

- a converted to nv_bfloat16 using round-up mode.

- __float2bfloat16_ru ( _±_ 0) returns _±_ 0 .

- __float2bfloat16_ru ( _±∞_ ) returns _±∞_ .

- __float2bfloat16_ru(NaN) returns NaN.

__host__ __device_ __nv_bfloat16_ **__float2bfloat16_rz** ( const float a )

Converts float number to nv_bfloat16 precision in round-towards-zero mode and returns nv_bfloat16 with converted value.

Converts float number a to nv_bfloat16 precision in round-towards-zero mode.

#### **Parameters**

**a** – **[in]** - float. Is only being read.

#### **Returns**

nv_bfloat16

   - a converted to nv_bfloat16 using round-towards-zero mode.

   - __float2bfloat16_rz ( _±_ 0) returns _±_ 0 .

   - __float2bfloat16_rz ( _±∞_ ) returns _±∞_ .

   - __float2bfloat16_rz(NaN) returns NaN.

- __host__ __device_ __nv_bfloat162_ **__floats2bfloat162_rn** ( const float a, const float b )

Converts both input floats to nv_bfloat16 precision in round-to-nearest-even mode and returns nv_bfloat162 with converted values.

Converts both input floats to nv_bfloat16 precision in round-to-nearest-even mode and combines the results into one nv_bfloat162 number. Low 16 bits of the return value correspond to the input a , high 16 bits correspond to the input b .

#### **See also:**

___float2bfloat16_rn(float)_ for further details.

#### **Parameters**

- **a** – **[in]** - float. Is only being read.

- **b** – **[in]** - float. Is only being read.

#### **Returns**

nv_bfloat162

- The nv_bfloat162 value with corresponding halves equal to the converted input floats.

**5.5. Bfloat16 Precision Conversion and Data Movement**

**187**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device_ __nv_bfloat162_ **__halves2bfloat162** ( const ___nv_bfloat16_ a, const

___nv_bfloat16_ b )

Combines two nv_bfloat16 numbers into one nv_bfloat162 number.

Combines two input nv_bfloat16 numbers, a and b into one nv_bfloat162 number. Input a is stored in low 16 bits of the return value, input b is stored in high 16 bits of the return value.

#### **Parameters**

- **a** – **[in]** - nv_bfloat16. Is only being read.

- **b** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

nv_bfloat162

- The nv_bfloat162 with one nv_bfloat16 equal to a and the other to b .

__host__ __device_ __nv_bfloat16_ **__high2bfloat16** ( const ___nv_bfloat162_ a )

Returns high 16 bits of nv_bfloat162 input.

Returns high 16 bits of nv_bfloat162 input a .

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat16

- The high 16 bits of the input.

__host__ __device_ __nv_bfloat162_ **__high2bfloat162** ( const ___nv_bfloat162_ a )

Extracts high 16 bits from nv_bfloat162 input.

Extracts high 16 bits from nv_bfloat162 input a and returns a new nv_bfloat162 number which has both halves equal to the extracted bits.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

   - The nv_bfloat162 with both halves equal to the high 16 bits of the input.

- __host__ __device__ float **__high2float** ( const ___nv_bfloat162_ a )

Converts high 16 bits of nv_bfloat162 to float and returns the result.

Converts high 16 bits of nv_bfloat162 input a to 32-bit floating-point number and returns the result.

#### **See also:**

___bfloat162float(__nv_bfloat16)_ for further details.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

float

- The high 16 bits of a converted to float.

**Chapter 5. Bfloat16 Precision Intrinsics**

**188**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device_ __nv_bfloat162_ **__highs2bfloat162** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Extracts high 16 bits from each of the two nv_bfloat162 inputs and combines into one nv_bfloat162 number.

Extracts high 16 bits from each of the two nv_bfloat162 inputs and combines into one nv_bfloat162 number. High 16 bits from input a are stored in low 16 bits of the return value, high 16 bits from input b are stored in high 16 bits of the return value.

#### **Parameters**

▶ **a** – **[in]** - nv_bfloat162. Is only being read.

▶ **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

▶ The high 16 bits of a and of b .

__device_ __nv_bfloat16_ **__int2bfloat16_rd** ( const int i )

Convert a signed integer to a nv_bfloat16 in round-down mode.

Convert the signed integer value i to a nv_bfloat16 floating-point value in round-down mode.

#### **Parameters**

**i** – **[in]** - int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

__host__ __device__ __tile_ __nv_bfloat16_ **__int2bfloat16_rn** ( const int i )

Convert a signed integer to a nv_bfloat16 in round-to-nearest-even mode.

Convert the signed integer value i to a nv_bfloat16 floating-point value in round-to-nearest-even mode.

#### **Parameters**

**i** – **[in]** - int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

__device_ __nv_bfloat16_ **__int2bfloat16_ru** ( const int i )

Convert a signed integer to a nv_bfloat16 in round-up mode.

Convert the signed integer value i to a nv_bfloat16 floating-point value in round-up mode.

#### **Parameters**

**i** – **[in]** - int. Is only being read.

#### **Returns**

nv_bfloat16

- i converted to nv_bfloat16.

**5.5. Bfloat16 Precision Conversion and Data Movement**

**189**

**CUDA Math API Reference Manual, Release 13.5**

__device_ __nv_bfloat16_ **__int2bfloat16_rz** ( const int i )

Convert a signed integer to a nv_bfloat16 in round-towards-zero mode.

Convert the signed integer value i to a nv_bfloat16 floating-point value in round-towards-zero mode.

#### **Parameters**

**i** – **[in]** - int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

__device_ __nv_bfloat162_ **__ldca** ( const ___nv_bfloat162_ *const ptr ) Generates a ld.global.ca load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __nv_bfloat16_ **__ldca** ( const ___nv_bfloat16_ *const ptr )

Generates a ld.global.ca load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __nv_bfloat16_ **__ldcg** ( const ___nv_bfloat16_ *const ptr )

Generates a ld.global.cg load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __nv_bfloat162_ **__ldcg** ( const ___nv_bfloat162_ *const ptr ) Generates a ld.global.cg load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __nv_bfloat162_ **__ldcs** ( const ___nv_bfloat162_ *const ptr ) Generates a ld.global.cs load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __nv_bfloat16_ **__ldcs** ( const ___nv_bfloat16_ *const ptr )

Generates a ld.global.cs load instruction.

**Chapter 5. Bfloat16 Precision Intrinsics**

**190**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __nv_bfloat16_ **__ldcv** ( const ___nv_bfloat16_ *const ptr ) Generates a ld.global.cv load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __nv_bfloat162_ **__ldcv** ( const ___nv_bfloat162_ *const ptr ) Generates a ld.global.cv load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __nv_bfloat162_ **__ldg** ( const ___nv_bfloat162_ *const ptr ) Generates a ld.global.nc load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __nv_bfloat16_ **__ldg** ( const ___nv_bfloat16_ *const ptr ) Generates a ld.global.nc load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __nv_bfloat162_ **__ldlu** ( const ___nv_bfloat162_ *const ptr ) Generates a ld.global.lu load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __nv_bfloat16_ **__ldlu** ( const ___nv_bfloat16_ *const ptr ) Generates a ld.global.lu load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

**5.5. Bfloat16 Precision Conversion and Data Movement**

**191**

**CUDA Math API Reference Manual, Release 13.5**

__device_ __nv_bfloat16_ **__ll2bfloat16_rd** ( const long long int i )

Convert a signed 64-bit integer to a nv_bfloat16 in round-down mode.

Convert the signed 64-bit integer value i to a nv_bfloat16 floating-point value in round-down mode.

#### **Parameters**

**i** – **[in]** - long long int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

__host__ __device__ __tile_ __nv_bfloat16_ **__ll2bfloat16_rn** ( const long long int i )

Convert a signed 64-bit integer to a nv_bfloat16 in round-to-nearest-even mode.

Convert the signed 64-bit integer value i to a nv_bfloat16 floating-point value in round-tonearest-even mode.

#### **Parameters**

**i** – **[in]** - long long int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

__device_ __nv_bfloat16_ **__ll2bfloat16_ru** ( const long long int i )

Convert a signed 64-bit integer to a nv_bfloat16 in round-up mode.

Convert the signed 64-bit integer value i to a nv_bfloat16 floating-point value in round-up mode.

#### **Parameters**

**i** – **[in]** - long long int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

__device_ __nv_bfloat16_ **__ll2bfloat16_rz** ( const long long int i )

Convert a signed 64-bit integer to a nv_bfloat16 in round-towards-zero mode.

Convert the signed 64-bit integer value i to a nv_bfloat16 floating-point value in round-towardszero mode.

#### **Parameters**

**i** – **[in]** - long long int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

__host__ __device_ __nv_bfloat16_ **__low2bfloat16** ( const ___nv_bfloat162_ a )

Returns low 16 bits of nv_bfloat162 input.

Returns low 16 bits of nv_bfloat162 input a .

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

**Chapter 5. Bfloat16 Precision Intrinsics**

**192**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

nv_bfloat16

▶ Returns nv_bfloat16 which contains low 16 bits of the input a .

- __host__ __device_ __nv_bfloat162_ **__low2bfloat162** ( const ___nv_bfloat162_ a )

Extracts low 16 bits from nv_bfloat162 input.

Extracts low 16 bits from nv_bfloat162 input a and returns a new nv_bfloat162 number which has both halves equal to the extracted bits.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

   - The nv_bfloat162 with both halves equal to the low 16 bits of the input.

- __host__ __device__ float **__low2float** ( const ___nv_bfloat162_ a )

Converts low 16 bits of nv_bfloat162 to float and returns the result.

Converts low 16 bits of nv_bfloat162 input a to 32-bit floating-point number and returns the result.

#### **See also:**

___bfloat162float(__nv_bfloat16)_ for further details.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

float

   - The low 16 bits of a converted to float.

- __host__ __device_ __nv_bfloat162_ **__lowhigh2highlow** ( const ___nv_bfloat162_ a )

Swaps both halves of the nv_bfloat162 input.

Swaps both halves of the nv_bfloat162 input and returns a new nv_bfloat162 number with swapped halves.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

▶ a with its halves being swapped.

__host__ __device_ __nv_bfloat162_ **__lows2bfloat162** ( const ___nv_bfloat162_ a, const

___nv_bfloat162_ b )

Extracts low 16 bits from each of the two nv_bfloat162 inputs and combines into one nv_bfloat162 number.

Extracts low 16 bits from each of the two nv_bfloat162 inputs and combines into one nv_bfloat162 number. Low 16 bits from input a are stored in low 16 bits of the return value, low 16 bits from input b are stored in high 16 bits of the return value.

#### **Parameters**

**5.5. Bfloat16 Precision Conversion and Data Movement**

**193**

**CUDA Math API Reference Manual, Release 13.5**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat162

▶ The low 16 bits of a and of b .

__device_ __nv_bfloat162_ **__shfl_down_sync** ( const unsigned int mask, const ___nv_bfloat162_ var, const unsigned int delta, const int width = warpSize )

Exchange a variable between threads within a warp.

Copy from a thread with higher ID relative to the caller.

Calculates a source thread ID by adding delta to the caller’s thread ID. The value of var held by the resulting thread ID is returned: this has the effect of shifting var down the warp by delta threads. If the width is less than warpSize , then each subsection of the warp behaves as a separate entity with a starting logical thread ID of 0. Similarly to the ___shfl_up_sync()_ , the ID number of the source thread will not wrap around the value of width and the upper delta threads will remain unchanged. Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - nv_bfloat162. Is only being read.

- **delta** – **[in]** - unsigned int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 4-byte word referenced by var from the source thread ID as nv_bfloat162 .

__device_ __nv_bfloat16_ **__shfl_down_sync** ( const unsigned int mask, const ___nv_bfloat16_ var, const unsigned int delta, const int width = warpSize )

Exchange a variable between threads within a warp.

Copy from a thread with higher ID relative to the caller.

**Chapter 5. Bfloat16 Precision Intrinsics**

**194**

**CUDA Math API Reference Manual, Release 13.5**

Calculates a source thread ID by adding delta to the caller’s thread ID. The value of var held by the resulting thread ID is returned: this has the effect of shifting var down the warp by delta threads. If the width is less than warpSize , then each subsection of the warp behaves as a separate entity with a starting logical thread ID of 0. Similarly to the ___shfl_up_sync()_ , the ID number of the source thread will not wrap around the value of width and the upper delta threads will remain unchanged. Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - nv_bfloat16. Is only being read.

- **delta** – **[in]** - unsigned int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 2-byte word referenced by var from the source thread ID as nv_bfloat16 .

- __device_ __nv_bfloat162_ **__shfl_sync** ( const unsigned int mask, const ___nv_bfloat162_ var, const int srcLane, const int width = warpSize )

Exchange a variable between threads within a warp.

Direct copy from indexed thread.

Returns the value of var held by the thread whose ID is given by srcLane . If the width is less than warpSize , then each subsection of the warp behaves as a separate entity with a starting logical thread ID of 0. If srcLane is outside the range [0:width-1], the value returned corresponds to the value of var held by the srcLane modulo width (i.e. within the same subsection). width must have a value which is a power of 2; results are undefined if width is not a power of 2, or is a number greater than warpSize . Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

**5.5. Bfloat16 Precision Conversion and Data Movement**

**195**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

▶ **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - nv_bfloat162. Is only being read.

- **srcLane** – **[in]** - int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 4-byte word referenced by var from the source thread ID as nv_bfloat162 .

- __device_ __nv_bfloat16_ **__shfl_sync** ( const unsigned int mask, const ___nv_bfloat16_ var, const int srcLane, const int width = warpSize )

Exchange a variable between threads within a warp.

Direct copy from indexed thread.

Returns the value of var held by the thread whose ID is given by srcLane . If the width is less than warpSize , then each subsection of the warp behaves as a separate entity with a starting logical thread ID of 0. If srcLane is outside the range [0:width-1], the value returned corresponds to the value of var held by the srcLane modulo width (i.e. within the same subsection). width must have a value which is a power of 2; results are undefined if width is not a power of 2, or is a number greater than warpSize . Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - nv_bfloat16. Is only being read.

**Chapter 5. Bfloat16 Precision Intrinsics**

**196**

**CUDA Math API Reference Manual, Release 13.5**

- **srcLane** – **[in]** - int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 2-byte word referenced by var from the source thread ID as nv_bfloat16 .

- __device_ __nv_bfloat16_ **__shfl_up_sync** ( const unsigned int mask, const ___nv_bfloat16_ var, const unsigned int delta, const int width = warpSize )

Exchange a variable between threads within a warp.

Copy from a thread with lower ID relative to the caller.

Calculates a source thread ID by subtracting delta from the caller’s lane ID. The value of var held by the resulting lane ID is returned: in effect, var is shifted up the warp by delta threads. If the width is less than warpSize , then each subsection of the warp behaves as a separate entity with a starting logical thread ID of 0. The source thread index will not wrap around the value of width , so effectively the lower delta threads will be unchanged. width must have a value which is a power of 2; results are undefined if width is not a power of 2, or is a number greater than warpSize . Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - nv_bfloat16. Is only being read.

- **delta** – **[in]** - unsigned int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 2-byte word referenced by var from the source thread ID as nv_bfloat16 .

__device_ __nv_bfloat162_ **__shfl_up_sync** ( const unsigned int mask, const ___nv_bfloat162_ var,

const unsigned int delta, const int width = warpSize )

Exchange a variable between threads within a warp.

Copy from a thread with lower ID relative to the caller.

Calculates a source thread ID by subtracting delta from the caller’s lane ID. The value of var held by the resulting lane ID is returned: in effect, var is shifted up the warp by delta threads. If

**5.5. Bfloat16 Precision Conversion and Data Movement**

**197**

**CUDA Math API Reference Manual, Release 13.5**

the width is less than warpSize , then each subsection of the warp behaves as a separate entity with a starting logical thread ID of 0. The source thread index will not wrap around the value of width , so effectively the lower delta threads will be unchanged. width must have a value which is a power of 2; results are undefined if width is not a power of 2, or is a number greater than warpSize . Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - nv_bfloat162. Is only being read.

- **delta** – **[in]** - unsigned int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 4-byte word referenced by var from the source thread ID as nv_bfloat162 .

- __device_ __nv_bfloat16_ **__shfl_xor_sync** ( const unsigned int mask, const ___nv_bfloat16_ var, const int laneMask, const int width = warpSize )

Exchange a variable between threads within a warp.

Copy from a thread based on bitwise XOR of own thread ID.

Calculates a source thread ID by performing a bitwise XOR of the caller’s thread ID with laneMask: the value of var held by the resulting thread ID is returned. If the width is less than warpSize , then each group of width consecutive threads are able to access elements from earlier groups of threads, however if they attempt to access elements from later groups of threads their own value of var will be returned. This mode implements a butterfly addressing pattern such as is used in tree reduction and broadcast. Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

**Chapter 5. Bfloat16 Precision Intrinsics**

**198**

**CUDA Math API Reference Manual, Release 13.5**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - nv_bfloat16. Is only being read.

- **laneMask** – **[in]** - int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 2-byte word referenced by var from the source thread ID as nv_bfloat16 .

- __device_ __nv_bfloat162_ **__shfl_xor_sync** ( const unsigned int mask, const ___nv_bfloat162_ var, const int laneMask, const int width = warpSize )

Exchange a variable between threads within a warp.

Copy from a thread based on bitwise XOR of own thread ID.

Calculates a source thread ID by performing a bitwise XOR of the caller’s thread ID with laneMask: the value of var held by the resulting thread ID is returned. If the width is less than warpSize , then each group of width consecutive threads are able to access elements from earlier groups of threads, however if they attempt to access elements from later groups of threads their own value of var will be returned. This mode implements a butterfly addressing pattern such as is used in tree reduction and broadcast. Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - nv_bfloat162. Is only being read.

- **laneMask** – **[in]** - int. Is only being read.

- **width** – **[in]** - int. Is only being read.

**5.5. Bfloat16 Precision Conversion and Data Movement**

**199**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

Returns the 4-byte word referenced by var from the source thread ID as nv_bfloat162 .

- __device_ __nv_bfloat16_ **__short2bfloat16_rd** ( const short int i )

Convert a signed short integer to a nv_bfloat16 in round-down mode.

Convert the signed short integer value i to a nv_bfloat16 floating-point value in round-down mode.

#### **Parameters**

**i** – **[in]** - short int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

- __host__ __device__ __tile_ __nv_bfloat16_ **__short2bfloat16_rn** ( const short int i )

Convert a signed short integer to a nv_bfloat16 in round-to-nearest-even mode.

Convert the signed short integer value i to a nv_bfloat16 floating-point value in round-tonearest-even mode.

#### **Parameters**

**i** – **[in]** - short int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

__device_ __nv_bfloat16_ **__short2bfloat16_ru** ( const short int i )

Convert a signed short integer to a nv_bfloat16 in round-up mode.

Convert the signed short integer value i to a nv_bfloat16 floating-point value in round-up mode.

#### **Parameters**

**i** – **[in]** - short int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

__device_ __nv_bfloat16_ **__short2bfloat16_rz** ( const short int i )

Convert a signed short integer to a nv_bfloat16 in round-towards-zero mode.

Convert the signed short integer value i to a nv_bfloat16 floating-point value in round-towardszero mode.

#### **Parameters**

**i** – **[in]** - short int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

- __host__ __device__ __tile_ __nv_bfloat16_ **__short_as_bfloat16** ( const short int i ) Reinterprets bits in a signed short integer as a nv_bfloat16 .

Reinterprets the bits in the signed short integer i as a nv_bfloat16 floating-point number.

**Chapter 5. Bfloat16 Precision Intrinsics**

**200**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

**i** – **[in]** - short int. Is only being read.

#### **Returns**

nv_bfloat16

▶ The reinterpreted value.

__device__ void **__stcg** ( ___nv_bfloat16_ *const ptr, const ___nv_bfloat16_ value ) Generates a st.global.cg store instruction.

#### **Parameters**

- **ptr** – **[out]** - memory location

- **value** – **[in]** - the value to be stored

__device__ void **__stcg** ( ___nv_bfloat162_ *const ptr, const ___nv_bfloat162_ value )

Generates a st.global.cg store instruction.

#### **Parameters**

- **ptr** – **[out]** - memory location

- **value** – **[in]** - the value to be stored

__device__ void **__stcs** ( ___nv_bfloat16_ *const ptr, const ___nv_bfloat16_ value )

Generates a st.global.cs store instruction.

#### **Parameters**



<!-- Start of picture text -->
▶ ptr  –  [out]  - memory location<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ value  –  [in]  - the value to be stored<br><!-- End of picture text -->

__device__ void **__stcs** ( ___nv_bfloat162_ *const ptr, const ___nv_bfloat162_ value ) Generates a st.global.cs store instruction.

#### **Parameters**



<!-- Start of picture text -->
▶ ptr  –  [out]  - memory location<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ value  –  [in]  - the value to be stored<br><!-- End of picture text -->

__device__ void **__stwb** ( ___nv_bfloat16_ *const ptr, const ___nv_bfloat16_ value )

Generates a st.global.wb store instruction.

#### **Parameters**



<!-- Start of picture text -->
▶ ptr  –  [out]  - memory location<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ value  –  [in]  - the value to be stored<br><!-- End of picture text -->

__device__ void **__stwb** ( ___nv_bfloat162_ *const ptr, const ___nv_bfloat162_ value )

Generates a st.global.wb store instruction.

#### **Parameters**



<!-- Start of picture text -->
▶ ptr  –  [out]  - memory location<br><!-- End of picture text -->

**5.5. Bfloat16 Precision Conversion and Data Movement**

**201**

**CUDA Math API Reference Manual, Release 13.5**

- **value** – **[in]** - the value to be stored

__device__ void **__stwt** ( ___nv_bfloat162_ *const ptr, const ___nv_bfloat162_ value )

Generates a st.global.wt store instruction.

#### **Parameters**

- **ptr** – **[out]** - memory location

- **value** – **[in]** - the value to be stored

__device__ void **__stwt** ( ___nv_bfloat16_ *const ptr, const ___nv_bfloat16_ value )

Generates a st.global.wt store instruction.

#### **Parameters**

- **ptr** – **[out]** - memory location

- **value** – **[in]** - the value to be stored

__device_ __nv_bfloat16_ **__uint2bfloat16_rd** ( const unsigned int i )

Convert an unsigned integer to a nv_bfloat16 in round-down mode.

Convert the unsigned integer value i to a nv_bfloat16 floating-point value in round-down mode.

#### **Parameters**

**i** – **[in]** - unsigned int. Is only being read.

#### **Returns**

nv_bfloat16

- i converted to nv_bfloat16.

__host__ __device__ __tile_ __nv_bfloat16_ **__uint2bfloat16_rn** ( const unsigned int i )

Convert an unsigned integer to a nv_bfloat16 in round-to-nearest-even mode.

Convert the unsigned integer value i to a nv_bfloat16 floating-point value in round-to-nearesteven mode.

#### **Parameters**

**i** – **[in]** - unsigned int. Is only being read.

#### **Returns**

nv_bfloat16

- i converted to nv_bfloat16.

__device_ __nv_bfloat16_ **__uint2bfloat16_ru** ( const unsigned int i )

Convert an unsigned integer to a nv_bfloat16 in round-up mode.

Convert the unsigned integer value i to a nv_bfloat16 floating-point value in round-up mode.

#### **Parameters**

**i** – **[in]** - unsigned int. Is only being read.

#### **Returns**

nv_bfloat16

- i converted to nv_bfloat16.

**Chapter 5. Bfloat16 Precision Intrinsics**

**202**

**CUDA Math API Reference Manual, Release 13.5**

- __device_ __nv_bfloat16_ **__uint2bfloat16_rz** ( const unsigned int i )

Convert an unsigned integer to a nv_bfloat16 in round-towards-zero mode.

Convert the unsigned integer value i to a nv_bfloat16 floating-point value in round-towards-zero mode.

#### **Parameters**

**i** – **[in]** - unsigned int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

__device_ __nv_bfloat16_ **__ull2bfloat16_rd** ( const unsigned long long int i )

Convert an unsigned 64-bit integer to a nv_bfloat16 in round-down mode.

Convert the unsigned 64-bit integer value i to a nv_bfloat16 floating-point value in round-down mode.

#### **Parameters**

**i** – **[in]** - unsigned long long int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

__host__ __device__ __tile_ __nv_bfloat16_ **__ull2bfloat16_rn** ( const unsigned long long int i )

Convert an unsigned 64-bit integer to a nv_bfloat16 in round-to-nearest-even mode.

Convert the unsigned 64-bit integer value i to a nv_bfloat16 floating-point value in round-tonearest-even mode.

#### **Parameters**

**i** – **[in]** - unsigned long long int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

__device_ __nv_bfloat16_ **__ull2bfloat16_ru** ( const unsigned long long int i )

Convert an unsigned 64-bit integer to a nv_bfloat16 in round-up mode.

Convert the unsigned 64-bit integer value i to a nv_bfloat16 floating-point value in round-up mode.

#### **Parameters**

**i** – **[in]** - unsigned long long int. Is only being read.

#### **Returns**

nv_bfloat16

▶ i converted to nv_bfloat16.

__device_ __nv_bfloat16_ **__ull2bfloat16_rz** ( const unsigned long long int i )

Convert an unsigned 64-bit integer to a nv_bfloat16 in round-towards-zero mode.

Convert the unsigned 64-bit integer value i to a nv_bfloat16 floating-point value in roundtowards-zero mode.

#### **Parameters**

**i** – **[in]** - unsigned long long int. Is only being read.

**5.5. Bfloat16 Precision Conversion and Data Movement**

**203**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

nv_bfloat16

   - i converted to nv_bfloat16.

- __device_ __nv_bfloat16_ **__ushort2bfloat16_rd** ( const unsigned short int i )

Convert an unsigned short integer to a nv_bfloat16 in round-down mode.

Convert the unsigned short integer value i to a nv_bfloat16 floating-point value in round-down mode.

#### **Parameters**

**i** – **[in]** - unsigned short int. Is only being read.

#### **Returns**

nv_bfloat16

   - i converted to nv_bfloat16.

- __host__ __device__ __tile_ __nv_bfloat16_ **__ushort2bfloat16_rn** ( const unsigned short int i ) Convert an unsigned short integer to a nv_bfloat16 in round-to-nearest-even mode.

Convert the unsigned short integer value i to a nv_bfloat16 floating-point value in round-tonearest-even mode.

#### **Parameters**

**i** – **[in]** - unsigned short int. Is only being read.

#### **Returns**

nv_bfloat16

- i converted to nv_bfloat16.

__device_ __nv_bfloat16_ **__ushort2bfloat16_ru** ( const unsigned short int i )

Convert an unsigned short integer to a nv_bfloat16 in round-up mode.

Convert the unsigned short integer value i to a nv_bfloat16 floating-point value in round-up mode.

#### **Parameters**

**i** – **[in]** - unsigned short int. Is only being read.

#### **Returns**

nv_bfloat16

- i converted to nv_bfloat16.

__device_ __nv_bfloat16_ **__ushort2bfloat16_rz** ( const unsigned short int i )

Convert an unsigned short integer to a nv_bfloat16 in round-towards-zero mode.

Convert the unsigned short integer value i to a nv_bfloat16 floating-point value in roundtowards-zero mode.

#### **Parameters**

**i** – **[in]** - unsigned short int. Is only being read.

#### **Returns**

nv_bfloat16

- i converted to nv_bfloat16.

**Chapter 5. Bfloat16 Precision Intrinsics**

**204**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ __tile_ __nv_bfloat16_ **__ushort_as_bfloat16** ( const unsigned short int i ) Reinterprets bits in an unsigned short integer as a nv_bfloat16 .

Reinterprets the bits in the unsigned short integer i as a nv_bfloat16 floating-point number.

#### **Parameters**

**i** – **[in]** - unsigned short int. Is only being read.

#### **Returns**

nv_bfloat16

▶ The reinterpreted value.

- __host__ __device_ __nv_bfloat162_ **make_bfloat162** ( const ___nv_bfloat16_ x, const ___nv_bfloat16_ y ) Vector function, combines two nv_bfloat16 numbers into one nv_bfloat162 number.

Combines two input nv_bfloat16 numbers, x and y into one nv_bfloat162 number. Input x is stored in low 16 bits of the return value, input y is stored in high 16 bits of the return value.

#### **Parameters**

- **x** – **[in]** - nv_bfloat16. Is only being read.

- **y** – **[in]** - nv_bfloat16. Is only being read.

#### **Returns**

___nv_bfloat162_

▶ The ___nv_bfloat162_ vector with one half equal to x and the other to y .

## 5.6. Bfloat162 Arithmetic Functions

To use these functions, include the header file cuda_bf16.h in your program.

#### **Functions**

- **__host__ __device__ __nv_bfloat162** **___h2div_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector division in round-to-nearest-even mode.

- **__host__ __device__ __nv_bfloat162** **___habs2_ (const __nv_bfloat162 a)** Calculates the absolute value of both halves of the input nv_bfloat162 number and returns the result.

- **__host__ __device__ __nv_bfloat162** **___hadd2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector addition in round-to-nearest-even mode.

- **__host__ __device__ __nv_bfloat162** **___hadd2_rn_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector addition in round-to-nearest-even mode.

- **__host__ __device__ __nv_bfloat162** **___hadd2_sat_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector addition in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__device__ __nv_bfloat162** **___hcmadd_ (const __nv_bfloat162 a, const __nv_bfloat162 b, const __nv_bfloat162 c)** Performs fast complex multiply-accumulate.

**5.6. Bfloat162 Arithmetic Functions**

**205**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ __nv_bfloat162** **___hfma2_ (const __nv_bfloat162 a, const __nv_bfloat162 b, const __nv_bfloat162 c)** Performs nv_bfloat162 vector fused multiply-add in round-to-nearest-even mode.

- **__device__ __nv_bfloat162** **___hfma2_relu_ (const __nv_bfloat162 a, const __nv_bfloat162 b, const __nv_bfloat162 c)**

   - Performs nv_bfloat162 vector fused multiply-add in round-to-nearest-even mode with relu saturation.

- **__device__ __nv_bfloat162** **___hfma2_sat_ (const __nv_bfloat162 a, const __nv_bfloat162 b, const __nv_bfloat162 c)**

   - Performs nv_bfloat162 vector fused multiply-add in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__host__ __device__ __nv_bfloat162** **___hmul2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector multiplication in round-to-nearest-even mode.

- **__host__ __device__ __nv_bfloat162** **___hmul2_rn_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector multiplication in round-to-nearest-even mode.

- **__host__ __device__ __nv_bfloat162** **___hmul2_sat_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector multiplication in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__host__ __device__ __nv_bfloat162** **___hneg2_ (const __nv_bfloat162 a)** Negates both halves of the input nv_bfloat162 number and returns the result.

- **__host__ __device__ __nv_bfloat162** **___hsub2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector subtraction in round-to-nearest-even mode.

- **__host__ __device__ __nv_bfloat162** **___hsub2_rn_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector subtraction in round-to-nearest-even mode.

- **__host__ __device__ __nv_bfloat162** **___hsub2_sat_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector subtraction in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__device__ __nv_bfloat162** **_atomicAdd_ (__nv_bfloat162 *const address, const __nv_bfloat162 val)** Vector add val to the value stored at address in global or shared memory, and writes this value back to address .

- **__host__ __device__ __nv_bfloat162** **_operator*_ (const __nv_bfloat162 &lh, const __nv_bfloat162 &rh)** Performs packed nv_bfloat16 multiplication operation.

- **__host__ __device__ __nv_bfloat162 &** **_operator*=_ (__nv_bfloat162 &lh, const __nv_bfloat162 &rh)** Performs packed nv_bfloat16 compound assignment with multiplication operation.

- **__host__ __device__ __nv_bfloat162** **_operator+_ (const __nv_bfloat162 &lh, const __nv_bfloat162 &rh)** Performs packed nv_bfloat16 addition operation.

- **__host__ __device__ __nv_bfloat162** **_operator+_ (const __nv_bfloat162 &h)** Implements packed nv_bfloat16 unary plus operator, returns input value.

- **__host__ __device__ __nv_bfloat162** **_operator++_ (__nv_bfloat162 &h, const int ignored)** Performs packed nv_bfloat16 postfix increment operation.

- **__host__ __device__ __nv_bfloat162 &** **_operator++_ (__nv_bfloat162 &h)** Performs packed nv_bfloat16 prefix increment operation.

- **__host__ __device__ __nv_bfloat162 &** **_operator+=_ (__nv_bfloat162 &lh, const __nv_bfloat162 &rh)** Performs packed nv_bfloat16 compound assignment with addition operation.

**Chapter 5. Bfloat16 Precision Intrinsics**

**206**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __nv_bfloat162** **_operator-_ (const __nv_bfloat162 &h)** Implements packed nv_bfloat16 unary minus operator.

- **__host__ __device__ __nv_bfloat162** **_operator-_ (const __nv_bfloat162 &lh, const __nv_bfloat162 &rh)** Performs packed nv_bfloat16 subtraction operation.

- **__host__ __device__ __nv_bfloat162** **_operator–_ (__nv_bfloat162 &h, const int ignored)** Performs packed nv_bfloat16 postfix decrement operation.

- **__host__ __device__ __nv_bfloat162 &** **_operator–_ (__nv_bfloat162 &h)** Performs packed nv_bfloat16 prefix decrement operation.

- **__host__ __device__ __nv_bfloat162 &** **_operator-=_ (__nv_bfloat162 &lh, const __nv_bfloat162 &rh)** Performs packed nv_bfloat16 compound assignment with subtraction operation.

- **__host__ __device__ __nv_bfloat162** **_operator/_ (const __nv_bfloat162 &lh, const __nv_bfloat162 &rh)** Performs packed nv_bfloat16 division operation.

- **__host__ __device__ __nv_bfloat162 &** **_operator/=_ (__nv_bfloat162 &lh, const __nv_bfloat162 &rh)** Performs packed nv_bfloat16 compound assignment with division operation.

### 5.6.1. Functions

- __host__ __device_ __nv_bfloat162_ **__h2div** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector division in round-to-nearest-even mode.

Divides nv_bfloat162 input vector a by input vector b in round-to-nearest-even mode.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

   - The elementwise division of a with b .

- __host__ __device_ __nv_bfloat162_ **__habs2** ( const ___nv_bfloat162_ a )

Calculates the absolute value of both halves of the input nv_bfloat162 number and returns the result.

Calculates the absolute value of both halves of the input nv_bfloat162 number and returns the result.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

bfloat2

▶ Returns a with the absolute value of both halves.

- __host__ __device_ __nv_bfloat162_ **__hadd2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector addition in round-to-nearest-even mode.

Performs nv_bfloat162 vector add of inputs a and b , in round-to-nearest-even mode.

**5.6. Bfloat162 Arithmetic Functions**

**207**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat162

- The sum of vectors a and b .

__host__ __device_ __nv_bfloat162_ **__hadd2_rn** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector addition in round-to-nearest-even mode.

Performs nv_bfloat162 vector add of inputs a and b , in round-to-nearest-even mode. Prevents floating-point contractions of mul+add into fma.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat162

▶ The sum of vectors a and b .

__host__ __device_ __nv_bfloat162_ **__hadd2_sat** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector addition in round-to-nearest-even mode, with saturation to [0.0, 1.0].

Performs nv_bfloat162 vector add of inputs a and b , in round-to-nearest-even mode, and clamps the results to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat162

- The sum of a and b , with respect to saturation.

__device_ __nv_bfloat162_ **__hcmadd** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b, const ___nv_bfloat162_ c )

Performs fast complex multiply-accumulate.

Interprets vector nv_bfloat162 input pairs a , b , and c as complex numbers in nv_bfloat16 precision and performs complex multiply-accumulate operation: a*b + c

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

- **c** – **[in]** - nv_bfloat162. Is only being read.

**Chapter 5. Bfloat16 Precision Intrinsics**

**208**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

nv_bfloat162

   - The result of complex multiply-accumulate operation on complex numbers a , b , and c

- __device_ __nv_bfloat162_ **__hfma2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b, const ___nv_bfloat162_ c )

Performs nv_bfloat162 vector fused multiply-add in round-to-nearest-even mode.

Performs nv_bfloat162 vector multiply on inputs a and b , then performs a nv_bfloat162 vector add of the result with c , rounding the result once in round-to-nearest-even mode.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

- **c** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

▶ The result of elementwise fused multiply-add operation on vectors a , b , and c .

__device_ __nv_bfloat162_ **__hfma2_relu** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b, const ___nv_bfloat162_ c )

Performs nv_bfloat162 vector fused multiply-add in round-to-nearest-even mode with relu saturation.

Performs nv_bfloat162 vector multiply on inputs a and b , then performs a nv_bfloat162 vector add of the result with c , rounding the result once in round-to-nearest-even mode. Then negative result is clamped to 0. NaN result is converted to canonical NaN.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

- **c** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

   - The result of elementwise fused multiply-add operation on vectors a , b , and c with relu saturation.

- __device_ __nv_bfloat162_ **__hfma2_sat** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b, const ___nv_bfloat162_ c )

Performs nv_bfloat162 vector fused multiply-add in round-to-nearest-even mode, with saturation to [0.0, 1.0].

Performs nv_bfloat162 vector multiply on inputs a and b , then performs a nv_bfloat162 vector add of the result with c , rounding the result once in round-to-nearest-even mode, and clamps the results to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**

**5.6. Bfloat162 Arithmetic Functions**

**209**

**CUDA Math API Reference Manual, Release 13.5**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

- **c** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

   - The result of elementwise fused multiply-add operation on vectors a , b , and c , with respect to saturation.

- __host__ __device_ __nv_bfloat162_ **__hmul2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector multiplication in round-to-nearest-even mode.

Performs nv_bfloat162 vector multiplication of inputs a and b , in round-to-nearest-even mode.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

   - The result of elementwise multiplying the vectors a and b .

- __host__ __device_ __nv_bfloat162_ **__hmul2_rn** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector multiplication in round-to-nearest-even mode.

Performs nv_bfloat162 vector multiplication of inputs a and b , in round-to-nearest-even mode. Prevents floating-point contractions of mul+add or sub into fma.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

   - The result of elementwise multiplying the vectors a and b .

- __host__ __device_ __nv_bfloat162_ **__hmul2_sat** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector multiplication in round-to-nearest-even mode, with saturation to [0.0, 1.0].

Performs nv_bfloat162 vector multiplication of inputs a and b , in round-to-nearest-even mode, and clamps the results to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

- The result of elementwise multiplication of vectors a and b , with respect to saturation.

**Chapter 5. Bfloat16 Precision Intrinsics**

**210**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device_ __nv_bfloat162_ **__hneg2** ( const ___nv_bfloat162_ a ) Negates both halves of the input nv_bfloat162 number and returns the result.

Negates both halves of the input nv_bfloat162 number a and returns the result.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

▶ Returns a with both halves negated.

__host__ __device_ __nv_bfloat162_ **__hsub2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector subtraction in round-to-nearest-even mode.

Subtracts nv_bfloat162 input vector b from input vector a in round-to-nearest-even mode.

#### **Parameters**

▶ **a** – **[in]** - nv_bfloat162. Is only being read.

▶ **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

▶ The subtraction of vector b from a .

__host__ __device_ __nv_bfloat162_ **__hsub2_rn** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector subtraction in round-to-nearest-even mode.

Subtracts nv_bfloat162 input vector b from input vector a in round-to-nearest-even mode. Prevents floating-point contractions of mul+sub into fma.

#### **Parameters**

▶ **a** – **[in]** - nv_bfloat162. Is only being read.

▶ **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

▶ The subtraction of vector b from a .

__host__ __device_ __nv_bfloat162_ **__hsub2_sat** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector subtraction in round-to-nearest-even mode, with saturation to [0.0, 1.0].

Subtracts nv_bfloat162 input vector b from input vector a in round-to-nearest-even mode, and clamps the results to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**

▶ **a** – **[in]** - nv_bfloat162. Is only being read. ▶ **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

**5.6. Bfloat162 Arithmetic Functions**

**211**

**CUDA Math API Reference Manual, Release 13.5**

- The subtraction of vector b from a , with respect to saturation.

__device_ __nv_bfloat162_ **atomicAdd** ( ___nv_bfloat162_ *const address, const ___nv_bfloat162_ val ) Vector add val to the value stored at address in global or shared memory, and writes this value back to address .

The atomicity of the add operation is guaranteed separately for each of the two nv_bfloat16 elements; the entire ___nv_bfloat162_ is not guaranteed to be atomic as a single 32-bit access.

The location of address must be in global or shared memory. This operation has undefined behavior otherwise. This operation is natively supported by devices of compute capability 9.x and higher, older devices use emulation path.

**Note:** For more details about this function, see the Atomic Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **address** – **[in]** - __nv_bfloat162*. An address in global or shared memory.

▶ **val** – **[in]** - ___nv_bfloat162_ . The value to be added.

#### **Returns**

___nv_bfloat162_

- The old value read from address .

__host__ __device_ __nv_bfloat162_ **operator*** ( const ___nv_bfloat162_ &lh, const ___nv_bfloat162_ &rh )

Performs packed nv_bfloat16 multiplication operation.

See also ___hmul2(__nv_bfloat162, __nv_bfloat162)_

__host__ __device_ __nv_bfloat162_ & **operator*=** ( ___nv_bfloat162_ &lh, const ___nv_bfloat162_ &rh ) Performs packed nv_bfloat16 compound assignment with multiplication operation.

__host__ __device_ __nv_bfloat162_ **operator+** ( const ___nv_bfloat162_ &lh, const ___nv_bfloat162_ &rh )

Performs packed nv_bfloat16 addition operation.

See also ___hadd2(__nv_bfloat162, __nv_bfloat162)_

__host__ __device_ __nv_bfloat162_ **operator+** ( const ___nv_bfloat162_ &h )

Implements packed nv_bfloat16 unary plus operator, returns input value.

- __host__ __device_ __nv_bfloat162_ **operator++** ( ___nv_bfloat162_ &h, const int ignored ) Performs packed nv_bfloat16 postfix increment operation.

__host__ __device_ __nv_bfloat162_ & **operator++** ( ___nv_bfloat162_ &h )

Performs packed nv_bfloat16 prefix increment operation.

- __host__ __device_ __nv_bfloat162_ & **operator+=** ( ___nv_bfloat162_ &lh, const ___nv_bfloat162_ &rh ) Performs packed nv_bfloat16 compound assignment with addition operation.

__host__ __device_ __nv_bfloat162_ **operator-** ( const ___nv_bfloat162_ &h )

Implements packed nv_bfloat16 unary minus operator.

See also ___hneg2(__nv_bfloat162)_

**Chapter 5. Bfloat16 Precision Intrinsics**

**212**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device_ __nv_bfloat162_ **operator-** ( const ___nv_bfloat162_ &lh, const ___nv_bfloat162_ &rh )

Performs packed nv_bfloat16 subtraction operation.

See also ___hsub2(__nv_bfloat162, __nv_bfloat162)_

- __host__ __device_ __nv_bfloat162_ **operator--** ( ___nv_bfloat162_ &h, const int ignored ) Performs packed nv_bfloat16 postfix decrement operation.

- __host__ __device_ __nv_bfloat162_ & **operator--** ( ___nv_bfloat162_ &h ) Performs packed nv_bfloat16 prefix decrement operation.

- __host__ __device_ __nv_bfloat162_ & **operator-=** ( ___nv_bfloat162_ &lh, const ___nv_bfloat162_ &rh ) Performs packed nv_bfloat16 compound assignment with subtraction operation.

- __host__ __device_ __nv_bfloat162_ **operator∕** ( const ___nv_bfloat162_ &lh, const ___nv_bfloat162_ &rh )

Performs packed nv_bfloat16 division operation.

See also ___h2div(__nv_bfloat162, __nv_bfloat162)_

- __host__ __device_ __nv_bfloat162_ & **operator∕=** ( ___nv_bfloat162_ &lh, const ___nv_bfloat162_ &rh ) Performs packed nv_bfloat16 compound assignment with division operation.

## 5.7. Bfloat162 Comparison Functions

To use these functions, include the header file cuda_bf16.h in your program.

#### **Functions**

- **__host__ __device__ bool** **___hbeq2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector if-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbequ2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered if-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbge2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector greater-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbgeu2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered greater-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbgt2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector greater-than comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbgtu2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered greater-than comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

**5.7. Bfloat162 Comparison Functions**

**213**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ bool** **___hble2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector less-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbleu2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered less-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hblt2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector less-than comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbltu2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered less-than comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbne2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector not-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbneu2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered not-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

- **__host__ __device__ __nv_bfloat162** **___heq2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector if-equal comparison.

- **__host__ __device__ unsigned int** **___heq2_mask_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector if-equal comparison.

- **__host__ __device__ __nv_bfloat162** **___hequ2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered if-equal comparison.

- **__host__ __device__ unsigned int** **___hequ2_mask_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered if-equal comparison.

- **__host__ __device__ __nv_bfloat162** **___hge2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector greater-equal comparison.

- **__host__ __device__ unsigned int** **___hge2_mask_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector greater-equal comparison.

- **__host__ __device__ __nv_bfloat162** **___hgeu2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered greater-equal comparison.

- **__host__ __device__ unsigned int** **___hgeu2_mask_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered greater-equal comparison.

- **__host__ __device__ __nv_bfloat162** **___hgt2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector greater-than comparison.

- **__host__ __device__ unsigned int** **___hgt2_mask_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector greater-than comparison.

- **__host__ __device__ __nv_bfloat162** **___hgtu2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered greater-than comparison.

- **__host__ __device__ unsigned int** **___hgtu2_mask_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered greater-than comparison.

- **__host__ __device__ __nv_bfloat162** **___hisnan2_ (const __nv_bfloat162 a)** Determine whether nv_bfloat162 argument is a NaN.

**Chapter 5. Bfloat16 Precision Intrinsics**

**214**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __nv_bfloat162** **___hle2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector less-equal comparison.

- **__host__ __device__ unsigned int** **___hle2_mask_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector less-equal comparison.

- **__host__ __device__ __nv_bfloat162** **___hleu2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered less-equal comparison.

- **__host__ __device__ unsigned int** **___hleu2_mask_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered less-equal comparison.

- **__host__ __device__ __nv_bfloat162** **___hlt2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector less-than comparison.

- **__host__ __device__ unsigned int** **___hlt2_mask_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector less-than comparison.

- **__host__ __device__ __nv_bfloat162** **___hltu2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered less-than comparison.

- **__host__ __device__ unsigned int** **___hltu2_mask_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered less-than comparison.

- **__host__ __device__ __nv_bfloat162** **___hmax2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Calculates nv_bfloat162 vector maximum of two inputs.

- **__host__ __device__ __nv_bfloat162** **___hmax2_nan_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Calculates nv_bfloat162 vector maximum of two inputs, NaNs pass through.

- **__host__ __device__ __nv_bfloat162** **___hmin2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Calculates nv_bfloat162 vector minimum of two inputs.

- **__host__ __device__ __nv_bfloat162** **___hmin2_nan_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Calculates nv_bfloat162 vector minimum of two inputs, NaNs pass through.

- **__host__ __device__ __nv_bfloat162** **___hne2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector not-equal comparison.

- **__host__ __device__ unsigned int** **___hne2_mask_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector not-equal comparison.

- **__host__ __device__ __nv_bfloat162** **___hneu2_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered not-equal comparison.

- **__host__ __device__ unsigned int** **___hneu2_mask_ (const __nv_bfloat162 a, const __nv_bfloat162 b)** Performs nv_bfloat162 vector unordered not-equal comparison.

- **__host__ __device__ bool** **_operator!=_ (const __nv_bfloat162 &lh, const __nv_bfloat162 &rh)** Performs packed nv_bfloat16 unordered compare not-equal operation.

- **__host__ __device__ bool** **_operator<_ (const __nv_bfloat162 &lh, const __nv_bfloat162 &rh)** Performs packed nv_bfloat16 ordered less-than compare operation.

- **__host__ __device__ bool** **_operator<=_ (const __nv_bfloat162 &lh, const __nv_bfloat162 &rh)** Performs packed nv_bfloat16 ordered less-or-equal compare operation.

- **__host__ __device__ bool** **_operator==_ (const __nv_bfloat162 &lh, const __nv_bfloat162 &rh)** Performs packed nv_bfloat16 ordered compare equal operation.

- **__host__ __device__ bool** **_operator>_ (const __nv_bfloat162 &lh, const __nv_bfloat162 &rh)** Performs packed nv_bfloat16 ordered greater-than compare operation.

**5.7. Bfloat162 Comparison Functions**

**215**

**CUDA Math API Reference Manual, Release 13.5**

**__host__ __device__ bool** **_operator>=_ (const __nv_bfloat162 &lh, const __nv_bfloat162 &rh)** Performs packed nv_bfloat16 ordered greater-or-equal compare operation.

### 5.7.1. Functions

__host__ __device__ bool **__hbeq2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector if-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

Performs nv_bfloat162 vector if-equal comparison of inputs a and b . The bool result is set to true only if both nv_bfloat16 if-equal comparisons evaluate to true, or false otherwise. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

bool

- true if both nv_bfloat16 results of if-equal comparison of vectors a and b are true;

- false otherwise.

__host__ __device__ bool **__hbequ2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector unordered if-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

Performs nv_bfloat162 vector if-equal comparison of inputs a and b . The bool result is set to true only if both nv_bfloat16 if-equal comparisons evaluate to true, or false otherwise. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

bool

- true if both nv_bfloat16 results of unordered if-equal comparison of vectors a and b are true;

- false otherwise.

__host__ __device__ bool **__hbge2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector greater-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

Performs nv_bfloat162 vector greater-equal comparison of inputs a and b . The bool result is set to true only if both nv_bfloat16 greater-equal comparisons evaluate to true, or false otherwise. NaN inputs generate false results.

**Chapter 5. Bfloat16 Precision Intrinsics**

**216**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

bool

- true if both nv_bfloat16 results of greater-equal comparison of vectors a and b are true;

- false otherwise.

__host__ __device__ bool **__hbgeu2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector unordered greater-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

Performs nv_bfloat162 vector greater-equal comparison of inputs a and b . The bool result is set to true only if both nv_bfloat16 greater-equal comparisons evaluate to true, or false otherwise. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

bool

- true if both nv_bfloat16 results of unordered greater-equal comparison of vectors a and b are true;

- false otherwise.

__host__ __device__ bool **__hbgt2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector greater-than comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

Performs nv_bfloat162 vector greater-than comparison of inputs a and b . The bool result is set to true only if both nv_bfloat16 greater-than comparisons evaluate to true, or false otherwise. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

bool

   - true if both nv_bfloat16 results of greater-than comparison of vectors a and b are true;

   - false otherwise.

- __host__ __device__ bool **__hbgtu2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector unordered greater-than comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

**5.7. Bfloat162 Comparison Functions**

**217**

**CUDA Math API Reference Manual, Release 13.5**

Performs nv_bfloat162 vector greater-than comparison of inputs a and b . The bool result is set to true only if both nv_bfloat16 greater-than comparisons evaluate to true, or false otherwise. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

bool

- true if both nv_bfloat16 results of unordered greater-than comparison of vectors a and b are true;

- false otherwise.

__host__ __device__ bool **__hble2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector less-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

Performs nv_bfloat162 vector less-equal comparison of inputs a and b . The bool result is set to true only if both nv_bfloat16 less-equal comparisons evaluate to true, or false otherwise. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

bool

- true if both nv_bfloat16 results of less-equal comparison of vectors a and b are true;

- false otherwise.

__host__ __device__ bool **__hbleu2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector unordered less-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

Performs nv_bfloat162 vector less-equal comparison of inputs a and b . The bool result is set to true only if both nv_bfloat16 less-equal comparisons evaluate to true, or false otherwise. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

bool

- true if both nv_bfloat16 results of unordered less-equal comparison of vectors a and b are true;

- false otherwise.

**Chapter 5. Bfloat16 Precision Intrinsics**

**218**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ bool **__hblt2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector less-than comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

Performs nv_bfloat162 vector less-than comparison of inputs a and b . The bool result is set to true only if both nv_bfloat16 less-than comparisons evaluate to true, or false otherwise. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

bool

- true if both nv_bfloat16 results of less-than comparison of vectors a and b are true;

- false otherwise.

__host__ __device__ bool **__hbltu2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector unordered less-than comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

Performs nv_bfloat162 vector less-than comparison of inputs a and b . The bool result is set to true only if both nv_bfloat16 less-than comparisons evaluate to true, or false otherwise. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

- true if both nv_bfloat16 results of unordered less-than comparison of vectors a and b are true;

- false otherwise.

__host__ __device__ bool **__hbne2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector not-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

Performs nv_bfloat162 vector not-equal comparison of inputs a and b . The bool result is set to true only if both nv_bfloat16 not-equal comparisons evaluate to true, or false otherwise. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

bool

**5.7. Bfloat162 Comparison Functions**

**219**

**CUDA Math API Reference Manual, Release 13.5**

   - true if both nv_bfloat16 results of not-equal comparison of vectors a and b are true,

   - false otherwise.

- __host__ __device__ bool **__hbneu2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector unordered not-equal comparison and returns boolean true if both nv_bfloat16 results are true, boolean false otherwise.

Performs nv_bfloat162 vector not-equal comparison of inputs a and b . The bool result is set to true only if both nv_bfloat16 not-equal comparisons evaluate to true, or false otherwise. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

bool

   - true if both nv_bfloat16 results of unordered not-equal comparison of vectors a and b are true;

   - false otherwise.

- __host__ __device_ __nv_bfloat162_ **__heq2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector if-equal comparison.

Performs nv_bfloat162 vector if-equal comparison of inputs a and b . The corresponding nv_bfloat16 results are set to 1.0 for true, or 0.0 for false. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat162

   - The vector result of if-equal comparison of vectors a and b .

- __host__ __device__ unsigned int **__heq2_mask** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector if-equal comparison.

Performs nv_bfloat162 vector if-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate false results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

unsigned int

- The vector mask result of if-equal comparison of vectors a and b .

**Chapter 5. Bfloat16 Precision Intrinsics**

**220**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device_ __nv_bfloat162_ **__hequ2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector unordered if-equal comparison.

Performs nv_bfloat162 vector if-equal comparison of inputs a and b . The corresponding nv_bfloat16 results are set to 1.0 for true, or 0.0 for false. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat162

   - The vector result of unordered if-equal comparison of vectors a and b .

- __host__ __device__ unsigned int **__hequ2_mask** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector unordered if-equal comparison.

Performs nv_bfloat162 vector if-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate true results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

#### unsigned int

   - The vector mask result of unordered if-equal comparison of vectors a and b .

- __host__ __device_ __nv_bfloat162_ **__hge2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector greater-equal comparison.

Performs nv_bfloat162 vector greater-equal comparison of inputs a and b . The corresponding nv_bfloat16 results are set to 1.0 for true, or 0.0 for false. NaN inputs generate false results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat162

   - The vector result of greater-equal comparison of vectors a and b .

- __host__ __device__ unsigned int **__hge2_mask** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector greater-equal comparison.

Performs nv_bfloat162 vector greater-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate false results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

**5.7. Bfloat162 Comparison Functions**

**221**

**CUDA Math API Reference Manual, Release 13.5**

▶ **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

unsigned int

   - The vector mask result of greater-equal comparison of vectors a and b .

- __host__ __device_ __nv_bfloat162_ **__hgeu2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector unordered greater-equal comparison.

Performs nv_bfloat162 vector greater-equal comparison of inputs a and b . The corresponding nv_bfloat16 results are set to 1.0 for true, or 0.0 for false. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

   - The nv_bfloat162 vector result of unordered greater-equal comparison of vectors a and b .

- __host__ __device__ unsigned int **__hgeu2_mask** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector unordered greater-equal comparison.

Performs nv_bfloat162 vector greater-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

unsigned int

   - The vector mask result of unordered greater-equal comparison of vectors a and b .

- __host__ __device_ __nv_bfloat162_ **__hgt2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector greater-than comparison.

Performs nv_bfloat162 vector greater-than comparison of inputs a and b . The corresponding nv_bfloat16 results are set to 1.0 for true, or 0.0 for false. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

- The vector result of greater-than comparison of vectors a and b .

**Chapter 5. Bfloat16 Precision Intrinsics**

**222**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ unsigned int **__hgt2_mask** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector greater-than comparison.

Performs nv_bfloat162 vector greater-than comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

unsigned int

   - The vector mask result of greater-than comparison of vectors a and b .

- __host__ __device_ __nv_bfloat162_ **__hgtu2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b )

Performs nv_bfloat162 vector unordered greater-than comparison.

Performs nv_bfloat162 vector greater-than comparison of inputs a and b . The corresponding nv_bfloat16 results are set to 1.0 for true, or 0.0 for false. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat162

- The nv_bfloat162 vector result of unordered greater-than comparison of vectors a and b .

__host__ __device__ unsigned int **__hgtu2_mask** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector unordered greater-than comparison.

Performs nv_bfloat162 vector greater-than comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

unsigned int

- The vector mask result of unordered greater-than comparison of vectors a and b .

__host__ __device_ __nv_bfloat162_ **__hisnan2** ( const ___nv_bfloat162_ a )

Determine whether nv_bfloat162 argument is a NaN.

Determine whether each nv_bfloat16 of input nv_bfloat162 number a is a NaN.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

**5.7. Bfloat162 Comparison Functions**

**223**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

nv_bfloat162

   - The nv_bfloat162 with the corresponding nv_bfloat16 results set to 1.0 for NaN, 0.0 otherwise.

- __host__ __device_ __nv_bfloat162_ **__hle2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector less-equal comparison.

Performs nv_bfloat162 vector less-equal comparison of inputs a and b . The corresponding nv_bfloat16 results are set to 1.0 for true, or 0.0 for false. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat162

   - The nv_bfloat162 result of less-equal comparison of vectors a and b .

- __host__ __device__ unsigned int **__hle2_mask** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector less-equal comparison.

Performs nv_bfloat162 vector less-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate false results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

unsigned int

   - The vector mask result of less-equal comparison of vectors a and b .

- __host__ __device_ __nv_bfloat162_ **__hleu2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector unordered less-equal comparison.

Performs nv_bfloat162 vector less-equal comparison of inputs a and b . The corresponding nv_bfloat16 results are set to 1.0 for true, or 0.0 for false. NaN inputs generate true results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat162

   - The vector result of unordered less-equal comparison of vectors a and b .

- __host__ __device__ unsigned int **__hleu2_mask** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector unordered less-equal comparison.

Performs nv_bfloat162 vector less-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate true results.

**Chapter 5. Bfloat16 Precision Intrinsics**

**224**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

unsigned int

- The vector mask result of unordered less-equal comparison of vectors a and b .

__host__ __device_ __nv_bfloat162_ **__hlt2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector less-than comparison.

Performs nv_bfloat162 vector less-than comparison of inputs a and b . The corresponding nv_bfloat16 results are set to 1.0 for true, or 0.0 for false. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat162

   - The nv_bfloat162 vector result of less-than comparison of vectors a and b .

- __host__ __device__ unsigned int **__hlt2_mask** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector less-than comparison.

Performs nv_bfloat162 vector less-than comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate false results.

#### **Parameters**

▶ **a** – **[in]** - nv_bfloat162. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

unsigned int

   - The vector mask result of less-than comparison of vectors a and b .

- __host__ __device_ __nv_bfloat162_ **__hltu2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector unordered less-than comparison.

Performs nv_bfloat162 vector less-than comparison of inputs a and b . The corresponding nv_bfloat16 results are set to 1.0 for true, or 0.0 for false. NaN inputs generate true results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat162

- The vector result of unordered less-than comparison of vectors a and b .

**5.7. Bfloat162 Comparison Functions**

**225**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ unsigned int **__hltu2_mask** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector unordered less-than comparison.

Performs nv_bfloat162 vector less-than comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

unsigned int

   - The vector mask result of unordered less-than comparison of vectors a and b .

- __host__ __device_ __nv_bfloat162_ **__hmax2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Calculates nv_bfloat162 vector maximum of two inputs.

Calculates nv_bfloat162 vector max( a , b ). Elementwise nv_bfloat16 operation is defined as ( a > b ) ? a : b .

- If either of inputs is NaN, the other input is returned.

- If both inputs are NaNs, then canonical NaN is returned.

- If values of both inputs are 0.0, then +0.0 > -0.0

- The result of elementwise maximum of vectors a and b

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

- __host__ __device_ __nv_bfloat162_ **__hmax2_nan** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Calculates nv_bfloat162 vector maximum of two inputs, NaNs pass through.

Calculates nv_bfloat162 vector max( a , b ). Elementwise nv_bfloat16 operation is defined as ( a > b ) ? a : b .

- If either of inputs is NaN, then canonical NaN is returned.

- If values of both inputs are 0.0, then +0.0 > -0.0

- The result of elementwise maximum of vectors a and b , with NaNs pass through

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

**Chapter 5. Bfloat16 Precision Intrinsics**

**226**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device_ __nv_bfloat162_ **__hmin2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Calculates nv_bfloat162 vector minimum of two inputs.

   - Calculates nv_bfloat162 vector min( a , b ). Elementwise nv_bfloat16 operation is defined as ( a < b ) ? a : b .

   - If either of inputs is NaN, the other input is returned.

   - If both inputs are NaNs, then canonical NaN is returned.

   - If values of both inputs are 0.0, then +0.0 > -0.0

   - The result of elementwise minimum of vectors a and b

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

- __host__ __device_ __nv_bfloat162_ **__hmin2_nan** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Calculates nv_bfloat162 vector minimum of two inputs, NaNs pass through.

   - Calculates nv_bfloat162 vector min( a , b ). Elementwise nv_bfloat16 operation is defined as ( a < b ) ? a : b .

   - If either of inputs is NaN, then canonical NaN is returned.

   - If values of both inputs are 0.0, then +0.0 > -0.0

   - The result of elementwise minimum of vectors a and b , with NaNs pass through

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

- __host__ __device_ __nv_bfloat162_ **__hne2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector not-equal comparison.

Performs nv_bfloat162 vector not-equal comparison of inputs a and b . The corresponding nv_bfloat16 results are set to 1.0 for true, or 0.0 for false. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.

- **b** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

- The vector result of not-equal comparison of vectors a and b .

**5.7. Bfloat162 Comparison Functions**

**227**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ unsigned int **__hne2_mask** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector not-equal comparison.

Performs nv_bfloat162 vector not-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

unsigned int

   - The vector mask result of not-equal comparison of vectors a and b .

- __host__ __device_ __nv_bfloat162_ **__hneu2** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector unordered not-equal comparison.

Performs nv_bfloat162 vector not-equal comparison of inputs a and b . The corresponding nv_bfloat16 results are set to 1.0 for true, or 0.0 for false. NaN inputs generate true results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

nv_bfloat162

   - The vector result of unordered not-equal comparison of vectors a and b .

- __host__ __device__ unsigned int **__hneu2_mask** ( const ___nv_bfloat162_ a, const ___nv_bfloat162_ b ) Performs nv_bfloat162 vector unordered not-equal comparison.

Performs nv_bfloat162 vector not-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - nv_bfloat162. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - nv_bfloat162. Is only being read.<br><!-- End of picture text -->

#### **Returns**

unsigned int

   - The vector mask result of unordered not-equal comparison of vectors a and b .

- __host__ __device__ bool **operator!=** ( const ___nv_bfloat162_ &lh, const ___nv_bfloat162_ &rh ) Performs packed nv_bfloat16 unordered compare not-equal operation.

See also ___hbneu2(__nv_bfloat162, __nv_bfloat162)_

- __host__ __device__ bool **operator<** ( const ___nv_bfloat162_ &lh, const ___nv_bfloat162_ &rh ) Performs packed nv_bfloat16 ordered less-than compare operation.

See also ___hblt2(__nv_bfloat162, __nv_bfloat162)_

**Chapter 5. Bfloat16 Precision Intrinsics**

**228**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ bool **operator<=** ( const ___nv_bfloat162_ &lh, const ___nv_bfloat162_ &rh ) Performs packed nv_bfloat16 ordered less-or-equal compare operation. See also ___hble2(__nv_bfloat162, __nv_bfloat162)_

- __host__ __device__ bool **operator==** ( const ___nv_bfloat162_ &lh, const ___nv_bfloat162_ &rh ) Performs packed nv_bfloat16 ordered compare equal operation. See also ___hbeq2(__nv_bfloat162, __nv_bfloat162)_

- __host__ __device__ bool **operator>** ( const ___nv_bfloat162_ &lh, const ___nv_bfloat162_ &rh ) Performs packed nv_bfloat16 ordered greater-than compare operation. See also ___hbgt2(__nv_bfloat162, __nv_bfloat162)_

- __host__ __device__ bool **operator>=** ( const ___nv_bfloat162_ &lh, const ___nv_bfloat162_ &rh ) Performs packed nv_bfloat16 ordered greater-or-equal compare operation. See also ___hbge2(__nv_bfloat162, __nv_bfloat162)_

## 5.8. Bfloat162 Math Functions

To use these functions, include the header file cuda_bf16.h in your program.

#### **Functions**

- **__device__ __nv_bfloat162** **_h2ceil_ (const __nv_bfloat162 h)** Calculate nv_bfloat162 vector ceiling of the input argument.

- **__device__ __nv_bfloat162** **_h2cos_ (const __nv_bfloat162 a)** Calculates nv_bfloat162 vector cosine in round-to-nearest-even mode.

- **__device__ __nv_bfloat162** **_h2exp_ (const __nv_bfloat162 a)** Calculates nv_bfloat162 vector exponential function in round-to-nearest-even mode.

- **__device__ __nv_bfloat162** **_h2exp10_ (const __nv_bfloat162 a)** Calculates nv_bfloat162 vector decimal exponential function in round-to-nearest-even mode.

- **__device__ __nv_bfloat162** **_h2exp2_ (const __nv_bfloat162 a)** Calculates nv_bfloat162 vector binary exponential function in round-to-nearest-even mode.

- **__device__ __nv_bfloat162** **_h2floor_ (const __nv_bfloat162 h)** Calculate the largest integer less than or equal to h .

- **__device__ __nv_bfloat162** **_h2log_ (const __nv_bfloat162 a)** Calculates nv_bfloat162 vector natural logarithm in round-to-nearest-even mode.

- **__device__ __nv_bfloat162** **_h2log10_ (const __nv_bfloat162 a)** Calculates nv_bfloat162 vector decimal logarithm in round-to-nearest-even mode.

- **__device__ __nv_bfloat162** **_h2log2_ (const __nv_bfloat162 a)** Calculates nv_bfloat162 vector binary logarithm in round-to-nearest-even mode.

- **__device__ __nv_bfloat162** **_h2rcp_ (const __nv_bfloat162 a)** Calculates nv_bfloat162 vector reciprocal in round-to-nearest-even mode.

- **__device__ __nv_bfloat162** **_h2rint_ (const __nv_bfloat162 h)** Round input to nearest integer value in nv_bfloat16 floating-point number.

**5.8. Bfloat162 Math Functions**

**229**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ __nv_bfloat162** **_h2rsqrt_ (const __nv_bfloat162 a)**

Calculates nv_bfloat162 vector reciprocal square root in round-to-nearest-even mode.

- **__device__ __nv_bfloat162** **_h2sin_ (const __nv_bfloat162 a)** Calculates nv_bfloat162 vector sine in round-to-nearest-even mode.

- **__device__ __nv_bfloat162** **_h2sqrt_ (const __nv_bfloat162 a)** Calculates nv_bfloat162 vector square root in round-to-nearest-even mode.

- **__device__ __nv_bfloat162** **_h2tanh_ (const __nv_bfloat162 a)**

Calculates nv_bfloat162 vector hyperbolic tangent function in round-to-nearest-even mode.

- **__device__ __nv_bfloat162** **_h2tanh_approx_ (const __nv_bfloat162 a)** Calculates nv_bfloat162 vector approximate hyperbolic tangent function.

- **__device__ __nv_bfloat162** **_h2trunc_ (const __nv_bfloat162 h)** Truncate nv_bfloat162 vector input argument to the integral part.

### 5.8.1. Functions

__device_ __nv_bfloat162_ **h2ceil** ( const ___nv_bfloat162_ h )

Calculate nv_bfloat162 vector ceiling of the input argument.

For each component of vector h compute the smallest integer value not less than h .

#### **Parameters**

**h** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

   - The vector of smallest integers not less than h .

- __device_ __nv_bfloat162_ **h2cos** ( const ___nv_bfloat162_ a )

Calculates nv_bfloat162 vector cosine in round-to-nearest-even mode.

Calculates nv_bfloat162 cosine of input vector a in round-to-nearest-even mode.

NOTE: this function’s implementation calls _cosf(float)_ function and is exposed to compiler optimizations. Specifically, --use_fast_math flag changes _cosf(float)_ into an intrinsic ___cosf(float)_ , which has less accurate numeric behavior.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

   - The elementwise cosine on vector a .

- __device_ __nv_bfloat162_ **h2exp** ( const ___nv_bfloat162_ a )

Calculates nv_bfloat162 vector exponential function in round-to-nearest-even mode.

Calculates nv_bfloat162 exponential function of input vector a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

**Chapter 5. Bfloat16 Precision Intrinsics**

**230**

**CUDA Math API Reference Manual, Release 13.5**

- The elementwise exponential function on vector a .

__device_ __nv_bfloat162_ **h2exp10** ( const ___nv_bfloat162_ a )

Calculates nv_bfloat162 vector decimal exponential function in round-to-nearest-even mode. Calculates nv_bfloat162 decimal exponential function of input vector a in round-to-nearesteven mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

▶ The elementwise decimal exponential function on vector a .

__device_ __nv_bfloat162_ **h2exp2** ( const ___nv_bfloat162_ a )

Calculates nv_bfloat162 vector binary exponential function in round-to-nearest-even mode.

Calculates nv_bfloat162 binary exponential function of input vector a in round-to-nearesteven mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

▶ The elementwise binary exponential function on vector a .

__device_ __nv_bfloat162_ **h2floor** ( const ___nv_bfloat162_ h )

Calculate the largest integer less than or equal to h .

For each component of vector h calculate the largest integer value which is less than or equal to h .

#### **Parameters**

**h** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

- The vector of largest integers which is less than or equal to h .

__device_ __nv_bfloat162_ **h2log** ( const ___nv_bfloat162_ a )

Calculates nv_bfloat162 vector natural logarithm in round-to-nearest-even mode.

Calculates nv_bfloat162 natural logarithm of input vector a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

▶ The elementwise natural logarithm on vector a .

__device_ __nv_bfloat162_ **h2log10** ( const ___nv_bfloat162_ a )

Calculates nv_bfloat162 vector decimal logarithm in round-to-nearest-even mode.

Calculates nv_bfloat162 decimal logarithm of input vector a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

**5.8. Bfloat162 Math Functions**

**231**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

nv_bfloat162

   - The elementwise decimal logarithm on vector a .

- __device_ __nv_bfloat162_ **h2log2** ( const ___nv_bfloat162_ a )

Calculates nv_bfloat162 vector binary logarithm in round-to-nearest-even mode.

Calculates nv_bfloat162 binary logarithm of input vector a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

   - The elementwise binary logarithm on vector a .

- __device_ __nv_bfloat162_ **h2rcp** ( const ___nv_bfloat162_ a )

Calculates nv_bfloat162 vector reciprocal in round-to-nearest-even mode.

Calculates nv_bfloat162 reciprocal of input vector a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

▶ The elementwise reciprocal on vector a .

__device_ __nv_bfloat162_ **h2rint** ( const ___nv_bfloat162_ h )

Round input to nearest integer value in nv_bfloat16 floating-point number.

Round each component of nv_bfloat162 vector h to the nearest integer value in nv_bfloat16 floating-point format, with halfway cases rounded to the nearest even integer value.

#### **Parameters**

**h** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

▶ The vector of rounded integer values.

- __device_ __nv_bfloat162_ **h2rsqrt** ( const ___nv_bfloat162_ a )

Calculates nv_bfloat162 vector reciprocal square root in round-to-nearest-even mode.

Calculates nv_bfloat162 reciprocal square root of input vector a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

▶ The elementwise reciprocal square root on vector a .

- __device_ __nv_bfloat162_ **h2sin** ( const ___nv_bfloat162_ a )

Calculates nv_bfloat162 vector sine in round-to-nearest-even mode.

Calculates nv_bfloat162 sine of input vector a in round-to-nearest-even mode.

**Chapter 5. Bfloat16 Precision Intrinsics**

**232**

**CUDA Math API Reference Manual, Release 13.5**

NOTE: this function’s implementation calls _sinf(float)_ function and is exposed to compiler optimizations. Specifically, --use_fast_math flag changes _sinf(float)_ into an intrinsic ___sinf(float)_ , which has less accurate numeric behavior.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

- The elementwise sine on vector a .

__device_ __nv_bfloat162_ **h2sqrt** ( const ___nv_bfloat162_ a )

Calculates nv_bfloat162 vector square root in round-to-nearest-even mode.

Calculates nv_bfloat162 square root of input vector a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

- The elementwise square root on vector a .

__device_ __nv_bfloat162_ **h2tanh** ( const ___nv_bfloat162_ a )

Calculates nv_bfloat162 vector hyperbolic tangent function in round-to-nearest-even mode.

Calculates nv_bfloat162 hyperbolic tangent function of input vector a in round-to-nearesteven mode.

#### **See also:**

_htanh(__nv_bfloat16)_ for further details.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

   - The elementwise hyperbolic tangent function on vector a .

- __device_ __nv_bfloat162_ **h2tanh_approx** ( const ___nv_bfloat162_ a )

Calculates nv_bfloat162 vector approximate hyperbolic tangent function.

Calculates nv_bfloat162 approximate hyperbolic tangent function of input vector a . This operation uses HW acceleration on devices of compute capability 9.x and higher.

#### **See also:**

_htanh_approx(__nv_bfloat16)_ for further details.

#### **Parameters**

**a** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

- The elementwise approximate hyperbolic tangent function on vector a .

**5.8. Bfloat162 Math Functions**

**233**

**CUDA Math API Reference Manual, Release 13.5**

__device_ __nv_bfloat162_ **h2trunc** ( const ___nv_bfloat162_ h )

Truncate nv_bfloat162 vector input argument to the integral part.

Round each component of vector h to the nearest integer value that does not exceed h in magnitude.

#### **Parameters**

**h** – **[in]** - nv_bfloat162. Is only being read.

#### **Returns**

nv_bfloat162

▶ The truncated h .

#### **Groups**

#### **_Bfloat16 Arithmetic Constants_**

To use these constants, include the header file cuda_bf16.h in your program.

#### **_Bfloat16 Arithmetic Functions_**

To use these functions, include the header file cuda_bf16.h in your program.

#### **_Bfloat16 Comparison Functions_**

To use these functions, include the header file cuda_bf16.h in your program.

#### **_Bfloat16 Math Functions_**

To use these functions, include the header file cuda_bf16.h in your program.

**_Bfloat16 Precision Conversion and Data Movement_**

To use these functions, include the header file cuda_bf16.h in your program.

#### **_Bfloat162 Arithmetic Functions_**

To use these functions, include the header file cuda_bf16.h in your program.

#### **_Bfloat162 Comparison Functions_**

To use these functions, include the header file cuda_bf16.h in your program.

#### **_Bfloat162 Math Functions_**

To use these functions, include the header file cuda_bf16.h in your program.

#### **Structs**

#### **___nv_bfloat16_**

nv_bfloat16 datatype

- **___nv_bfloat162_**

   - nv_bfloat162 datatype

- **___nv_bfloat162_raw_**

___nv_bfloat162_raw_ data type

#### **___nv_bfloat16_raw_**

___nv_bfloat16_raw_ data type

**Chapter 5. Bfloat16 Precision Intrinsics**

**234**

**CUDA Math API Reference Manual, Release 13.5**

#### **Typedefs**

#### **_nv_bfloat16_**

This datatype is meant to be the first-class or fundamental implementation of the bfloat16 numbers format.

#### **_nv_bfloat162_**

This datatype is meant to be the first-class or fundamental implementation of the type for pairs of bfloat16 numbers.

## 5.9. Typedefs

typedef ___nv_bfloat16_ **nv_bfloat16**

This datatype is meant to be the first-class or fundamental implementation of the bfloat16 numbers format.

Should be implemented in the compiler in the future. Current implementation is a simple typedef to a respective user-level type with underscores.

typedef ___nv_bfloat162_ **nv_bfloat162**

This datatype is meant to be the first-class or fundamental implementation of the type for pairs of bfloat16 numbers.

Should be implemented in the compiler in the future. Current implementation is a simple typedef to a respective user-level type with underscores.

**5.9. Typedefs**

**235**

**CUDA Math API Reference Manual, Release 13.5**

**Chapter 5. Bfloat16 Precision Intrinsics**

**236**
