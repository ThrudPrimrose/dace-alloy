---
name: docs-md-sm90-45-half-precision-intrinsics
description: "CUDA Math API: Half Precision Intrinsics (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA Math API: Half Precision Intrinsics while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 4. Half Precision Intrinsics

This section describes half precision intrinsic functions.

To use these functions, include the header file cuda_fp16.h in your program. All of the functions defined here are available in SIMT device code. Some of the functions are also available to host compilers, please refer to respective functions’ documentation for details. The functions which are annotated with __tile__ are available in tile code. For information about tile programming with CUDA Tile C++, please see the CUDA Programming Guide.

NOTE: Aggressive floating-point optimizations performed by host or device compilers may affect numeric behavior of the functions implemented in this header.

The following macros are available to help users selectively enable/disable various definitions present in the header file:

- CUDA_NO_HALF - If defined, this macro will prevent the definition of additional type aliases in the global namespace, helping to avoid potential conflicts with symbols defined in the user program.

- __CUDA_NO_HALF_CONVERSIONS__ - If defined, this macro will prevent the use of the C++ type conversions (converting constructors and conversion operators) that are common for built-in floating-point types, but may be undesirable for half which is essentially a user-defined type.

- __CUDA_NO_HALF_OPERATORS__ and __CUDA_NO_HALF2_OPERATORS__ - If defined, these macros will prevent the inadvertent use of usual arithmetic and comparison operators. This enforces the storage-only type semantics and prevents C++ style computations on half and half2 types.

## 4.1. Half Arithmetic Constants

To use these constants, include the header file cuda_fp16.h in your program.

#### **Macros**

#### **_CUDART_INF_FP16_**

Defines floating-point positive infinity value for the half data type.

#### **_CUDART_MAX_NORMAL_FP16_**

Defines a maximum representable value for the half data type.

#### **_CUDART_MIN_DENORM_FP16_**

Defines a minimum representable (denormalized) value for the half data type.

**53**

**CUDA Math API Reference Manual, Release 13.5**

#### **_CUDART_NAN_FP16_**

Defines canonical NaN value for the half data type.

#### **_CUDART_NEG_ZERO_FP16_**

Defines a negative zero value for the half data type.

#### **_CUDART_ONE_FP16_**

Defines a value of 1.0 for the half data type.

#### **_CUDART_ZERO_FP16_**

Defines a positive zero value for the half data type.

### 4.1.1. Macros

**CUDART_INF_FP16** ___ushort_as_half_ ((unsigned short)0x7C00U)

Defines floating-point positive infinity value for the half data type.

**CUDART_MAX_NORMAL_FP16** ___ushort_as_half_ ((unsigned short)0x7BFFU)

   - Defines a maximum representable value for the half data type.

- **CUDART_MIN_DENORM_FP16** ___ushort_as_half_ ((unsigned short)0x0001U)

Defines a minimum representable (denormalized) value for the half data type.

**CUDART_NAN_FP16** ___ushort_as_half_ ((unsigned short)0x7FFFU)

Defines canonical NaN value for the half data type.

- **CUDART_NEG_ZERO_FP16** ___ushort_as_half_ ((unsigned short)0x8000U)

Defines a negative zero value for the half data type.

**CUDART_ONE_FP16** ___ushort_as_half_ ((unsigned short)0x3C00U) Defines a value of 1.0 for the half data type.

**CUDART_ZERO_FP16** ___ushort_as_half_ ((unsigned short)0x0000U)

Defines a positive zero value for the half data type.

## 4.2. Half Arithmetic Functions

To use these functions, include the header file cuda_fp16.h in your program.

**Chapter 4. Half Precision Intrinsics**

**54**

**CUDA Math API Reference Manual, Release 13.5**

#### **Functions**

- **__host__ __device__ __tile__ __half** **___habs_ (const __half a)** Calculates the absolute value of input half number and returns the result.

- **__host__ __device__ __tile__ __half** **___hadd_ (const __half a, const __half b)** Performs half addition in round-to-nearest-even mode.

- **__host__ __device__ __tile__ __half** **___hadd_rn_ (const __half a, const __half b)** Performs half addition in round-to-nearest-even mode.

- **__host__ __device__ __tile__ __half** **___hadd_sat_ (const __half a, const __half b)** Performs half addition in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__host__ __device__ __tile__ __half** **___hdiv_ (const __half a, const __half b)** Performs half division in round-to-nearest-even mode.

- **__device__ __half __tile_ __hfma_ (const __half a, const __half b, const __half c)** Performs half fused multiply-add in round-to-nearest-even mode.

- **__device__ __half __tile_ __hfma_relu_ (const __half a, const __half b, const __half c)** Performs half fused multiply-add in round-to-nearest-even mode with relu saturation.

- **__device__ __half __tile_ __hfma_sat_ (const __half a, const __half b, const __half c)** Performs half fused multiply-add in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__host__ __device__ __tile__ __half** **___hmul_ (const __half a, const __half b)** Performs half multiplication in round-to-nearest-even mode.

- **__host__ __device__ __tile__ __half** **___hmul_rn_ (const __half a, const __half b)** Performs half multiplication in round-to-nearest-even mode.

- **__host__ __device__ __tile__ __half** **___hmul_sat_ (const __half a, const __half b)** Performs half multiplication in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__host__ __device__ __tile__ __half** **___hneg_ (const __half a)** Negates input half number and returns the result.

- **__host__ __device__ __tile__ __half** **___hsub_ (const __half a, const __half b)** Performs half subtraction in round-to-nearest-even mode.

- **__host__ __device__ __tile__ __half** **___hsub_rn_ (const __half a, const __half b)** Performs half subtraction in round-to-nearest-even mode.

- **__host__ __device__ __tile__ __half** **___hsub_sat_ (const __half a, const __half b)** Performs half subtraction in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__device__ __half** **_atomicAdd_ (__half *const address, const __half val)** Adds val to the value stored at address in global or shared memory, and writes this value back to address .

- **__host__ __device__ __tile__ __half** **_operator*_ (const __half &lh, const __half &rh)** Performs half multiplication operation.

- **__host__ __device__ __tile__ __half &** **_operator*=_ (__half &lh, const __half &rh)** Performs half compound assignment with multiplication operation.

- **__host__ __device__ __tile__ __half** **_operator+_ (const __half &h)** Implements half unary plus operator, returns input value.

- **__host__ __device__ __tile__ __half** **_operator+_ (const __half &lh, const __half &rh)** Performs half addition operation.

**4.2. Half Arithmetic Functions**

**55**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __tile__ __half** **_operator++_ (__half &h, const int ignored)** Performs half postfix increment operation.

- **__host__ __device__ __tile__ __half &** **_operator++_ (__half &h)** Performs half prefix increment operation.

- **__host__ __device__ __tile__ __half &** **_operator+=_ (__half &lh, const __half &rh)** Performs half compound assignment with addition operation.

- **__host__ __device__ __tile__ __half** **_operator-_ (const __half &lh, const __half &rh)** Performs half subtraction operation.

- **__host__ __device__ __tile__ __half** **_operator-_ (const __half &h)** Implements half unary minus operator.

- **__host__ __device__ __tile__ __half** **_operator–_ (__half &h, const int ignored)** Performs half postfix decrement operation.

- **__host__ __device__ __tile__ __half &** **_operator–_ (__half &h)** Performs half prefix decrement operation.

- **__host__ __device__ __tile__ __half &** **_operator-=_ (__half &lh, const __half &rh)** Performs half compound assignment with subtraction operation.

- **__host__ __device__ __tile__ __half** **_operator/_ (const __half &lh, const __half &rh)** Performs half division operation.

- **__host__ __device__ __tile__ __half &** **_operator/=_ (__half &lh, const __half &rh)** Performs half compound assignment with division operation.

### 4.2.1. Functions

__host__ __device__ __tile_ __half_ **__habs** ( const ___half_ a ) Calculates the absolute value of input half number and returns the result.

Calculates the absolute value of input half number and returns the result.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

   - The absolute value of a .

   - __habs ( _±_ 0) returns +0.

   - __habs ( _±∞_ ) returns + _∞_ .

   - __habs(NaN) returns NaN.

- __host__ __device__ __tile_ __half_ **__hadd** ( const ___half_ a, const ___half_ b ) Performs half addition in round-to-nearest-even mode.

Performs half addition of inputs a and b , in round-to-nearest-even mode.

#### **Parameters**

▶ **a** – **[in]** - half. Is only being read.

- **b** – **[in]** - half. Is only being read.

**Chapter 4. Half Precision Intrinsics**

**56**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

half

▶ The sum of a and b .

__host__ __device__ __tile_ __half_ **__hadd_rn** ( const ___half_ a, const ___half_ b )

Performs half addition in round-to-nearest-even mode.

Performs half addition of inputs a and b , in round-to-nearest-even mode. Prevents floatingpoint contractions of mul+add into fma.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half

▶ The sum of a and b .

__host__ __device__ __tile_ __half_ **__hadd_sat** ( const ___half_ a, const ___half_ b )

Performs half addition in round-to-nearest-even mode, with saturation to [0.0, 1.0].

Performs half add of inputs a and b , in round-to-nearest-even mode, and clamps the result to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half

▶ The sum of a and b , with respect to saturation.

__host__ __device__ __tile_ __half_ **__hdiv** ( const ___half_ a, const ___half_ b ) Performs half division in round-to-nearest-even mode.

Divides half input a by input b in round-to-nearest-even mode.

#### **Parameters**

▶ **a** – **[in]** - half. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half

▶ The result of dividing a by b .

__device_ __half_ __tile__ **__hfma** ( const ___half_ a, const ___half_ b, const ___half_ c ) Performs half fused multiply-add in round-to-nearest-even mode.

Performs half multiply on inputs a and b , then performs a half add of the result with c , rounding the result once in round-to-nearest-even mode.

#### **Parameters**

**4.2. Half Arithmetic Functions**

**57**

**CUDA Math API Reference Manual, Release 13.5**

- **a** – **[in]** - half. Is only being read.

- **b** – **[in]** - half. Is only being read.

- **c** – **[in]** - half. Is only being read.

#### **Returns**

half

   - The result of fused multiply-add operation on a , b , and c .

- __device_ __half_ __tile__ **__hfma_relu** ( const ___half_ a, const ___half_ b, const ___half_ c )

Performs half fused multiply-add in round-to-nearest-even mode with relu saturation.

Performs half multiply on inputs a and b , then performs a half add of the result with c , rounding the result once in round-to-nearest-even mode. Then negative result is clamped to 0. NaN result is converted to canonical NaN.

#### **Parameters**

- **a** – **[in]** - half. Is only being read.

- **b** – **[in]** - half. Is only being read.

- **c** – **[in]** - half. Is only being read.

#### **Returns**

half

   - The result of fused multiply-add operation on a , b , and c with relu saturation.

- __device_ __half_ __tile__ **__hfma_sat** ( const ___half_ a, const ___half_ b, const ___half_ c )

Performs half fused multiply-add in round-to-nearest-even mode, with saturation to [0.0, 1.0].

Performs half multiply on inputs a and b , then performs a half add of the result with c , rounding the result once in round-to-nearest-even mode, and clamps the result to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**

- **a** – **[in]** - half. Is only being read.

- **b** – **[in]** - half. Is only being read.

- **c** – **[in]** - half. Is only being read.

#### **Returns**

half

   - The result of fused multiply-add operation on a , b , and c , with respect to saturation.

- __host__ __device__ __tile_ __half_ **__hmul** ( const ___half_ a, const ___half_ b )

Performs half multiplication in round-to-nearest-even mode.

Performs half multiplication of inputs a and b , in round-to-nearest-even mode.

#### **Parameters**

- **a** – **[in]** - half. Is only being read.

- **b** – **[in]** - half. Is only being read.

**Chapter 4. Half Precision Intrinsics**

**58**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

half

▶ The result of multiplying a and b .

__host__ __device__ __tile_ __half_ **__hmul_rn** ( const ___half_ a, const ___half_ b )

Performs half multiplication in round-to-nearest-even mode.

Performs half multiplication of inputs a and b , in round-to-nearest-even mode. Prevents floating-point contractions of mul+add or sub into fma.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half

▶ The result of multiplying a and b .

__host__ __device__ __tile_ __half_ **__hmul_sat** ( const ___half_ a, const ___half_ b )

Performs half multiplication in round-to-nearest-even mode, with saturation to [0.0, 1.0].

Performs half multiplication of inputs a and b , in round-to-nearest-even mode, and clamps the result to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half

▶ The result of multiplying a and b , with respect to saturation.

__host__ __device__ __tile_ __half_ **__hneg** ( const ___half_ a )

Negates input half number and returns the result.

Negates input half number and returns the result.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

▶ Negated input a .

▶ __hneg ( _±_ 0) returns _∓_ 0 .

- __hneg ( _±∞_ ) returns _∓∞_ .

- __hneg(NaN) returns NaN.

__host__ __device__ __tile_ __half_ **__hsub** ( const ___half_ a, const ___half_ b )

Performs half subtraction in round-to-nearest-even mode.

Subtracts half input b from input a in round-to-nearest-even mode.

**4.2. Half Arithmetic Functions**

**59**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

▶ **a** – **[in]** - half. Is only being read.

▶ **b** – **[in]** - half. Is only being read.

#### **Returns**

half

▶ The result of subtracting b from a .

__host__ __device__ __tile_ __half_ **__hsub_rn** ( const ___half_ a, const ___half_ b )

Performs half subtraction in round-to-nearest-even mode.

Subtracts half input b from input a in round-to-nearest-even mode. Prevents floating-point contractions of mul+sub into fma.

#### **Parameters**

▶ **a** – **[in]** - half. Is only being read.

▶ **b** – **[in]** - half. Is only being read.

#### **Returns**

half

▶ The result of subtracting b from a .

__host__ __device__ __tile_ __half_ **__hsub_sat** ( const ___half_ a, const ___half_ b )

Performs half subtraction in round-to-nearest-even mode, with saturation to [0.0, 1.0].

Subtracts half input b from input a in round-to-nearest-even mode, and clamps the result to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**

▶ **a** – **[in]** - half. Is only being read.

- **b** – **[in]** - half. Is only being read.

#### **Returns**

half

- The result of subtraction of b from a , with respect to saturation.

__device_ __half_ **atomicAdd** ( ___half_ *const address, const ___half_ val )

Adds val to the value stored at address in global or shared memory, and writes this value back to address .

This operation is performed in one atomic operation.

The location of address must be in global or shared memory. This operation has undefined behavior otherwise. This operation is only supported by devices of compute capability 7.x and higher.

**Note:** For more details about this function, see the Atomic Functions section in the CUDA C++ Programming Guide.

**Chapter 4. Half Precision Intrinsics**

**60**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

▶ **address** – **[in]** - half*. An address in global or shared memory.

▶ **val** – **[in]** - half. The value to be added.

#### **Returns**

half

▶ The old value read from address .

__host__ __device__ __tile_ __half_ **operator*** ( const ___half_ &lh, const ___half_ &rh ) Performs half multiplication operation.

#### **See also:**

___hmul(__half, __half)_

__host__ __device__ __tile_ __half_ & **operator*=** ( ___half_ &lh, const ___half_ &rh ) Performs half compound assignment with multiplication operation.

#### **See also:**

___hmul(__half, __half)_

__host__ __device__ __tile_ __half_ **operator+** ( const ___half_ &h ) Implements half unary plus operator, returns input value.

__host__ __device__ __tile_ __half_ **operator+** ( const ___half_ &lh, const ___half_ &rh ) Performs half addition operation.

#### **See also:**

___hadd(__half, __half)_

__host__ __device__ __tile_ __half_ **operator++** ( ___half_ &h, const int ignored ) Performs half postfix increment operation.

#### **See also:**

___hadd(__half, __half)_

__host__ __device__ __tile_ __half_ & **operator++** ( ___half_ &h ) Performs half prefix increment operation.

**See also:**

___hadd(__half, __half)_

__host__ __device__ __tile_ __half_ & **operator+=** ( ___half_ &lh, const ___half_ &rh ) Performs half compound assignment with addition operation.

**4.2. Half Arithmetic Functions**

**61**

**CUDA Math API Reference Manual, Release 13.5**

**See also:** ___hadd(__half, __half)_ __host__ __device__ __tile_ __half_ **operator-** ( const ___half_ &lh, const ___half_ &rh ) Performs half subtraction operation.

**See also:** ___hsub(__half, __half)_ __host__ __device__ __tile_ __half_ **operator-** ( const ___half_ &h ) Implements half unary minus operator.

**See also:** ___hneg(__half)_ __host__ __device__ __tile_ __half_ **operator--** ( ___half_ &h, const int ignored ) Performs half postfix decrement operation.

**See also:**

___hsub(__half, __half)_ __host__ __device__ __tile_ __half_ & **operator--** ( ___half_ &h ) Performs half prefix decrement operation.

**See also:**

___hsub(__half, __half)_ __host__ __device__ __tile_ __half_ & **operator-=** ( ___half_ &lh, const ___half_ &rh ) Performs half compound assignment with subtraction operation.

**See also:** ___hsub(__half, __half)_ __host__ __device__ __tile_ __half_ **operator∕** ( const ___half_ &lh, const ___half_ &rh ) Performs half division operation.

**See also:** ___hdiv(__half, __half)_ __host__ __device__ __tile_ __half_ & **operator∕=** ( ___half_ &lh, const ___half_ &rh ) Performs half compound assignment with division operation.

**See also:** ___hdiv(__half, __half)_

**Chapter 4. Half Precision Intrinsics**

**62**

**CUDA Math API Reference Manual, Release 13.5**

## 4.3. Half Comparison Functions

To use these functions, include the header file cuda_fp16.h in your program.

#### **Functions**

- **__host__ __device__ __tile__ bool** **___heq_ (const __half a, const __half b)** Performs half if-equal comparison.

- **__host__ __device__ __tile__ bool** **___hequ_ (const __half a, const __half b)** Performs half unordered if-equal comparison.

- **__host__ __device__ __tile__ bool** **___hge_ (const __half a, const __half b)** Performs half greater-equal comparison.

- **__host__ __device__ __tile__ bool** **___hgeu_ (const __half a, const __half b)** Performs half unordered greater-equal comparison.

- **__host__ __device__ __tile__ bool** **___hgt_ (const __half a, const __half b)** Performs half greater-than comparison.

- **__host__ __device__ __tile__ bool** **___hgtu_ (const __half a, const __half b)** Performs half unordered greater-than comparison.

- **__host__ __device__ __tile__ int** **___hisinf_ (const __half a)** Checks if the input half number is infinite.

- **__host__ __device__ __tile__ bool** **___hisnan_ (const __half a)** Determine whether half argument is a NaN.

- **__host__ __device__ __tile__ bool** **___hle_ (const __half a, const __half b)** Performs half less-equal comparison.

- **__host__ __device__ __tile__ bool** **___hleu_ (const __half a, const __half b)** Performs half unordered less-equal comparison.

- **__host__ __device__ __tile__ bool** **___hlt_ (const __half a, const __half b)** Performs half less-than comparison.

- **__host__ __device__ __tile__ bool** **___hltu_ (const __half a, const __half b)** Performs half unordered less-than comparison.

- **__host__ __device__ __tile__ __half** **___hmax_ (const __half a, const __half b)** Calculates half maximum of two input values.

- **__host__ __device__ __tile__ __half** **___hmax_nan_ (const __half a, const __half b)** Calculates half maximum of two input values, NaNs pass through.

- **__host__ __device__ __tile__ __half** **___hmin_ (const __half a, const __half b)** Calculates half minimum of two input values.

- **__host__ __device__ __tile__ __half** **___hmin_nan_ (const __half a, const __half b)** Calculates half minimum of two input values, NaNs pass through.

- **__host__ __device__ __tile__ bool** **___hne_ (const __half a, const __half b)** Performs half not-equal comparison.

- **__host__ __device__ __tile__ bool** **___hneu_ (const __half a, const __half b)** Performs half unordered not-equal comparison.

**4.3. Half Comparison Functions**

**63**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __tile__ bool** **_operator!=_ (const __half &lh, const __half &rh)** Performs half unordered compare not-equal operation.

- **__host__ __device__ __tile__ bool** **_operator<_ (const __half &lh, const __half &rh)** Performs half ordered less-than compare operation.

- **__host__ __device__ __tile__ bool** **_operator<=_ (const __half &lh, const __half &rh)** Performs half ordered less-or-equal compare operation.

- **__host__ __device__ __tile__ bool** **_operator==_ (const __half &lh, const __half &rh)** Performs half ordered compare equal operation.

- **__host__ __device__ __tile__ bool** **_operator>_ (const __half &lh, const __half &rh)** Performs half ordered greater-than compare operation.

- **__host__ __device__ __tile__ bool** **_operator>=_ (const __half &lh, const __half &rh)** Performs half ordered greater-or-equal compare operation.

### 4.3.1. Functions

- __host__ __device__ __tile__ bool **__heq** ( const ___half_ a, const ___half_ b ) Performs half if-equal comparison.

Performs half if-equal comparison of inputs a and b . NaN inputs generate false results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

   - The boolean result of if-equal comparison of a and b .

- __host__ __device__ __tile__ bool **__hequ** ( const ___half_ a, const ___half_ b ) Performs half unordered if-equal comparison.

Performs half if-equal comparison of inputs a and b . NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - half. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

   - The boolean result of unordered if-equal comparison of a and b .

- __host__ __device__ __tile__ bool **__hge** ( const ___half_ a, const ___half_ b ) Performs half greater-equal comparison.

Performs half greater-equal comparison of inputs a and b . NaN inputs generate false results.

#### **Parameters**

**Chapter 4. Half Precision Intrinsics**

**64**

**CUDA Math API Reference Manual, Release 13.5**

- **a** – **[in]** - half. Is only being read.

▶ **b** – **[in]** - half. Is only being read.

#### **Returns**

bool

   - The boolean result of greater-equal comparison of a and b .

- __host__ __device__ __tile__ bool **__hgeu** ( const ___half_ a, const ___half_ b )

Performs half unordered greater-equal comparison.

Performs half greater-equal comparison of inputs a and b . NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - half. Is only being read.

- **b** – **[in]** - half. Is only being read.

#### **Returns**

bool

   - The boolean result of unordered greater-equal comparison of a and b .

- __host__ __device__ __tile__ bool **__hgt** ( const ___half_ a, const ___half_ b ) Performs half greater-than comparison.

Performs half greater-than comparison of inputs a and b . NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - half. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

   - The boolean result of greater-than comparison of a and b .

- __host__ __device__ __tile__ bool **__hgtu** ( const ___half_ a, const ___half_ b ) Performs half unordered greater-than comparison.

Performs half greater-than comparison of inputs a and b . NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - half. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

   - The boolean result of unordered greater-than comparison of a and b .

- __host__ __device__ __tile__ int **__hisinf** ( const ___half_ a ) Checks if the input half number is infinite.

Checks if the input half number a is infinite.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

**4.3. Half Comparison Functions**

**65**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

int

▶ -1 if a is equal to negative infinity,

▶ 1 if a is equal to positive infinity,

▶ 0 otherwise.

__host__ __device__ __tile__ bool **__hisnan** ( const ___half_ a )

Determine whether half argument is a NaN.

Determine whether half value a is a NaN.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

bool

▶ true if argument is NaN.

__host__ __device__ __tile__ bool **__hle** ( const ___half_ a, const ___half_ b )

Performs half less-equal comparison.

Performs half less-equal comparison of inputs a and b . NaN inputs generate false results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

▶ The boolean result of less-equal comparison of a and b .

__host__ __device__ __tile__ bool **__hleu** ( const ___half_ a, const ___half_ b ) Performs half unordered less-equal comparison.

Performs half less-equal comparison of inputs a and b . NaN inputs generate true results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

▶ The boolean result of unordered less-equal comparison of a and b .

__host__ __device__ __tile__ bool **__hlt** ( const ___half_ a, const ___half_ b )

Performs half less-than comparison.

Performs half less-than comparison of inputs a and b . NaN inputs generate false results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

**Chapter 4. Half Precision Intrinsics**

**66**

**CUDA Math API Reference Manual, Release 13.5**

▶ **b** – **[in]** - half. Is only being read.

#### **Returns**

bool

- The boolean result of less-than comparison of a and b .

__host__ __device__ __tile__ bool **__hltu** ( const ___half_ a, const ___half_ b )

Performs half unordered less-than comparison.

Performs half less-than comparison of inputs a and b . NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - half. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

- The boolean result of unordered less-than comparison of a and b .

__host__ __device__ __tile_ __half_ **__hmax** ( const ___half_ a, const ___half_ b )

Calculates half maximum of two input values.

Calculates half max( a , b ) defined as ( a > b ) ? a : b .

- If either of inputs is NaN, the other input is returned.

- If both inputs are NaNs, then canonical NaN is returned.

- If values of both inputs are 0.0, then +0.0 > -0.0

#### **Parameters**

- **a** – **[in]** - half. Is only being read.

- **b** – **[in]** - half. Is only being read.

#### **Returns**

half

__host__ __device__ __tile_ __half_ **__hmax_nan** ( const ___half_ a, const ___half_ b ) Calculates half maximum of two input values, NaNs pass through.

Calculates half max( a , b ) defined as ( a > b ) ? a : b .

- If either of inputs is NaN, then canonical NaN is returned.

- If values of both inputs are 0.0, then +0.0 > -0.0

#### **Parameters**

- **a** – **[in]** - half. Is only being read.

- **b** – **[in]** - half. Is only being read.

#### **Returns**

half

**4.3. Half Comparison Functions**

**67**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ __tile_ __half_ **__hmin** ( const ___half_ a, const ___half_ b ) Calculates half minimum of two input values.

Calculates half min( a , b ) defined as ( a < b ) ? a : b .

- If either of inputs is NaN, the other input is returned.

- If both inputs are NaNs, then canonical NaN is returned.

- If values of both inputs are 0.0, then +0.0 > -0.0

#### **Parameters**

- **a** – **[in]** - half. Is only being read.

- **b** – **[in]** - half. Is only being read.

#### **Returns**

half

- __host__ __device__ __tile_ __half_ **__hmin_nan** ( const ___half_ a, const ___half_ b ) Calculates half minimum of two input values, NaNs pass through.

Calculates half min( a , b ) defined as ( a < b ) ? a : b .

- If either of inputs is NaN, then canonical NaN is returned.

- If values of both inputs are 0.0, then +0.0 > -0.0

#### **Parameters**

- **a** – **[in]** - half. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half

- __host__ __device__ __tile__ bool **__hne** ( const ___half_ a, const ___half_ b ) Performs half not-equal comparison.

Performs half not-equal comparison of inputs a and b . NaN inputs generate false results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

   - The boolean result of not-equal comparison of a and b .

- __host__ __device__ __tile__ bool **__hneu** ( const ___half_ a, const ___half_ b ) Performs half unordered not-equal comparison.

Performs half not-equal comparison of inputs a and b . NaN inputs generate true results.

#### **Parameters**

**Chapter 4. Half Precision Intrinsics**

**68**

**CUDA Math API Reference Manual, Release 13.5**

▶ **a** – **[in]** - half. Is only being read.

▶ **b** – **[in]** - half. Is only being read.

#### **Returns**

bool

▶ The boolean result of unordered not-equal comparison of a and b .

__host__ __device__ __tile__ bool **operator!=** ( const ___half_ &lh, const ___half_ &rh ) Performs half unordered compare not-equal operation.

#### **See also:**

___hneu(__half, __half)_

__host__ __device__ __tile__ bool **operator<** ( const ___half_ &lh, const ___half_ &rh ) Performs half ordered less-than compare operation.

#### **See also:**

___hlt(__half, __half)_

__host__ __device__ __tile__ bool **operator<=** ( const ___half_ &lh, const ___half_ &rh ) Performs half ordered less-or-equal compare operation.

#### **See also:**

___hle(__half, __half)_

__host__ __device__ __tile__ bool **operator==** ( const ___half_ &lh, const ___half_ &rh ) Performs half ordered compare equal operation.

#### **See also:**

___heq(__half, __half)_

__host__ __device__ __tile__ bool **operator>** ( const ___half_ &lh, const ___half_ &rh ) Performs half ordered greater-than compare operation.

#### **See also:**

___hgt(__half, __half)_

__host__ __device__ __tile__ bool **operator>=** ( const ___half_ &lh, const ___half_ &rh ) Performs half ordered greater-or-equal compare operation.

#### **See also:**

___hge(__half, __half)_

**4.3. Half Comparison Functions**

**69**

**CUDA Math API Reference Manual, Release 13.5**

## 4.4. Half Math Functions

To use these functions, include the header file cuda_fp16.h in your program.

#### **Functions**

- **__device__ __tile__ __half** **_hceil_ (const __half h)** Calculate ceiling of the input argument.

- **__device__ __tile__ __half** **_hcos_ (const __half a)** Calculates half cosine in round-to-nearest-even mode.

- **__device__ __tile__ __half** **_hexp_ (const __half a)** Calculates half natural exponential function in round-to-nearest-even mode.

- **__device__ __half** **_hexp10_ (const __half a)** Calculates half decimal exponential function in round-to-nearest-even mode.

- **__device__ __tile__ __half** **_hexp2_ (const __half a)** Calculates half binary exponential function in round-to-nearest-even mode.

- **__device__ __tile__ __half** **_hfloor_ (const __half h)** Calculate the largest integer less than or equal to h .

- **__device__ __tile__ __half** **_hlog_ (const __half a)** Calculates half natural logarithm in round-to-nearest-even mode.

- **__device__ __half** **_hlog10_ (const __half a)** Calculates half decimal logarithm in round-to-nearest-even mode.

- **__device__ __tile__ __half** **_hlog2_ (const __half a)** Calculates half binary logarithm in round-to-nearest-even mode.

- **__device__ __tile__ __half** **_hrcp_ (const __half a)** Calculates half reciprocal in round-to-nearest-even mode.

- **__device__ __half** **_hrint_ (const __half h)** Round input to nearest integer value in half-precision floating-point number.

- **__device__ __tile__ __half** **_hrsqrt_ (const __half a)** Calculates half reciprocal square root in round-to-nearest-even mode.

- **__device__ __tile__ __half** **_hsin_ (const __half a)** Calculates half sine in round-to-nearest-even mode.

- **__device__ __tile__ __half** **_hsqrt_ (const __half a)** Calculates half square root in round-to-nearest-even mode.

- **__device__ __tile__ __half** **_htanh_ (const __half a)** Calculates half hyperbolic tangent function in round-to-nearest-even mode.

- **__device__ __tile__ __half** **_htanh_approx_ (const __half a)** Calculates approximate half hyperbolic tangent function.

- **__device__ __half** **_htrunc_ (const __half h)** Truncate input argument to the integral part.

**Chapter 4. Half Precision Intrinsics**

**70**

**CUDA Math API Reference Manual, Release 13.5**

### 4.4.1. Functions

__device__ __tile_ __half_ **hceil** ( const ___half_ h )

Calculate ceiling of the input argument.

Compute the smallest integer value not less than h .

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

half

- The smallest integer value not less than h .

- hceil( _±_ 0 ) returns _±_ 0 .

- hceil( _±∞_ ) returns _±∞_ .

- hceil(NaN) returns NaN.

__device__ __tile_ __half_ **hcos** ( const ___half_ a )

Calculates half cosine in round-to-nearest-even mode.

Calculates half cosine of input a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

- The cosine of a .

- hcos ( _±_ 0) returns 1.

- hcos ( _±∞_ ) returns NaN.

- hcos(NaN) returns NaN.

__device__ __tile_ __half_ **hexp** ( const ___half_ a )

Calculates half natural exponential function in round-to-nearest-even mode.

Calculates half natural exponential function of input: _e_<sup>_a_</sup> in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

   - The natural exponential function on a .

   - hexp ( _±_ 0) returns 1.

   - hexp ( _−∞_ ) returns +0.

   - hexp (+ _∞_ ) returns + _∞_ .

   - hexp(NaN) returns NaN.

- __device_ __half_ **hexp10** ( const ___half_ a )

Calculates half decimal exponential function in round-to-nearest-even mode.

Calculates half decimal exponential function of input: 10<sup>_a_</sup> in round-to-nearest-even mode.

**4.4. Half Math Functions**

**71**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

▶ The decimal exponential function on a .

▶ hexp10 ( _±_ 0) returns 1.

- hexp10 ( _−∞_ ) returns +0.

- ▶ hexp10 (+ _∞_ ) returns + _∞_ .

▶ hexp10(NaN) returns NaN.

__device__ __tile_ __half_ **hexp2** ( const ___half_ a )

Calculates half binary exponential function in round-to-nearest-even mode.

Calculates half binary exponential function of input: 2<sup>_a_</sup> in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

▶ The binary exponential function on a .

▶ hexp2 ( _±_ 0) returns 1.

- hexp2 ( _−∞_ ) returns +0.

- ▶ hexp2 (+ _∞_ ) returns + _∞_ .

▶ hexp2(NaN) returns NaN.

__device__ __tile_ __half_ **hfloor** ( const ___half_ h )

Calculate the largest integer less than or equal to h .

Calculate the largest integer value which is less than or equal to h .

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

half

▶ The largest integer value which is less than or equal to h .

▶ hfloor( _±_ 0 ) returns _±_ 0 .

▶ hfloor( _±∞_ ) returns _±∞_ .

▶ hfloor(NaN) returns NaN.

__device__ __tile_ __half_ **hlog** ( const ___half_ a )

Calculates half natural logarithm in round-to-nearest-even mode.

Calculates half natural logarithm of input: ln ( _a_ ) in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

**Chapter 4. Half Precision Intrinsics**

**72**

**CUDA Math API Reference Manual, Release 13.5**

   - The natural logarithm of a .

   - hlog ( _±_ 0) returns _−∞_ .

   - hlog(1) returns +0.

   - hlog(x), x < 0 returns NaN.

   - hlog (+ _∞_ ) returns + _∞_ .

   - hlog(NaN) returns NaN.

- __device_ __half_ **hlog10** ( const ___half_ a )

Calculates half decimal logarithm in round-to-nearest-even mode.

Calculates half decimal logarithm of input: log 10( _a_ ) in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

- The decimal logarithm of a .

- hlog10 ( _±_ 0) returns _−∞_ .

- hlog10(1) returns +0.

- hlog10(x), x < 0 returns NaN.

- hlog10 (+ _∞_ ) returns + _∞_ .

- hlog10(NaN) returns NaN.

__device__ __tile_ __half_ **hlog2** ( const ___half_ a )

Calculates half binary logarithm in round-to-nearest-even mode.

Calculates half binary logarithm of input: log 2( _a_ ) in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

- The binary logarithm of a .

- hlog2 ( _±_ 0) returns _−∞_ .

- hlog2(1) returns +0.

- hlog2(x), x < 0 returns NaN.

- hlog2 (+ _∞_ ) returns + _∞_ .

- hlog2(NaN) returns NaN.

__device__ __tile_ __half_ **hrcp** ( const ___half_ a )

Calculates half reciprocal in round-to-nearest-even mode.

Calculates half reciprocal of input: _a_<sup><u>1</u>in round-to-nearest-even mode.</sup>

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

**4.4. Half Math Functions**

**73**

**CUDA Math API Reference Manual, Release 13.5**

   - The reciprocal of a .

   - hrcp ( _±_ 0) returns _±∞_ .

   - hrcp ( _±∞_ ) returns _±_ 0 .

   - hrcp(NaN) returns NaN.

- __device_ __half_ **hrint** ( const ___half_ h )

Round input to nearest integer value in half-precision floating-point number.

Round h to the nearest integer value in half-precision floating-point format, with halfway cases rounded to the nearest even integer value.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

half

▶ The nearest integer to h .

- hrint( _±_ 0 ) returns _±_ 0 .

- hrint( _±∞_ ) returns _±∞_ .

- hrint(NaN) returns NaN.

__device__ __tile_ __half_ **hrsqrt** ( const ___half_ a )

Calculates half reciprocal square root in round-to-nearest-even mode.

Calculates half reciprocal square root of input: _~~√~~_ <u>1</u> _<u>a</u>_<sup>in round-to-nearest-even mode.</sup>

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

   - The reciprocal square root of a .

   - hrsqrt ( _±_ 0) returns _±∞_ .

   - hrsqrt (+ _∞_ ) returns +0.

   - hrsqrt ( _x_ ) _, x <_ 0 _._ 0 returns NaN.

   - hrsqrt(NaN) returns NaN.

- __device__ __tile_ __half_ **hsin** ( const ___half_ a )

Calculates half sine in round-to-nearest-even mode.

Calculates half sine of input a in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

- The sine of a .

- hsin ( _±_ 0) returns ( _±_ 0) .

- hsin ( _±∞_ ) returns NaN.

- hsin(NaN) returns NaN.

**Chapter 4. Half Precision Intrinsics**

**74**

**CUDA Math API Reference Manual, Release 13.5**

__device__ __tile_ __half_ **hsqrt** ( const ___half_ a )

Calculates half square root in round-to-nearest-even mode.

Calculates half square root of input:<sup>_~~√~~_</sup> _<u>a</u>_ in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

▶ The square root of a . ▶ hsqrt (+ _∞_ ) returns + _∞_ . ▶ hsqrt ( _±_ 0) returns _±_ 0 . ▶ hsqrt ( _x_ ) _, x <_ 0 _._ 0 returns NaN.

▶ hsqrt(NaN) returns NaN.

__device__ __tile_ __half_ **htanh** ( const ___half_ a )

Calculates half hyperbolic tangent function in round-to-nearest-even mode.

Calculates half hyperbolic tangent function: tanh ( _a_ ) in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

▶ The hyperbolic tangent function of a .

▶ htanh ( _±_ 0) returns ( _±_ 0) .

▶ htanh ( _±∞_ ) returns ( _±_ 1) .

- htanh(NaN) returns NaN.

__device__ __tile_ __half_ **htanh_approx** ( const ___half_ a )

Calculates approximate half hyperbolic tangent function.

Calculates approximate half hyperbolic tangent function: tanh ( _a_ ) . This operation uses HW acceleration on devices of compute capability 7.5 and higher.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half

- The approximate hyperbolic tangent function of a .

- htanh_approx ( _±_ 0) returns ( _±_ 0) .

- htanh_approx ( _±∞_ ) returns ( _±_ 1) .

- htanh_approx(NaN) returns NaN.

__device_ __half_ **htrunc** ( const ___half_ h )

Truncate input argument to the integral part.

Round h to the largest integer value that does not exceed h in magnitude.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

**4.4. Half Math Functions**

**75**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

half

- The truncated value.

- htrunc( _±_ 0 ) returns _±_ 0 .

- htrunc( _±∞_ ) returns _±∞_ .

- htrunc(NaN) returns NaN.

## 4.5. Half Precision Conversion and Data Movement

To use these functions, include the header file cuda_fp16.h in your program.

#### **Functions**

- **__host__ __device__ __tile__ __half** **___double2half_ (const double a)** Converts double number to half precision in round-to-nearest-even mode and returns half with converted value.

- **__host__ __device__ __half2** **___float22half2_rn_ (const float2 a)** Converts both components of float2 number to half precision in round-to-nearest-even mode and returns half2 with converted values.

- **__host__ __device__ __tile__ __half** **___float2half_ (const float a)** Converts float number to half precision in round-to-nearest-even mode and returns half with converted value.

- **__host__ __device__ __half2** **___float2half2_rn_ (const float a)** Converts input to half precision in round-to-nearest-even mode and populates both halves of half2 with converted value.

- **__host__ __device__ __half** **___float2half_rd_ (const float a)** Converts float number to half precision in round-down mode and returns half with converted value.

- **__host__ __device__ __tile__ __half** **___float2half_rn_ (const float a)** Converts float number to half precision in round-to-nearest-even mode and returns half with converted value.

- **__host__ __device__ __half** **___float2half_ru_ (const float a)** Converts float number to half precision in round-up mode and returns half with converted value.

- **__host__ __device__ __half** **___float2half_rz_ (const float a)** Converts float number to half precision in round-towards-zero mode and returns half with converted value.

- **__host__ __device__ __half2** **___floats2half2_rn_ (const float a, const float b)** Converts both input floats to half precision in round-to-nearest-even mode and returns half2 with converted values.

- **__host__ __device__ float2** **___half22float2_ (const __half2 a)** Converts both halves of half2 to float2 and returns the result.

**Chapter 4. Half Precision Intrinsics**

**76**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device_ __half2::__half2_ (const __half2_raw &h2r)** Constructor from __half2_raw .

- **__host__ __device__ constexpr** **___half2::__half2_ (const __half &a, const __half &b)** Constructor from two __half variables.

- **__host__ __device_ __half2::__half2_ (const __half2 &&src)** Move constructor, available for C++11 and later dialects.

- **__host__ __device_ __half2::__half2_ (const __half2 &src)** Copy constructor.

- **___half2::__half2_ ()=default** Constructor by default.

- **__host__ __device_ __half2::operator __half2_raw_ () const** Conversion operator to __half2_raw .

- **__host__ __device__ __half2 &** **___half2::operator=_ (const __half2_raw &h2r)** Assignment operator from __half2_raw .

- **__host__ __device__ __half2 &** **___half2::operator=_ (const __half2 &&src)** Move assignment operator, available for C++11 and later dialects.

- **__host__ __device__ __half2 &** **___half2::operator=_ (const __half2 &src)** Copy assignment operator.

- **__host__ __device__ __tile__ signed char** **___half2char_rz_ (const __half h)** Convert a half to a signed char in round-towards-zero mode.

- **__host__ __device__ __tile__ float** **___half2float_ (const __half a)** Converts half number to float.

- **__host__ __device__ __half2** **___half2half2_ (const __half a)** Returns half2 with both halves equal to the input value.

- **__device__ int** **___half2int_rd_ (const __half h)** Convert a half to a signed integer in round-down mode.

- **__device__ int** **___half2int_rn_ (const __half h)** Convert a half to a signed integer in round-to-nearest-even mode.

- **__device__ int** **___half2int_ru_ (const __half h)** Convert a half to a signed integer in round-up mode.

- **__host__ __device__ __tile__ int** **___half2int_rz_ (const __half h)** Convert a half to a signed integer in round-towards-zero mode.

- **__device__ long long int** **___half2ll_rd_ (const __half h)** Convert a half to a signed 64-bit integer in round-down mode.

- **__device__ long long int** **___half2ll_rn_ (const __half h)** Convert a half to a signed 64-bit integer in round-to-nearest-even mode.

- **__device__ long long int** **___half2ll_ru_ (const __half h)** Convert a half to a signed 64-bit integer in round-up mode.

- **__host__ __device__ __tile__ long long int** **___half2ll_rz_ (const __half h)** Convert a half to a signed 64-bit integer in round-towards-zero mode.

- **__device__ short int** **___half2short_rd_ (const __half h)** Convert a half to a signed short integer in round-down mode.

**4.5. Half Precision Conversion and Data Movement**

**77**

#### **CUDA Math API Reference Manual, Release 13.5**

- **__device__ short int** **___half2short_rn_ (const __half h)** Convert a half to a signed short integer in round-to-nearest-even mode.

- **__device__ short int** **___half2short_ru_ (const __half h)** Convert a half to a signed short integer in round-up mode.

- **__host__ __device__ __tile__ short int** **___half2short_rz_ (const __half h)** Convert a half to a signed short integer in round-towards-zero mode.

- **__host__ __device__ __tile__ unsigned char** **___half2uchar_rz_ (const __half h)** Convert a half to an unsigned char in round-towards-zero mode.

- **__device__ unsigned int** **___half2uint_rd_ (const __half h)** Convert a half to an unsigned integer in round-down mode.

- **__device__ unsigned int** **___half2uint_rn_ (const __half h)** Convert a half to an unsigned integer in round-to-nearest-even mode.

- **__device__ unsigned int** **___half2uint_ru_ (const __half h)** Convert a half to an unsigned integer in round-up mode.

- **__host__ __device__ __tile__ unsigned int** **___half2uint_rz_ (const __half h)** Convert a half to an unsigned integer in round-towards-zero mode.

- **__device__ unsigned long long int** **___half2ull_rd_ (const __half h)** Convert a half to an unsigned 64-bit integer in round-down mode.

- **__device__ unsigned long long int** **___half2ull_rn_ (const __half h)** Convert a half to an unsigned 64-bit integer in round-to-nearest-even mode.

- **__device__ unsigned long long int** **___half2ull_ru_ (const __half h)** Convert a half to an unsigned 64-bit integer in round-up mode.

- **__host__ __device__ __tile__ unsigned long long int** **___half2ull_rz_ (const __half h)** Convert a half to an unsigned 64-bit integer in round-towards-zero mode.

- **__device__ unsigned short int** **___half2ushort_rd_ (const __half h)** Convert a half to an unsigned short integer in round-down mode.

- **__device__ unsigned short int** **___half2ushort_rn_ (const __half h)** Convert a half to an unsigned short integer in round-to-nearest-even mode.

- **__device__ unsigned short int** **___half2ushort_ru_ (const __half h)** Convert a half to an unsigned short integer in round-up mode.

- **__host__ __device__ __tile__ unsigned short int** **___half2ushort_rz_ (const __half h)** Convert a half to an unsigned short integer in round-towards-zero mode.

- **__host__ __device__ constexpr** **___half::__half_ (const __half_raw &hr)** Constructor from __half_raw .

- **__host__ __device__ __tile_ __half::__half_ (const long long val)** Construct __half from long long input using default round-to-nearest-even rounding mode.

- **__host__ __device__ __tile_ __half::__half_ (const short val)** Construct __half from short integer input using default round-to-nearest-even rounding mode.

- **__host__ __device__ __tile_ __half::__half_ (const unsigned long long val)** Construct __half from unsigned long long input using default round-to-nearest-even rounding mode.

**Chapter 4. Half Precision Intrinsics**

**78**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __tile_ __half::__half_ (const unsigned short val)**

Construct __half from unsigned short integer input using default round-to-nearest-even rounding mode.

**__host__ __device__ __tile_ __half::__half_ (const int val)**

Construct __half from int input using default round-to-nearest-even rounding mode.

**__host__ __device__ __tile_ __half::__half_ (const float f)**

Construct __half from float input using default round-to-nearest-even rounding mode.

**__host__ __device__ __tile_ __half::__half_ (const __nv_bfloat16 f)**

Construct __half from __nv_bfloat16 input using default round-to-nearest-even rounding mode.

**__host__ __device__ __tile_ __half::__half_ (const long val)**

Construct __half from long input using default round-to-nearest-even rounding mode.

**__host__ __device__ __tile_ __half::__half_ (const unsigned long val)**

Construct __half from unsigned long input using default round-to-nearest-even rounding mode.

**___half::__half_ ()=default** Constructor by default.

**__host__ __device__ __tile_ __half::__half_ (const unsigned int val)**

Construct __half from unsigned int input using default round-to-nearest-even rounding mode.

**__host__ __device__ __tile_ __half::__half_ (const double f)**

Construct __half from double input using default round-to-nearest-even rounding mode.

**__host__ __device_ __half::operator __half_raw_ () const volatile**

Type cast to __half_raw operator with volatile input.

**__host__ __device_ __half::operator __half_raw_ () const** Type cast to __half_raw operator.

**__host__ __device__ __tile_ __half::operator bool_ () const** Conversion operator to bool data type.

**__host__ __device__ __tile_ __half::operator char_ () const**

Conversion operator to an implementation defined char data type.

**__host__ __device__ __tile_ __half::operator float_ () const** Type cast to float operator.

**__host__ __device__ __tile_ __half::operator int_ () const** Conversion operator to int data type.

- **__host__ __device__ __tile_ __half::operator long_ () const** Conversion operator to long data type.

- **__host__ __device__ __tile_ __half::operator long long_ () const** Conversion operator to long long data type.

- **__host__ __device__ __tile_ __half::operator short_ () const** Conversion operator to short data type.

- **__host__ __device__ __tile_ __half::operator signed char_ () const** Conversion operator to signed char data type.

- **__host__ __device__ __tile_ __half::operator unsigned char_ () const** Conversion operator to unsigned char data type.

**4.5. Half Precision Conversion and Data Movement**

**79**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __tile_ __half::operator unsigned int_ () const** Conversion operator to unsigned int data type.

- **__host__ __device__ __tile_ __half::operator unsigned long_ () const** Conversion operator to unsigned long data type.

- **__host__ __device__ __tile_ __half::operator unsigned long long_ () const** Conversion operator to unsigned long long data type.

- **__host__ __device__ __tile_ __half::operator unsigned short_ () const** Conversion operator to unsigned short data type.

- **__host__ __device__ volatile __half &** **___half::operator=_ (const volatile __half_raw &hr) volatile** Assignment operator from volatile __half_raw to volatile __half .

- **__host__ __device__ volatile __half &** **___half::operator=_ (const __half_raw &hr) volatile** Assignment operator from __half_raw to volatile __half .

- **__host__ __device__ __tile__ __half &** **___half::operator=_ (const short val)**

   - Type cast from short assignment operator, using default round-to-nearest-even rounding mode.

- **__host__ __device__ __tile__ __half &** **___half::operator=_ (const int val)** Type cast from int assignment operator, using default round-to-nearest-even rounding mode.

- **__host__ __device__ __tile__ __half &** **___half::operator=_ (const unsigned long long val)** Type cast from unsigned long long assignment operator, using default round-to-nearest-even rounding mode.

- **__host__ __device__ __tile__ __half &** **___half::operator=_ (const unsigned short val)** Type cast from unsigned short assignment operator, using default round-to-nearest-even rounding mode.

- **__host__ __device__ __tile__ __half &** **___half::operator=_ (const double f)** Type cast to __half assignment operator from double input using default round-to-nearesteven rounding mode.

- **__host__ __device__ __tile__ __half &** **___half::operator=_ (const float f)**

   - Type cast to __half assignment operator from float input using default round-to-nearest-even rounding mode.

- **__host__ __device__ __tile__ __half &** **___half::operator=_ (const long long val)**

   - Type cast from long long assignment operator, using default round-to-nearest-even rounding mode.

- **__host__ __device__ __half &** **___half::operator=_ (const __half_raw &hr)** Assignment operator from __half_raw .

- **__host__ __device__ __tile__ __half &** **___half::operator=_ (const unsigned int val)**

   - Type cast from unsigned int assignment operator, using default round-to-nearest-even rounding mode.

- **__host__ __device__ __tile__ short int** **___half_as_short_ (const __half h)** Reinterprets bits in a half as a signed short integer.

- **__host__ __device__ __tile__ unsigned short int** **___half_as_ushort_ (const __half h)** Reinterprets bits in a half as an unsigned short integer.

- **__host__ __device__ __half2** **___halves2half2_ (const __half a, const __half b)** Combines two half numbers into one half2 number.

- **__host__ __device__ float** **___high2float_ (const __half2 a)** Converts high 16 bits of half2 to float and returns the result.

**Chapter 4. Half Precision Intrinsics**

**80**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __half** **___high2half_ (const __half2 a)** Returns high 16 bits of half2 input.

- **__host__ __device__ __half2** **___high2half2_ (const __half2 a)** Extracts high 16 bits from half2 input.

- **__host__ __device__ __half2** **___highs2half2_ (const __half2 a, const __half2 b)** Extracts high 16 bits from each of the two half2 inputs and combines into one half2 number.

- **__host__ __device__ __half** **___int2half_rd_ (const int i)** Convert a signed integer to a half in round-down mode.

- **__host__ __device__ __tile__ __half** **___int2half_rn_ (const int i)** Convert a signed integer to a half in round-to-nearest-even mode.

- **__host__ __device__ __half** **___int2half_ru_ (const int i)** Convert a signed integer to a half in round-up mode.

- **__host__ __device__ __half** **___int2half_rz_ (const int i)** Convert a signed integer to a half in round-towards-zero mode.

- **__device__ __half2** **___ldca_ (const __half2 *const ptr)** Generates a ld.global.ca load instruction.

- **__device__ __half** **___ldca_ (const __half *const ptr)** Generates a ld.global.ca load instruction.

- **__device__ __half** **___ldcg_ (const __half *const ptr)** Generates a ld.global.cg load instruction.

- **__device__ __half2** **___ldcg_ (const __half2 *const ptr)** Generates a ld.global.cg load instruction.

- **__device__ __half** **___ldcs_ (const __half *const ptr)** Generates a ld.global.cs load instruction.

- **__device__ __half2** **___ldcs_ (const __half2 *const ptr)** Generates a ld.global.cs load instruction.

- **__device__ __half2** **___ldcv_ (const __half2 *const ptr)** Generates a ld.global.cv load instruction.

- **__device__ __half** **___ldcv_ (const __half *const ptr)** Generates a ld.global.cv load instruction.

- **__device__ __half2** **___ldg_ (const __half2 *const ptr)** Generates a ld.global.nc load instruction.

- **__device__ __half** **___ldg_ (const __half *const ptr)** Generates a ld.global.nc load instruction.

- **__device__ __half** **___ldlu_ (const __half *const ptr)** Generates a ld.global.lu load instruction.

- **__device__ __half2** **___ldlu_ (const __half2 *const ptr)** Generates a ld.global.lu load instruction.

- **__host__ __device__ __half** **___ll2half_rd_ (const long long int i)** Convert a signed 64-bit integer to a half in round-down mode.

- **__host__ __device__ __tile__ __half** **___ll2half_rn_ (const long long int i)** Convert a signed 64-bit integer to a half in round-to-nearest-even mode.

**4.5. Half Precision Conversion and Data Movement**

**81**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __half** **___ll2half_ru_ (const long long int i)** Convert a signed 64-bit integer to a half in round-up mode.

- **__host__ __device__ __half** **___ll2half_rz_ (const long long int i)** Convert a signed 64-bit integer to a half in round-towards-zero mode.

- **__host__ __device__ float** **___low2float_ (const __half2 a)** Converts low 16 bits of half2 to float and returns the result.

- **__host__ __device__ __half** **___low2half_ (const __half2 a)** Returns low 16 bits of half2 input.

- **__host__ __device__ __half2** **___low2half2_ (const __half2 a)** Extracts low 16 bits from half2 input.

- **__host__ __device__ __half2** **___lowhigh2highlow_ (const __half2 a)** Swaps both halves of the half2 input.

- **__host__ __device__ __half2** **___lows2half2_ (const __half2 a, const __half2 b)**

   - Extracts low 16 bits from each of the two half2 inputs and combines into one half2 number.

- **__device__ __half** **___shfl_down_sync_ (const unsigned int mask, const __half var, const unsigned int delta, const int width=warpSize)** Exchange a variable between threads within a warp.

- **__device__ __half2** **___shfl_down_sync_ (const unsigned int mask, const __half2 var, const unsigned int delta, const int width=warpSize)**

Exchange a variable between threads within a warp.

- **__device__ __half2** **___shfl_sync_ (const unsigned int mask, const __half2 var, const int srcLane, const int width=warpSize)**

   - Exchange a variable between threads within a warp.

- **__device__ __half** **___shfl_sync_ (const unsigned int mask, const __half var, const int srcLane, const int width=warpSize)**

Exchange a variable between threads within a warp.

- **__device__ __half2** **___shfl_up_sync_ (const unsigned int mask, const __half2 var, const unsigned int delta, const int width=warpSize)**

Exchange a variable between threads within a warp.

- **__device__ __half** **___shfl_up_sync_ (const unsigned int mask, const __half var, const unsigned int delta, const int width=warpSize)**

Exchange a variable between threads within a warp.

- **__device__ __half2** **___shfl_xor_sync_ (const unsigned int mask, const __half2 var, const int laneMask, const int width=warpSize)**

Exchange a variable between threads within a warp.

- **__device__ __half** **___shfl_xor_sync_ (const unsigned int mask, const __half var, const int laneMask, const int width=warpSize)**

Exchange a variable between threads within a warp.

- **__host__ __device__ __half** **___short2half_rd_ (const short int i)** Convert a signed short integer to a half in round-down mode.

- **__host__ __device__ __tile__ __half** **___short2half_rn_ (const short int i)** Convert a signed short integer to a half in round-to-nearest-even mode.

- **__host__ __device__ __half** **___short2half_ru_ (const short int i)** Convert a signed short integer to a half in round-up mode.

**Chapter 4. Half Precision Intrinsics**

**82**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __half** **___short2half_rz_ (const short int i)** Convert a signed short integer to a half in round-towards-zero mode.

- **__host__ __device__ __tile__ __half** **___short_as_half_ (const short int i)** Reinterprets bits in a signed short integer as a half .

- **__device__ void** **___stcg_ (__half2 *const ptr, const __half2 value)** Generates a st.global.cg store instruction.

- **__device__ void** **___stcg_ (__half *const ptr, const __half value)** Generates a st.global.cg store instruction.

- **__device__ void** **___stcs_ (__half2 *const ptr, const __half2 value)** Generates a st.global.cs store instruction.

- **__device__ void** **___stcs_ (__half *const ptr, const __half value)** Generates a st.global.cs store instruction.

- **__device__ void** **___stwb_ (__half2 *const ptr, const __half2 value)** Generates a st.global.wb store instruction.

- **__device__ void** **___stwb_ (__half *const ptr, const __half value)** Generates a st.global.wb store instruction.

- **__device__ void** **___stwt_ (__half *const ptr, const __half value)** Generates a st.global.wt store instruction.

- **__device__ void** **___stwt_ (__half2 *const ptr, const __half2 value)** Generates a st.global.wt store instruction.

- **__host__ __device__ __half** **___uint2half_rd_ (const unsigned int i)** Convert an unsigned integer to a half in round-down mode.

- **__host__ __device__ __tile__ __half** **___uint2half_rn_ (const unsigned int i)** Convert an unsigned integer to a half in round-to-nearest-even mode.

- **__host__ __device__ __half** **___uint2half_ru_ (const unsigned int i)** Convert an unsigned integer to a half in round-up mode.

- **__host__ __device__ __half** **___uint2half_rz_ (const unsigned int i)** Convert an unsigned integer to a half in round-towards-zero mode.

- **__host__ __device__ __half** **___ull2half_rd_ (const unsigned long long int i)** Convert an unsigned 64-bit integer to a half in round-down mode.

- **__host__ __device__ __tile__ __half** **___ull2half_rn_ (const unsigned long long int i)** Convert an unsigned 64-bit integer to a half in round-to-nearest-even mode.

- **__host__ __device__ __half** **___ull2half_ru_ (const unsigned long long int i)** Convert an unsigned 64-bit integer to a half in round-up mode.

- **__host__ __device__ __half** **___ull2half_rz_ (const unsigned long long int i)** Convert an unsigned 64-bit integer to a half in round-towards-zero mode.

- **__host__ __device__ __half** **___ushort2half_rd_ (const unsigned short int i)** Convert an unsigned short integer to a half in round-down mode.

- **__host__ __device__ __tile__ __half** **___ushort2half_rn_ (const unsigned short int i)** Convert an unsigned short integer to a half in round-to-nearest-even mode.

- **__host__ __device__ __half** **___ushort2half_ru_ (const unsigned short int i)** Convert an unsigned short integer to a half in round-up mode.

**4.5. Half Precision Conversion and Data Movement**

**83**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __half** **___ushort2half_rz_ (const unsigned short int i)** Convert an unsigned short integer to a half in round-towards-zero mode.

- **__host__ __device__ __tile__ __half** **___ushort_as_half_ (const unsigned short int i)** Reinterprets bits in an unsigned short integer as a half .

- **__host__ __device__ __half2** **_make_half2_ (const __half x, const __half y)**

Vector function, combines two __half numbers into one __half2 number.

### 4.5.1. Functions

__host__ __device__ __tile_ __half_ **__double2half** ( const double a )

Converts double number to half precision in round-to-nearest-even mode and returns half with converted value.

Converts double number a to half precision in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - double. Is only being read.

#### **Returns**

half

   - a converted to half precision using round-to-nearest-even mode.

   - __double2half ( _±_ 0) returns _±_ 0 .

   - __double2half ( _±∞_ ) returns _±∞_ .

   - __double2half(NaN) returns NaN.

- __host__ __device_ __half2_ **__float22half2_rn** ( const float2 a )

Converts both components of float2 number to half precision in round-to-nearest-even mode and returns half2 with converted values.

Converts both components of float2 to half precision in round-to-nearest-even mode and combines the results into one half2 number. Low 16 bits of the return value correspond to a.x and high 16 bits of the return value correspond to a.y .

#### **See also:**

___float2half_rn(float)_ for further details.

#### **Parameters**

**a** – **[in]** - float2. Is only being read.

#### **Returns**

half2

   - The half2 which has corresponding halves equal to the converted float2 components.

- __host__ __device__ __tile_ __half_ **__float2half** ( const float a )

Converts float number to half precision in round-to-nearest-even mode and returns half with converted value.

Converts float number a to half precision in round-to-nearest-even mode.

**Chapter 4. Half Precision Intrinsics**

**84**

**CUDA Math API Reference Manual, Release 13.5**

#### **See also:**

___float2half_rn(float)_ for further details.

#### **Parameters**

**a** – **[in]** - float. Is only being read.

#### **Returns**

half

- a converted to half precision using round-to-nearest-even mode.

__host__ __device_ __half2_ **__float2half2_rn** ( const float a )

Converts input to half precision in round-to-nearest-even mode and populates both halves of half2 with converted value.

Converts input a to half precision in round-to-nearest-even mode and populates both halves of half2 with converted value.

#### **See also:**

___float2half_rn(float)_ for further details.

#### **Parameters**

**a** – **[in]** - float. Is only being read.

#### **Returns**

half2

- The half2 value with both halves equal to the converted half precision number.

__host__ __device_ __half_ **__float2half_rd** ( const float a )

Converts float number to half precision in round-down mode and returns half with converted value.

Converts float number a to half precision in round-down mode.

#### **Parameters**

**a** – **[in]** - float. Is only being read.

#### **Returns**

half

- a converted to half precision using round-down mode.

- __float2half_rd ( _±_ 0) returns _±_ 0 .

- __float2half_rd ( _±∞_ ) returns _±∞_ .

- __float2half_rd(NaN) returns NaN.

__host__ __device__ __tile_ __half_ **__float2half_rn** ( const float a )

Converts float number to half precision in round-to-nearest-even mode and returns half with converted value.

Converts float number a to half precision in round-to-nearest-even mode.

#### **Parameters**

**a** – **[in]** - float. Is only being read.

#### **Returns**

half

**4.5. Half Precision Conversion and Data Movement**

**85**

**CUDA Math API Reference Manual, Release 13.5**

- a converted to half precision using round-to-nearest-even mode.

- __float2half_rn ( _±_ 0) returns _±_ 0 .

- __float2half_rn ( _±∞_ ) returns _±∞_ .

- __float2half_rn(NaN) returns NaN.

__host__ __device_ __half_ **__float2half_ru** ( const float a )

Converts float number to half precision in round-up mode and returns half with converted value.

Converts float number a to half precision in round-up mode.

#### **Parameters**

**a** – **[in]** - float. Is only being read.

#### **Returns**

half

- a converted to half precision using round-up mode.

- __float2half_ru ( _±_ 0) returns _±_ 0 .

- __float2half_ru ( _±∞_ ) returns _±∞_ .

- __float2half_ru(NaN) returns NaN.

__host__ __device_ __half_ **__float2half_rz** ( const float a )

Converts float number to half precision in round-towards-zero mode and returns half with converted value.

Converts float number a to half precision in round-towards-zero mode.

#### **Parameters**

**a** – **[in]** - float. Is only being read.

#### **Returns**

half

- a converted to half precision using round-towards-zero mode.

- __float2half_rz ( _±_ 0) returns _±_ 0 .

- __float2half_rz ( _±∞_ ) returns _±∞_ .

- __float2half_rz(NaN) returns NaN.

__host__ __device_ __half2_ **__floats2half2_rn** ( const float a, const float b )

Converts both input floats to half precision in round-to-nearest-even mode and returns half2 with converted values.

Converts both input floats to half precision in round-to-nearest-even mode and combines the results into one half2 number. Low 16 bits of the return value correspond to the input a , high 16 bits correspond to the input b .

#### **See also:**

___float2half_rn(float)_ for further details.

#### **Parameters**

- **a** – **[in]** - float. Is only being read.

- **b** – **[in]** - float. Is only being read.

**Chapter 4. Half Precision Intrinsics**

**86**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

half2

▶ The half2 value with corresponding halves equal to the converted input floats.

__host__ __device__ float2 **__half22float2** ( const ___half2_ a )

Converts both halves of half2 to float2 and returns the result.

Converts both halves of half2 input a to float2 and returns the result.

**See also:**

___half2float(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

float2

▶ a converted to float2 .

__host__ __device__ __tile__ signed char **__half2char_rz** ( const ___half_ h )

Convert a half to a signed char in round-towards-zero mode.

Convert the half-precision floating-point value h to a signed char integer in round-towards-zero mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

signed char

▶ h converted to a signed char using round-towards-zero mode.

▶ __half2char_rz ( _±_ 0) returns 0.

▶ __half2char_rz ( _x_ ) _, x >_ 127 returns SCHAR_MAX = 0x7F . ▶ __half2char_rz ( _x_ ) _, x < −_ 128 returns SCHAR_MIN = 0x80 .

▶ __half2char_rz(NaN) returns 0.

__host__ __device__ __tile__ float **__half2float** ( const ___half_ a )

Converts half number to float.

Converts half number a to float.

#### **Parameters**

**a** – **[in]** - float. Is only being read.

#### **Returns**

float

▶ a converted to float. ▶ __half2float ( _±_ 0) returns _±_ 0 .

▶ __half2float ( _±∞_ ) returns _±∞_ .

▶ __half2float(NaN) returns NaN.

**4.5. Half Precision Conversion and Data Movement**

**87**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device_ __half2_ **__half2half2** ( const ___half_ a )

Returns half2 with both halves equal to the input value.

Returns half2 number with both halves equal to the input a half number.

#### **Parameters**

**a** – **[in]** - half. Is only being read.

#### **Returns**

half2

- The vector which has both its halves equal to the input a .

__device__ int **__half2int_rd** ( const ___half_ h )

Convert a half to a signed integer in round-down mode.

Convert the half-precision floating-point value h to a signed integer in round-down mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

int

   - h converted to a signed integer using round-down mode.

   - __half2int_rd ( _±_ 0) returns 0.

   - __half2int_rd (+ _∞_ ) returns INT_MAX = 0x7FFFFFFF .

   - __half2int_rd ( _−∞_ ) returns INT_MIN = 0x80000000 .

   - __half2int_rd(NaN) returns 0.

- __device__ int **__half2int_rn** ( const ___half_ h )

Convert a half to a signed integer in round-to-nearest-even mode.

Convert the half-precision floating-point value h to a signed integer in round-to-nearest-even mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

int

   - h converted to a signed integer using round-to-nearest-even mode.

   - __half2int_rn ( _±_ 0) returns 0.

   - __half2int_rn (+ _∞_ ) returns INT_MAX = 0x7FFFFFFF .

   - __half2int_rn ( _−∞_ ) returns INT_MIN = 0x80000000 .

   - __half2int_rn(NaN) returns 0.

- __device__ int **__half2int_ru** ( const ___half_ h )

Convert a half to a signed integer in round-up mode.

Convert the half-precision floating-point value h to a signed integer in round-up mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

**Chapter 4. Half Precision Intrinsics**

**88**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

int

- h converted to a signed integer using round-up mode.

- __half2int_ru ( _±_ 0) returns 0.

- __half2int_ru (+ _∞_ ) returns INT_MAX = 0x7FFFFFFF .

- __half2int_ru ( _−∞_ ) returns INT_MIN = 0x80000000 .

- __half2int_ru(NaN) returns 0.

__host__ __device__ __tile__ int **__half2int_rz** ( const ___half_ h )

Convert a half to a signed integer in round-towards-zero mode.

Convert the half-precision floating-point value h to a signed integer in round-towards-zero mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

int

- h converted to a signed integer using round-towards-zero mode.

- __half2int_rz ( _±_ 0) returns 0.

- __half2int_rz (+ _∞_ ) returns INT_MAX = 0x7FFFFFFF .

- __half2int_rz ( _−∞_ ) returns INT_MIN = 0x80000000 .

- __half2int_rz(NaN) returns 0.

__device__ long long int **__half2ll_rd** ( const ___half_ h )

Convert a half to a signed 64-bit integer in round-down mode.

Convert the half-precision floating-point value h to a signed 64-bit integer in round-down mode. NaN inputs return a long long int with hex value of 0x8000000000000000 .

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

long long int

- h converted to a signed 64-bit integer using round-down mode.

- __half2ll_rd ( _±_ 0) returns 0.

- __half2ll_rd (+ _∞_ ) returns LLONG_MAX = 0x7FFFFFFFFFFFFFFF .

- __half2ll_rd ( _−∞_ ) returns LLONG_MIN = 0x8000000000000000 .

- __half2ll_rd(NaN) returns 0x8000000000000000 .

__device__ long long int **__half2ll_rn** ( const ___half_ h )

Convert a half to a signed 64-bit integer in round-to-nearest-even mode.

Convert the half-precision floating-point value h to a signed 64-bit integer in round-to-nearesteven mode. NaN inputs return a long long int with hex value of 0x8000000000000000 .

#### **Parameters**

**h** – **[in]** - half. Is only being read.

**4.5. Half Precision Conversion and Data Movement**

**89**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

long long int

- h converted to a signed 64-bit integer using round-to-nearest-even mode.

- __half2ll_rn ( _±_ 0) returns 0.

- __half2ll_rn (+ _∞_ ) returns LLONG_MAX = 0x7FFFFFFFFFFFFFFF .

- __half2ll_rn ( _−∞_ ) returns LLONG_MIN = 0x8000000000000000 .

- __half2ll_rn(NaN) returns 0x8000000000000000 .

__device__ long long int **__half2ll_ru** ( const ___half_ h )

Convert a half to a signed 64-bit integer in round-up mode.

Convert the half-precision floating-point value h to a signed 64-bit integer in round-up mode. NaN inputs return a long long int with hex value of 0x8000000000000000 .

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

long long int

- h converted to a signed 64-bit integer using round-up mode.

- __half2ll_ru ( _±_ 0) returns 0.

- __half2ll_ru (+ _∞_ ) returns LLONG_MAX = 0x7FFFFFFFFFFFFFFF .

- __half2ll_ru ( _−∞_ ) returns LLONG_MIN = 0x8000000000000000 .

- __half2ll_ru(NaN) returns 0x8000000000000000 .

__host__ __device__ __tile__ long long int **__half2ll_rz** ( const ___half_ h )

Convert a half to a signed 64-bit integer in round-towards-zero mode.

Convert the half-precision floating-point value h to a signed 64-bit integer in round-towards-zero mode. NaN inputs return a long long int with hex value of 0x8000000000000000 .

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

long long int

- h converted to a signed 64-bit integer using round-towards-zero mode.

- __half2ll_rz ( _±_ 0) returns 0.

- __half2ll_rz (+ _∞_ ) returns LLONG_MAX = 0x7FFFFFFFFFFFFFFF .

- __half2ll_rz ( _−∞_ ) returns LLONG_MIN = 0x8000000000000000 .

- __half2ll_rz(NaN) returns 0x8000000000000000 .

__device__ short int **__half2short_rd** ( const ___half_ h )

Convert a half to a signed short integer in round-down mode.

Convert the half-precision floating-point value h to a signed short integer in round-down mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

**Chapter 4. Half Precision Intrinsics**

**90**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

short int

- h converted to a signed short integer using round-down mode.

- __half2short_rd ( _±_ 0) returns 0.

- __half2short_rd ( _x_ ) _, x >_ 32767 returns SHRT_MAX = 0x7FFF .

- __half2short_rd ( _x_ ) _, x < −_ 32768 returns SHRT_MIN = 0x8000 .

- __half2short_rd(NaN) returns 0.

__device__ short int **__half2short_rn** ( const ___half_ h )

Convert a half to a signed short integer in round-to-nearest-even mode.

Convert the half-precision floating-point value h to a signed short integer in round-to-nearesteven mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

short int

- h converted to a signed short integer using round-to-nearest-even mode.

- __half2short_rn ( _±_ 0) returns 0.

- __half2short_rn ( _x_ ) _, x >_ 32767 returns SHRT_MAX = 0x7FFF .

- __half2short_rn ( _x_ ) _, x < −_ 32768 returns SHRT_MIN = 0x8000 .

- __half2short_rn(NaN) returns 0.

__device__ short int **__half2short_ru** ( const ___half_ h )

Convert a half to a signed short integer in round-up mode.

Convert the half-precision floating-point value h to a signed short integer in round-up mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

short int

   - h converted to a signed short integer using round-up mode.

   - __half2short_ru ( _±_ 0) returns 0.

   - __half2short_ru ( _x_ ) _, x >_ 32767 returns SHRT_MAX = 0x7FFF .

   - __half2short_ru ( _x_ ) _, x < −_ 32768 returns SHRT_MIN = 0x8000 .

   - __half2short_ru(NaN) returns 0.

- __host__ __device__ __tile__ short int **__half2short_rz** ( const ___half_ h )

Convert a half to a signed short integer in round-towards-zero mode.

Convert the half-precision floating-point value h to a signed short integer in round-towards-zero mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

**4.5. Half Precision Conversion and Data Movement**

**91**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

short int

- h converted to a signed short integer using round-towards-zero mode.

- __half2short_rz ( _±_ 0) returns 0.

- __half2short_rz ( _x_ ) _, x >_ 32767 returns SHRT_MAX = 0x7FFF .

- __half2short_rz ( _x_ ) _, x < −_ 32768 returns SHRT_MIN = 0x8000 .

- __half2short_rz(NaN) returns 0.

__host__ __device__ __tile__ unsigned char **__half2uchar_rz** ( const ___half_ h )

Convert a half to an unsigned char in round-towards-zero mode.

Convert the half-precision floating-point value h to an unsigned char in round-towards-zero mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

unsigned char

- h converted to an unsigned char using round-towards-zero mode.

- __half2uchar_rz ( _±_ 0) returns 0.

- __half2uchar_rz ( _x_ ) _, x >_ 255 returns UCHAR_MAX = 0xFF .

- __half2uchar_rz ( _x_ ) _, x <_ 0 _._ 0 returns 0.

- __half2uchar_rz(NaN) returns 0.

__device__ unsigned int **__half2uint_rd** ( const ___half_ h )

Convert a half to an unsigned integer in round-down mode.

Convert the half-precision floating-point value h to an unsigned integer in round-down mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

unsigned int

- h converted to an unsigned integer using round-down mode.

- __half2uint_rd ( _±_ 0) returns 0.

- __half2uint_rd (+ _∞_ ) returns UINT_MAX = 0xFFFFFFFF .

- __half2uint_rd ( _x_ ) _, x <_ 0 _._ 0 returns 0.

- __half2uint_rd(NaN) returns 0.

__device__ unsigned int **__half2uint_rn** ( const ___half_ h )

Convert a half to an unsigned integer in round-to-nearest-even mode.

Convert the half-precision floating-point value h to an unsigned integer in round-to-nearest-even mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

**Chapter 4. Half Precision Intrinsics**

**92**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

unsigned int

- h converted to an unsigned integer using round-to-nearest-even mode.

- __half2uint_rn ( _±_ 0) returns 0.

- __half2uint_rn (+ _∞_ ) returns UINT_MAX = 0xFFFFFFFF .

- __half2uint_rn ( _x_ ) _, x <_ 0 _._ 0 returns 0.

- __half2uint_rn(NaN) returns 0.

__device__ unsigned int **__half2uint_ru** ( const ___half_ h )

Convert a half to an unsigned integer in round-up mode.

Convert the half-precision floating-point value h to an unsigned integer in round-up mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

unsigned int

- h converted to an unsigned integer using round-up mode.

- __half2uint_ru ( _±_ 0) returns 0.

- __half2uint_ru (+ _∞_ ) returns UINT_MAX = 0xFFFFFFFF .

- __half2uint_ru ( _x_ ) _, x <_ 0 _._ 0 returns 0.

- __half2uint_ru(NaN) returns 0.

__host__ __device__ __tile__ unsigned int **__half2uint_rz** ( const ___half_ h )

Convert a half to an unsigned integer in round-towards-zero mode.

Convert the half-precision floating-point value h to an unsigned integer in round-towards-zero mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

unsigned int

- h converted to an unsigned integer using round-towards-zero mode.

- __half2uint_rz ( _±_ 0) returns 0.

- __half2uint_rz (+ _∞_ ) returns UINT_MAX = 0xFFFFFFFF .

- __half2uint_rz ( _x_ ) _, x <_ 0 _._ 0 returns 0.

- __half2uint_rz(NaN) returns 0.

__device__ unsigned long long int **__half2ull_rd** ( const ___half_ h )

Convert a half to an unsigned 64-bit integer in round-down mode.

Convert the half-precision floating-point value h to an unsigned 64-bit integer in round-down mode. NaN inputs return 0x8000000000000000 .

#### **Parameters**

**h** – **[in]** - half. Is only being read.

**4.5. Half Precision Conversion and Data Movement**

**93**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

unsigned long long int

- h converted to an unsigned 64-bit integer using round-down mode.

- __half2ull_rd ( _±_ 0) returns 0.

- __half2ull_rd (+ _∞_ ) returns ULLONG_MAX = 0xFFFFFFFFFFFFFFFF .

- __half2ull_rd ( _x_ ) _, x <_ 0 _._ 0 returns 0.

- __half2ull_rd(NaN) returns 0x8000000000000000 .

__device__ unsigned long long int **__half2ull_rn** ( const ___half_ h )

Convert a half to an unsigned 64-bit integer in round-to-nearest-even mode.

Convert the half-precision floating-point value h to an unsigned 64-bit integer in round-tonearest-even mode. NaN inputs return 0x8000000000000000 .

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

unsigned long long int

- h converted to an unsigned 64-bit integer using round-to-nearest-even mode.

- __half2ull_rn ( _±_ 0) returns 0.

- __half2ull_rn (+ _∞_ ) returns ULLONG_MAX = 0xFFFFFFFFFFFFFFFF .

- __half2ull_rn ( _x_ ) _, x <_ 0 _._ 0 returns 0.

- __half2ull_rn(NaN) returns 0x8000000000000000 .

__device__ unsigned long long int **__half2ull_ru** ( const ___half_ h )

Convert a half to an unsigned 64-bit integer in round-up mode.

Convert the half-precision floating-point value h to an unsigned 64-bit integer in round-up mode. NaN inputs return 0x8000000000000000 .

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

unsigned long long int

   - h converted to an unsigned 64-bit integer using round-up mode.

   - __half2ull_ru ( _±_ 0) returns 0.

   - __half2ull_ru (+ _∞_ ) returns ULLONG_MAX = 0xFFFFFFFFFFFFFFFF .

   - __half2ull_ru ( _x_ ) _, x <_ 0 _._ 0 returns 0.

   - __half2ull_ru(NaN) returns 0x8000000000000000 .

- __host__ __device__ __tile__ unsigned long long int **__half2ull_rz** ( const ___half_ h )

Convert a half to an unsigned 64-bit integer in round-towards-zero mode.

Convert the half-precision floating-point value h to an unsigned 64-bit integer in round-towardszero mode. NaN inputs return 0x8000000000000000 .

#### **Parameters**

**h** – **[in]** - half. Is only being read.

**Chapter 4. Half Precision Intrinsics**

**94**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

unsigned long long int

- h converted to an unsigned 64-bit integer using round-towards-zero mode.

- __half2ull_rz ( _±_ 0) returns 0.

- __half2ull_rz (+ _∞_ ) returns ULLONG_MAX = 0xFFFFFFFFFFFFFFFF .

- __half2ull_rz ( _x_ ) _, x <_ 0 _._ 0 returns 0.

- __half2ull_rz(NaN) returns 0x8000000000000000 .

__device__ unsigned short int **__half2ushort_rd** ( const ___half_ h )

Convert a half to an unsigned short integer in round-down mode.

Convert the half-precision floating-point value h to an unsigned short integer in round-down mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

unsigned short int

- h converted to an unsigned short integer using round-down mode.

- __half2ushort_rd ( _±_ 0) returns 0.

- __half2ushort_rd (+ _∞_ ) returns USHRT_MAX = 0xFFFF .

- __half2ushort_rd ( _x_ ) _, x <_ 0 _._ 0 returns 0.

- __half2ushort_rd(NaN) returns 0.

__device__ unsigned short int **__half2ushort_rn** ( const ___half_ h )

Convert a half to an unsigned short integer in round-to-nearest-even mode.

Convert the half-precision floating-point value h to an unsigned short integer in round-tonearest-even mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

unsigned short int

- h converted to an unsigned short integer using round-to-nearest-even mode.

- __half2ushort_rn ( _±_ 0) returns 0.

- __half2ushort_rn (+ _∞_ ) returns USHRT_MAX = 0xFFFF .

- __half2ushort_rn ( _x_ ) _, x <_ 0 _._ 0 returns 0.

- __half2ushort_rn(NaN) returns 0.

__device__ unsigned short int **__half2ushort_ru** ( const ___half_ h )

Convert a half to an unsigned short integer in round-up mode.

Convert the half-precision floating-point value h to an unsigned short integer in round-up mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

**4.5. Half Precision Conversion and Data Movement**

**95**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

unsigned short int

   - h converted to an unsigned short integer using round-up mode.

   - __half2ushort_ru ( _±_ 0) returns 0.

   - __half2ushort_ru (+ _∞_ ) returns USHRT_MAX = 0xFFFF .

   - __half2ushort_ru ( _x_ ) _, x <_ 0 _._ 0 returns 0.

   - __half2ushort_ru(NaN) returns 0.

- __host__ __device__ __tile__ unsigned short int **__half2ushort_rz** ( const ___half_ h )

Convert a half to an unsigned short integer in round-towards-zero mode.

Convert the half-precision floating-point value h to an unsigned short integer in round-towardszero mode. NaN inputs are converted to 0.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

unsigned short int

   - h converted to an unsigned short integer using round-towards-zero mode.

   - __half2ushort_rz ( _±_ 0) returns 0.

   - __half2ushort_rz (+ _∞_ ) returns USHRT_MAX = 0xFFFF .

   - __half2ushort_rz ( _x_ ) _, x <_ 0 _._ 0 returns 0.

   - __half2ushort_rz(NaN) returns 0.

- __host__ __device__ __tile__ short int **__half_as_short** ( const ___half_ h )

Reinterprets bits in a half as a signed short integer.

Reinterprets the bits in the half-precision floating-point number h as a signed short integer.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

#### short int

   - The reinterpreted value.

- __host__ __device__ __tile__ unsigned short int **__half_as_ushort** ( const ___half_ h )

Reinterprets bits in a half as an unsigned short integer.

Reinterprets the bits in the half-precision floating-point h as an unsigned short number.

#### **Parameters**

**h** – **[in]** - half. Is only being read.

#### **Returns**

unsigned short int

   - The reinterpreted value.

- __host__ __device_ __half2_ **__halves2half2** ( const ___half_ a, const ___half_ b )

Combines two half numbers into one half2 number.

Combines two input half numbers, a and b into one half2 number. Input a is stored in low 16 bits of the return value, input b is stored in high 16 bits of the return value.

**Chapter 4. Half Precision Intrinsics**

**96**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

▶ **a** – **[in]** - half. Is only being read.

▶ **b** – **[in]** - half. Is only being read.

#### **Returns**

half2

▶ The half2 with one half equal to a and the other to b .

__host__ __device__ float **__high2float** ( const ___half2_ a )

Converts high 16 bits of half2 to float and returns the result.

Converts high 16 bits of half2 input a to 32-bit floating-point number and returns the result.

#### **See also:**

___half2float(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

float

▶ The high 16 bits of a converted to float.

__host__ __device_ __half_ **__high2half** ( const ___half2_ a )

Returns high 16 bits of half2 input.

Returns high 16 bits of half2 input a .

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half

▶ The high 16 bits of the input.

__host__ __device_ __half2_ **__high2half2** ( const ___half2_ a )

Extracts high 16 bits from half2 input.

Extracts high 16 bits from half2 input a and returns a new half2 number which has both halves equal to the extracted bits.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The half2 with both halves equal to the high 16 bits of the input.

__host__ __device_ __half2_ **__highs2half2** ( const ___half2_ a, const ___half2_ b )

Extracts high 16 bits from each of the two half2 inputs and combines into one half2 number.

Extracts high 16 bits from each of the two half2 inputs and combines into one half2 number. High 16 bits from input a are stored in low 16 bits of the return value, high 16 bits from input b are stored in high 16 bits of the return value.

**4.5. Half Precision Conversion and Data Movement**

**97**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

▶ **a** – **[in]** - half2. Is only being read.

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The high 16 bits of a and of b .

__host__ __device_ __half_ **__int2half_rd** ( const int i )

Convert a signed integer to a half in round-down mode.

Convert the signed integer value i to a half-precision floating-point value in round-down mode.

#### **Parameters**

**i** – **[in]** - int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device__ __tile_ __half_ **__int2half_rn** ( const int i )

Convert a signed integer to a half in round-to-nearest-even mode.

Convert the signed integer value i to a half-precision floating-point value in round-to-nearesteven mode.

#### **Parameters**

**i** – **[in]** - int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device_ __half_ **__int2half_ru** ( const int i )

Convert a signed integer to a half in round-up mode.

Convert the signed integer value i to a half-precision floating-point value in round-up mode.

#### **Parameters**

**i** – **[in]** - int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device_ __half_ **__int2half_rz** ( const int i )

Convert a signed integer to a half in round-towards-zero mode.

Convert the signed integer value i to a half-precision floating-point value in round-towards-zero mode.

#### **Parameters**

**i** – **[in]** - int. Is only being read.

#### **Returns**

half

▶ i converted to half.

**Chapter 4. Half Precision Intrinsics**

**98**

**CUDA Math API Reference Manual, Release 13.5**

__device_ __half2_ **__ldca** ( const ___half2_ *const ptr ) Generates a ld.global.ca load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __half_ **__ldca** ( const ___half_ *const ptr )

Generates a ld.global.ca load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __half_ **__ldcg** ( const ___half_ *const ptr )

Generates a ld.global.cg load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __half2_ **__ldcg** ( const ___half2_ *const ptr )

Generates a ld.global.cg load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __half_ **__ldcs** ( const ___half_ *const ptr )

Generates a ld.global.cs load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __half2_ **__ldcs** ( const ___half2_ *const ptr )

Generates a ld.global.cs load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __half2_ **__ldcv** ( const ___half2_ *const ptr ) Generates a ld.global.cv load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

**4.5. Half Precision Conversion and Data Movement**

**99**

**CUDA Math API Reference Manual, Release 13.5**

__device_ __half_ **__ldcv** ( const ___half_ *const ptr )

Generates a ld.global.cv load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __half2_ **__ldg** ( const ___half2_ *const ptr )

Generates a ld.global.nc load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __half_ **__ldg** ( const ___half_ *const ptr )

Generates a ld.global.nc load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __half_ **__ldlu** ( const ___half_ *const ptr )

Generates a ld.global.lu load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__device_ __half2_ **__ldlu** ( const ___half2_ *const ptr )

Generates a ld.global.lu load instruction.

#### **Parameters**

**ptr** – **[in]** - memory location

#### **Returns**

The value at address ptr

__host__ __device_ __half_ **__ll2half_rd** ( const long long int i )

Convert a signed 64-bit integer to a half in round-down mode.

Convert the signed 64-bit integer value i to a half-precision floating-point value in round-down mode.

#### **Parameters**

**i** – **[in]** - long long int. Is only being read.

#### **Returns**

half

▶ i converted to half.

**Chapter 4. Half Precision Intrinsics**

**100**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device__ __tile_ __half_ **__ll2half_rn** ( const long long int i )

Convert a signed 64-bit integer to a half in round-to-nearest-even mode.

Convert the signed 64-bit integer value i to a half-precision floating-point value in round-tonearest-even mode.

#### **Parameters**

**i** – **[in]** - long long int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device_ __half_ **__ll2half_ru** ( const long long int i )

Convert a signed 64-bit integer to a half in round-up mode.

Convert the signed 64-bit integer value i to a half-precision floating-point value in round-up mode.

#### **Parameters**

**i** – **[in]** - long long int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device_ __half_ **__ll2half_rz** ( const long long int i )

Convert a signed 64-bit integer to a half in round-towards-zero mode.

Convert the signed 64-bit integer value i to a half-precision floating-point value in roundtowards-zero mode.

#### **Parameters**

**i** – **[in]** - long long int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device__ float **__low2float** ( const ___half2_ a )

Converts low 16 bits of half2 to float and returns the result.

Converts low 16 bits of half2 input a to 32-bit floating-point number and returns the result.

**See also:**

___half2float(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

float

▶ The low 16 bits of a converted to float.

__host__ __device_ __half_ **__low2half** ( const ___half2_ a ) Returns low 16 bits of half2 input.

Returns low 16 bits of half2 input a .

**4.5. Half Precision Conversion and Data Movement**

**101**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half

- Returns half which contains low 16 bits of the input a .

__host__ __device_ __half2_ **__low2half2** ( const ___half2_ a )

Extracts low 16 bits from half2 input.

Extracts low 16 bits from half2 input a and returns a new half2 number which has both halves equal to the extracted bits.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- The half2 with both halves equal to the low 16 bits of the input.

__host__ __device_ __half2_ **__lowhigh2highlow** ( const ___half2_ a )

Swaps both halves of the half2 input.

Swaps both halves of the half2 input and returns a new half2 number with swapped halves.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ a with its halves being swapped.

__host__ __device_ __half2_ **__lows2half2** ( const ___half2_ a, const ___half2_ b )

Extracts low 16 bits from each of the two half2 inputs and combines into one half2 number.

Extracts low 16 bits from each of the two half2 inputs and combines into one half2 number. Low 16 bits from input a are stored in low 16 bits of the return value, low 16 bits from input b are stored in high 16 bits of the return value.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half2

   - The low 16 bits of a and of b .

- __device_ __half_ **__shfl_down_sync** ( const unsigned int mask, const ___half_ var, const unsigned int delta, const int width = warpSize )

Exchange a variable between threads within a warp.

Copy from a thread with higher ID relative to the caller.

Calculates a source thread ID by adding delta to the caller’s thread ID. The value of var held by the resulting thread ID is returned: this has the effect of shifting var down the warp by delta threads. If the width is less than warpSize , then each subsection of the warp behaves as a separate entity with a starting logical thread ID of 0. Similarly to the ___shfl_up_sync()_ , the ID number

**Chapter 4. Half Precision Intrinsics**

**102**

**CUDA Math API Reference Manual, Release 13.5**

of the source thread will not wrap around the value of width and the upper delta threads will remain unchanged. Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - half. Is only being read.

- **delta** – **[in]** - unsigned int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 2-byte word referenced by var from the source thread ID as half .

- __device_ __half2_ **__shfl_down_sync** ( const unsigned int mask, const ___half2_ var, const unsigned int delta, const int width = warpSize )

Exchange a variable between threads within a warp.

Copy from a thread with higher ID relative to the caller.

Calculates a source thread ID by adding delta to the caller’s thread ID. The value of var held by the resulting thread ID is returned: this has the effect of shifting var down the warp by delta threads. If the width is less than warpSize , then each subsection of the warp behaves as a separate entity with a starting logical thread ID of 0. Similarly to the ___shfl_up_sync()_ , the ID number of the source thread will not wrap around the value of width and the upper delta threads will remain unchanged. Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

**4.5. Half Precision Conversion and Data Movement**

**103**

**CUDA Math API Reference Manual, Release 13.5**

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - half2. Is only being read.

- **delta** – **[in]** - unsigned int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 4-byte word referenced by var from the source thread ID as half2 .

- __device_ __half2_ **__shfl_sync** ( const unsigned int mask, const ___half2_ var, const int srcLane, const int width = warpSize )

Exchange a variable between threads within a warp.

Direct copy from indexed thread.

Returns the value of var held by the thread whose ID is given by srcLane . If the width is less than warpSize , then each subsection of the warp behaves as a separate entity with a starting logical thread ID of 0. If srcLane is outside the range [0:width-1], the value returned corresponds to the value of var held by the srcLane modulo width (i.e. within the same subsection). width must have a value which is a power of 2; results are undefined if width is not a power of 2, or is a number greater than warpSize . Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - half2. Is only being read.

- **srcLane** – **[in]** - int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 4-byte word referenced by var from the source thread ID as half2 .

**Chapter 4. Half Precision Intrinsics**

**104**

**CUDA Math API Reference Manual, Release 13.5**

- __device_ __half_ **__shfl_sync** ( const unsigned int mask, const ___half_ var, const int srcLane, const int width = warpSize )

Exchange a variable between threads within a warp.

Direct copy from indexed thread.

Returns the value of var held by the thread whose ID is given by srcLane . If the width is less than warpSize , then each subsection of the warp behaves as a separate entity with a starting logical thread ID of 0. If srcLane is outside the range [0:width-1], the value returned corresponds to the value of var held by the srcLane modulo width (i.e. within the same subsection). width must have a value which is a power of 2; results are undefined if width is not a power of 2, or is a number greater than warpSize . Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - half. Is only being read.

- **srcLane** – **[in]** - int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 2-byte word referenced by var from the source thread ID as half .

- __device_ __half2_ **__shfl_up_sync** ( const unsigned int mask, const ___half2_ var, const unsigned int delta, const int width = warpSize )

Exchange a variable between threads within a warp.

Copy from a thread with lower ID relative to the caller.

Calculates a source thread ID by subtracting delta from the caller’s lane ID. The value of var held by the resulting lane ID is returned: in effect, var is shifted up the warp by delta threads. If the width is less than warpSize , then each subsection of the warp behaves as a separate entity with a starting logical thread ID of 0. The source thread index will not wrap around the value of width , so effectively the lower delta threads will be unchanged. width must have a value which is a power of 2; results are undefined if width is not a power of 2, or is a number greater than warpSize . Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**4.5. Half Precision Conversion and Data Movement**

**105**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - half2. Is only being read.

- **delta** – **[in]** - unsigned int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 4-byte word referenced by var from the source thread ID as half2 .

- __device_ __half_ **__shfl_up_sync** ( const unsigned int mask, const ___half_ var, const unsigned int delta, const int width = warpSize )

Exchange a variable between threads within a warp.

Copy from a thread with lower ID relative to the caller.

Calculates a source thread ID by subtracting delta from the caller’s lane ID. The value of var held by the resulting lane ID is returned: in effect, var is shifted up the warp by delta threads. If the width is less than warpSize , then each subsection of the warp behaves as a separate entity with a starting logical thread ID of 0. The source thread index will not wrap around the value of width , so effectively the lower delta threads will be unchanged. width must have a value which is a power of 2; results are undefined if width is not a power of 2, or is a number greater than warpSize . Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

**Chapter 4. Half Precision Intrinsics**

**106**

**CUDA Math API Reference Manual, Release 13.5**

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - half. Is only being read.

- **delta** – **[in]** - unsigned int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 2-byte word referenced by var from the source thread ID as half .

- __device_ __half2_ **__shfl_xor_sync** ( const unsigned int mask, const ___half2_ var, const int laneMask, const int width = warpSize )

Exchange a variable between threads within a warp.

Copy from a thread based on bitwise XOR of own thread ID.

Calculates a source thread ID by performing a bitwise XOR of the caller’s thread ID with laneMask: the value of var held by the resulting thread ID is returned. If the width is less than warpSize , then each group of width consecutive threads are able to access elements from earlier groups of threads, however if they attempt to access elements from later groups of threads their own value of var will be returned. This mode implements a butterfly addressing pattern such as is used in tree reduction and broadcast. Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - half2. Is only being read.

- **laneMask** – **[in]** - int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 4-byte word referenced by var from the source thread ID as half2 .

- __device_ __half_ **__shfl_xor_sync** ( const unsigned int mask, const ___half_ var, const int laneMask, const int width = warpSize )

Exchange a variable between threads within a warp.

**4.5. Half Precision Conversion and Data Movement**

**107**

**CUDA Math API Reference Manual, Release 13.5**

Copy from a thread based on bitwise XOR of own thread ID.

Calculates a source thread ID by performing a bitwise XOR of the caller’s thread ID with laneMask: the value of var held by the resulting thread ID is returned. If the width is less than warpSize , then each group of width consecutive threads are able to access elements from earlier groups of threads, however if they attempt to access elements from later groups of threads their own value of var will be returned. This mode implements a butterfly addressing pattern such as is used in tree reduction and broadcast. Threads may only read data from another thread which is actively participating in the __shfl_*sync () command. If the target thread is inactive, the retrieved value is undefined.

**Note:** For more details about this function, see the Warp Shuffle Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **mask** – **[in]** - unsigned int. Is only being read.

- Indicates the threads participating in the call.

- A bit, representing the thread’s lane ID, must be set for each participating thread to ensure they are properly converged before the intrinsic is executed by the hardware.

- Each calling thread must have its own bit set in the mask and all non-exited threads named in mask must execute the same intrinsic with the same mask , or the result is undefined.

- **var** – **[in]** - half. Is only being read.

- **laneMask** – **[in]** - int. Is only being read.

- **width** – **[in]** - int. Is only being read.

#### **Returns**

Returns the 2-byte word referenced by var from the source thread ID as half .

__host__ __device_ __half_ **__short2half_rd** ( const short int i )

Convert a signed short integer to a half in round-down mode.

Convert the signed short integer value i to a half-precision floating-point value in round-down mode.

#### **Parameters**

**i** – **[in]** - short int. Is only being read.

#### **Returns**

half

   - i converted to half.

- __host__ __device__ __tile_ __half_ **__short2half_rn** ( const short int i )

Convert a signed short integer to a half in round-to-nearest-even mode.

Convert the signed short integer value i to a half-precision floating-point value in round-tonearest-even mode.

#### **Parameters**

**i** – **[in]** - short int. Is only being read.

**Chapter 4. Half Precision Intrinsics**

**108**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

half

▶ i converted to half.

__host__ __device_ __half_ **__short2half_ru** ( const short int i )

Convert a signed short integer to a half in round-up mode.

Convert the signed short integer value i to a half-precision floating-point value in round-up mode.

#### **Parameters**

**i** – **[in]** - short int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device_ __half_ **__short2half_rz** ( const short int i )

Convert a signed short integer to a half in round-towards-zero mode.

Convert the signed short integer value i to a half-precision floating-point value in round-towardszero mode.

#### **Parameters**

**i** – **[in]** - short int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device__ __tile_ __half_ **__short_as_half** ( const short int i )

Reinterprets bits in a signed short integer as a half .

Reinterprets the bits in the signed short integer i as a half-precision floating-point number.

#### **Parameters**

**i** – **[in]** - short int. Is only being read.

#### **Returns**

half

▶ The reinterpreted value.

__device__ void **__stcg** ( ___half2_ *const ptr, const ___half2_ value )

Generates a st.global.cg store instruction.

#### **Parameters**

▶ **ptr** – **[out]** - memory location



<!-- Start of picture text -->
▶ value  –  [in]  - the value to be stored<br><!-- End of picture text -->

__device__ void **__stcg** ( ___half_ *const ptr, const ___half_ value )

Generates a st.global.cg store instruction.

#### **Parameters**

▶ **ptr** – **[out]** - memory location

▶ **value** – **[in]** - the value to be stored

**4.5. Half Precision Conversion and Data Movement**

**109**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ void **__stcs** ( ___half2_ *const ptr, const ___half2_ value ) Generates a st.global.cs store instruction.

#### **Parameters**

   - **ptr** – **[out]** - memory location

   - **value** – **[in]** - the value to be stored

- __device__ void **__stcs** ( ___half_ *const ptr, const ___half_ value ) Generates a st.global.cs store instruction.

#### **Parameters**

   - **ptr** – **[out]** - memory location

   - **value** – **[in]** - the value to be stored

- __device__ void **__stwb** ( ___half2_ *const ptr, const ___half2_ value ) Generates a st.global.wb store instruction.

#### **Parameters**

   - **ptr** – **[out]** - memory location

   - **value** – **[in]** - the value to be stored

- __device__ void **__stwb** ( ___half_ *const ptr, const ___half_ value )

Generates a st.global.wb store instruction.

#### **Parameters**



<!-- Start of picture text -->
▶ ptr  –  [out]  - memory location<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ value  –  [in]  - the value to be stored<br><!-- End of picture text -->

- __device__ void **__stwt** ( ___half_ *const ptr, const ___half_ value )

Generates a st.global.wt store instruction.

#### **Parameters**



<!-- Start of picture text -->
▶ ptr  –  [out]  - memory location<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ value  –  [in]  - the value to be stored<br><!-- End of picture text -->

__device__ void **__stwt** ( ___half2_ *const ptr, const ___half2_ value )

Generates a st.global.wt store instruction.

#### **Parameters**



<!-- Start of picture text -->
▶ ptr  –  [out]  - memory location<br><!-- End of picture text -->

      - **value** – **[in]** - the value to be stored

- __host__ __device_ __half_ **__uint2half_rd** ( const unsigned int i )

   - Convert an unsigned integer to a half in round-down mode.

Convert the unsigned integer value i to a half-precision floating-point value in round-down mode.

**Chapter 4. Half Precision Intrinsics**

**110**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

**i** – **[in]** - unsigned int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device__ __tile_ __half_ **__uint2half_rn** ( const unsigned int i )

Convert an unsigned integer to a half in round-to-nearest-even mode.

Convert the unsigned integer value i to a half-precision floating-point value in round-to-nearesteven mode.

#### **Parameters**

**i** – **[in]** - unsigned int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device_ __half_ **__uint2half_ru** ( const unsigned int i )

Convert an unsigned integer to a half in round-up mode.

Convert the unsigned integer value i to a half-precision floating-point value in round-up mode.

#### **Parameters**

**i** – **[in]** - unsigned int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device_ __half_ **__uint2half_rz** ( const unsigned int i )

Convert an unsigned integer to a half in round-towards-zero mode.

Convert the unsigned integer value i to a half-precision floating-point value in round-towardszero mode.

#### **Parameters**

**i** – **[in]** - unsigned int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device_ __half_ **__ull2half_rd** ( const unsigned long long int i )

Convert an unsigned 64-bit integer to a half in round-down mode.

Convert the unsigned 64-bit integer value i to a half-precision floating-point value in round-down mode.

#### **Parameters**

**i** – **[in]** - unsigned long long int. Is only being read.

#### **Returns**

half

▶ i converted to half.

**4.5. Half Precision Conversion and Data Movement**

**111**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device__ __tile_ __half_ **__ull2half_rn** ( const unsigned long long int i )

Convert an unsigned 64-bit integer to a half in round-to-nearest-even mode.

Convert the unsigned 64-bit integer value i to a half-precision floating-point value in round-tonearest-even mode.

#### **Parameters**

**i** – **[in]** - unsigned long long int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device_ __half_ **__ull2half_ru** ( const unsigned long long int i )

Convert an unsigned 64-bit integer to a half in round-up mode.

Convert the unsigned 64-bit integer value i to a half-precision floating-point value in round-up mode.

#### **Parameters**

**i** – **[in]** - unsigned long long int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device_ __half_ **__ull2half_rz** ( const unsigned long long int i )

Convert an unsigned 64-bit integer to a half in round-towards-zero mode.

Convert the unsigned 64-bit integer value i to a half-precision floating-point value in roundtowards-zero mode.

#### **Parameters**

**i** – **[in]** - unsigned long long int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device_ __half_ **__ushort2half_rd** ( const unsigned short int i )

Convert an unsigned short integer to a half in round-down mode.

Convert the unsigned short integer value i to a half-precision floating-point value in round-down mode.

#### **Parameters**

**i** – **[in]** - unsigned short int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device__ __tile_ __half_ **__ushort2half_rn** ( const unsigned short int i )

Convert an unsigned short integer to a half in round-to-nearest-even mode.

Convert the unsigned short integer value i to a half-precision floating-point value in round-tonearest-even mode.

#### **Parameters**

**i** – **[in]** - unsigned short int. Is only being read.

**Chapter 4. Half Precision Intrinsics**

**112**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

half

▶ i converted to half.

__host__ __device_ __half_ **__ushort2half_ru** ( const unsigned short int i )

Convert an unsigned short integer to a half in round-up mode.

Convert the unsigned short integer value i to a half-precision floating-point value in round-up mode.

#### **Parameters**

**i** – **[in]** - unsigned short int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device_ __half_ **__ushort2half_rz** ( const unsigned short int i )

Convert an unsigned short integer to a half in round-towards-zero mode.

Convert the unsigned short integer value i to a half-precision floating-point value in roundtowards-zero mode.

#### **Parameters**

**i** – **[in]** - unsigned short int. Is only being read.

#### **Returns**

half

▶ i converted to half.

__host__ __device__ __tile_ __half_ **__ushort_as_half** ( const unsigned short int i ) Reinterprets bits in an unsigned short integer as a half .

Reinterprets the bits in the unsigned short integer i as a half-precision floating-point number.

#### **Parameters**

**i** – **[in]** - unsigned short int. Is only being read.

#### **Returns**

half

▶ The reinterpreted value.

__host__ __device_ __half2_ **make_half2** ( const ___half_ x, const ___half_ y )

Vector function, combines two ___half_ numbers into one ___half2_ number.

Combines two input ___half_ numbers, x and y into one ___half2_ number. Input x is stored in low 16 bits of the return value, input y is stored in high 16 bits of the return value.

#### **Parameters**



<!-- Start of picture text -->
▶ x  –  [in]  - half. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ y  –  [in]  - half. Is only being read.<br><!-- End of picture text -->

#### **Returns**

___half2_

▶ The ___half2_ vector with one half equal to x and the other to y .

**4.5. Half Precision Conversion and Data Movement**

**113**

**CUDA Math API Reference Manual, Release 13.5**

## 4.6. Half2 Arithmetic Functions

To use these functions, include the header file cuda_fp16.h in your program.

#### **Functions**

- **__host__ __device__ __half2** **___h2div_ (const __half2 a, const __half2 b)** Performs half2 vector division in round-to-nearest-even mode.

- **__host__ __device__ __half2** **___habs2_ (const __half2 a)** Calculates the absolute value of both halves of the input half2 number and returns the result.

- **__host__ __device__ __half2** **___hadd2_ (const __half2 a, const __half2 b)** Performs half2 vector addition in round-to-nearest-even mode.

- **__host__ __device__ __half2** **___hadd2_rn_ (const __half2 a, const __half2 b)** Performs half2 vector addition in round-to-nearest-even mode.

- **__host__ __device__ __half2** **___hadd2_sat_ (const __half2 a, const __half2 b)** Performs half2 vector addition in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__device__ __half2** **___hcmadd_ (const __half2 a, const __half2 b, const __half2 c)** Performs fast complex multiply-accumulate.

- **__device__ __half2** **___hfma2_ (const __half2 a, const __half2 b, const __half2 c)** Performs half2 vector fused multiply-add in round-to-nearest-even mode.

- **__device__ __half2** **___hfma2_relu_ (const __half2 a, const __half2 b, const __half2 c)** Performs half2 vector fused multiply-add in round-to-nearest-even mode with relu saturation.

- **__device__ __half2** **___hfma2_sat_ (const __half2 a, const __half2 b, const __half2 c)** Performs half2 vector fused multiply-add in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__host__ __device__ __half2** **___hmul2_ (const __half2 a, const __half2 b)** Performs half2 vector multiplication in round-to-nearest-even mode.

- **__host__ __device__ __half2** **___hmul2_rn_ (const __half2 a, const __half2 b)** Performs half2 vector multiplication in round-to-nearest-even mode.

- **__host__ __device__ __half2** **___hmul2_sat_ (const __half2 a, const __half2 b)** Performs half2 vector multiplication in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__host__ __device__ __half2** **___hneg2_ (const __half2 a)** Negates both halves of the input half2 number and returns the result.

- **__host__ __device__ __half2** **___hsub2_ (const __half2 a, const __half2 b)** Performs half2 vector subtraction in round-to-nearest-even mode.

- **__host__ __device__ __half2** **___hsub2_rn_ (const __half2 a, const __half2 b)** Performs half2 vector subtraction in round-to-nearest-even mode.

- **__host__ __device__ __half2** **___hsub2_sat_ (const __half2 a, const __half2 b)** Performs half2 vector subtraction in round-to-nearest-even mode, with saturation to [0.0, 1.0].

- **__device__ __half2** **_atomicAdd_ (__half2 *const address, const __half2 val)** Vector add val to the value stored at address in global or shared memory, and writes this value back to address .

**Chapter 4. Half Precision Intrinsics**

**114**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __half2** **_operator*_ (const __half2 &lh, const __half2 &rh)** Performs packed half multiplication operation.

- **__host__ __device__ __half2 &** **_operator*=_ (__half2 &lh, const __half2 &rh)** Performs packed half compound assignment with multiplication operation.

- **__host__ __device__ __half2** **_operator+_ (const __half2 &h)** Implements packed half unary plus operator, returns input value.

- **__host__ __device__ __half2** **_operator+_ (const __half2 &lh, const __half2 &rh)** Performs packed half addition operation.

- **__host__ __device__ __half2** **_operator++_ (__half2 &h, const int ignored)** Performs packed half postfix increment operation.

- **__host__ __device__ __half2 &** **_operator++_ (__half2 &h)** Performs packed half prefix increment operation.

- **__host__ __device__ __half2 &** **_operator+=_ (__half2 &lh, const __half2 &rh)** Performs packed half compound assignment with addition operation.

- **__host__ __device__ __half2** **_operator-_ (const __half2 &h)** Implements packed half unary minus operator.

- **__host__ __device__ __half2** **_operator-_ (const __half2 &lh, const __half2 &rh)** Performs packed half subtraction operation.

- **__host__ __device__ __half2 &** **_operator–_ (__half2 &h)** Performs packed half prefix decrement operation.

- **__host__ __device__ __half2** **_operator–_ (__half2 &h, const int ignored)** Performs packed half postfix decrement operation.

- **__host__ __device__ __half2 &** **_operator-=_ (__half2 &lh, const __half2 &rh)** Performs packed half compound assignment with subtraction operation.

- **__host__ __device__ __half2** **_operator/_ (const __half2 &lh, const __half2 &rh)** Performs packed half division operation.

- **__host__ __device__ __half2 &** **_operator/=_ (__half2 &lh, const __half2 &rh)** Performs packed half compound assignment with division operation.

### 4.6.1. Functions

- __host__ __device_ __half2_ **__h2div** ( const ___half2_ a, const ___half2_ b ) Performs half2 vector division in round-to-nearest-even mode.

Divides half2 input vector a by input vector b in round-to-nearest-even mode.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- The elementwise division of a with b .

**4.6. Half2 Arithmetic Functions**

**115**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device_ __half2_ **__habs2** ( const ___half2_ a ) Calculates the absolute value of both halves of the input half2 number and returns the result. Calculates the absolute value of both halves of the input half2 number and returns the result.

#### **See also:**

___habs(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ Returns a with the absolute value of both halves.

__host__ __device_ __half2_ **__hadd2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector addition in round-to-nearest-even mode.

Performs half2 vector add of inputs a and b , in round-to-nearest-even mode.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The sum of vectors a and b .

__host__ __device_ __half2_ **__hadd2_rn** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector addition in round-to-nearest-even mode.

Performs half2 vector add of inputs a and b , in round-to-nearest-even mode. Prevents floatingpoint contractions of mul+add into fma.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half2

▶ The sum of vectors a and b .

__host__ __device_ __half2_ **__hadd2_sat** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector addition in round-to-nearest-even mode, with saturation to [0.0, 1.0].

Performs half2 vector add of inputs a and b , in round-to-nearest-even mode, and clamps the results to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

**Chapter 4. Half Precision Intrinsics**

**116**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

half2

▶ The sum of a and b , with respect to saturation.

__device_ __half2_ **__hcmadd** ( const ___half2_ a, const ___half2_ b, const ___half2_ c )

Performs fast complex multiply-accumulate.

Interprets vector half2 input pairs a , b , and c as complex numbers in half precision: (a.x + I*a.y), (b.x + I*b.y), (c.x + I*c.y) and performs complex multiply-accumulate operation: a*b + c in a simple way: ((a.x*b.x + c.x) - a.y*b.y) + I*((a.x*b.y + c.y) + a.y*b.x)

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

- **c** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- The result of complex multiply-accumulate operation on complex numbers a , b , and c

- ___half2_ result = __hcmadd(a, b, c) is numerically in agreement with:

- result.x = __hfma(-a.y, b.y, __hfma(a.x, b.x, c.x))

- result.y = __hfma( a.y, b.x, __hfma(a.x, b.y, c.y))

__device_ __half2_ **__hfma2** ( const ___half2_ a, const ___half2_ b, const ___half2_ c )

Performs half2 vector fused multiply-add in round-to-nearest-even mode.

Performs half2 vector multiply on inputs a and b , then performs a half2 vector add of the result with c , rounding the result once in round-to-nearest-even mode.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

- **c** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The result of elementwise fused multiply-add operation on vectors a , b , and c .

__device_ __half2_ **__hfma2_relu** ( const ___half2_ a, const ___half2_ b, const ___half2_ c )

Performs half2 vector fused multiply-add in round-to-nearest-even mode with relu saturation.

Performs half2 vector multiply on inputs a and b , then performs a half2 vector add of the result with c , rounding the result once in round-to-nearest-even mode. Then negative result is clamped to 0. NaN result is converted to canonical NaN.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

**4.6. Half2 Arithmetic Functions**

**117**

**CUDA Math API Reference Manual, Release 13.5**

- **c** – **[in]** - half2. Is only being read.

#### **Returns**

half2

   - The result of elementwise fused multiply-add operation on vectors a , b , and c with relu saturation.

- __device_ __half2_ **__hfma2_sat** ( const ___half2_ a, const ___half2_ b, const ___half2_ c )

Performs half2 vector fused multiply-add in round-to-nearest-even mode, with saturation to [0.0, 1.0].

Performs half2 vector multiply on inputs a and b , then performs a half2 vector add of the result with c , rounding the result once in round-to-nearest-even mode, and clamps the results to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

- **c** – **[in]** - half2. Is only being read.

#### **Returns**

half2

   - The result of elementwise fused multiply-add operation on vectors a , b , and c , with respect to saturation.

- __host__ __device_ __half2_ **__hmul2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector multiplication in round-to-nearest-even mode.

Performs half2 vector multiplication of inputs a and b , in round-to-nearest-even mode.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

   - The result of elementwise multiplying the vectors a and b .

- __host__ __device_ __half2_ **__hmul2_rn** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector multiplication in round-to-nearest-even mode.

Performs half2 vector multiplication of inputs a and b , in round-to-nearest-even mode. Prevents floating-point contractions of mul+add or sub into fma.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half2

- The result of elementwise multiplying the vectors a and b .

**Chapter 4. Half Precision Intrinsics**

**118**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device_ __half2_ **__hmul2_sat** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector multiplication in round-to-nearest-even mode, with saturation to [0.0, 1.0].

Performs half2 vector multiplication of inputs a and b , in round-to-nearest-even mode, and clamps the results to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- The result of elementwise multiplication of vectors a and b , with respect to saturation.

__host__ __device_ __half2_ **__hneg2** ( const ___half2_ a )

Negates both halves of the input half2 number and returns the result.

Negates both halves of the input half2 number a and returns the result.

#### **See also:**

___hneg(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- Returns a with both halves negated.

__host__ __device_ __half2_ **__hsub2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector subtraction in round-to-nearest-even mode.

Subtracts half2 input vector b from input vector a in round-to-nearest-even mode.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half2

▶ The subtraction of vector b from a .

__host__ __device_ __half2_ **__hsub2_rn** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector subtraction in round-to-nearest-even mode.

Subtracts half2 input vector b from input vector a in round-to-nearest-even mode. Prevents floating-point contractions of mul+sub into fma.

#### **Parameters**

**4.6. Half2 Arithmetic Functions**

**119**

**CUDA Math API Reference Manual, Release 13.5**

- **a** – **[in]** - half2. Is only being read.

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The subtraction of vector b from a .

__host__ __device_ __half2_ **__hsub2_sat** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector subtraction in round-to-nearest-even mode, with saturation to [0.0, 1.0]. Subtracts half2 input vector b from input vector a in round-to-nearest-even mode, and clamps the results to range [0.0, 1.0]. NaN results are flushed to +0.0.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

   - The subtraction of vector b from a , with respect to saturation.

- __device_ __half2_ **atomicAdd** ( ___half2_ *const address, const ___half2_ val )

Vector add val to the value stored at address in global or shared memory, and writes this value back to address .

The atomicity of the add operation is guaranteed separately for each of the two ___half_ elements; the entire ___half2_ is not guaranteed to be atomic as a single 32-bit access.

The location of address must be in global or shared memory. This operation has undefined behavior otherwise. This operation is natively supported by devices of compute capability 6.x and higher, older devices use emulation path.

**Note:** For more details about this function, see the Atomic Functions section in the CUDA C++ Programming Guide.

#### **Parameters**

- **address** – **[in]** - half2*. An address in global or shared memory.

- **val** – **[in]** - half2. The value to be added.

#### **Returns**

half2

   - The old value read from address .

- __host__ __device_ __half2_ **operator*** ( const ___half2_ &lh, const ___half2_ &rh ) Performs packed half multiplication operation.

#### **See also:**

___hmul2(__half2, __half2)_

**Chapter 4. Half Precision Intrinsics**

**120**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device_ __half2_ & **operator*=** ( ___half2_ &lh, const ___half2_ &rh ) Performs packed half compound assignment with multiplication operation.

#### **See also:**

___hmul2(__half2, __half2)_

__host__ __device_ __half2_ **operator+** ( const ___half2_ &h )

Implements packed half unary plus operator, returns input value.

- __host__ __device_ __half2_ **operator+** ( const ___half2_ &lh, const ___half2_ &rh ) Performs packed half addition operation.

#### **See also:**

___hadd2(__half2, __half2)_

__host__ __device_ __half2_ **operator++** ( ___half2_ &h, const int ignored ) Performs packed half postfix increment operation.

#### **See also:**

___hadd2(__half2, __half2)_

__host__ __device_ __half2_ & **operator++** ( ___half2_ &h ) Performs packed half prefix increment operation.

#### **See also:**

___hadd2(__half2, __half2)_

__host__ __device_ __half2_ & **operator+=** ( ___half2_ &lh, const ___half2_ &rh ) Performs packed half compound assignment with addition operation.

#### **See also:**

___hadd2(__half2, __half2)_

__host__ __device_ __half2_ **operator-** ( const ___half2_ &h ) Implements packed half unary minus operator.

**See also:**

___hneg2(__half2)_

__host__ __device_ __half2_ **operator-** ( const ___half2_ &lh, const ___half2_ &rh ) Performs packed half subtraction operation.

**See also:**

___hsub2(__half2, __half2)_

**4.6. Half2 Arithmetic Functions**

**121**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device_ __half2_ & **operator--** ( ___half2_ &h ) Performs packed half prefix decrement operation.

#### **See also:**

___hsub2(__half2, __half2)_

__host__ __device_ __half2_ **operator--** ( ___half2_ &h, const int ignored ) Performs packed half postfix decrement operation.

#### **See also:**

___hsub2(__half2, __half2)_

__host__ __device_ __half2_ & **operator-=** ( ___half2_ &lh, const ___half2_ &rh ) Performs packed half compound assignment with subtraction operation.

#### **See also:**

___hsub2(__half2, __half2)_

__host__ __device_ __half2_ **operator∕** ( const ___half2_ &lh, const ___half2_ &rh ) Performs packed half division operation.

#### **See also:**

___h2div(__half2, __half2)_

__host__ __device_ __half2_ & **operator∕=** ( ___half2_ &lh, const ___half2_ &rh ) Performs packed half compound assignment with division operation.

**See also:**

___h2div(__half2, __half2)_

## 4.7. Half2 Comparison Functions

To use these functions, include the header file cuda_fp16.h in your program.

**Chapter 4. Half Precision Intrinsics**

**122**

**CUDA Math API Reference Manual, Release 13.5**

#### **Functions**

- **__host__ __device__ bool** **___hbeq2_ (const __half2 a, const __half2 b)** Performs half2 vector if-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbequ2_ (const __half2 a, const __half2 b)** Performs half2 vector unordered if-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbge2_ (const __half2 a, const __half2 b)** Performs half2 vector greater-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbgeu2_ (const __half2 a, const __half2 b)** Performs half2 vector unordered greater-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbgt2_ (const __half2 a, const __half2 b)** Performs half2 vector greater-than comparison and returns boolean true if both half results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbgtu2_ (const __half2 a, const __half2 b)** Performs half2 vector unordered greater-than comparison and returns boolean true if both half results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hble2_ (const __half2 a, const __half2 b)** Performs half2 vector less-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbleu2_ (const __half2 a, const __half2 b)** Performs half2 vector unordered less-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hblt2_ (const __half2 a, const __half2 b)** Performs half2 vector less-than comparison and returns boolean true if both half results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbltu2_ (const __half2 a, const __half2 b)** Performs half2 vector unordered less-than comparison and returns boolean true if both half results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbne2_ (const __half2 a, const __half2 b)** Performs half2 vector not-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

- **__host__ __device__ bool** **___hbneu2_ (const __half2 a, const __half2 b)** Performs half2 vector unordered not-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

- **__host__ __device__ __half2** **___heq2_ (const __half2 a, const __half2 b)** Performs half2 vector if-equal comparison.

- **__host__ __device__ unsigned int** **___heq2_mask_ (const __half2 a, const __half2 b)** Performs half2 vector if-equal comparison.

- **__host__ __device__ __half2** **___hequ2_ (const __half2 a, const __half2 b)** Performs half2 vector unordered if-equal comparison.

- **__host__ __device__ unsigned int** **___hequ2_mask_ (const __half2 a, const __half2 b)** Performs half2 vector unordered if-equal comparison.

**4.7. Half2 Comparison Functions**

**123**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __half2** **___hge2_ (const __half2 a, const __half2 b)** Performs half2 vector greater-equal comparison.

- **__host__ __device__ unsigned int** **___hge2_mask_ (const __half2 a, const __half2 b)** Performs half2 vector greater-equal comparison.

- **__host__ __device__ __half2** **___hgeu2_ (const __half2 a, const __half2 b)** Performs half2 vector unordered greater-equal comparison.

- **__host__ __device__ unsigned int** **___hgeu2_mask_ (const __half2 a, const __half2 b)** Performs half2 vector unordered greater-equal comparison.

- **__host__ __device__ __half2** **___hgt2_ (const __half2 a, const __half2 b)** Performs half2 vector greater-than comparison.

- **__host__ __device__ unsigned int** **___hgt2_mask_ (const __half2 a, const __half2 b)** Performs half2 vector greater-than comparison.

- **__host__ __device__ __half2** **___hgtu2_ (const __half2 a, const __half2 b)** Performs half2 vector unordered greater-than comparison.

- **__host__ __device__ unsigned int** **___hgtu2_mask_ (const __half2 a, const __half2 b)** Performs half2 vector unordered greater-than comparison.

- **__host__ __device__ __half2** **___hisnan2_ (const __half2 a)** Determine whether half2 argument is a NaN.

- **__host__ __device__ __half2** **___hle2_ (const __half2 a, const __half2 b)** Performs half2 vector less-equal comparison.

- **__host__ __device__ unsigned int** **___hle2_mask_ (const __half2 a, const __half2 b)** Performs half2 vector less-equal comparison.

- **__host__ __device__ __half2** **___hleu2_ (const __half2 a, const __half2 b)** Performs half2 vector unordered less-equal comparison.

- **__host__ __device__ unsigned int** **___hleu2_mask_ (const __half2 a, const __half2 b)** Performs half2 vector unordered less-equal comparison.

- **__host__ __device__ __half2** **___hlt2_ (const __half2 a, const __half2 b)** Performs half2 vector less-than comparison.

- **__host__ __device__ unsigned int** **___hlt2_mask_ (const __half2 a, const __half2 b)** Performs half2 vector less-than comparison.

- **__host__ __device__ __half2** **___hltu2_ (const __half2 a, const __half2 b)** Performs half2 vector unordered less-than comparison.

- **__host__ __device__ unsigned int** **___hltu2_mask_ (const __half2 a, const __half2 b)** Performs half2 vector unordered less-than comparison.

- **__host__ __device__ __half2** **___hmax2_ (const __half2 a, const __half2 b)** Calculates half2 vector maximum of two inputs.

- **__host__ __device__ __half2** **___hmax2_nan_ (const __half2 a, const __half2 b)** Calculates half2 vector maximum of two inputs, NaNs pass through.

- **__host__ __device__ __half2** **___hmin2_ (const __half2 a, const __half2 b)** Calculates half2 vector minimum of two inputs.

- **__host__ __device__ __half2** **___hmin2_nan_ (const __half2 a, const __half2 b)** Calculates half2 vector minimum of two inputs, NaNs pass through.

**Chapter 4. Half Precision Intrinsics**

**124**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __half2** **___hne2_ (const __half2 a, const __half2 b)** Performs half2 vector not-equal comparison.

- **__host__ __device__ unsigned int** **___hne2_mask_ (const __half2 a, const __half2 b)** Performs half2 vector not-equal comparison.

- **__host__ __device__ __half2** **___hneu2_ (const __half2 a, const __half2 b)** Performs half2 vector unordered not-equal comparison.

- **__host__ __device__ unsigned int** **___hneu2_mask_ (const __half2 a, const __half2 b)** Performs half2 vector unordered not-equal comparison.

- **__host__ __device__ bool** **_operator!=_ (const __half2 &lh, const __half2 &rh)** Performs packed half unordered compare not-equal operation.

- **__host__ __device__ bool** **_operator<_ (const __half2 &lh, const __half2 &rh)** Performs packed half ordered less-than compare operation.

- **__host__ __device__ bool** **_operator<=_ (const __half2 &lh, const __half2 &rh)** Performs packed half ordered less-or-equal compare operation.

- **__host__ __device__ bool** **_operator==_ (const __half2 &lh, const __half2 &rh)** Performs packed half ordered compare equal operation.

- **__host__ __device__ bool** **_operator>_ (const __half2 &lh, const __half2 &rh)** Performs packed half ordered greater-than compare operation.

- **__host__ __device__ bool** **_operator>=_ (const __half2 &lh, const __half2 &rh)** Performs packed half ordered greater-or-equal compare operation.

### 4.7.1. Functions

- __host__ __device__ bool **__hbeq2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector if-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

Performs half2 vector if-equal comparison of inputs a and b . The bool result is set to true only if both half if-equal comparisons evaluate to true, or false otherwise. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

bool

   - true if both half results of if-equal comparison of vectors a and b are true;

   - false otherwise.

- __host__ __device__ bool **__hbequ2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered if-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

**4.7. Half2 Comparison Functions**

**125**

**CUDA Math API Reference Manual, Release 13.5**

Performs half2 vector if-equal comparison of inputs a and b . The bool result is set to true only if both half if-equal comparisons evaluate to true, or false otherwise. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

bool

- true if both half results of unordered if-equal comparison of vectors a and b are true;

- false otherwise.

__host__ __device__ bool **__hbge2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector greater-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

Performs half2 vector greater-equal comparison of inputs a and b . The bool result is set to true only if both half greater-equal comparisons evaluate to true, or false otherwise. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

- true if both half results of greater-equal comparison of vectors a and b are true;

- false otherwise.

__host__ __device__ bool **__hbgeu2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered greater-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

Performs half2 vector greater-equal comparison of inputs a and b . The bool result is set to true only if both half greater-equal comparisons evaluate to true, or false otherwise. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

bool

- true if both half results of unordered greater-equal comparison of vectors a and b are true;

- false otherwise.

**Chapter 4. Half Precision Intrinsics**

**126**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ bool **__hbgt2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector greater-than comparison and returns boolean true if both half results are true, boolean false otherwise.

Performs half2 vector greater-than comparison of inputs a and b . The bool result is set to true only if both half greater-than comparisons evaluate to true, or false otherwise. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

bool

- true if both half results of greater-than comparison of vectors a and b are true;

- false otherwise.

__host__ __device__ bool **__hbgtu2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered greater-than comparison and returns boolean true if both half results are true, boolean false otherwise.

Performs half2 vector greater-than comparison of inputs a and b . The bool result is set to true only if both half greater-than comparisons evaluate to true, or false otherwise. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

bool

- true if both half results of unordered greater-than comparison of vectors a and b are true;

- false otherwise.

__host__ __device__ bool **__hble2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector less-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

Performs half2 vector less-equal comparison of inputs a and b . The bool result is set to true only if both half less-equal comparisons evaluate to true, or false otherwise. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

bool

▶ true if both half results of less-equal comparison of vectors a and b are true;

**4.7. Half2 Comparison Functions**

**127**

**CUDA Math API Reference Manual, Release 13.5**

#### ▶ false otherwise.

__host__ __device__ bool **__hbleu2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered less-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

Performs half2 vector less-equal comparison of inputs a and b . The bool result is set to true only if both half less-equal comparisons evaluate to true, or false otherwise. NaN inputs generate true results.

#### **Parameters**

▶ **a** – **[in]** - half2. Is only being read.

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

bool

- true if both half results of unordered less-equal comparison of vectors a and b are true;

- false otherwise.

__host__ __device__ bool **__hblt2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector less-than comparison and returns boolean true if both half results are true, boolean false otherwise.

Performs half2 vector less-than comparison of inputs a and b . The bool result is set to true only if both half less-than comparisons evaluate to true, or false otherwise. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

bool

- true if both half results of less-than comparison of vectors a and b are true;

- false otherwise.

__host__ __device__ bool **__hbltu2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered less-than comparison and returns boolean true if both half results are true, boolean false otherwise.

Performs half2 vector less-than comparison of inputs a and b . The bool result is set to true only if both half less-than comparisons evaluate to true, or false otherwise. NaN inputs generate true results.

#### **Parameters**

▶ **a** – **[in]** - half2. Is only being read. ▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

bool

**Chapter 4. Half Precision Intrinsics**

**128**

**CUDA Math API Reference Manual, Release 13.5**

- true if both half results of unordered less-than comparison of vectors a and b are true;

▶ false otherwise.

__host__ __device__ bool **__hbne2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector not-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

Performs half2 vector not-equal comparison of inputs a and b . The bool result is set to true only if both half not-equal comparisons evaluate to true, or false otherwise. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

bool

▶ true if both half results of not-equal comparison of vectors a and b are true,

- false otherwise.

__host__ __device__ bool **__hbneu2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered not-equal comparison and returns boolean true if both half results are true, boolean false otherwise.

Performs half2 vector not-equal comparison of inputs a and b . The bool result is set to true only if both half not-equal comparisons evaluate to true, or false otherwise. NaN inputs generate true results.

#### **Parameters**

▶ **a** – **[in]** - half2. Is only being read.

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

bool

- true if both half results of unordered not-equal comparison of vectors a and b are true;

- false otherwise.

__host__ __device_ __half2_ **__heq2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector if-equal comparison.

Performs half2 vector if-equal comparison of inputs a and b . The corresponding half results are set to 1.0 for true, or 0.0 for false. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

**4.7. Half2 Comparison Functions**

**129**

**CUDA Math API Reference Manual, Release 13.5**

   - The vector result of if-equal comparison of vectors a and b .

- __host__ __device__ unsigned int **__heq2_mask** ( const ___half2_ a, const ___half2_ b ) Performs half2 vector if-equal comparison.

Performs half2 vector if-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate false results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

unsigned int

   - The vector mask result of if-equal comparison of vectors a and b .

- __host__ __device_ __half2_ **__hequ2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered if-equal comparison.

Performs half2 vector if-equal comparison of inputs a and b . The corresponding half results are set to 1.0 for true, or 0.0 for false. NaN inputs generate true results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half2

   - The vector result of unordered if-equal comparison of vectors a and b .

- __host__ __device__ unsigned int **__hequ2_mask** ( const ___half2_ a, const ___half2_ b ) Performs half2 vector unordered if-equal comparison.

Performs half2 vector if-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate true results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

unsigned int

   - The vector mask result of unordered if-equal comparison of vectors a and b .

- __host__ __device_ __half2_ **__hge2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector greater-equal comparison.

Performs half2 vector greater-equal comparison of inputs a and b . The corresponding half results are set to 1.0 for true, or 0.0 for false. NaN inputs generate false results.

#### **Parameters**

**Chapter 4. Half Precision Intrinsics**

**130**

**CUDA Math API Reference Manual, Release 13.5**

- **a** – **[in]** - half2. Is only being read.

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- The vector result of greater-equal comparison of vectors a and b .

__host__ __device__ unsigned int **__hge2_mask** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector greater-equal comparison.

Performs half2 vector greater-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

unsigned int

- The vector mask result of greater-equal comparison of vectors a and b .

__host__ __device_ __half2_ **__hgeu2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered greater-equal comparison.

Performs half2 vector greater-equal comparison of inputs a and b . The corresponding half results are set to 1.0 for true, or 0.0 for false. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

   - The half2 vector result of unordered greater-equal comparison of vectors a and b .

- __host__ __device__ unsigned int **__hgeu2_mask** ( const ___half2_ a, const ___half2_ b ) Performs half2 vector unordered greater-equal comparison.

Performs half2 vector greater-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

unsigned int

- The vector mask result of unordered greater-equal comparison of vectors a and b .

**4.7. Half2 Comparison Functions**

**131**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device_ __half2_ **__hgt2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector greater-than comparison.

Performs half2 vector greater-than comparison of inputs a and b . The corresponding half results are set to 1.0 for true, or 0.0 for false. NaN inputs generate false results.

#### **Parameters**

▶ **a** – **[in]** - half2. Is only being read.

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

   - The vector result of greater-than comparison of vectors a and b .

- __host__ __device__ unsigned int **__hgt2_mask** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector greater-than comparison.

Performs half2 vector greater-than comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

unsigned int

▶ The vector mask result of greater-than comparison of vectors a and b .

__host__ __device_ __half2_ **__hgtu2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered greater-than comparison.

Performs half2 vector greater-than comparison of inputs a and b . The corresponding half results are set to 1.0 for true, or 0.0 for false. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half2

- The half2 vector result of unordered greater-than comparison of vectors a and b .

__host__ __device__ unsigned int **__hgtu2_mask** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered greater-than comparison.

Performs half2 vector greater-than comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate true results.

#### **Parameters**

▶ **a** – **[in]** - half2. Is only being read.

**Chapter 4. Half Precision Intrinsics**

**132**

**CUDA Math API Reference Manual, Release 13.5**

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

unsigned int

- The vector mask result of unordered greater-than comparison of vectors a and b .

__host__ __device_ __half2_ **__hisnan2** ( const ___half2_ a )

Determine whether half2 argument is a NaN.

Determine whether each half of input half2 number a is a NaN.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- The half2 with the corresponding half results set to 1.0 for NaN, 0.0 otherwise.

__host__ __device_ __half2_ **__hle2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector less-equal comparison.

Performs half2 vector less-equal comparison of inputs a and b . The corresponding half results are set to 1.0 for true, or 0.0 for false. NaN inputs generate false results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half2

- The half2 result of less-equal comparison of vectors a and b .

__host__ __device__ unsigned int **__hle2_mask** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector less-equal comparison.

Performs half2 vector less-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate false results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

unsigned int

▶ The vector mask result of less-equal comparison of vectors a and b .

__host__ __device_ __half2_ **__hleu2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered less-equal comparison.

Performs half2 vector less-equal comparison of inputs a and b . The corresponding half results are set to 1.0 for true, or 0.0 for false. NaN inputs generate true results.

#### **Parameters**

**4.7. Half2 Comparison Functions**

**133**

**CUDA Math API Reference Manual, Release 13.5**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

   - The vector result of unordered less-equal comparison of vectors a and b .

- __host__ __device__ unsigned int **__hleu2_mask** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered less-equal comparison.

Performs half2 vector less-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

unsigned int

   - The vector mask result of unordered less-equal comparison of vectors a and b .

- __host__ __device_ __half2_ **__hlt2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector less-than comparison.

Performs half2 vector less-than comparison of inputs a and b . The corresponding half results are set to 1.0 for true, or 0.0 for false. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

   - The half2 vector result of less-than comparison of vectors a and b .

- __host__ __device__ unsigned int **__hlt2_mask** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector less-than comparison.

Performs half2 vector less-than comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

unsigned int

- The vector mask result of less-than comparison of vectors a and b .

**Chapter 4. Half Precision Intrinsics**

**134**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device_ __half2_ **__hltu2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered less-than comparison.

Performs half2 vector less-than comparison of inputs a and b . The corresponding half results are set to 1.0 for true, or 0.0 for false. NaN inputs generate true results.

#### **Parameters**

▶ **a** – **[in]** - half2. Is only being read. ▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- The vector result of unordered less-than comparison of vectors a and b .

__host__ __device__ unsigned int **__hltu2_mask** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered less-than comparison.

Performs half2 vector less-than comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate true results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

unsigned int

▶ The vector mask result of unordered less-than comparison of vectors a and b .

__host__ __device_ __half2_ **__hmax2** ( const ___half2_ a, const ___half2_ b )

Calculates half2 vector maximum of two inputs.

Calculates half2 vector max( a , b ). Elementwise half operation is defined as ( a > b ) ? a : b .

- If either of inputs is NaN, the other input is returned.

- If both inputs are NaNs, then canonical NaN is returned.

- If values of both inputs are 0.0, then +0.0 > -0.0

- The result of elementwise maximum of vectors a and b

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half2

__host__ __device_ __half2_ **__hmax2_nan** ( const ___half2_ a, const ___half2_ b ) Calculates half2 vector maximum of two inputs, NaNs pass through.

Calculates half2 vector max( a , b ). Elementwise half operation is defined as ( a > b ) ? a : b .

- If either of inputs is NaN, then canonical NaN is returned.

**4.7. Half2 Comparison Functions**

**135**

**CUDA Math API Reference Manual, Release 13.5**

- If values of both inputs are 0.0, then +0.0 > -0.0

- The result of elementwise maximum of vectors a and b , with NaNs pass through

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- __host__ __device_ __half2_ **__hmin2** ( const ___half2_ a, const ___half2_ b ) Calculates half2 vector minimum of two inputs.

Calculates half2 vector min( a , b ). Elementwise half operation is defined as ( a < b ) ? a : b .

- If either of inputs is NaN, the other input is returned.

- If both inputs are NaNs, then canonical NaN is returned.

- If values of both inputs are 0.0, then +0.0 > -0.0

- The result of elementwise minimum of vectors a and b

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

- **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- __host__ __device_ __half2_ **__hmin2_nan** ( const ___half2_ a, const ___half2_ b ) Calculates half2 vector minimum of two inputs, NaNs pass through.

Calculates half2 vector min( a , b ). Elementwise half operation is defined as ( a < b ) ? a : b .

- If either of inputs is NaN, then canonical NaN is returned.

- If values of both inputs are 0.0, then +0.0 > -0.0

- The result of elementwise minimum of vectors a and b , with NaNs pass through

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- __host__ __device_ __half2_ **__hne2** ( const ___half2_ a, const ___half2_ b ) Performs half2 vector not-equal comparison.

Performs half2 vector not-equal comparison of inputs a and b . The corresponding half results are set to 1.0 for true, or 0.0 for false. NaN inputs generate false results.

**Chapter 4. Half Precision Intrinsics**

**136**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

▶ **a** – **[in]** - half2. Is only being read.

▶ **b** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The vector result of not-equal comparison of vectors a and b .

__host__ __device__ unsigned int **__hne2_mask** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector not-equal comparison.

Performs half2 vector not-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate false results.

#### **Parameters**

- **a** – **[in]** - half2. Is only being read.



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

unsigned int

- The vector mask result of not-equal comparison of vectors a and b .

__host__ __device_ __half2_ **__hneu2** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered not-equal comparison.

Performs half2 vector not-equal comparison of inputs a and b . The corresponding half results are set to 1.0 for true, or 0.0 for false. NaN inputs generate true results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

half2

- The vector result of unordered not-equal comparison of vectors a and b .

__host__ __device__ unsigned int **__hneu2_mask** ( const ___half2_ a, const ___half2_ b )

Performs half2 vector unordered not-equal comparison.

Performs half2 vector not-equal comparison of inputs a and b . The corresponding unsigned bits are set to 0xFFFF for true, or 0x0 for false. NaN inputs generate true results.

#### **Parameters**



<!-- Start of picture text -->
▶ a  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->



<!-- Start of picture text -->
▶ b  –  [in]  - half2. Is only being read.<br><!-- End of picture text -->

#### **Returns**

unsigned int

▶ The vector mask result of unordered not-equal comparison of vectors a and b .

**4.7. Half2 Comparison Functions**

**137**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device__ bool **operator!=** ( const ___half2_ &lh, const ___half2_ &rh ) Performs packed half unordered compare not-equal operation.

#### **See also:**

___hbneu2(__half2, __half2)_

__host__ __device__ bool **operator<** ( const ___half2_ &lh, const ___half2_ &rh ) Performs packed half ordered less-than compare operation.

#### **See also:**

___hblt2(__half2, __half2)_

__host__ __device__ bool **operator<=** ( const ___half2_ &lh, const ___half2_ &rh ) Performs packed half ordered less-or-equal compare operation.

#### **See also:**

___hble2(__half2, __half2)_

__host__ __device__ bool **operator==** ( const ___half2_ &lh, const ___half2_ &rh ) Performs packed half ordered compare equal operation.

#### **See also:**

___hbeq2(__half2, __half2)_

__host__ __device__ bool **operator>** ( const ___half2_ &lh, const ___half2_ &rh ) Performs packed half ordered greater-than compare operation.

#### **See also:**

___hbgt2(__half2, __half2)_

__host__ __device__ bool **operator>=** ( const ___half2_ &lh, const ___half2_ &rh ) Performs packed half ordered greater-or-equal compare operation.

#### **See also:**

___hbge2(__half2, __half2)_

**Chapter 4. Half Precision Intrinsics**

**138**

**CUDA Math API Reference Manual, Release 13.5**

## 4.8. Half2 Math Functions

To use these functions, include the header file cuda_fp16.h in your program.

#### **Functions**

- **__device__ __half2** **_h2ceil_ (const __half2 h)** Calculate half2 vector ceiling of the input argument.

- **__device__ __half2** **_h2cos_ (const __half2 a)** Calculates half2 vector cosine in round-to-nearest-even mode.

- **__device__ __half2** **_h2exp_ (const __half2 a)** Calculates half2 vector exponential function in round-to-nearest-even mode.

- **__device__ __half2** **_h2exp10_ (const __half2 a)** Calculates half2 vector decimal exponential function in round-to-nearest-even mode.

- **__device__ __half2** **_h2exp2_ (const __half2 a)** Calculates half2 vector binary exponential function in round-to-nearest-even mode.

- **__device__ __half2** **_h2floor_ (const __half2 h)**

Calculate the largest integer less than or equal to h .

- **__device__ __half2** **_h2log_ (const __half2 a)** Calculates half2 vector natural logarithm in round-to-nearest-even mode.

- **__device__ __half2** **_h2log10_ (const __half2 a)** Calculates half2 vector decimal logarithm in round-to-nearest-even mode.

- **__device__ __half2** **_h2log2_ (const __half2 a)** Calculates half2 vector binary logarithm in round-to-nearest-even mode.

- **__device__ __half2** **_h2rcp_ (const __half2 a)** Calculates half2 vector reciprocal in round-to-nearest-even mode.

- **__device__ __half2** **_h2rint_ (const __half2 h)** Round input to nearest integer value in half-precision floating-point number.

- **__device__ __half2** **_h2rsqrt_ (const __half2 a)** Calculates half2 vector reciprocal square root in round-to-nearest-even mode.

- **__device__ __half2** **_h2sin_ (const __half2 a)** Calculates half2 vector sine in round-to-nearest-even mode.

- **__device__ __half2** **_h2sqrt_ (const __half2 a)** Calculates half2 vector square root in round-to-nearest-even mode.

- **__device__ __half2** **_h2tanh_ (const __half2 a)** Calculates half2 vector hyperbolic tangent function in round-to-nearest-even mode.

- **__device__ __half2** **_h2tanh_approx_ (const __half2 a)** Calculates half2 vector approximate hyperbolic tangent function.

- **__device__ __half2** **_h2trunc_ (const __half2 h)** Truncate half2 vector input argument to the integral part.

**4.8. Half2 Math Functions**

**139**

**CUDA Math API Reference Manual, Release 13.5**

### 4.8.1. Functions

__device_ __half2_ **h2ceil** ( const ___half2_ h )

Calculate half2 vector ceiling of the input argument.

For each component of vector h compute the smallest integer value not less than h .

#### **See also:**

_hceil(__half)_ for further details.

#### **Parameters**

**h** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The vector of smallest integers not less than h .

- __device_ __half2_ **h2cos** ( const ___half2_ a )

Calculates half2 vector cosine in round-to-nearest-even mode.

Calculates half2 cosine of input vector a in round-to-nearest-even mode.

#### **See also:**

_hcos(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The elementwise cosine on vector a .

- __device_ __half2_ **h2exp** ( const ___half2_ a )

Calculates half2 vector exponential function in round-to-nearest-even mode.

Calculates half2 exponential function of input vector a in round-to-nearest-even mode.

#### **See also:**

_hexp(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The elementwise exponential function on vector a .

- __device_ __half2_ **h2exp10** ( const ___half2_ a )

Calculates half2 vector decimal exponential function in round-to-nearest-even mode.

Calculates half2 decimal exponential function of input vector a in round-to-nearest-even mode.

#### **See also:**

_hexp10(__half)_ for further details.

**Chapter 4. Half Precision Intrinsics**

**140**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- The elementwise decimal exponential function on vector a .

__device_ __half2_ **h2exp2** ( const ___half2_ a )

Calculates half2 vector binary exponential function in round-to-nearest-even mode.

Calculates half2 binary exponential function of input vector a in round-to-nearest-even mode.

#### **See also:**

_hexp2(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The elementwise binary exponential function on vector a .

- __device_ __half2_ **h2floor** ( const ___half2_ h )

Calculate the largest integer less than or equal to h .

For each component of vector h calculate the largest integer value which is less than or equal to h .

#### **See also:**

_hfloor(__half)_ for further details.

#### **Parameters**

**h** – **[in]** - half2. Is only being read.

#### **Returns**

half2

   - The vector of largest integers which is less than or equal to h .

- __device_ __half2_ **h2log** ( const ___half2_ a )

Calculates half2 vector natural logarithm in round-to-nearest-even mode.

Calculates half2 natural logarithm of input vector a in round-to-nearest-even mode.

#### **See also:**

_hlog(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- The elementwise natural logarithm on vector a .

**4.8. Half2 Math Functions**

**141**

**CUDA Math API Reference Manual, Release 13.5**

__device_ __half2_ **h2log10** ( const ___half2_ a )

Calculates half2 vector decimal logarithm in round-to-nearest-even mode.

Calculates half2 decimal logarithm of input vector a in round-to-nearest-even mode.

#### **See also:**

_hlog10(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The elementwise decimal logarithm on vector a .

__device_ __half2_ **h2log2** ( const ___half2_ a )

Calculates half2 vector binary logarithm in round-to-nearest-even mode.

Calculates half2 binary logarithm of input vector a in round-to-nearest-even mode.

#### **See also:**

_hlog2(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The elementwise binary logarithm on vector a .

- __device_ __half2_ **h2rcp** ( const ___half2_ a )

Calculates half2 vector reciprocal in round-to-nearest-even mode.

Calculates half2 reciprocal of input vector a in round-to-nearest-even mode.

#### **See also:**

_hrcp(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The elementwise reciprocal on vector a .

- __device_ __half2_ **h2rint** ( const ___half2_ h )

Round input to nearest integer value in half-precision floating-point number.

Round each component of half2 vector h to the nearest integer value in half-precision floatingpoint format, with halfway cases rounded to the nearest even integer value.

#### **See also:**

_hrint(__half)_ for further details.

**Chapter 4. Half Precision Intrinsics**

**142**

**CUDA Math API Reference Manual, Release 13.5**

#### **Parameters**

**h** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The vector of rounded integer values.

__device_ __half2_ **h2rsqrt** ( const ___half2_ a )

Calculates half2 vector reciprocal square root in round-to-nearest-even mode.

Calculates half2 reciprocal square root of input vector a in round-to-nearest-even mode.

#### **See also:**

_hrsqrt(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The elementwise reciprocal square root on vector a .

__device_ __half2_ **h2sin** ( const ___half2_ a )

Calculates half2 vector sine in round-to-nearest-even mode.

Calculates half2 sine of input vector a in round-to-nearest-even mode.

#### **See also:**

_hsin(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The elementwise sine on vector a .

__device_ __half2_ **h2sqrt** ( const ___half2_ a )

Calculates half2 vector square root in round-to-nearest-even mode.

Calculates half2 square root of input vector a in round-to-nearest-even mode.

**See also:**

_hsqrt(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- The elementwise square root on vector a .

**4.8. Half2 Math Functions**

**143**

**CUDA Math API Reference Manual, Release 13.5**

- __device_ __half2_ **h2tanh** ( const ___half2_ a )

Calculates half2 vector hyperbolic tangent function in round-to-nearest-even mode.

Calculates half2 hyperbolic tangent function of input vector a in round-to-nearest-even mode.

#### **See also:**

_htanh(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

▶ The elementwise hyperbolic tangent function on vector a .

- __device_ __half2_ **h2tanh_approx** ( const ___half2_ a )

Calculates half2 vector approximate hyperbolic tangent function.

Calculates half2 approximate hyperbolic tangent function of input vector a . This operation uses HW acceleration on devices of compute capability 7.5 and higher.

#### **See also:**

_htanh_approx(__half)_ for further details.

#### **Parameters**

**a** – **[in]** - half2. Is only being read.

#### **Returns**

half2

   - The elementwise approximate hyperbolic tangent function on vector a .

- __device_ __half2_ **h2trunc** ( const ___half2_ h )

Truncate half2 vector input argument to the integral part.

Round each component of vector h to the largest integer value that does not exceed h in magnitude.

#### **See also:**

_htrunc(__half)_ for further details.

#### **Parameters**

**h** – **[in]** - half2. Is only being read.

#### **Returns**

half2

- The truncated h .

**Chapter 4. Half Precision Intrinsics**

**144**

**CUDA Math API Reference Manual, Release 13.5**

#### **Groups**

#### **_Half Arithmetic Constants_**

To use these constants, include the header file cuda_fp16.h in your program.

#### **_Half Arithmetic Functions_**

To use these functions, include the header file cuda_fp16.h in your program.

- **_Half Comparison Functions_**

   - To use these functions, include the header file cuda_fp16.h in your program.

- **_Half Math Functions_**

   - To use these functions, include the header file cuda_fp16.h in your program.

- **_Half Precision Conversion and Data Movement_**

   - To use these functions, include the header file cuda_fp16.h in your program.

- **_Half2 Arithmetic Functions_**

To use these functions, include the header file cuda_fp16.h in your program.

#### **_Half2 Comparison Functions_**

To use these functions, include the header file cuda_fp16.h in your program.

#### **_Half2 Math Functions_**

To use these functions, include the header file cuda_fp16.h in your program.

#### **Structs**

**___half_**

___half_ data type

- **___half2_** ___half2_ data type

- **___half2_raw_** ___half2_raw_ data type

**___half_raw_** ___half_raw_ data type

#### **Typedefs**

#### **___nv_half_**

This datatype is an __nv_ prefixed alias.

- **___nv_half2_** This datatype is an __nv_ prefixed alias.

- **___nv_half2_raw_**

This datatype is an __nv_ prefixed alias.

- **___nv_half_raw_**

This datatype is an __nv_ prefixed alias.

- **_half_** This datatype is meant to be the first-class or fundamental implementation of the half-precision numbers format.

**4.8. Half2 Math Functions**

**145**

**CUDA Math API Reference Manual, Release 13.5**

#### **_half2_**

This datatype is meant to be the first-class or fundamental implementation of the type for pairs of half-precision numbers.

#### **_nv_half_**

This datatype is an nv_ prefixed alias.

#### **_nv_half2_**

This datatype is an nv_ prefixed alias.

## 4.9. Typedefs

typedef ___half_ **__nv_half**

This datatype is an __nv_ prefixed alias.

#### typedef ___half2_ **__nv_half2**

This datatype is an __nv_ prefixed alias.

#### typedef ___half2_raw_ **__nv_half2_raw**

This datatype is an __nv_ prefixed alias.

#### typedef ___half_raw_ **__nv_half_raw**

This datatype is an __nv_ prefixed alias.

#### typedef ___half_ **half**

This datatype is meant to be the first-class or fundamental implementation of the half-precision numbers format.

Should be implemented in the compiler in the future. Current implementation is a simple typedef to a respective user-level type with underscores.

#### typedef ___half2_ **half2**

This datatype is meant to be the first-class or fundamental implementation of the type for pairs of half-precision numbers.

Should be implemented in the compiler in the future. Current implementation is a simple typedef to a respective user-level type with underscores.

#### typedef ___half_ **nv_half**

This datatype is an nv_ prefixed alias.

#### typedef ___half2_ **nv_half2**

This datatype is an nv_ prefixed alias.

**Chapter 4. Half Precision Intrinsics**

**146**
