---
name: docs-md-sm90-43-fp6-intrinsics
description: "CUDA Math API: FP6 Intrinsics (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA Math API: FP6 Intrinsics while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 2. FP6 Intrinsics

This section describes fp6 intrinsic functions.

To use these functions, include the header file cuda_fp6.h in your program.

The following macros are available to help users selectively enable/disable various definitions present in the header file:

- __CUDA_NO_FP6_CONVERSIONS__ - If defined, this macro will prevent any use of the C++ type conversions (converting constructors and conversion operators) defined in the header.

- __CUDA_NO_FP6_CONVERSION_OPERATORS__ - If defined, this macro will prevent any use of the C++ conversion operators from fp6 to other types.

**Note:** Most of the operations defined here benefit from native HW support when compiled for specific GPU targets (e.g. devices of compute capability 10.0a), other targets use emulation path.

- 2.1. C++ struct for handling fp6 data type of e2m3 kind.

**Structs**

**___nv_fp6_e2m3_**

___nv_fp6_e2m3_ datatype

2.2. C++ struct for handling fp6 data type of e3m2 kind.

**Structs**

**___nv_fp6_e3m2_**

___nv_fp6_e3m2_ datatype

**13**

**CUDA Math API Reference Manual, Release 13.5**

2.3. C++ struct for handling vector type of four fp6 values of e2m3 kind.

#### **Structs**

**___nv_fp6x4_e2m3_**

___nv_fp6x4_e2m3_ datatype

- 2.4. C++ struct for handling vector type of four fp6 values of e3m2 kind.

**Structs**

**___nv_fp6x4_e3m2_**

___nv_fp6x4_e3m2_ datatype

- 2.5. C++ struct for handling vector type of two fp6 values of e2m3 kind.

#### **Structs**

**___nv_fp6x2_e2m3_**

___nv_fp6x2_e2m3_ datatype

- 2.6. C++ struct for handling vector type of two fp6 values of e3m2 kind.

**Structs**

**___nv_fp6x2_e3m2_**

___nv_fp6x2_e3m2_ datatype

**Chapter 2. FP6 Intrinsics**

**14**

**CUDA Math API Reference Manual, Release 13.5**

## 2.7. FP6 Conversion and Data Movement

To use these functions, include the header file cuda_fp6.h in your program.

#### **Enumerations**

#### **___nv_fp6_interpretation_t_**

Enumerates the possible interpretations of the 8-bit values when referring to them as fp6 types.

#### **Functions**

- **__host__ __device__ __nv_fp6x2_storage_t** **___nv_cvt_bfloat16raw2_to_fp6x2_ (const __nv_bfloat162_raw x, const __nv_fp6_interpretation_t fp6_interpretation, const enum cudaRoundMode rounding)**

Converts input vector of two nv_bfloat16 precision numbers packed in __nv_bfloat162_raw x into a vector of two values of fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

- **__host__ __device__ __nv_fp6_storage_t** **___nv_cvt_bfloat16raw_to_fp6_ (const __nv_bfloat16_raw x, const __nv_fp6_interpretation_t fp6_interpretation, const enum cudaRoundMode rounding)** Converts input nv_bfloat16 precision x to fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

- **__host__ __device__ __nv_fp6x2_storage_t** **___nv_cvt_double2_to_fp6x2_ (const double2 x, const __nv_fp6_interpretation_t fp6_interpretation, const enum cudaRoundMode rounding)** Converts input vector of two double precision numbers packed in double2 x into a vector of two values of fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

- **__host__ __device__ __nv_fp6_storage_t** **___nv_cvt_double_to_fp6_ (const double x, const __nv_fp6_interpretation_t fp6_interpretation, const enum cudaRoundMode rounding)** Converts input double precision x to fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

- **__host__ __device__ __nv_fp6x2_storage_t** **___nv_cvt_float2_to_fp6x2_ (const float2 x, const __nv_fp6_interpretation_t fp6_interpretation, const enum cudaRoundMode rounding)** Converts input vector of two single precision numbers packed in float2 x into a vector of two values of fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

- **__host__ __device__ __nv_fp6_storage_t** **___nv_cvt_float_to_fp6_ (const float x, const __nv_fp6_interpretation_t fp6_interpretation, const enum cudaRoundMode rounding)** Converts input single precision x to fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

- **__host__ __device__ __nv_bfloat16_raw** **___nv_cvt_fp6_to_bf16raw_ (const __nv_fp6_storage_t x, const __nv_fp6_interpretation_t fp6_interpretation)** Converts input fp6 x of the specified kind to bfloat16 precision.

- **__host__ __device__ __half_raw** **___nv_cvt_fp6_to_halfraw_ (const __nv_fp6_storage_t x, const __nv_fp6_interpretation_t fp6_interpretation)** Converts input fp6 x of the specified kind to half precision.

**2.7. FP6 Conversion and Data Movement**

**15**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __nv_bfloat162_raw** **___nv_cvt_fp6x2_to_bf162raw_ (const __nv_fp6x2_storage_t x, const __nv_fp6_interpretation_t fp6_interpretation)** Converts input vector of two fp6 values of the specified kind to a vector of two bfloat16 precision values packed in __nv_bfloat162_raw structure.

- **__host__ __device__ __half2_raw** **___nv_cvt_fp6x2_to_halfraw2_ (const __nv_fp6x2_storage_t x, const __nv_fp6_interpretation_t fp6_interpretation)**

Converts input vector of two fp6 values of the specified kind to a vector of two half precision values packed in __half2_raw structure.

- **__host__ __device__ __nv_fp6x2_storage_t** **___nv_cvt_halfraw2_to_fp6x2_ (const __half2_raw x, const __nv_fp6_interpretation_t fp6_interpretation, const enum cudaRoundMode rounding)** Converts input vector of two half precision numbers packed in __half2_raw x into a vector of two values of fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

- **__host__ __device__ __nv_fp6_storage_t** **___nv_cvt_halfraw_to_fp6_ (const __half_raw x, const __nv_fp6_interpretation_t fp6_interpretation, const enum cudaRoundMode rounding)** Converts input half precision x to fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

- **__host__ __device_ __nv_fp6_e2m3::__nv_fp6_e2m3_ ()** Constructor by default.

- **__host__ __device_ __nv_fp6_e2m3::__nv_fp6_e2m3_ (const float f)** Constructor from float data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

- **__host__ __device_ __nv_fp6_e2m3::__nv_fp6_e2m3_ (const long long int val)** Constructor from long long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6_e2m3::__nv_fp6_e2m3_ (const long int val)** Constructor from long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6_e2m3::__nv_fp6_e2m3_ (const unsigned short int val)** Constructor from unsigned short int data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device_ __nv_fp6_e2m3::__nv_fp6_e2m3_ (const double f)** Constructor from double data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

- **__host__ __device_ __nv_fp6_e2m3::__nv_fp6_e2m3_ (const unsigned long long int val)** Constructor from unsigned long long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6_e2m3::__nv_fp6_e2m3_ (const short int val)** Constructor from short int data type.

- **__host__ __device_ __nv_fp6_e2m3::__nv_fp6_e2m3_ (const __nv_bfloat16 f)** Constructor from __nv_bfloat16 data type, relies on __NV_SATFINITE behavior for out-ofrange values and cudaRoundNearest rounding mode.

- **__host__ __device_ __nv_fp6_e2m3::__nv_fp6_e2m3_ (const int val)** Constructor from int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6_e2m3::__nv_fp6_e2m3_ (const __half f)** Constructor from __half data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

**Chapter 2. FP6 Intrinsics**

**16**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device_ __nv_fp6_e2m3::__nv_fp6_e2m3_ (const unsigned int val)** Constructor from unsigned int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6_e2m3::__nv_fp6_e2m3_ (const unsigned long int val)** Constructor from unsigned long int data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device_ __nv_fp6_e3m2::__nv_fp6_e3m2_ (const long long int val)**

   - Constructor from long long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6_e3m2::__nv_fp6_e3m2_ (const __half f)** Constructor from __half data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

- **__host__ __device_ __nv_fp6_e3m2::__nv_fp6_e3m2_ (const int val)** Constructor from int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6_e3m2::__nv_fp6_e3m2_ (const float f)**

Constructor from float data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

- **__host__ __device_ __nv_fp6_e3m2::__nv_fp6_e3m2_ (const short int val)** Constructor from short int data type.

- **__host__ __device_ __nv_fp6_e3m2::__nv_fp6_e3m2_ (const long int val)**

   - Constructor from long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6_e3m2::__nv_fp6_e3m2_ (const unsigned long long int val)** Constructor from unsigned long long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6_e3m2::__nv_fp6_e3m2_ (const unsigned short int val)** Constructor from unsigned short int data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device_ __nv_fp6_e3m2::__nv_fp6_e3m2_ (const __nv_bfloat16 f)** Constructor from __nv_bfloat16 data type, relies on __NV_SATFINITE behavior for out-ofrange values and cudaRoundNearest rounding mode.

- **__host__ __device_ __nv_fp6_e3m2::__nv_fp6_e3m2_ (const double f)**

   - Constructor from double data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

- **__host__ __device_ __nv_fp6_e3m2::__nv_fp6_e3m2_ (const unsigned int val)** Constructor from unsigned int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6_e3m2::__nv_fp6_e3m2_ ()** Constructor by default.

- **__host__ __device_ __nv_fp6_e3m2::__nv_fp6_e3m2_ (const unsigned long int val)** Constructor from unsigned long int data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device_ __nv_fp6x2_e2m3::__nv_fp6x2_e2m3_ (const __nv_bfloat162 f)** Constructor from __nv_bfloat162 data type, relies on __NV_SATFINITE behavior for out-ofrange values.

**2.7. FP6 Conversion and Data Movement**

**17**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device_ __nv_fp6x2_e2m3::__nv_fp6x2_e2m3_ (const float2 f)**

   - Constructor from float2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6x2_e2m3::__nv_fp6x2_e2m3_ (const double2 f)** Constructor from double2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6x2_e2m3::__nv_fp6x2_e2m3_ (const __half2 f)**

   - Constructor from __half2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6x2_e2m3::__nv_fp6x2_e2m3_ ()** Constructor by default.

- **__host__ __device_ __nv_fp6x2_e3m2::__nv_fp6x2_e3m2_ (const __half2 f)** Constructor from __half2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6x2_e3m2::__nv_fp6x2_e3m2_ (const float2 f)**

   - Constructor from float2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6x2_e3m2::__nv_fp6x2_e3m2_ (const __nv_bfloat162 f)** Constructor from __nv_bfloat162 data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- **__host__ __device_ __nv_fp6x2_e3m2::__nv_fp6x2_e3m2_ (const double2 f)** Constructor from double2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6x2_e3m2::__nv_fp6x2_e3m2_ ()** Constructor by default.

- **__host__ __device_ __nv_fp6x4_e2m3::__nv_fp6x4_e2m3_ (const double4_32a f)** Constructor from double4_32a vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device_ __nv_fp6x4_e2m3::__nv_fp6x4_e2m3_ (const double4_16a f)** Constructor from double4_16a vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device_ __nv_fp6x4_e2m3::__nv_fp6x4_e2m3_ (const __half2 flo, const __half2 fhi)** Constructor from a pair of __half2 data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6x4_e2m3::__nv_fp6x4_e2m3_ (const float4 f)** Constructor from float4 vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6x4_e2m3::__nv_fp6x4_e2m3_ (const double4 f)** Constructor from double4 vector data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- **__host__ __device_ __nv_fp6x4_e2m3::__nv_fp6x4_e2m3_ (const __nv_bfloat162 flo, const __nv_bfloat162 fhi)** Constructor from a pair of __nv_bfloat162 data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6x4_e2m3::__nv_fp6x4_e2m3_ ()** Constructor by default.

- **__host__ __device_ __nv_fp6x4_e3m2::__nv_fp6x4_e3m2_ ()** Constructor by default.

**Chapter 2. FP6 Intrinsics**

**18**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device_ __nv_fp6x4_e3m2::__nv_fp6x4_e3m2_ (const double4_32a f)** Constructor from double4_32a vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device_ __nv_fp6x4_e3m2::__nv_fp6x4_e3m2_ (const __half2 flo, const __half2 fhi)** Constructor from a pair of __half2 data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6x4_e3m2::__nv_fp6x4_e3m2_ (const double4_16a f)**

Constructor from double4_16a vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device_ __nv_fp6x4_e3m2::__nv_fp6x4_e3m2_ (const float4 f)**

Constructor from float4 vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp6x4_e3m2::__nv_fp6x4_e3m2_ (const __nv_bfloat162 flo, const __nv_bfloat162 fhi)** Constructor from a pair of __nv_bfloat162 data type values, relies on __NV_SATFINITE behavior for out-of-range values.

**__host__ __device_ __nv_fp6x4_e3m2::__nv_fp6x4_e3m2_ (const double4 f)** Constructor from double4 vector data type, relies on __NV_SATFINITE behavior for out-ofrange values.

#### **Typedefs**

#### **___nv_fp6_storage_t_**

   - 8-bit unsigned integer type abstraction used for fp6 floating-point numbers storage.

- **___nv_fp6x2_storage_t_**

   - 16-bit unsigned integer type abstraction used for storage of pairs of fp6 floating-point numbers.

- **___nv_fp6x4_storage_t_**

   - 32-bit unsigned integer type abstraction used for storage of tetrads of fp6 floating-point numbers.

### 2.7.1. Enumerations

#### enum **__nv_fp6_interpretation_t**

Enumerates the possible interpretations of the 8-bit values when referring to them as fp6 types.

**Note:** Callers shall pass one of the values defined by this enumeration. As a defensive fallback, any other value is treated as __NV_E2M3 .

_Values:_

enumerator **__NV_E2M3**

Stands for fp6 numbers of e2m3 kind.

**2.7. FP6 Conversion and Data Movement**

**19**

**CUDA Math API Reference Manual, Release 13.5**

enumerator **__NV_E3M2**

Stands for fp6 numbers of e3m2 kind.

### 2.7.2. Functions

__host__ __device_ __nv_fp6x2_storage_t_ **__nv_cvt_bfloat16raw2_to_fp6x2** ( const

___nv_bfloat162_raw_ x, const

___nv_fp6_interpretation_t_ fp6_interpretation, const enum cudaRoundMode rounding )

Converts input vector of two nv_bfloat16 precision numbers packed in ___nv_bfloat162_raw_ x into a vector of two values of fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

Converts input vector x to a vector of two fp6 values of the kind specified by fp6_interpretation parameter, using rounding mode specified by rounding parameter. Large out-of-range values saturate to MAXNORM of the same sign. NaN input values result in positive MAXNORM.

#### **Returns**

▶ The __nv_fp6x2_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp6_storage_t_ **__nv_cvt_bfloat16raw_to_fp6** ( const

___nv_bfloat16_raw_ x, const ___nv_fp6_interpretation_t_ fp6_interpretation, const enum cudaRoundMode rounding )

Converts input nv_bfloat16 precision x to fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

Converts input x to fp6 type of the kind specified by fp6_interpretation parameter, using rounding mode specified by rounding parameter. Large out-of-range values saturate to MAXNORM of the same sign. NaN input values result in positive MAXNORM.

#### **Returns**

▶ The __nv_fp6_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp6x2_storage_t_ **__nv_cvt_double2_to_fp6x2** ( const double2 x, const

___nv_fp6_interpretation_t_ fp6_interpretation, const enum cudaRoundMode rounding )

Converts input vector of two double precision numbers packed in double2 x into a vector of

**Chapter 2. FP6 Intrinsics**

**20**

**CUDA Math API Reference Manual, Release 13.5**

two values of fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

Converts input vector x to a vector of two fp6 values of the kind specified by fp6_interpretation parameter, using rounding mode specified by rounding parameter. Large out-of-range values saturate to MAXNORM of the same sign. NaN input values result in positive MAXNORM.

#### **Returns**

▶ The __nv_fp6x2_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp6_storage_t_ **__nv_cvt_double_to_fp6** ( const double x, const

___nv_fp6_interpretation_t_ fp6_interpretation, const enum cudaRoundMode rounding )

Converts input double precision x to fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

Converts input x to fp6 type of the kind specified by fp6_interpretation parameter, using rounding mode specified by rounding parameter. Large out-of-range values saturate to MAXNORM of the same sign. NaN input values result in positive MAXNORM.

#### **Returns**

▶ The __nv_fp6_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp6x2_storage_t_ **__nv_cvt_float2_to_fp6x2** ( const float2 x, const

___nv_fp6_interpretation_t_ fp6_interpretation, const enum cudaRoundMode rounding )

Converts input vector of two single precision numbers packed in float2 x into a vector of two values of fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

Converts input vector x to a vector of two fp6 values of the kind specified by fp6_interpretation parameter, using rounding mode specified by rounding parameter. Large out-of-range values saturate to MAXNORM of the same sign. NaN input values result in positive MAXNORM.

#### **Returns**

▶ The __nv_fp6x2_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp6_storage_t_ **__nv_cvt_float_to_fp6** ( const float x, const

___nv_fp6_interpretation_t_ fp6_interpretation, const enum cudaRoundMode rounding )

Converts input single precision x to fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

Converts input x to fp6 type of the kind specified by fp6_interpretation parameter, using rounding mode specified by rounding parameter. Large out-of-range values saturate to MAXNORM of the same sign. NaN input values result in positive MAXNORM.

**2.7. FP6 Conversion and Data Movement**

**21**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

▶ The __nv_fp6_storage_t value holds the result of conversion.

__host__ __device_ __nv_bfloat16_raw_ **__nv_cvt_fp6_to_bf16raw** ( const ___nv_fp6_storage_t_ x,

const

___nv_fp6_interpretation_t_ fp6_interpretation )

Converts input fp6 x of the specified kind to bfloat16 precision.

Converts input x of fp6 type of the kind specified by fp6_interpretation parameter to bfloat16 precision.

#### **Returns**

▶ The ___nv_bfloat16_raw_ value holds the result of conversion.

__host__ __device_ __half_raw_ **__nv_cvt_fp6_to_halfraw** ( const ___nv_fp6_storage_t_ x, const

___nv_fp6_interpretation_t_ fp6_interpretation )

Converts input fp6 x of the specified kind to half precision.

Converts input x of fp6 type of the kind specified by fp6_interpretation parameter to half precision.

#### **Returns**

▶ The ___half_raw_ value holds the result of conversion.

__host__ __device_ __nv_bfloat162_raw_ **__nv_cvt_fp6x2_to_bf162raw** ( const

___nv_fp6x2_storage_t_ x, const

___nv_fp6_interpretation_t_ fp6_interpretation )

Converts input vector of two fp6 values of the specified kind to a vector of two bfloat16 precision values packed in ___nv_bfloat162_raw_ structure.

Converts input vector x of fp6 type of the kind specified by fp6_interpretation parameter to a vector of two bfloat16 precision values packed in ___nv_bfloat162_raw_ structure.

#### **Returns**

▶ The ___nv_bfloat162_raw_ value holds the result of conversion.

__host__ __device_ __half2_raw_ **__nv_cvt_fp6x2_to_halfraw2** ( const ___nv_fp6x2_storage_t_ x,

const ___nv_fp6_interpretation_t_ fp6_interpretation )

Converts input vector of two fp6 values of the specified kind to a vector of two half precision values packed in ___half2_raw_ structure.

Converts input vector x of fp6 type of the kind specified by fp6_interpretation parameter to a vector of two half precision values packed in ___half2_raw_ structure.

#### **Returns**

- The ___half2_raw_ value holds the result of conversion.

**Chapter 2. FP6 Intrinsics**

**22**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device_ __nv_fp6x2_storage_t_ **__nv_cvt_halfraw2_to_fp6x2** ( const ___half2_raw_ x,

const

___nv_fp6_interpretation_t_ fp6_interpretation, const enum cudaRoundMode rounding )

Converts input vector of two half precision numbers packed in ___half2_raw_ x into a vector of two values of fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

Converts input vector x to a vector of two fp6 values of the kind specified by fp6_interpretation parameter, using rounding mode specified by rounding parameter. Large out-of-range values saturate to MAXNORM of the same sign. NaN input values result in positive MAXNORM.

#### **Returns**

▶ The __nv_fp6x2_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp6_storage_t_ **__nv_cvt_halfraw_to_fp6** ( const ___half_raw_ x, const

___nv_fp6_interpretation_t_ fp6_interpretation, const enum cudaRoundMode

rounding )

Converts input half precision x to fp6 type of the requested kind using specified rounding mode and saturating the out-of-range values.

Converts input x to fp6 type of the kind specified by fp6_interpretation parameter, using rounding mode specified by rounding parameter. Large out-of-range values saturate to MAXNORM of the same sign. NaN input values result in positive MAXNORM.

#### **Returns**

▶ The __nv_fp6_storage_t value holds the result of conversion.

### 2.7.3. Typedefs

typedef ___nv_fp8_storage_t_ **__nv_fp6_storage_t**

8-bit unsigned integer type abstraction used for fp6 floating-point numbers storage.

typedef ___nv_fp8x2_storage_t_ **__nv_fp6x2_storage_t**

16-bit unsigned integer type abstraction used for storage of pairs of fp6 floating-point numbers.

typedef ___nv_fp8x4_storage_t_ **__nv_fp6x4_storage_t**

32-bit unsigned integer type abstraction used for storage of tetrads of fp6 floating-point numbers.

**2.7. FP6 Conversion and Data Movement**

**23**

**CUDA Math API Reference Manual, Release 13.5**

#### **Groups**

**_C++ struct for handling fp6 data type of e2m3 kind._**

**_C++ struct for handling fp6 data type of e3m2 kind._**

**_C++ struct for handling vector type of four fp6 values of e2m3 kind._**

**_C++ struct for handling vector type of four fp6 values of e3m2 kind._**

**_C++ struct for handling vector type of two fp6 values of e2m3 kind._**

**_C++ struct for handling vector type of two fp6 values of e3m2 kind._**

#### **_FP6 Conversion and Data Movement_**

To use these functions, include the header file cuda_fp6.h in your program.

**Chapter 2. FP6 Intrinsics**

**24**
