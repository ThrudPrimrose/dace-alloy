---
name: docs-md-sm90-44-fp8-intrinsics
description: "CUDA Math API: FP8 Intrinsics (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA Math API: FP8 Intrinsics while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 3. FP8 Intrinsics

This section describes fp8 intrinsic functions.

To use these functions, include the header file cuda_fp8.h in your program. The following macros are available to help users selectively enable/disable various definitions present in the header file:

   - __CUDA_NO_FP8_CONVERSIONS__ - If defined, this macro will prevent any use of the C++ type conversions (converting constructors and conversion operators) defined in the header.

   - __CUDA_NO_FP8_CONVERSION_OPERATORS__ - If defined, this macro will prevent any use of the C++ conversion operators from fp8 to other types.

- 3.1. C++ struct for handling fp8 data type of e4m3 kind.

**Structs**

**___nv_fp8_e4m3_**

___nv_fp8_e4m3_ datatype

- 3.2. C++ struct for handling fp8 data type of e5m2 kind.

**Structs**

**___nv_fp8_e5m2_** ___nv_fp8_e5m2_ datatype

**25**

**CUDA Math API Reference Manual, Release 13.5**

3.3. C++ struct for handling fp8 data type of ue5m3 kind.

#### **Structs**

**___nv_fp8_ue5m3_**

___nv_fp8_ue5m3_ datatype

- 3.4. C++ struct for handling scale factor data type of e8m0 kind.

**Structs**

**___nv_fp8_e8m0_**

___nv_fp8_e8m0_ datatype

- 3.5. C++ struct for handling vector type of four fp8 values of e4m3 kind.

#### **Structs**

**___nv_fp8x4_e4m3_**

___nv_fp8x4_e4m3_ datatype

- 3.6. C++ struct for handling vector type of four fp8 values of e5m2 kind.

**Structs**

**___nv_fp8x4_e5m2_** ___nv_fp8x4_e5m2_ datatype

**Chapter 3. FP8 Intrinsics**

**26**

**CUDA Math API Reference Manual, Release 13.5**

- 3.7. C++ struct for handling vector type of four fp8 values of ue5m3 kind.

**Structs**

**___nv_fp8x4_ue5m3_**

___nv_fp8x4_ue5m3_ datatype

- 3.8. C++ struct for handling vector type of four scale factors of e8m0 kind.

**Structs**

**___nv_fp8x4_e8m0_**

___nv_fp8x4_e8m0_ datatype

- 3.9. C++ struct for handling vector type of two fp8 values of e4m3 kind.

**Structs**

**___nv_fp8x2_e4m3_**

___nv_fp8x2_e4m3_ datatype

- 3.10. C++ struct for handling vector type of two fp8 values of e5m2 kind.

**Structs**

**___nv_fp8x2_e5m2_**

___nv_fp8x2_e5m2_ datatype

**3.7. C++ struct for handling vector type of four fp8 values of ue5m3 kind.**

**27**

**CUDA Math API Reference Manual, Release 13.5**

- 3.11. C++ struct for handling vector type of two fp8 values of ue5m3 kind.

#### **Structs**

**___nv_fp8x2_ue5m3_**

___nv_fp8x2_ue5m3_ datatype

- 3.12. C++ struct for handling vector type of two scale factors of e8m0 kind.

#### **Structs**

**___nv_fp8x2_e8m0_**

___nv_fp8x2_e8m0_ datatype

## 3.13. FP8 Conversion and Data Movement

To use these functions, include the header file cuda_fp8.h in your program.

#### **Enumerations**

#### **___nv_fp8_interpretation_t_**

Enumerates the possible interpretations of the 8-bit values when referring to them as fp8 types.

- **___nv_saturation_t_**

   - Enumerates the modes applicable when performing a narrowing conversion to fp8 destination types.

#### **Functions**

**__host__ __device__ __nv_fp8x2_storage_t** **___nv_cvt_bfloat162raw_to_e8m0x2_ (const __nv_bfloat162_raw x, const __nv_saturation_t saturate, const enum cudaRoundMode rounding)**

Converts a pair of bfloat16 values into a pair of scaling factors of e8m0 kind.

- **__host__ __device__ __nv_fp8x2_storage_t** **___nv_cvt_bfloat162raw_to_ue5m3x2_ (const __nv_bfloat162_raw x, const __nv_saturation_t saturate, const enum cudaRoundMode rounding)**

Converts a pair of nv_bfloat16 precision values into a pair of fp8 values of ue5m3 kind using requested rounding and saturation modes.

**Chapter 3. FP8 Intrinsics**

**28**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __nv_fp8x2_storage_t** **___nv_cvt_bfloat16raw2_to_fp8x2_ (const __nv_bfloat162_raw x, const __nv_saturation_t saturate, const __nv_fp8_interpretation_t fp8_interpretation)**

Converts input vector of two nv_bfloat16 precision numbers packed in __nv_bfloat162_raw x into a vector of two values of fp8 type of the requested kind using round-to-nearest-even rounding and requested saturation mode.

- **__host__ __device__ __nv_fp8_storage_t** **___nv_cvt_bfloat16raw_to_e8m0_ (const __nv_bfloat16_raw x, const __nv_saturation_t saturate, const enum cudaRoundMode rounding)** Converts input bfloat16 value into a scaling factor of e8m0 kind.

- **__host__ __device__ __nv_fp8_storage_t** **___nv_cvt_bfloat16raw_to_fp8_ (const __nv_bfloat16_raw x, const __nv_saturation_t saturate, const __nv_fp8_interpretation_t fp8_interpretation)** Converts input nv_bfloat16 precision x to fp8 type of the requested kind using round-tonearest-even rounding and requested saturation mode.

- **__host__ __device__ __nv_fp8_storage_t** **___nv_cvt_bfloat16raw_to_ue5m3_ (const __nv_bfloat16_raw x, const __nv_saturation_t saturate, const enum cudaRoundMode rounding)** Converts input nv_bfloat16 precision x into an fp8 type of ue5m3 kind using requested rounding and saturation modes.

- **__host__ __device__ __nv_fp8x2_storage_t** **___nv_cvt_double2_to_e8m0x2_ (const double2 x, const __nv_saturation_t saturate, const enum cudaRoundMode rounding)** Converts a pair of double values into a pair of scaling factors of e8m0 kind.

- **__host__ __device__ __nv_fp8x2_storage_t** **___nv_cvt_double2_to_fp8x2_ (const double2 x, const __nv_saturation_t saturate, const __nv_fp8_interpretation_t fp8_interpretation)** Converts input vector of two double precision numbers packed in double2 x into a vector of two values of fp8 type of the requested kind using round-to-nearest-even rounding and requested saturation mode.

- **__host__ __device__ __nv_fp8x2_storage_t** **___nv_cvt_double2_to_ue5m3x2_ (const double2 x, const __nv_saturation_t saturate, const enum cudaRoundMode rounding)** Converts a pair of double values into a pair of fp8 values of ue5m3 kind using requested rounding and saturation modes.

- **__host__ __device__ __nv_fp8_storage_t** **___nv_cvt_double_to_e8m0_ (const double x, const __nv_saturation_t saturate, const enum cudaRoundMode rounding)** Converts input double value into a scaling factor of e8m0 kind.

- **__host__ __device__ __nv_fp8_storage_t** **___nv_cvt_double_to_fp8_ (const double x, const __nv_saturation_t saturate, const __nv_fp8_interpretation_t fp8_interpretation)** Converts input double precision x to fp8 type of the requested kind using round-to-nearesteven rounding and requested saturation mode.

- **__host__ __device__ __nv_fp8_storage_t** **___nv_cvt_double_to_ue5m3_ (const double x, const __nv_saturation_t saturate, const enum cudaRoundMode rounding)** Converts input double value into an fp8 value of ue5m3 kind using requested rounding and saturation modes.

- **__host__ __device__ __nv_bfloat16_raw** **___nv_cvt_e8m0_to_bf16raw_ (const __nv_fp8_storage_t x)** Converts input scaling factor value of e8m0 kind into bfloat16 .

- **__host__ __device__ __nv_bfloat162_raw** **___nv_cvt_e8m0x2_to_bf162raw_ (const __nv_fp8x2_storage_t x)**

Converts input pair of scaling factors of e8m0 kind into a pair of bfloat16 values.

- **__host__ __device__ __nv_fp8x2_storage_t** **___nv_cvt_float2_to_e8m0x2_ (const float2 x, const __nv_saturation_t saturate, const enum cudaRoundMode rounding)** Converts a pair of float values into a pair of scaling factors of e8m0 kind.

**3.13. FP8 Conversion and Data Movement**

**29**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __nv_fp8x2_storage_t** **___nv_cvt_float2_to_fp8x2_ (const float2 x, const __nv_saturation_t saturate, const __nv_fp8_interpretation_t fp8_interpretation)** Converts input vector of two single precision numbers packed in float2 x into a vector of two values of fp8 type of the requested kind using round-to-nearest-even rounding and requested saturation mode.

- **__host__ __device__ __nv_fp8x2_storage_t** **___nv_cvt_float2_to_ue5m3x2_ (const float2 x, const __nv_saturation_t saturate, const enum cudaRoundMode rounding)** Converts a pair of float values into a pair of fp8 values of ue5m3 kind using requested rounding and saturation modes.

- **__host__ __device__ __nv_fp8_storage_t** **___nv_cvt_float_to_e8m0_ (const float x, const __nv_saturation_t saturate, const enum cudaRoundMode rounding)** Converts input float value into a scaling factor of e8m0 kind.

- **__host__ __device__ __nv_fp8_storage_t** **___nv_cvt_float_to_fp8_ (const float x, const __nv_saturation_t saturate, const __nv_fp8_interpretation_t fp8_interpretation)**

Converts input single precision x to fp8 type of the requested kind using round-to-nearesteven rounding and requested saturation mode.

- **__host__ __device__ __nv_fp8_storage_t** **___nv_cvt_float_to_ue5m3_ (const float x, const __nv_saturation_t saturate, const enum cudaRoundMode rounding)**

Converts input float value into an fp8 value of ue5m3 kind using requested rounding and saturation modes.

- **__host__ __device__ __nv_bfloat16_raw** **___nv_cvt_fp8_to_bf16raw_ (const __nv_fp8_storage_t x, const __nv_fp8_interpretation_t fp8_interpretation)**

Converts input fp8 x of the specified kind to bfloat16 precision.

- **__host__ __device__ __half_raw** **___nv_cvt_fp8_to_halfraw_ (const __nv_fp8_storage_t x, const __nv_fp8_interpretation_t fp8_interpretation)**

Converts input fp8 x of the specified kind to half precision.

**__host__ __device__ __nv_bfloat162_raw** **___nv_cvt_fp8x2_to_bf162raw_ (const __nv_fp8x2_storage_t x, const __nv_fp8_interpretation_t fp8_interpretation)** Converts input vector of two fp8 values of the specified kind to a vector of two bfloat16 precision values packed in __nv_bfloat162_raw structure.

- **__host__ __device__ __half2_raw** **___nv_cvt_fp8x2_to_halfraw2_ (const __nv_fp8x2_storage_t x, const __nv_fp8_interpretation_t fp8_interpretation)**

Converts input vector of two fp8 values of the specified kind to a vector of two half precision values packed in __half2_raw structure.

- **__host__ __device__ __nv_fp8x2_storage_t** **___nv_cvt_half2raw_to_ue5m3x2_ (const __half2_raw x, const __nv_saturation_t saturate, const enum cudaRoundMode rounding)** Converts a pair of half precision values into a pair of fp8 values of ue5m3 kind using requested rounding and saturation modes.

**__host__ __device__ __nv_fp8x2_storage_t** **___nv_cvt_halfraw2_to_fp8x2_ (const __half2_raw x, const __nv_saturation_t saturate, const __nv_fp8_interpretation_t fp8_interpretation)** Converts input vector of two half precision numbers packed in __half2_raw x into a vector of two values of fp8 type of the requested kind using round-to-nearest-even rounding and requested saturation mode.

- **__host__ __device__ __nv_fp8_storage_t** **___nv_cvt_halfraw_to_fp8_ (const __half_raw x, const __nv_saturation_t saturate, const __nv_fp8_interpretation_t fp8_interpretation)** Converts input half precision x to fp8 type of the requested kind using round-to-nearest-even rounding and requested saturation mode.

**Chapter 3. FP8 Intrinsics**

**30**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __nv_fp8_storage_t** **___nv_cvt_halfraw_to_ue5m3_ (const __half_raw x, const __nv_saturation_t saturate, const enum cudaRoundMode rounding)** Converts input half precision x into an fp8 type of ue5m3 kind using requested rounding and saturation modes.

- **__host__ __device__ __nv_bfloat16_raw** **___nv_cvt_ue5m3_to_bf16raw_ (const __nv_fp8_storage_t x)** Converts input fp8 value of ue5m3 kind into nv_bfloat16 .

- **__host__ __device__ __half_raw** **___nv_cvt_ue5m3_to_halfraw_ (const __nv_fp8_storage_t x)** Converts input fp8 value of ue5m3 kind into half .

- **__host__ __device__ __nv_bfloat162_raw** **___nv_cvt_ue5m3x2_to_bf162raw_ (const __nv_fp8x2_storage_t x)**

Converts a pair of fp8 values of ue5m3 kind into nv_bfloat162 .

- **__host__ __device__ __half2_raw** **___nv_cvt_ue5m3x2_to_halfraw2_ (const __nv_fp8x2_storage_t x)** Converts a pair of fp8 values of ue5m3 kind into half2 .

- **__host__ __device__ __tile_ __nv_fp8_e4m3::__nv_fp8_e4m3_ (const double f)** Constructor from double data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::__nv_fp8_e4m3_ (const float f)**

   - Constructor from float data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::__nv_fp8_e4m3_ (const long int val)** Constructor from long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **___nv_fp8_e4m3::__nv_fp8_e4m3_ ()=default**

   - Constructor by default.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::__nv_fp8_e4m3_ (const unsigned long long int val)** Constructor from unsigned long long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::__nv_fp8_e4m3_ (const unsigned int val)** Constructor from unsigned int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::__nv_fp8_e4m3_ (const int val)** Constructor from int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::__nv_fp8_e4m3_ (const unsigned long int val)** Constructor from unsigned long int data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::__nv_fp8_e4m3_ (const long long int val)** Constructor from long long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::__nv_fp8_e4m3_ (const __half f)** Constructor from __half data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::__nv_fp8_e4m3_ (const unsigned short int val)** Constructor from unsigned short int data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::__nv_fp8_e4m3_ (const __nv_bfloat16 f)** Constructor from __nv_bfloat16 data type, relies on __NV_SATFINITE behavior for out-ofrange values.

**3.13. FP8 Conversion and Data Movement**

**31**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __tile_ __nv_fp8_e4m3::__nv_fp8_e4m3_ (const short int val)** Constructor from short int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator __half_ () const** Conversion operator to __half data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator __nv_bfloat16_ () const** Conversion operator to __nv_bfloat16 data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator bool_ () const** Conversion operator to bool data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator char_ () const** Conversion operator to an implementation defined char data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator double_ () const** Conversion operator to double data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator float_ () const** Conversion operator to float data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator int_ () const** Conversion operator to int data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator long int_ () const** Conversion operator to long int data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator long long int_ () const** Conversion operator to long long int data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator short int_ () const** Conversion operator to short int data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator signed char_ () const** Conversion operator to signed char data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator unsigned char_ () const** Conversion operator to unsigned char data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator unsigned int_ () const** Conversion operator to unsigned int data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator unsigned long int_ () const** Conversion operator to unsigned long int data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator unsigned long long int_ () const** Conversion operator to unsigned long long int data type.

- **__host__ __device__ __tile_ __nv_fp8_e4m3::operator unsigned short int_ () const** Conversion operator to unsigned short int data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::__nv_fp8_e5m2_ (const __nv_bfloat16 f)** Constructor from __nv_bfloat16 data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- **___nv_fp8_e5m2::__nv_fp8_e5m2_ ()=default** Constructor by default.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::__nv_fp8_e5m2_ (const unsigned short int val)** Constructor from unsigned short int data type, relies on __NV_SATFINITE behavior for outof-range values.

**Chapter 3. FP8 Intrinsics**

**32**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __tile_ __nv_fp8_e5m2::__nv_fp8_e5m2_ (const float f)**

   - Constructor from float data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::__nv_fp8_e5m2_ (const long int val)** Constructor from long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::__nv_fp8_e5m2_ (const unsigned long long int val)** Constructor from unsigned long long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::__nv_fp8_e5m2_ (const unsigned int val)** Constructor from unsigned int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::__nv_fp8_e5m2_ (const double f)** Constructor from double data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::__nv_fp8_e5m2_ (const short int val)** Constructor from short int data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::__nv_fp8_e5m2_ (const __half f)** Constructor from __half data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::__nv_fp8_e5m2_ (const long long int val)** Constructor from long long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::__nv_fp8_e5m2_ (const int val)** Constructor from int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::__nv_fp8_e5m2_ (const unsigned long int val)** Constructor from unsigned long int data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator __half_ () const** Conversion operator to __half data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator __nv_bfloat16_ () const** Conversion operator to __nv_bfloat16 data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator bool_ () const** Conversion operator to bool data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator char_ () const** Conversion operator to an implementation defined char data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator double_ () const** Conversion operator to double data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator float_ () const** Conversion operator to float data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator int_ () const** Conversion operator to int data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator long int_ () const** Conversion operator to long int data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator long long int_ () const** Conversion operator to long long int data type.

**3.13. FP8 Conversion and Data Movement**

**33**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator short int_ () const** Conversion operator to short int data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator signed char_ () const** Conversion operator to signed char data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator unsigned char_ () const** Conversion operator to unsigned char data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator unsigned int_ () const** Conversion operator to unsigned int data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator unsigned long int_ () const** Conversion operator to unsigned long int data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator unsigned long long int_ () const** Conversion operator to unsigned long long int data type.

- **__host__ __device__ __tile_ __nv_fp8_e5m2::operator unsigned short int_ () const** Conversion operator to unsigned short int data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::__nv_fp8_e8m0_ (const unsigned long long int val)** Constructor from unsigned long long int data type, relies on cudaRoundPosInf rounding.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::__nv_fp8_e8m0_ (const unsigned short int val)** Constructor from unsigned short int data type, relies on cudaRoundPosInf rounding.

- **___nv_fp8_e8m0::__nv_fp8_e8m0_ ()=default** Constructor by default.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::__nv_fp8_e8m0_ (const float f)** Constructor from float data type, relies on __NV_SATFINITE behavior behavior for large input values and cudaRoundPosInf for rounding.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::__nv_fp8_e8m0_ (const __half f)** Constructor from __half data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundPosInf for rounding.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::__nv_fp8_e8m0_ (const long long int val)** Constructor from long long int data type, relies on cudaRoundPosInf rounding.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::__nv_fp8_e8m0_ (const unsigned long int val)** Constructor from unsigned long int data type, relies on cudaRoundPosInf rounding.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::__nv_fp8_e8m0_ (const unsigned int val)** Constructor from unsigned int data type, relies on cudaRoundPosInf rounding.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::__nv_fp8_e8m0_ (const short int val)** Constructor from short int data type, relies on cudaRoundPosInf rounding.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::__nv_fp8_e8m0_ (const double f)** Constructor from double data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundPosInf for rounding.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::__nv_fp8_e8m0_ (const __nv_bfloat16 f)** Constructor from __nv_bfloat16 data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundPosInf for rounding.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::__nv_fp8_e8m0_ (const long int val)** Constructor from long int data type, relies on cudaRoundPosInf rounding.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::__nv_fp8_e8m0_ (const int val)** Constructor from int data type, relies on cudaRoundPosInf rounding.

**Chapter 3. FP8 Intrinsics**

**34**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator __half_ () const** Conversion operator to __half data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator __nv_bfloat16_ () const** Conversion operator to __nv_bfloat16 data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator bool_ () const** Conversion operator to bool data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator char_ () const** Conversion operator to an implementation defined char data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator double_ () const** Conversion operator to double data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator float_ () const** Conversion operator to float data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator int_ () const** Conversion operator to int data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator long int_ () const** Conversion operator to long int data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator long long int_ () const** Conversion operator to long long int data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator short int_ () const** Conversion operator to short int data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator signed char_ () const** Conversion operator to signed char data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator unsigned char_ () const** Conversion operator to unsigned char data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator unsigned int_ () const** Conversion operator to unsigned int data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator unsigned long int_ () const** Conversion operator to unsigned long int data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator unsigned long long int_ () const** Conversion operator to unsigned long long int data type.

- **__host__ __device__ __tile_ __nv_fp8_e8m0::operator unsigned short int_ () const** Conversion operator to unsigned short int data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::__nv_fp8_ue5m3_ (const __half f)** Constructor from __half data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::__nv_fp8_ue5m3_ (const unsigned long long int val)** Constructor from unsigned long long int data type, relies on cudaRoundNearest rounding.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::__nv_fp8_ue5m3_ (const unsigned short int val)** Constructor from unsigned short int data type, relies on cudaRoundNearest rounding.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::__nv_fp8_ue5m3_ (const unsigned int val)** Constructor from unsigned int data type, relies on cudaRoundNearest rounding.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::__nv_fp8_ue5m3_ (const unsigned long int val)** Constructor from unsigned long int data type, relies on cudaRoundNearest rounding.

**3.13. FP8 Conversion and Data Movement**

**35**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::__nv_fp8_ue5m3_ (const double f)** Constructor from double data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::__nv_fp8_ue5m3_ (const float f)** Constructor from float data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

- **___nv_fp8_ue5m3::__nv_fp8_ue5m3_ ()=default** Constructor by default.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::__nv_fp8_ue5m3_ (const short int val)** Constructor from short int data type, relies on cudaRoundNearest rounding.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::__nv_fp8_ue5m3_ (const __nv_bfloat16 f)** Constructor from __nv_bfloat16 data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::__nv_fp8_ue5m3_ (const long long int val)** Constructor from long long int data type, relies on cudaRoundNearest rounding.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::__nv_fp8_ue5m3_ (const int val)** Constructor from int data type, relies on cudaRoundNearest rounding.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::__nv_fp8_ue5m3_ (const long int val)** Constructor from long int data type, relies on cudaRoundNearest rounding.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator __half_ () const** Conversion operator to __half data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator __nv_bfloat16_ () const** Conversion operator to __nv_bfloat16 data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator bool_ () const** Conversion operator to bool data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator char_ () const** Conversion operator to an implementation defined char data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator double_ () const** Conversion operator to double data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator float_ () const** Conversion operator to float data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator int_ () const** Conversion operator to int data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator long int_ () const** Conversion operator to long int data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator long long int_ () const** Conversion operator to long long int data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator short int_ () const** Conversion operator to short int data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator signed char_ () const** Conversion operator to signed char data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator unsigned char_ () const** Conversion operator to unsigned char data type.

**Chapter 3. FP8 Intrinsics**

**36**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator unsigned int_ () const** Conversion operator to unsigned int data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator unsigned long int_ () const** Conversion operator to unsigned long int data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator unsigned long long int_ () const** Conversion operator to unsigned long long int data type.

- **__host__ __device__ __tile_ __nv_fp8_ue5m3::operator unsigned short int_ () const** Conversion operator to unsigned short int data type.

- **___nv_fp8x2_e4m3::__nv_fp8x2_e4m3_ ()=default** Constructor by default.

- **__host__ __device_ __nv_fp8x2_e4m3::__nv_fp8x2_e4m3_ (const __nv_bfloat162 f)** Constructor from __nv_bfloat162 data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- **__host__ __device_ __nv_fp8x2_e4m3::__nv_fp8x2_e4m3_ (const double2 f)** Constructor from double2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp8x2_e4m3::__nv_fp8x2_e4m3_ (const __half2 f)** Constructor from __half2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp8x2_e4m3::__nv_fp8x2_e4m3_ (const float2 f)** Constructor from float2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp8x2_e4m3::operator __half2_ () const** Conversion operator to __half2 data type.

- **__host__ __device_ __nv_fp8x2_e4m3::operator __nv_bfloat162_ () const** Conversion operator to __nv_bfloat162 data type.

- **__host__ __device_ __nv_fp8x2_e4m3::operator float2_ () const** Conversion operator to float2 data type.

- **__host__ __device_ __nv_fp8x2_e5m2::__nv_fp8x2_e5m2_ (const __nv_bfloat162 f)** Constructor from __nv_bfloat162 data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- **__host__ __device_ __nv_fp8x2_e5m2::__nv_fp8x2_e5m2_ (const double2 f)** Constructor from double2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp8x2_e5m2::__nv_fp8x2_e5m2_ (const __half2 f)** Constructor from __half2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **___nv_fp8x2_e5m2::__nv_fp8x2_e5m2_ ()=default** Constructor by default.

- **__host__ __device_ __nv_fp8x2_e5m2::__nv_fp8x2_e5m2_ (const float2 f)** Constructor from float2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp8x2_e5m2::operator __half2_ () const** Conversion operator to __half2 data type.

- **__host__ __device_ __nv_fp8x2_e5m2::operator __nv_bfloat162_ () const** Conversion operator to __nv_bfloat162 data type.

**3.13. FP8 Conversion and Data Movement**

**37**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device_ __nv_fp8x2_e5m2::operator float2_ () const** Conversion operator to float2 data type.

- **__host__ __device_ __nv_fp8x2_e8m0::__nv_fp8x2_e8m0_ (const __half2 f)** Constructor from __half2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp8x2_e8m0::__nv_fp8x2_e8m0_ (const float2 f)**

   - Constructor from float2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp8x2_e8m0::__nv_fp8x2_e8m0_ (const __nv_bfloat162 f)**

   - Constructor from __nv_bfloat162 data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- **__host__ __device_ __nv_fp8x2_e8m0::__nv_fp8x2_e8m0_ (const double2 f)** Constructor from double2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **___nv_fp8x2_e8m0::__nv_fp8x2_e8m0_ ()=default** Constructor by default.

- **__host__ __device_ __nv_fp8x2_e8m0::operator __half2_ () const** Conversion operator to __half2 data type.

- **__host__ __device_ __nv_fp8x2_e8m0::operator __nv_bfloat162_ () const** Conversion operator to __nv_bfloat162 data type.

- **__host__ __device_ __nv_fp8x2_e8m0::operator float2_ () const** Conversion operator to float2 data type.

- **__host__ __device_ __nv_fp8x2_ue5m3::__nv_fp8x2_ue5m3_ (const double2 f)** Constructor from double2 data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

- **___nv_fp8x2_ue5m3::__nv_fp8x2_ue5m3_ ()=default** Constructor by default.

- **__host__ __device_ __nv_fp8x2_ue5m3::__nv_fp8x2_ue5m3_ (const __half2 f)** Constructor from __half2 data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

- **__host__ __device_ __nv_fp8x2_ue5m3::__nv_fp8x2_ue5m3_ (const __nv_bfloat162 f)** Constructor from __nv_bfloat162 data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

- **__host__ __device_ __nv_fp8x2_ue5m3::__nv_fp8x2_ue5m3_ (const float2 f)** Constructor from float2 data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

- **__host__ __device_ __nv_fp8x2_ue5m3::operator __half2_ () const** Conversion operator to __half2 data type.

- **__host__ __device_ __nv_fp8x2_ue5m3::operator __nv_bfloat162_ () const** Conversion operator to __nv_bfloat162 data type.

- **__host__ __device_ __nv_fp8x2_ue5m3::operator float2_ () const** Conversion operator to float2 data type.

- **__host__ __device_ __nv_fp8x4_e4m3::__nv_fp8x4_e4m3_ (const __nv_bfloat162 flo, const __nv_bfloat162 fhi)** Constructor from a pair of __nv_bfloat162 data type values, relies on __NV_SATFINITE behavior for out-of-range values.

**Chapter 3. FP8 Intrinsics**

**38**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device_ __nv_fp8x4_e4m3::__nv_fp8x4_e4m3_ (const double4 f)** Constructor from double4 vector data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- **__host__ __device_ __nv_fp8x4_e4m3::__nv_fp8x4_e4m3_ (const double4_32a f)** Constructor from double4_32a vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- **___nv_fp8x4_e4m3::__nv_fp8x4_e4m3_ ()=default** Constructor by default.

- **__host__ __device_ __nv_fp8x4_e4m3::__nv_fp8x4_e4m3_ (const float4 f)** Constructor from float4 vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp8x4_e4m3::__nv_fp8x4_e4m3_ (const __half2 flo, const __half2 fhi)** Constructor from a pair of __half2 data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp8x4_e4m3::__nv_fp8x4_e4m3_ (const double4_16a f)** Constructor from double4_16a vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device_ __nv_fp8x4_e4m3::operator float4_ () const** Conversion operator to float4 vector data type.

- **___nv_fp8x4_e5m2::__nv_fp8x4_e5m2_ ()=default** Constructor by default.

- **__host__ __device_ __nv_fp8x4_e5m2::__nv_fp8x4_e5m2_ (const double4_32a f)** Constructor from double4_32a vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device_ __nv_fp8x4_e5m2::__nv_fp8x4_e5m2_ (const double4_16a f)** Constructor from double4_16a vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device_ __nv_fp8x4_e5m2::__nv_fp8x4_e5m2_ (const double4 f)** Constructor from double4 vector data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- **__host__ __device_ __nv_fp8x4_e5m2::__nv_fp8x4_e5m2_ (const float4 f)** Constructor from float4 vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp8x4_e5m2::__nv_fp8x4_e5m2_ (const __nv_bfloat162 flo, const __nv_bfloat162 fhi)** Constructor from a pair of __nv_bfloat162 data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp8x4_e5m2::__nv_fp8x4_e5m2_ (const __half2 flo, const __half2 fhi)** Constructor from a pair of __half2 data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp8x4_e5m2::operator float4_ () const** Conversion operator to float4 vector data type.

- **__host__ __device_ __nv_fp8x4_e8m0::__nv_fp8x4_e8m0_ (const __half2 flo, const __half2 fhi)** Constructor from a pair of __half2 data type values, relies on __NV_SATFINITE behavior for out-of-range values.

**3.13. FP8 Conversion and Data Movement**

**39**

**CUDA Math API Reference Manual, Release 13.5**

- **__host__ __device_ __nv_fp8x4_e8m0::__nv_fp8x4_e8m0_ (const float4 f)** Constructor from float4 vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

- **__host__ __device_ __nv_fp8x4_e8m0::__nv_fp8x4_e8m0_ (const double4_16a f)** Constructor from double4_16a vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device_ __nv_fp8x4_e8m0::__nv_fp8x4_e8m0_ (const double4 f)** Constructor from double4 vector data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- **__host__ __device_ __nv_fp8x4_e8m0::__nv_fp8x4_e8m0_ (const __nv_bfloat162 flo, const __nv_bfloat162 fhi)** Constructor from a pair of __nv_bfloat162 data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- **___nv_fp8x4_e8m0::__nv_fp8x4_e8m0_ ()=default** Constructor by default.

- **__host__ __device_ __nv_fp8x4_e8m0::__nv_fp8x4_e8m0_ (const double4_32a f)** Constructor from double4_32a vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- **__host__ __device_ __nv_fp8x4_e8m0::operator float4_ () const** Conversion operator to float4 vector data type.

- **__host__ __device_ __nv_fp8x4_ue5m3::__nv_fp8x4_ue5m3_ (const __nv_bfloat162 flo, const __nv_bfloat162 fhi)**

Constructor from a pair of __nv_bfloat162 data type values, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

- **__host__ __device_ __nv_fp8x4_ue5m3::__nv_fp8x4_ue5m3_ (const float4 f)** Constructor from float4 vector data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

- **__host__ __device_ __nv_fp8x4_ue5m3::__nv_fp8x4_ue5m3_ (const double4 f)** Constructor from double4 vector data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

- **___nv_fp8x4_ue5m3::__nv_fp8x4_ue5m3_ ()=default** Constructor by default.

- **__host__ __device_ __nv_fp8x4_ue5m3::__nv_fp8x4_ue5m3_ (const __half2 flo, const __half2 fhi)** Constructor from a pair of __half2 data type values, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

- **__host__ __device_ __nv_fp8x4_ue5m3::__nv_fp8x4_ue5m3_ (const double4_32a f)** Constructor from double4_32a vector data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

- **__host__ __device_ __nv_fp8x4_ue5m3::__nv_fp8x4_ue5m3_ (const double4_16a f)** Constructor from double4_16a vector data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

- **__host__ __device_ __nv_fp8x4_ue5m3::operator float4_ () const** Conversion operator to float4 vector data type.

**Chapter 3. FP8 Intrinsics**

**40**

**CUDA Math API Reference Manual, Release 13.5**

#### **Typedefs**

- **___nv_fp8_storage_t_**

   - 8-bit unsigned integer type abstraction used for fp8 floating-point numbers storage.

- **___nv_fp8x2_storage_t_**

   - 16-bit unsigned integer type abstraction used for storage of pairs of fp8 floating-point numbers.

- **___nv_fp8x4_storage_t_**

   - 32-bit unsigned integer type abstraction used for storage of tetrads of fp8 floating-point numbers.

### 3.13.1. Enumerations

#### enum **__nv_fp8_interpretation_t**

Enumerates the possible interpretations of the 8-bit values when referring to them as fp8 types.

**Note:** Callers shall pass one of the values defined by this enumeration. As a defensive fallback, any other value is treated as __NV_E4M3 .

_Values:_

enumerator **__NV_E4M3**

Stands for fp8 numbers of e4m3 kind.

#### enumerator **__NV_E5M2**

Stands for fp8 numbers of e5m2 kind.

#### enum **__nv_saturation_t**

Enumerates the modes applicable when performing a narrowing conversion to fp8 destination types.

**Note:** Callers shall pass one of the values defined by this enumeration. As a defensive fallback, any other value is treated as __NV_SATFINITE .

_Values:_

#### enumerator **__NV_NOSAT**

Means no saturation to finite is performed when conversion results in rounding values outside the range of destination type.

NOTE: for the target fp8 types of e4m3 and ue5m3 kinds, the results that are larger than the maximum representable finite number of the target format become NaN.

#### enumerator **__NV_SATFINITE**

Means input larger than the maximum representable finite number MAXNORM of the target format round to the MAXNORM of the same sign as input.

**3.13. FP8 Conversion and Data Movement**

**41**

**CUDA Math API Reference Manual, Release 13.5**

### 3.13.2. Functions

__host__ __device_ __nv_fp8x2_storage_t_ **__nv_cvt_bfloat162raw_to_e8m0x2** ( const

___nv_bfloat162_raw_ x, const

___nv_saturation_t_ saturate, const enum cudaRoundMode rounding )

Converts a pair of bfloat16 values into a pair of scaling factors of e8m0 kind.

#### **See also:**

___nv_cvt_bfloat16raw_to_e8m0()_ for details of conversion.

#### **Returns**

▶ The __nv_fp8x2_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8x2_storage_t_ **__nv_cvt_bfloat162raw_to_ue5m3x2** ( const

___nv_bfloat162_raw_ x, const

___nv_saturation_t_ saturate, const enum cudaRoundMode rounding )

Converts a pair of nv_bfloat16 precision values into a pair of fp8 values of ue5m3 kind using requested rounding and saturation modes.

Because ue5m3 does not support the sign in encoding, the input sign is discarded first and then the absolute value is converted to fp8 type of ue5m3 kind using requested rounding and saturation modes.

#### **Returns**

▶ The __nv_fp8x2_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8x2_storage_t_ **__nv_cvt_bfloat16raw2_to_fp8x2** ( const

___nv_bfloat162_raw_ x, const

___nv_saturation_t_ saturate, const

___nv_fp8_interpretation_t_ fp8_interpretation )

Converts input vector of two nv_bfloat16 precision numbers packed in ___nv_bfloat162_raw_ x into a vector of two values of fp8 type of the requested kind using round-to-nearest-even rounding and requested saturation mode.

Converts input vector x to a vector of two fp8 values of the kind specified by fp8_interpretation parameter, using round-to-nearest-even rounding and saturation mode specified by saturate parameter.

**Chapter 3. FP8 Intrinsics**

**42**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

▶ The __nv_fp8x2_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8_storage_t_ **__nv_cvt_bfloat16raw_to_e8m0** ( const

___nv_bfloat16_raw_ x,

const

___nv_saturation_t_ saturate, const enum cudaRoundMode rounding )

Converts input bfloat16 value into a scaling factor of e8m0 kind.

Input number’s absolute value is rounded to the closest power of two in the direction specified via rounding parameter. Rounded results that are smaller than the smallest representable target format number 2^-127 are then clipped to 2^-127. Results that are larger than the largest representable target format number 2^127 are either clipped to 2^127 if saturate equals __NV_SATFINITE , or converted to NaN otherwise. NaN inputs are converted into a NaN output, encoded as 0xFF in the target format. cudaRoundNearest uses real-value distance and rounds an exact midpoint up to the next power of two. Because the input sign is discarded, cudaRoundMinInf is equivalent to cudaRoundZero . Callers shall pass a value defined by cudaRoundMode ; as a defensive fallback, any other value is treated as cudaRoundPosInf .

#### **Returns**

▶ The __nv_fp8_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8_storage_t_ **__nv_cvt_bfloat16raw_to_fp8** ( const

___nv_bfloat16_raw_ x, const ___nv_saturation_t_ saturate, const

___nv_fp8_interpretation_t_ fp8_interpretation )

Converts input nv_bfloat16 precision x to fp8 type of the requested kind using round-tonearest-even rounding and requested saturation mode.

Converts input x to fp8 type of the kind specified by fp8_interpretation parameter, using round-to-nearest-even rounding and saturation mode specified by saturate parameter.

#### **Returns**

▶ The __nv_fp8_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8_storage_t_ **__nv_cvt_bfloat16raw_to_ue5m3** ( const

___nv_bfloat16_raw_ x, const

___nv_saturation_t_

saturate, const enum cudaRoundMode rounding )

Converts input nv_bfloat16 precision x into an fp8 type of ue5m3 kind using requested rounding and saturation modes.

Because ue5m3 does not support the sign in encoding, the input sign is discarded first and then the absolute value is converted to fp8 type of ue5m3 kind using requested rounding and saturation modes.

**3.13. FP8 Conversion and Data Movement**

**43**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

▶ The __nv_fp8_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8x2_storage_t_ **__nv_cvt_double2_to_e8m0x2** ( const double2 x, const

___nv_saturation_t_ saturate, const enum cudaRoundMode rounding )

Converts a pair of double values into a pair of scaling factors of e8m0 kind.

#### **See also:**

___nv_cvt_bfloat16raw_to_e8m0()_ for details of conversion.

#### **Returns**

▶ The __nv_fp8x2_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8x2_storage_t_ **__nv_cvt_double2_to_fp8x2** ( const double2 x, const

___nv_saturation_t_ saturate, const

___nv_fp8_interpretation_t_ fp8_interpretation )

Converts input vector of two double precision numbers packed in double2 x into a vector of two values of fp8 type of the requested kind using round-to-nearest-even rounding and requested saturation mode.

Converts input vector x to a vector of two fp8 values of the kind specified by fp8_interpretation parameter, using round-to-nearest-even rounding and saturation mode specified by saturate parameter.

#### **Returns**

▶ The __nv_fp8x2_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8x2_storage_t_ **__nv_cvt_double2_to_ue5m3x2** ( const double2 x,

const ___nv_saturation_t_ saturate, const enum cudaRoundMode rounding )

Converts a pair of double values into a pair of fp8 values of ue5m3 kind using requested rounding and saturation modes.

Because ue5m3 does not support the sign in encoding, the input sign is discarded first and then the absolute value is converted to fp8 type of ue5m3 kind using requested rounding and saturation modes.

#### **Returns**

- The __nv_fp8x2_storage_t value holds the result of conversion.

**Chapter 3. FP8 Intrinsics**

**44**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device_ __nv_fp8_storage_t_ **__nv_cvt_double_to_e8m0** ( const double x, const

___nv_saturation_t_ saturate, const enum cudaRoundMode rounding )

Converts input double value into a scaling factor of e8m0 kind.

#### **See also:**

___nv_cvt_bfloat16raw_to_e8m0()_ for details of conversion.

#### **Returns**

▶ The __nv_fp8_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8_storage_t_ **__nv_cvt_double_to_fp8** ( const double x, const

___nv_saturation_t_ saturate, const

___nv_fp8_interpretation_t_ fp8_interpretation )

Converts input double precision x to fp8 type of the requested kind using round-to-nearesteven rounding and requested saturation mode.

Converts input x to fp8 type of the kind specified by fp8_interpretation parameter, using round-to-nearest-even rounding and saturation mode specified by saturate parameter.

#### **Returns**

▶ The __nv_fp8_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8_storage_t_ **__nv_cvt_double_to_ue5m3** ( const double x, const

___nv_saturation_t_ saturate, const enum cudaRoundMode rounding )

Converts input double value into an fp8 value of ue5m3 kind using requested rounding and saturation modes.

Because ue5m3 does not support the sign in encoding, the input sign is discarded first and then the absolute value is converted to fp8 type of ue5m3 kind using requested rounding and saturation modes.

#### **Returns**

   - The __nv_fp8_storage_t value holds the result of conversion.

- __host__ __device_ __nv_bfloat16_raw_ **__nv_cvt_e8m0_to_bf16raw** ( const ___nv_fp8_storage_t_ x ) Converts input scaling factor value of e8m0 kind into bfloat16 .

Input scales are exact powers of two or a NaN value, also representable in the target format.

#### **Returns**

- The ___nv_bfloat16_raw_ value holds the result of conversion.

**3.13. FP8 Conversion and Data Movement**

**45**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device_ __nv_bfloat162_raw_ **__nv_cvt_e8m0x2_to_bf162raw** ( const

___nv_fp8x2_storage_t_ x )

Converts input pair of scaling factors of e8m0 kind into a pair of bfloat16 values.

#### **Returns**

▶ The ___nv_bfloat162_raw_ value holds the result of conversion.

__host__ __device_ __nv_fp8x2_storage_t_ **__nv_cvt_float2_to_e8m0x2** ( const float2 x, const

___nv_saturation_t_ saturate, const enum cudaRoundMode rounding )

Converts a pair of float values into a pair of scaling factors of e8m0 kind.

#### **See also:**

___nv_cvt_bfloat16raw_to_e8m0()_ for details of conversion.

#### **Returns**

▶ The __nv_fp8x2_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8x2_storage_t_ **__nv_cvt_float2_to_fp8x2** ( const float2 x, const

___nv_saturation_t_ saturate, const

___nv_fp8_interpretation_t_ fp8_interpretation )

Converts input vector of two single precision numbers packed in float2 x into a vector of two values of fp8 type of the requested kind using round-to-nearest-even rounding and requested saturation mode.

Converts input vector x to a vector of two fp8 values of the kind specified by fp8_interpretation parameter, using round-to-nearest-even rounding and saturation mode specified by saturate parameter.

#### **Returns**

▶ The __nv_fp8x2_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8x2_storage_t_ **__nv_cvt_float2_to_ue5m3x2** ( const float2 x, const

___nv_saturation_t_ saturate, const enum cudaRoundMode rounding )

Converts a pair of float values into a pair of fp8 values of ue5m3 kind using requested rounding and saturation modes.

Because ue5m3 does not support the sign in encoding, the input sign is discarded first and then the absolute value is converted to fp8 type of ue5m3 kind using requested rounding and saturation modes.

**Chapter 3. FP8 Intrinsics**

**46**

**CUDA Math API Reference Manual, Release 13.5**

#### **Returns**

▶ The __nv_fp8x2_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8_storage_t_ **__nv_cvt_float_to_e8m0** ( const float x, const

___nv_saturation_t_ saturate, const enum cudaRoundMode rounding )

Converts input float value into a scaling factor of e8m0 kind.

#### **See also:**

___nv_cvt_bfloat16raw_to_e8m0()_ for details of conversion.

#### **Returns**

▶ The __nv_fp8_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8_storage_t_ **__nv_cvt_float_to_fp8** ( const float x, const

___nv_saturation_t_ saturate, const ___nv_fp8_interpretation_t_ fp8_interpretation )

Converts input single precision x to fp8 type of the requested kind using round-to-nearesteven rounding and requested saturation mode.

Converts input x to fp8 type of the kind specified by fp8_interpretation parameter, using round-to-nearest-even rounding and saturation mode specified by saturate parameter.

#### **Returns**

▶ The __nv_fp8_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8_storage_t_ **__nv_cvt_float_to_ue5m3** ( const float x, const

___nv_saturation_t_ saturate, const enum cudaRoundMode rounding )

Converts input float value into an fp8 value of ue5m3 kind using requested rounding and saturation modes.

Because ue5m3 does not support the sign in encoding, the input sign is discarded first and then the absolute value is converted to fp8 type of ue5m3 kind using requested rounding and saturation modes.

#### **Returns**

▶ The __nv_fp8_storage_t value holds the result of conversion.

__host__ __device_ __nv_bfloat16_raw_ **__nv_cvt_fp8_to_bf16raw** ( const ___nv_fp8_storage_t_ x, const ___nv_fp8_interpretation_t_ fp8_interpretation )

Converts input fp8 x of the specified kind to bfloat16 precision.

**3.13. FP8 Conversion and Data Movement**

**47**

**CUDA Math API Reference Manual, Release 13.5**

Converts input x of fp8 type of the kind specified by fp8_interpretation parameter to bfloat16 precision.

#### **Returns**

▶ The ___nv_bfloat16_raw_ value holds the result of conversion.

__host__ __device_ __half_raw_ **__nv_cvt_fp8_to_halfraw** ( const ___nv_fp8_storage_t_ x, const

___nv_fp8_interpretation_t_ fp8_interpretation )

Converts input fp8 x of the specified kind to half precision.

Converts input x of fp8 type of the kind specified by fp8_interpretation parameter to half precision.

#### **Returns**

▶ The ___half_raw_ value holds the result of conversion.

__host__ __device_ __nv_bfloat162_raw_ **__nv_cvt_fp8x2_to_bf162raw** ( const

___nv_fp8x2_storage_t_ x, const

___nv_fp8_interpretation_t_ fp8_interpretation )

Converts input vector of two fp8 values of the specified kind to a vector of two bfloat16 precision values packed in ___nv_bfloat162_raw_ structure.

Converts input vector x of fp8 type of the kind specified by fp8_interpretation parameter to a vector of two bfloat16 precision values packed in ___nv_bfloat162_raw_ structure.

#### **Returns**

▶ The ___nv_bfloat162_raw_ value holds the result of conversion.

__host__ __device_ __half2_raw_ **__nv_cvt_fp8x2_to_halfraw2** ( const ___nv_fp8x2_storage_t_ x, const ___nv_fp8_interpretation_t_ fp8_interpretation )

Converts input vector of two fp8 values of the specified kind to a vector of two half precision values packed in ___half2_raw_ structure.

Converts input vector x of fp8 type of the kind specified by fp8_interpretation parameter to a vector of two half precision values packed in ___half2_raw_ structure.

#### **Returns**



<!-- Start of picture text -->
▶ The  __half2_raw  value holds the result of conversion.<br><!-- End of picture text -->

__host__ __device_ __nv_fp8x2_storage_t_ **__nv_cvt_half2raw_to_ue5m3x2** ( const ___half2_raw_ x,

const ___nv_saturation_t_ saturate, const enum cudaRoundMode rounding )

Converts a pair of half precision values into a pair of fp8 values of ue5m3 kind using requested rounding and saturation modes.

**Chapter 3. FP8 Intrinsics**

**48**

**CUDA Math API Reference Manual, Release 13.5**

Because ue5m3 does not support the sign in encoding, the input sign is discarded first and then the absolute value is converted to fp8 type of ue5m3 kind using requested rounding and saturation modes.

#### **Returns**

▶ The __nv_fp8x2_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8x2_storage_t_ **__nv_cvt_halfraw2_to_fp8x2** ( const ___half2_raw_ x,

const

___nv_saturation_t_ saturate, const

___nv_fp8_interpretation_t_ fp8_interpretation )

Converts input vector of two half precision numbers packed in ___half2_raw_ x into a vector of two values of fp8 type of the requested kind using round-to-nearest-even rounding and requested saturation mode.

Converts input vector x to a vector of two fp8 values of the kind specified by fp8_interpretation parameter, using round-to-nearest-even rounding and saturation mode specified by saturate parameter.

#### **Returns**

▶ The __nv_fp8x2_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8_storage_t_ **__nv_cvt_halfraw_to_fp8** ( const ___half_raw_ x, const

___nv_saturation_t_ saturate, const ___nv_fp8_interpretation_t_ fp8_interpretation )

Converts input half precision x to fp8 type of the requested kind using round-to-nearest-even rounding and requested saturation mode.

Converts input x to fp8 type of the kind specified by fp8_interpretation parameter, using round-to-nearest-even rounding and saturation mode specified by saturate parameter.

#### **Returns**

▶ The __nv_fp8_storage_t value holds the result of conversion.

__host__ __device_ __nv_fp8_storage_t_ **__nv_cvt_halfraw_to_ue5m3** ( const ___half_raw_ x, const

___nv_saturation_t_ saturate, const enum cudaRoundMode rounding )

Converts input half precision x into an fp8 type of ue5m3 kind using requested rounding and saturation modes.

Because ue5m3 does not support the sign in encoding, the input sign is discarded first and then the absolute value is converted to fp8 type of ue5m3 kind using requested rounding and saturation modes.

#### **Returns**

▶ The __nv_fp8_storage_t value holds the result of conversion.

**3.13. FP8 Conversion and Data Movement**

**49**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device_ __nv_bfloat16_raw_ **__nv_cvt_ue5m3_to_bf16raw** ( const ___nv_fp8_storage_t_ x )

Converts input fp8 value of ue5m3 kind into nv_bfloat16 .

#### **Returns**

▶ The ___nv_bfloat16_raw_ value holds the result of conversion.

__host__ __device_ __half_raw_ **__nv_cvt_ue5m3_to_halfraw** ( const ___nv_fp8_storage_t_ x ) Converts input fp8 value of ue5m3 kind into half .

#### **Returns**

▶ The ___half_raw_ value holds the result of conversion.

__host__ __device_ __nv_bfloat162_raw_ **__nv_cvt_ue5m3x2_to_bf162raw** ( const

___nv_fp8x2_storage_t_ x )

Converts a pair of fp8 values of ue5m3 kind into nv_bfloat162 .

#### **Returns**

▶ The ___nv_bfloat162_raw_ value holds the result of conversion.

__host__ __device_ __half2_raw_ **__nv_cvt_ue5m3x2_to_halfraw2** ( const ___nv_fp8x2_storage_t_ x )

Converts a pair of fp8 values of ue5m3 kind into half2 .

#### **Returns**

▶ The ___half2_raw_ value holds the result of conversion.

### 3.13.3. Typedefs

typedef unsigned char **__nv_fp8_storage_t**

8-bit unsigned integer type abstraction used for fp8 floating-point numbers storage.

typedef unsigned short int **__nv_fp8x2_storage_t**

- 16-bit unsigned integer type abstraction used for storage of pairs of fp8 floating-point numbers.

typedef unsigned int **__nv_fp8x4_storage_t**

- 32-bit unsigned integer type abstraction used for storage of tetrads of fp8 floating-point numbers.

**Chapter 3. FP8 Intrinsics**

**50**

**CUDA Math API Reference Manual, Release 13.5**

#### **Groups**

**_C++ struct for handling fp8 data type of e4m3 kind._**

**_C++ struct for handling fp8 data type of e5m2 kind._**

**_C++ struct for handling fp8 data type of ue5m3 kind._**

**_C++ struct for handling scale factor data type of e8m0 kind._**

**_C++ struct for handling vector type of four fp8 values of e4m3 kind._**

**_C++ struct for handling vector type of four fp8 values of e5m2 kind._**

**_C++ struct for handling vector type of four fp8 values of ue5m3 kind._**

**_C++ struct for handling vector type of four scale factors of e8m0 kind._**

**_C++ struct for handling vector type of two fp8 values of e4m3 kind._**

**_C++ struct for handling vector type of two fp8 values of e5m2 kind._**

**_C++ struct for handling vector type of two fp8 values of ue5m3 kind._**

**_C++ struct for handling vector type of two scale factors of e8m0 kind._**

#### **_FP8 Conversion and Data Movement_**

To use these functions, include the header file cuda_fp8.h in your program.

**3.13. FP8 Conversion and Data Movement**

**51**

**CUDA Math API Reference Manual, Release 13.5**

**Chapter 3. FP8 Intrinsics**

**52**
