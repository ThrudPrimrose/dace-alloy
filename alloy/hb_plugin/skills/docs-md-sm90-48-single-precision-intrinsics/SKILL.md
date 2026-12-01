---
name: docs-md-sm90-48-single-precision-intrinsics
description: "CUDA Math API: Single Precision Intrinsics (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA Math API: Single Precision Intrinsics while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 7. Single Precision Intrinsics

This section describes single precision intrinsic functions that are only supported in device code. To use these functions, you do not need to include any additional header file in your program.

### **Functions**

- **__device__ float** **___cos2pif_ (float x)** Calculate the fast approximation to the cosine of the input argument, expressed in cycles.

- **__device__ float** **___cosf_ (float x)** Calculate the fast approximation to the cosine of the input argument.

- **__device__ float** **___exp10f_ (float x)** Calculate the fast approximation to the base 10 exponential of the input argument.

- **__device__ float** **___expf_ (float x)** Calculate the fast approximation to the base _e_ exponential of the input argument.

- **__device__ float2** **___fadd2_rd_ (float2 x, float2 y)** Compute vector add operation _x_ + _y_ in round-down mode.

- **__device__ float2** **___fadd2_rn_ (float2 x, float2 y)** Compute vector add operation _x_ + _y_ in round-to-nearest-even mode.

- **__device__ float2** **___fadd2_ru_ (float2 x, float2 y)** Compute vector add operation _x_ + _y_ in round-up mode.

- **__device__ float2** **___fadd2_rz_ (float2 x, float2 y)** Compute vector add operation _x_ + _y_ in round-towards-zero mode.

- **__device__ float** **___fadd_rd_ (float x, float y)** Add two floating-point values in round-down mode.

- **__device__ float** **___fadd_rn_ (float x, float y)** Add two floating-point values in round-to-nearest-even mode.

- **__device__ float** **___fadd_ru_ (float x, float y)** Add two floating-point values in round-up mode.

- **__device__ float** **___fadd_rz_ (float x, float y)** Add two floating-point values in round-towards-zero mode.

- **__device__ float** **___fdiv_rd_ (float x, float y)** Divide two floating-point values in round-down mode.

- **__device__ float** **___fdiv_rn_ (float x, float y)**

Divide two floating-point values in round-to-nearest-even mode.

**273**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ float** **___fdiv_ru_ (float x, float y)**

Divide two floating-point values in round-up mode.

- **__device__ float** **___fdiv_rz_ (float x, float y)**

Divide two floating-point values in round-towards-zero mode.

- **__device__ float** **___fdividef_ (float x, float y)**

Calculate the fast approximation to the quotient of the input arguments.

- **__device__ float2** **___ffma2_rd_ (float2 x, float2 y, float2 z)**

Compute vector fused multiply-add operation _x × y_ + _z_ in round-down mode.

- **__device__ float2** **___ffma2_rn_ (float2 x, float2 y, float2 z)** Compute vector fused multiply-add operation _x × y_ + _z_ in round-to-nearest-even mode.

- **__device__ float2** **___ffma2_ru_ (float2 x, float2 y, float2 z)** Compute vector fused multiply-add operation _x × y_ + _z_ in round-up mode.

- **__device__ float2** **___ffma2_rz_ (float2 x, float2 y, float2 z)** Compute vector fused multiply-add operation _x × y_ + _z_ in round-towards-zero mode.

- **__device__ float** **___fmaf_ieee_rd_ (float x, float y, float z)**

Compute fused multiply-add operation in round-down mode, ignoring -ftz=true compiler flag.

**__device__ float** **___fmaf_ieee_rn_ (float x, float y, float z)** Compute fused multiply-add operation in round-to-nearest-even mode, ignoring -ftz=true compiler flag.

- **__device__ float** **___fmaf_ieee_ru_ (float x, float y, float z)** Compute fused multiply-add operation in round-up mode, ignoring -ftz=true compiler flag.

- **__device__ float** **___fmaf_ieee_rz_ (float x, float y, float z)**

   - Compute fused multiply-add operation in round-towards-zero mode, ignoring -ftz=true compiler flag.

- **__device__ float** **___fmaf_rd_ (float x, float y, float z)** Compute _x × y_ + _z_ as a single operation in round-down mode.

- **__device__ float** **___fmaf_rn_ (float x, float y, float z)** Compute _x × y_ + _z_ as a single operation in round-to-nearest-even mode.

- **__device__ float** **___fmaf_ru_ (float x, float y, float z)** Compute _x × y_ + _z_ as a single operation in round-up mode.

- **__device__ float** **___fmaf_rz_ (float x, float y, float z)** Compute _x × y_ + _z_ as a single operation in round-towards-zero mode.

- **__device__ float2** **___fmul2_rd_ (float2 x, float2 y)** Compute vector multiply operation _x × y_ in round-down mode.

- **__device__ float2** **___fmul2_rn_ (float2 x, float2 y)** Compute vector multiply operation _x × y_ in round-to-nearest-even mode.

- **__device__ float2** **___fmul2_ru_ (float2 x, float2 y)** Compute vector multiply operation _x × y_ in round-up mode.

- **__device__ float2** **___fmul2_rz_ (float2 x, float2 y)** Compute vector multiply operation _x × y_ in round-towards-zero mode.

- **__device__ float** **___fmul_rd_ (float x, float y)** Multiply two floating-point values in round-down mode.

- **__device__ float** **___fmul_rn_ (float x, float y)** Multiply two floating-point values in round-to-nearest-even mode.

**Chapter 7. Single Precision Intrinsics**

**274**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ float** **___fmul_ru_ (float x, float y)**

Multiply two floating-point values in round-up mode.

- **__device__ float** **___fmul_rz_ (float x, float y)**

Multiply two floating-point values in round-towards-zero mode.

**__device__ float** **___frcp_rd_ (float x)** Compute _x_<sup><u>1</u>in round-down mode.</sup>

- **__device__ float** **___frcp_rn_ (float x)**

Compute _x_<sup><u>1</u>in round-to-nearest-even mode.</sup>

**__device__ float** **___frcp_ru_ (float x)** Compute _x_<sup><u>1</u>in round-up mode.</sup>

**__device__ float** **___frcp_rz_ (float x)** Compute _x_<sup><u>1</u>in round-towards-zero mode.</sup>

- **__device__ float** **___frsqrt_rn_ (float x)**

Compute 1/<sup>_~~√~~_</sup> _<u>x</u>_ in round-to-nearest-even mode.

- **__device__ float** **___fsqrt_rd_ (float x)**

Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-down mode.

- **__device__ float** **___fsqrt_rn_ (float x)**

Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-to-nearest-even mode.

- **__device__ float** **___fsqrt_ru_ (float x)**

Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-up mode.

- **__device__ float** **___fsqrt_rz_ (float x)** Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-towards-zero mode.

- **__device__ float** **___fsub_rd_ (float x, float y)** Subtract two floating-point values in round-down mode.

- **__device__ float** **___fsub_rn_ (float x, float y)**

Subtract two floating-point values in round-to-nearest-even mode.

- **__device__ float** **___fsub_ru_ (float x, float y)** Subtract two floating-point values in round-up mode.

- **__device__ float** **___fsub_rz_ (float x, float y)** Subtract two floating-point values in round-towards-zero mode.

- **__device__ float** **___log10f_ (float x)**

Calculate the fast approximation to the base 10 logarithm of the input argument.

- **__device__ float** **___log2f_ (float x)**

Calculate the fast approximation to the base 2 logarithm of the input argument.

- **__device__ float** **___logf_ (float x)**

Calculate the fast approximation to the base _e_ logarithm of the input argument.

- **__device__ float** **___powf_ (float x, float y)** Calculate a fast approximation to _x_<sup>_y_</sup> .

- **__device__ float** **___saturatef_ (float x)** Clamp the input argument to [+0.0, 1.0].

- **__device__ float** **___sin2pif_ (float x)**

Calculate the fast approximation to the sine of the input argument, expressed in cycles.

**275**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ void** **___sincos2pif_ (float x, float *sptr, float *cptr)** Calculate the fast approximation to the sine and cosine of the first input argument, expressed in cycles.

- **__device__ void** **___sincosf_ (float x, float *sptr, float *cptr)**

Calculate the fast approximation to the sine and cosine of the first input argument.

- **__device__ float** **___sinf_ (float x)**

Calculate the fast approximation to the sine of the input argument.

- **__device__ float** **___tanf_ (float x)**

Calculate the fast approximation to the tangent of the input argument.

- **__device__ float** **___tanhf_ (float x)**

Calculate the fast approximation to the hyperbolic tangent of the input argument.

## 7.1. Functions

- __device__ float **__cos2pif** ( float x )

Calculate the fast approximation to the cosine of the input argument, expressed in cycles.

Calculate the fast approximation to the cosine of the input argument x , measured in cycles (units of 2 _π_ ).

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Inputs and outputs in the denormal range are flushed to sign-preserving 0.0.

### **Returns**

   - __cos2pif( _±_ 0 ) returns +1 _._ 0 .

   - __cos2pif( _±∞_ ) returns NaN.

   - __cos2pif(NaN) returns NaN.

- __device__ float **__cosf** ( float x )

Calculate the fast approximation to the cosine of the input argument.

Calculate the fast approximation to the cosine of the input argument x , measured in radians.

### **See also:**

_cosf()_ for further special case behavior specification.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Chapter 7. Single Precision Intrinsics**

**276**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

Returns the approximate cosine of x .

- __device__ float **__exp10f** ( float x )

Calculate the fast approximation to the base 10 exponential of the input argument.

Calculate the fast approximation to the base 10 exponential of the input argument x , 10<sup>_x_</sup> .

### **See also:**

_exp10f()_ for further special case behavior specification.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns an approximation to 10<sup>_x_</sup> .

- __device__ float **__expf** ( float x )

Calculate the fast approximation to the base _e_ exponential of the input argument.

Calculate the fast approximation to the base _e_ exponential of the input argument x , _e_<sup>_x_</sup> .

### **See also:**

_expf()_ for further special case behavior specification.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns an approximation to _e_<sup>_x_</sup> .

- __device__ float2 **__fadd2_rd** ( float2 x, float2 y )

Compute vector add operation _x_ + _y_ in round-down mode.

Numeric behavior per component is the same as ___fadd_rd()_ .

**Note:** This intrinsic requires compute capability >= 10.0.

**Note:** The vector variants may not always provide better performance.

- __device__ float2 **__fadd2_rn** ( float2 x, float2 y )

Compute vector add operation _x_ + _y_ in round-to-nearest-even mode.

Numeric behavior per component is the same as ___fadd_rn()_ .

**7.1. Functions**

**277**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** This intrinsic requires compute capability >= 10.0.

**Note:** The vector variants may not always provide better performance.

- __device__ float2 **__fadd2_ru** ( float2 x, float2 y )

Compute vector add operation _x_ + _y_ in round-up mode.

Numeric behavior per component is the same as ___fadd_ru()_ .

**Note:** This intrinsic requires compute capability >= 10.0.

**Note:** The vector variants may not always provide better performance.

- __device__ float2 **__fadd2_rz** ( float2 x, float2 y )

Compute vector add operation _x_ + _y_ in round-towards-zero mode.

Numeric behavior per component is the same as ___fadd_rz()_ .

**Note:** This intrinsic requires compute capability >= 10.0.

**Note:** The vector variants may not always provide better performance.

- __device__ float **__fadd_rd** ( float x, float y )

Add two floating-point values in round-down mode.

Compute the sum of x and y in round-down (to negative infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x + y .

- __fadd_rd( x , y ) is equivalent to __fadd_rd( y , x ).

- __fadd_rd( x , _±∞_ ) returns _±∞_ for finite x .

- __fadd_rd( _±∞_ , _±∞_ ) returns _±∞_ .

- __fadd_rd( _±∞_ , _∓∞_ ) returns NaN.

- __fadd_rd( _±_ 0 , _±_ 0 ) returns _±_ 0 .

- __fadd_rd( x , -x ) returns _−_ 0 for finite x , including _±_ 0 .

**Chapter 7. Single Precision Intrinsics**

**278**

**CUDA Math API Reference Manual, Release 13.5**

   - If either argument is NaN, NaN is returned.

- __device__ float **__fadd_rn** ( float x, float y )

Add two floating-point values in round-to-nearest-even mode.

Compute the sum of x and y in round-to-nearest-even rounding mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x + y .

   - __fadd_rn( x , y ) is equivalent to __fadd_rn( y , x ).

   - __fadd_rn( x , _±∞_ ) returns _±∞_ for finite x .

   - __fadd_rn( _±∞_ , _±∞_ ) returns _±∞_ .

   - __fadd_rn( _±∞_ , _∓∞_ ) returns NaN.

   - __fadd_rn( _±_ 0 , _±_ 0 ) returns _±_ 0 .

   - __fadd_rn( x , -x ) returns +0 for finite x , including _±_ 0 .

   - If either argument is NaN, NaN is returned.

- __device__ float **__fadd_ru** ( float x, float y )

Add two floating-point values in round-up mode.

Compute the sum of x and y in round-up (to positive infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x + y .

- __fadd_ru( x , y ) is equivalent to __fadd_ru( y , x ).

- __fadd_ru( x , _±∞_ ) returns _±∞_ for finite x .

- __fadd_ru( _±∞_ , _±∞_ ) returns _±∞_ .

- __fadd_ru( _±∞_ , _∓∞_ ) returns NaN.

- __fadd_ru( _±_ 0 , _±_ 0 ) returns _±_ 0 .

- __fadd_ru( x , -x ) returns +0 for finite x , including _±_ 0 .

- If either argument is NaN, NaN is returned.

**7.1. Functions**

**279**

**CUDA Math API Reference Manual, Release 13.5**

__device__ float **__fadd_rz** ( float x, float y )

Add two floating-point values in round-towards-zero mode.

Compute the sum of x and y in round-towards-zero mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x + y .

- __fadd_rz( x , y ) is equivalent to __fadd_rz( y , x ).

- __fadd_rz( x , _±∞_ ) returns _±∞_ for finite x .

- __fadd_rz( _±∞_ , _±∞_ ) returns _±∞_ .

- __fadd_rz( _±∞_ , _∓∞_ ) returns NaN.

- __fadd_rz( _±_ 0 , _±_ 0 ) returns _±_ 0 .

- __fadd_rz( x , -x ) returns +0 for finite x , including _±_ 0 .

- If either argument is NaN, NaN is returned.

__device__ float **__fdiv_rd** ( float x, float y )

Divide two floating-point values in round-down mode.

Divide two floating-point values x by y in round-down (to negative infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns x / y .

- sign of the quotient x / y is XOR of the signs of x and y when neither inputs nor result are NaN.

- __fdiv_rd( _±_ 0 , _±_ 0 ) returns NaN.

- __fdiv_rd( _±∞_ , _±∞_ ) returns NaN.

- __fdiv_rd( x , _±∞_ ) returns 0 of appropriate sign for finite x .

- __fdiv_rd( _±∞_ , y ) returns _∞_ of appropriate sign for finite y .

- __fdiv_rd( x , _±_ 0 ) returns _∞_ of appropriate sign for x _̸_ = 0 .

- __fdiv_rd( _±_ 0 , y ) returns 0 of appropriate sign for y _̸_ = 0 .

- If either argument is NaN, NaN is returned.

**Chapter 7. Single Precision Intrinsics**

**280**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ float **__fdiv_rn** ( float x, float y )

Divide two floating-point values in round-to-nearest-even mode.

Divide two floating-point values x by y in round-to-nearest-even mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns x / y .

   - sign of the quotient x / y is XOR of the signs of x and y when neither inputs nor result are NaN.

   - __fdiv_rn( _±_ 0 , _±_ 0 ) returns NaN.

   - __fdiv_rn( _±∞_ , _±∞_ ) returns NaN.

   - __fdiv_rn( x , _±∞_ ) returns 0 of appropriate sign for finite x .

   - __fdiv_rn( _±∞_ , y ) returns _∞_ of appropriate sign for finite y .

   - __fdiv_rn( x , _±_ 0 ) returns _∞_ of appropriate sign for x _̸_ = 0 .

   - __fdiv_rn( _±_ 0 , y ) returns 0 of appropriate sign for y _̸_ = 0 .

   - If either argument is NaN, NaN is returned.

- __device__ float **__fdiv_ru** ( float x, float y )

Divide two floating-point values in round-up mode.

Divide two floating-point values x by y in round-up (to positive infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns x / y .

- sign of the quotient x / y is XOR of the signs of x and y when neither inputs nor result are NaN.

- __fdiv_ru( _±_ 0 , _±_ 0 ) returns NaN.

- __fdiv_ru( _±∞_ , _±∞_ ) returns NaN.

- __fdiv_ru( x , _±∞_ ) returns 0 of appropriate sign for finite x .

- __fdiv_ru( _±∞_ , y ) returns _∞_ of appropriate sign for finite y .

- __fdiv_ru( x , _±_ 0 ) returns _∞_ of appropriate sign for x _̸_ = 0 .

- __fdiv_ru( _±_ 0 , y ) returns 0 of appropriate sign for y _̸_ = 0 .

- If either argument is NaN, NaN is returned.

**7.1. Functions**

**281**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ float **__fdiv_rz** ( float x, float y )

Divide two floating-point values in round-towards-zero mode.

Divide two floating-point values x by y in round-towards-zero mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns x / y .

- sign of the quotient x / y is XOR of the signs of x and y when neither inputs nor result are NaN.

- __fdiv_rz( _±_ 0 , _±_ 0 ) returns NaN.

- __fdiv_rz( _±∞_ , _±∞_ ) returns NaN.

- __fdiv_rz( x , _±∞_ ) returns 0 of appropriate sign for finite x .

- __fdiv_rz( _±∞_ , y ) returns _∞_ of appropriate sign for finite y .

- __fdiv_rz( x , _±_ 0 ) returns _∞_ of appropriate sign for x _̸_ = 0 .

- __fdiv_rz( _±_ 0 , y ) returns 0 of appropriate sign for y _̸_ = 0 .

- If either argument is NaN, NaN is returned.

__device__ float **__fdividef** ( float x, float y )

Calculate the fast approximation to the quotient of the input arguments.

Calculate the fast approximation to the quotient of x by y .

### **See also:**

___fdiv_rn()_ for further special case behavior specification.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns x / y .

- __fdividef( _∞_ , y ) returns NaN for 2<sup>126</sup> _< |y| <_ 2<sup>128</sup> .

- __fdividef( x , y ) returns 0 for 2<sup>126</sup> _< |y| <_ 2<sup>128</sup> and finite _x_ .

__device__ float2 **__ffma2_rd** ( float2 x, float2 y, float2 z )

Compute vector fused multiply-add operation _x × y_ + _z_ in round-down mode.

Numeric behavior per component is the same as ___fmaf_rd()_ .

**Note:** This intrinsic requires compute capability >= 10.0.

**Chapter 7. Single Precision Intrinsics**

**282**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** The vector variants may not always provide better performance.

__device__ float2 **__ffma2_rn** ( float2 x, float2 y, float2 z ) Compute vector fused multiply-add operation _x × y_ + _z_ in round-to-nearest-even mode. Numeric behavior per component is the same as ___fmaf_rn()_ .

**Note:** This intrinsic requires compute capability >= 10.0.

**Note:** The vector variants may not always provide better performance.

__device__ float2 **__ffma2_ru** ( float2 x, float2 y, float2 z ) Compute vector fused multiply-add operation _x × y_ + _z_ in round-up mode. Numeric behavior per component is the same as ___fmaf_ru()_ .

**Note:** This intrinsic requires compute capability >= 10.0.

**Note:** The vector variants may not always provide better performance.

__device__ float2 **__ffma2_rz** ( float2 x, float2 y, float2 z ) Compute vector fused multiply-add operation _x × y_ + _z_ in round-towards-zero mode. Numeric behavior per component is the same as ___fmaf_rz()_ .

**Note:** This intrinsic requires compute capability >= 10.0.

**Note:** The vector variants may not always provide better performance.

- __device__ float **__fmaf_ieee_rd** ( float x, float y, float z )

Compute fused multiply-add operation in round-down mode, ignoring -ftz=true compiler flag. Behavior is the same as ___fmaf_rd_ ( x , y , z ), the difference is in handling denormalized inputs and outputs: -ftz compiler flag has no effect.

- __device__ float **__fmaf_ieee_rn** ( float x, float y, float z )

Compute fused multiply-add operation in round-to-nearest-even mode, ignoring -ftz=true compiler flag.

Behavior is the same as ___fmaf_rn_ ( x , y , z ), the difference is in handling denormalized inputs and outputs: -ftz compiler flag has no effect.

- __device__ float **__fmaf_ieee_ru** ( float x, float y, float z )

Compute fused multiply-add operation in round-up mode, ignoring -ftz=true compiler flag.

Behavior is the same as ___fmaf_ru_ ( x , y , z ), the difference is in handling denormalized inputs and outputs: -ftz compiler flag has no effect.

**7.1. Functions**

**283**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ float **__fmaf_ieee_rz** ( float x, float y, float z )

Compute fused multiply-add operation in round-towards-zero mode, ignoring -ftz=true compiler flag.

Behavior is the same as ___fmaf_rz_ ( x , y , z ), the difference is in handling denormalized inputs and outputs: -ftz compiler flag has no effect.

- __device__ float **__fmaf_rd** ( float x, float y, float z )

Compute _x × y_ + _z_ as a single operation in round-down mode.

Computes the value of _x × y_ + _z_ as a single ternary operation, rounding the result once in rounddown (to negative infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns the rounded value of _x × y_ + _z_ as a single operation.

▶ __fmaf_rd( _±∞_ , _±_ 0 , z ) returns NaN. ▶ __fmaf_rd( _±_ 0 , _±∞_ , z ) returns NaN. ▶ __fmaf_rd( x , y , _−∞_ ) returns NaN if _x × y_ is an exact + _∞_ . ▶ __fmaf_rd( x , y , + _∞_ ) returns NaN if _x × y_ is an exact _−∞_ . ▶ __fmaf_rd( x , y , _±_ 0 ) returns _±_ 0 if _x × y_ is exact _±_ 0 . ▶ __fmaf_rd( x , y , _∓_ 0 ) returns _−_ 0 if _x × y_ is exact _±_ 0 .

▶ __fmaf_rd( x , y , z ) returns _−_ 0 if _x × y_ + _z_ is exactly zero and _z̸_ = 0 .

- If either argument is NaN, NaN is returned.

__device__ float **__fmaf_rn** ( float x, float y, float z )

Compute _x × y_ + _z_ as a single operation in round-to-nearest-even mode.

Computes the value of _x × y_ + _z_ as a single ternary operation, rounding the result once in roundto-nearest-even mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns the rounded value of _x × y_ + _z_ as a single operation.

▶ __fmaf_rn( _±∞_ , _±_ 0 , z ) returns NaN. ▶ __fmaf_rn( _±_ 0 , _±∞_ , z ) returns NaN. ▶ __fmaf_rn( x , y , _−∞_ ) returns NaN if _x × y_ is an exact + _∞_ . ▶ __fmaf_rn( x , y , + _∞_ ) returns NaN if _x × y_ is an exact _−∞_ . ▶ __fmaf_rn( x , y , _±_ 0 ) returns _±_ 0 if _x × y_ is exact _±_ 0 . ▶ __fmaf_rn( x , y , _∓_ 0 ) returns +0 if _x × y_ is exact _±_ 0 .

- __fmaf_rn( x , y , z ) returns +0 if _x × y_ + _z_ is exactly zero and _z̸_ = 0 .

**Chapter 7. Single Precision Intrinsics**

**284**

**CUDA Math API Reference Manual, Release 13.5**

- If either argument is NaN, NaN is returned.

__device__ float **__fmaf_ru** ( float x, float y, float z )

Compute _x × y_ + _z_ as a single operation in round-up mode.

Computes the value of _x×y_ + _z_ as a single ternary operation, rounding the result once in round-up (to positive infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns the rounded value of _x × y_ + _z_ as a single operation.

▶ __fmaf_ru( _±∞_ , _±_ 0 , z ) returns NaN. ▶ __fmaf_ru( _±_ 0 , _±∞_ , z ) returns NaN. ▶ __fmaf_ru( x , y , _−∞_ ) returns NaN if _x × y_ is an exact + _∞_ . ▶ __fmaf_ru( x , y , + _∞_ ) returns NaN if _x × y_ is an exact _−∞_ . ▶ __fmaf_ru( x , y , _±_ 0 ) returns _±_ 0 if _x × y_ is exact _±_ 0 . ▶ __fmaf_ru( x , y , _∓_ 0 ) returns +0 if _x × y_ is exact _±_ 0 . ▶ __fmaf_ru( x , y , z ) returns +0 if _x × y_ + _z_ is exactly zero and _z̸_ = 0 . ▶ If either argument is NaN, NaN is returned.

__device__ float **__fmaf_rz** ( float x, float y, float z )

Compute _x × y_ + _z_ as a single operation in round-towards-zero mode.

Computes the value of _x × y_ + _z_ as a single ternary operation, rounding the result once in roundtowards-zero mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns the rounded value of _x × y_ + _z_ as a single operation.

▶ __fmaf_rz( _±∞_ , _±_ 0 , z ) returns NaN. ▶ __fmaf_rz( _±_ 0 , _±∞_ , z ) returns NaN. ▶ __fmaf_rz( x , y , _−∞_ ) returns NaN if _x × y_ is an exact + _∞_ . ▶ __fmaf_rz( x , y , + _∞_ ) returns NaN if _x × y_ is an exact _−∞_ . ▶ __fmaf_rz( x , y , _±_ 0 ) returns _±_ 0 if _x × y_ is exact _±_ 0 . ▶ __fmaf_rz( x , y , _∓_ 0 ) returns +0 if _x × y_ is exact _±_ 0 . ▶ __fmaf_rz( x , y , z ) returns +0 if _x × y_ + _z_ is exactly zero and _z̸_ = 0 . ▶ If either argument is NaN, NaN is returned.

**7.1. Functions**

**285**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ float2 **__fmul2_rd** ( float2 x, float2 y ) Compute vector multiply operation _x × y_ in round-down mode.

Numeric behavior per component is the same as ___fmul_rd()_ .

**Note:** This intrinsic requires compute capability >= 10.0.

**Note:** The vector variants may not always provide better performance.

- __device__ float2 **__fmul2_rn** ( float2 x, float2 y ) Compute vector multiply operation _x × y × y y_ in round-to-nearest-even mode. Numeric behavior per component is the same as ___fmul_rn()_ .

Compute vector multiply operation _x × y × y y_ in round-to-nearest-even mode.

**Note:** This intrinsic requires compute capability >= 10.0.

**Note:** The vector variants may not always provide better performance.

- __device__ float2 **__fmul2_ru** ( float2 x, float2 y ) Compute vector multiply operation _x × y_ in round-up mode.

Numeric behavior per component is the same as ___fmul_ru()_ .

**Note:** This intrinsic requires compute capability >= 10.0.

**Note:** The vector variants may not always provide better performance.

- __device__ float2 **__fmul2_rz** ( float2 x, float2 y )

Compute vector multiply operation _x × y_ in round-towards-zero mode.

Numeric behavior per component is the same as ___fmul_rz()_ .

**Note:** This intrinsic requires compute capability >= 10.0.

**Note:** The vector variants may not always provide better performance.

- __device__ float **__fmul_rd** ( float x, float y )

Multiply two floating-point values in round-down mode.

Compute the product of x and y in round-down (to negative infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Chapter 7. Single Precision Intrinsics**

**286**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x * y .

   - sign of the product x * y is XOR of the signs of x and y when neither inputs nor result are NaN.

   - __fmul_rd( x , y ) is equivalent to __fmul_rd( y , x ).

   - __fmul_rd( x , _±∞_ ) returns _∞_ of appropriate sign for x _̸_ = 0 .

   - __fmul_rd( _±_ 0 , _±∞_ ) returns NaN.

   - __fmul_rd( _±_ 0 , y ) returns 0 of appropriate sign for finite y .

   - If either argument is NaN, NaN is returned.

- __device__ float **__fmul_rn** ( float x, float y )

Multiply two floating-point values in round-to-nearest-even mode.

Compute the product of x and y in round-to-nearest-even mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x * y .

   - sign of the product x * y is XOR of the signs of x and y when neither inputs nor result are NaN.

   - __fmul_rn( x , y ) is equivalent to __fmul_rn( y , x ).

   - __fmul_rn( x , _±∞_ ) returns _∞_ of appropriate sign for x _̸_ = 0 .

   - __fmul_rn( _±_ 0 , _±∞_ ) returns NaN.

   - __fmul_rn( _±_ 0 , y ) returns 0 of appropriate sign for finite y .

   - If either argument is NaN, NaN is returned.

- __device__ float **__fmul_ru** ( float x, float y )

Multiply two floating-point values in round-up mode.

Compute the product of x and y in round-up (to positive infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

**7.1. Functions**

**287**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

Returns x * y .

- sign of the product x * y is XOR of the signs of x and y when neither inputs nor result are NaN.

- __fmul_ru( x , y ) is equivalent to __fmul_ru( y , x ).

- __fmul_ru( x , _±∞_ ) returns _∞_ of appropriate sign for x _̸_ = 0 .

- __fmul_ru( _±_ 0 , _±∞_ ) returns NaN.

- __fmul_ru( _±_ 0 , y ) returns 0 of appropriate sign for finite y .

- If either argument is NaN, NaN is returned.

__device__ float **__fmul_rz** ( float x, float y )

Multiply two floating-point values in round-towards-zero mode.

Compute the product of x and y in round-towards-zero mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x * y .

- sign of the product x * y is XOR of the signs of x and y when neither inputs nor result are NaN.

- __fmul_rz( x , y ) is equivalent to __fmul_rz( y , x ).

- __fmul_rz( x , _±∞_ ) returns _∞_ of appropriate sign for x _̸_ = 0 .

- __fmul_rz( _±_ 0 , _±∞_ ) returns NaN.

- __fmul_rz( _±_ 0 , y ) returns 0 of appropriate sign for finite y .

- If either argument is NaN, NaN is returned.

__device__ float **__frcp_rd** ( float x )

Compute _x_<sup><u>1</u>in round-down mode.</sup>

Compute the reciprocal of x in round-down (to negative infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns<sup><u>1</u></sup>

_x_<sup>.</sup>

- __frcp_rd( _±_ 0 ) returns _±∞_ .

- __frcp_rd( _±∞_ ) returns _±_ 0 .

**Chapter 7. Single Precision Intrinsics**

**288**

**CUDA Math API Reference Manual, Release 13.5**

- __frcp_rd(NaN) returns NaN.

__device__ float **__frcp_rn** ( float x )

Compute _x_<sup><u>1</u>in round-to-nearest-even mode.</sup>

Compute the reciprocal of x in round-to-nearest-even mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns<sup><u>1</u></sup> _x_<sup>.</sup>

- __frcp_rn( _±_ 0 ) returns _±∞_ .

- __frcp_rn( _±∞_ ) returns _±_ 0 .

- __frcp_rn(NaN) returns NaN.

__device__ float **__frcp_ru** ( float x )

Compute _x_<sup><u>1</u>in round-up mode.</sup>

Compute the reciprocal of x in round-up (to positive infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns<sup><u>1</u></sup> _x_<sup>.</sup>

- __frcp_ru( _±_ 0 ) returns _±∞_ .

- __frcp_ru( _±∞_ ) returns _±_ 0 .

- __frcp_ru(NaN) returns NaN.

__device__ float **__frcp_rz** ( float x )

Compute _x_<sup><u>1</u>in round-towards-zero mode.</sup>

Compute the reciprocal of x in round-towards-zero mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns<sup><u>1</u></sup> _x_<sup>.</sup>

- __frcp_rz( _±_ 0 ) returns _±∞_ .

- __frcp_rz( _±∞_ ) returns _±_ 0 .

- __frcp_rz(NaN) returns NaN.

**7.1. Functions**

**289**

**CUDA Math API Reference Manual, Release 13.5**

__device__ float **__frsqrt_rn** ( float x )

Compute 1/<sup>_~~√~~_</sup> _<u>x</u>_ in round-to-nearest-even mode.

Compute the reciprocal square root of x in round-to-nearest-even mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns 1/<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

   - __frsqrt_rn( _±_ 0 ) returns _±∞_ .

   - __frsqrt_rn( + _∞_ ) returns +0 .

   - __frsqrt_rn( x ) returns NaN for x < 0.

   - __frsqrt_rn(NaN) returns NaN.

- __device__ float **__fsqrt_rd** ( float x )

Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-down mode.

Compute the square root of x in round-down (to negative infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

   - __fsqrt_rd( _±_ 0 ) returns _±_ 0 .

   - __fsqrt_rd( + _∞_ ) returns + _∞_ .

   - __fsqrt_rd( x ) returns NaN for x < 0.

   - __fsqrt_rd(NaN) returns NaN.

- __device__ float **__fsqrt_rn** ( float x )

Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-to-nearest-even mode.

Compute the square root of x in round-to-nearest-even mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

- __fsqrt_rn( _±_ 0 ) returns _±_ 0 .

- __fsqrt_rn( + _∞_ ) returns + _∞_ .

- __fsqrt_rn( x ) returns NaN for x < 0.

- __fsqrt_rn(NaN) returns NaN.

**Chapter 7. Single Precision Intrinsics**

**290**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ float **__fsqrt_ru** ( float x )

Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-up mode.

Compute the square root of x in round-up (to positive infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

- __fsqrt_ru( _±_ 0 ) returns _±_ 0 .

- __fsqrt_ru( + _∞_ ) returns + _∞_ .

- __fsqrt_ru( x ) returns NaN for x < 0.

- __fsqrt_ru(NaN) returns NaN.

__device__ float **__fsqrt_rz** ( float x )

Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-towards-zero mode.

Compute the square root of x in round-towards-zero mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

   - __fsqrt_rz( _±_ 0 ) returns _±_ 0 .

   - __fsqrt_rz( + _∞_ ) returns + _∞_ .

   - __fsqrt_rz( x ) returns NaN for x < 0.

   - __fsqrt_rz(NaN) returns NaN.

- __device__ float **__fsub_rd** ( float x, float y )

Subtract two floating-point values in round-down mode.

Compute the difference of x and y in round-down (to negative infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x - y .

- __fsub_rd( _±∞_ , y ) returns _±∞_ for finite y .

- __fsub_rd( x , _±∞_ ) returns _∓∞_ for finite x .

**7.1. Functions**

**291**

**CUDA Math API Reference Manual, Release 13.5**

   - __fsub_rd( _±∞_ , _±∞_ ) returns NaN.

   - __fsub_rd( _±∞_ , _∓∞_ ) returns _±∞_ .

   - __fsub_rd( _±_ 0 , _∓_ 0 ) returns _±_ 0 .

   - __fsub_rd( x , x ) returns _−_ 0 for finite x , including _±_ 0 .

   - If either argument is NaN, NaN is returned.

- __device__ float **__fsub_rn** ( float x, float y )

Subtract two floating-point values in round-to-nearest-even mode.

Compute the difference of x and y in round-to-nearest-even rounding mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x - y .

   - __fsub_rn( _±∞_ , y ) returns _±∞_ for finite y .

   - __fsub_rn( x , _±∞_ ) returns _∓∞_ for finite x .

   - __fsub_rn( _±∞_ , _±∞_ ) returns NaN.

   - __fsub_rn( _±∞_ , _∓∞_ ) returns _±∞_ .

   - __fsub_rn( _±_ 0 , _∓_ 0 ) returns _±_ 0 .

   - __fsub_rn( x , x ) returns +0 for finite x , including _±_ 0 .

   - If either argument is NaN, NaN is returned.

- __device__ float **__fsub_ru** ( float x, float y )

Subtract two floating-point values in round-up mode.

Compute the difference of x and y in round-up (to positive infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x - y .

- __fsub_ru( _±∞_ , y ) returns _±∞_ for finite y .

- __fsub_ru( x , _±∞_ ) returns _∓∞_ for finite x .

- __fsub_ru( _±∞_ , _±∞_ ) returns NaN.

**Chapter 7. Single Precision Intrinsics**

**292**

**CUDA Math API Reference Manual, Release 13.5**

- __fsub_ru( _±∞_ , _∓∞_ ) returns _±∞_ .

- __fsub_ru( _±_ 0 , _∓_ 0 ) returns _±_ 0 .

- __fsub_ru( x , x ) returns +0 for finite x , including _±_ 0 .

- If either argument is NaN, NaN is returned.

__device__ float **__fsub_rz** ( float x, float y )

Subtract two floating-point values in round-towards-zero mode.

Compute the difference of x and y in round-towards-zero mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x - y .

- __fsub_rz( _±∞_ , y ) returns _±∞_ for finite y .

- __fsub_rz( x , _±∞_ ) returns _∓∞_ for finite x .

- __fsub_rz( _±∞_ , _±∞_ ) returns NaN.

- __fsub_rz( _±∞_ , _∓∞_ ) returns _±∞_ .

- __fsub_rz( _±_ 0 , _∓_ 0 ) returns _±_ 0 .

- __fsub_rz( x , x ) returns +0 for finite x , including _±_ 0 .

- If either argument is NaN, NaN is returned.

__device__ float **__log10f** ( float x )

Calculate the fast approximation to the base 10 logarithm of the input argument.

Calculate the fast approximation to the base 10 logarithm of the input argument x .

### **See also:**

_log10f()_ for further special case behavior specification.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns an approximation to log 10( _x_ ) .

**7.1. Functions**

**293**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ float **__log2f** ( float x )

Calculate the fast approximation to the base 2 logarithm of the input argument.

Calculate the fast approximation to the base 2 logarithm of the input argument x .

### **See also:**

_log2f()_ for further special case behavior specification.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns an approximation to log 2( _x_ ) .

- __device__ float **__logf** ( float x )

Calculate the fast approximation to the base _e_ logarithm of the input argument.

Calculate the fast approximation to the base _e_ logarithm of the input argument x .

### **See also:**

_logf()_ for further special case behavior specification.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns an approximation to log _e_ ( _x_ ) .

- __device__ float **__powf** ( float x, float y )

Calculate a fast approximation to _x_<sup>_y_</sup> .

Calculate a fast approximation to the first input argument, x , raised to the power of the second input argument, y: _x_<sup>_y_</sup> .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns an approximation to _x_<sup>_y_</sup> .

- __device__ float **__saturatef** ( float x )

Clamp the input argument to [+0.0, 1.0].

Clamp the input argument x to be within the interval [+0.0, 1.0].

### **Returns**

**Chapter 7. Single Precision Intrinsics**

**294**

**CUDA Math API Reference Manual, Release 13.5**

- __saturatef( x ) returns +0 if _x ≤_ 0 .

- __saturatef( x ) returns 1 if _x ≥_ 1 .

- __saturatef( x ) returns x if 0 _< x <_ 1 .

- __saturatef(NaN) returns +0.

__device__ float **__sin2pif** ( float x )

Calculate the fast approximation to the sine of the input argument, expressed in cycles.

Calculate the fast approximation to the sine of the input argument x , measured in cycles (units of 2 _π_ ).

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Inputs and outputs in the denormal range are flushed to sign-preserving 0.0.

### **Returns**

   - __sin2pif( _±_ 0 ) returns _±_ 0 .

   - __sin2pif( _±∞_ ) returns NaN.

   - __sin2pif(NaN) returns NaN.

- __device__ void **__sincos2pif** ( float x, float *sptr, float *cptr )

Calculate the fast approximation to the sine and cosine of the first input argument, expressed in cycles.

Calculate the fast approximation to the sine and cosine of the first input argument x (measured in cycles, units of 2 _π_ ). The results for sine and cosine are written into the second and third arguments, sptr and cptr , respectively.

### **See also:**

___sin2pif()_ and ___cos2pif()_ .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Inputs and outputs in the denormal range are flushed to sign-preserving 0.0.

- __device__ void **__sincosf** ( float x, float *sptr, float *cptr )

Calculate the fast approximation to the sine and cosine of the first input argument.

Calculate the fast approximation to the sine and cosine of the first input argument x (measured in radians). The results for sine and cosine are written into the second and third arguments, sptr and cptr , respectively.

**7.1. Functions**

**295**

**CUDA Math API Reference Manual, Release 13.5**

### **See also:**

___sinf()_ and ___cosf()_ .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Inputs and outputs in the denormal range are flushed to sign-preserving 0.0.

- __device__ float **__sinf** ( float x )

Calculate the fast approximation to the sine of the input argument.

Calculate the fast approximation to the sine of the input argument x , measured in radians.

### **See also:**

_sinf()_ for further special case behavior specification.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Output in the denormal range is flushed to sign preserving 0.0.

### **Returns**

Returns the approximate sine of x .

- __device__ float **__tanf** ( float x )

Calculate the fast approximation to the tangent of the input argument.

Calculate the fast approximation to the tangent of the input argument x , measured in radians.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** The result is computed as the fast divide of ___sinf()_ by ___cosf()_ . Denormal output is flushed to sign-preserving 0.0.

### **Returns**

Returns the approximate tangent of x .

- __device__ float **__tanhf** ( float x )

Calculate the fast approximation to the hyperbolic tangent of the input argument.

Calculate the fast approximation to the hyperbolic tangent of the input argument x .

**Chapter 7. Single Precision Intrinsics**

**296**

**CUDA Math API Reference Manual, Release 13.5**

### **See also:**

_tanhf()_ for further special case behavior specification.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns the approximate hyperbolic tangent of x .

**7.1. Functions**

**297**

**CUDA Math API Reference Manual, Release 13.5**

**Chapter 7. Single Precision Intrinsics**

**298**
