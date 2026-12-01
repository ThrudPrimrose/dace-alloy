---
name: docs-md-sm90-51-fp128-quad-precision-mathematical-functi
description: "CUDA Math API: FP128 Quad Precision Mathematical Functions (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA Math API: FP128 Quad Precision Mathematical Functions while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 10. FP128 Quad Precision Mathematical Functions

This section describes quad precision mathematical functions.

To use these functions, include the header file device_fp128_functions.h in your program.

Functions declared here have __nv_fp128_ prefix to distinguish them from other global namespace symbols.

Note that FP128 CUDA Math functions are only available to device programs on platforms where host compiler supports the basic quad precision datatype __float128 or _Float128 .

Every FP128 CUDA Math function name is overloaded to support either of these host-compilerspecific types, whenever the types are available. See for example:

_#ifdef __FLOAT128_CPP_SPELLING_ENABLED___ __float128 __nv_fp128_sqrt(__float128 x); _#endif #ifdef __FLOAT128_C_SPELLING_ENABLED___ _Float128 __nv_fp128_sqrt(_Float128 x); _#endif_

**Note:** FP128 device computations require compute capability >= 10.0.

### **Functions**

- **__device__ __float128** **___nv_fp128_acos_ (__float128 x)** Calculate cos<sup>_−_1</sup> _x_ , the arc cosine of the input argument.

- **__device__ __float128** **___nv_fp128_acosh_ (__float128 x)** Calculate cosh<sup>_−_1</sup> _x_ , the nonnegative inverse hyperbolic cosine of the input argument.

- **__device__ __float128** **___nv_fp128_add_ (__float128 x, __float128 y)** Compute _x_ + _y_ , the sum of the two floating-point inputs using round-to-nearest-even rounding mode.

- **__device__ __float128** **___nv_fp128_asin_ (__float128 x)** Calculate sin<sup>_−_1</sup> _x_ , the arc sine of the input argument.

- **__device__ __float128** **___nv_fp128_asinh_ (__float128 x)** Calculate sinh<sup>_−_1</sup> _x_ , the inverse hyperbolic sine of the input argument.

**351**

**CUDA Math API Reference Manual, Release 13.5**

**__device__ __float128** **___nv_fp128_atan_ (__float128 x)**

Calculate tan<sup>_−_1</sup> _x_ , the arc tangent of the input argument.

- **__device__ __float128** **___nv_fp128_atanh_ (__float128 x)**

Calculate tanh<sup>_−_1</sup> _x_ , the inverse hyperbolic tangent of the input argument.

- **__device__ __float128** **___nv_fp128_ceil_ (__float128 x)**

Calculate _⌈x⌉_ , the smallest integer greater than or equal to x .

- **__device__ __float128** **___nv_fp128_copysign_ (__float128 x, __float128 y)**

Create value with the magnitude of the first argument x , and the sign of the second argument y .

- **__device__ __float128** **___nv_fp128_cos_ (__float128 x)**

Calculate cos _x_ , the cosine of the input argument (measured in radians).

- **__device__ __float128** **___nv_fp128_cosh_ (__float128 x)**

Calculate cosh _x_ , the hyperbolic cosine of the input argument.

- **__device__ __float128** **___nv_fp128_div_ (__float128 x, __float128 y)**

   - Compute<sup>_<u>x</u>_</sup> _y_<sup>, the quotient of the two floating-point inputs using round-to-nearest-even rounding</sup> mode.

- **__device__ __float128** **___nv_fp128_exp_ (__float128 x)**

Calculate _e_<sup>_x_</sup> , the base _e_ exponential of the input argument.

- **__device__ __float128** **___nv_fp128_exp10_ (__float128 x)** Calculate 10<sup>_x_</sup> , the base 10 exponential of the input argument.

- **__device__ __float128** **___nv_fp128_exp2_ (__float128 x)** Calculate 2<sup>_x_</sup> , the base 2 exponential of the input argument.

- **__device__ __float128** **___nv_fp128_expm1_ (__float128 x)** Calculate _e_<sup>_x_</sup> _−_ 1 , the base e exponential of the input argument, minus 1.

- **__device__ __float128** **___nv_fp128_fabs_ (__float128 x)** Calculate _|x|_ , the absolute value of the input argument.

- **__device__ __float128** **___nv_fp128_fdim_ (__float128 x, __float128 y)** Compute the positive difference between x and y .

- **__device__ __float128** **___nv_fp128_floor_ (__float128 x)** Calculate _⌊x⌋_ , the largest integer less than or equal to x .

- **__device__ __float128** **___nv_fp128_fma_ (__float128 x, __float128 y, __float128 z)**

Compute _x × y_ + _z_ as a single operation using round-to-nearest-even rounding mode.

- **__device__ __float128** **___nv_fp128_fmax_ (__float128 x, __float128 y)** Determine the maximum numeric value of the arguments.

- **__device__ __float128** **___nv_fp128_fmin_ (__float128 x, __float128 y)** Determine the minimum numeric value of the arguments.

- **__device__ __float128** **___nv_fp128_fmod_ (__float128 x, __float128 y)** Calculate the floating-point remainder of x / y .

- **__device__ __float128** **___nv_fp128_frexp_ (__float128 x, int *nptr)** Extract mantissa and exponent of the floating-point input argument.

- **__device__ __float128** **_<u>__nv_fp128_hypot</u>_ (__float128 x, __float128 y)** Calculate ~~√~~ _x_<sup>2</sup> + _y_<sup>2</sup> , the square root of the sum of squares of two arguments.

- **__device__ int** **___nv_fp128_ilogb_ (__float128 x)** Compute the unbiased integer exponent of the input argument.

**Chapter 10. FP128 Quad Precision Mathematical Functions**

**352**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ int** **___nv_fp128_isnan_ (__float128 x)** Determine whether the input argument is a NaN.

- **__device__ int** **___nv_fp128_isunordered_ (__float128 x, __float128 y)** Determine whether the pair of inputs is unordered.

- **__device__ __float128** **___nv_fp128_ldexp_ (__float128 x, int exp)** Calculate the value of _x ·_ 2<sup>_exp_</sup> .

- **__device__ __float128** **___nv_fp128_log_ (__float128 x)** Calculate log _e x_ , the base _e_ logarithm of the input argument.

- **__device__ __float128** **___nv_fp128_log10_ (__float128 x)** Calculate log 10 _x_ , the base 10 logarithm of the input argument.

- **__device__ __float128** **___nv_fp128_log1p_ (__float128 x)** Calculate the value of log _e_ (1 + _x_ ) .

- **__device__ __float128** **___nv_fp128_log2_ (__float128 x)** Calculate log 2 _x_ , the base 2 logarithm of the input argument.

- **__device__ __float128** **___nv_fp128_modf_ (__float128 x, __float128 *iptr)** Break down the input argument into fractional and integral parts.

- **__device__ __float128** **___nv_fp128_mul_ (__float128 x, __float128 y)** Compute _x·y_ , the product of the two floating-point inputs using round-to-nearest-even rounding mode.

- **__device__ __float128** **___nv_fp128_pow_ (__float128 x, __float128 y)** Calculate the value of _x_<sup>_y_</sup> , first argument to the power of second argument.

- **__device__ __float128** **___nv_fp128_remainder_ (__float128 x, __float128 y)** Compute the floating-point remainder function.

- **__device__ __float128** **___nv_fp128_rint_ (__float128 x)** Round to nearest integer value in floating-point format, with halfway cases rounded to the nearest even integer value.

- **__device__ __float128** **___nv_fp128_round_ (__float128 x)** Round to nearest integer value in floating-point format, with halfway cases rounded away from zero.

- **__device__ __float128** **___nv_fp128_sin_ (__float128 x)** Calculate sin _x_ , the sine of the input argument (measured in radians).

- **__device__ __float128** **___nv_fp128_sinh_ (__float128 x)** Calculate sinh _x_ , the hyperbolic sine of the input argument.

- **__device__ __float128** **___nv_fp128_sqrt_ (__float128 x)** Calculate<sup>_~~√~~_</sup> _<u>x</u>_ , the square root of the input argument.

- **__device__ __float128** **___nv_fp128_sub_ (__float128 x, __float128 y)**

   - Compute _x − y_ , the difference of the two floating-point inputs using round-to-nearest-even rounding mode.

- **__device__ __float128** **___nv_fp128_tan_ (__float128 x)** Calculate tan _x_ , the tangent of the input argument (measured in radians).

- **__device__ __float128** **___nv_fp128_tanh_ (__float128 x)** Calculate tanh _x_ , the hyperbolic tangent of the input argument.

- **__device__ __float128** **___nv_fp128_trunc_ (__float128 x)** Truncate input argument to the integral part.

**353**

**CUDA Math API Reference Manual, Release 13.5**

## 10.1. Functions

__device__ __float128 **__nv_fp128_acos** ( __float128 x )

Calculate cos<sup>_−_1</sup> _x_ , the arc cosine of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

The principal value of the arc cosine of the input argument x . Result will be in radians, in the interval [0, _π_ ] for x inside [-1, +1].

   - __nv_fp128_acos(1) returns +0.

   - __nv_fp128_acos( x ) returns NaN for x outside [-1, +1].

   - __nv_fp128_acos(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_acosh** ( __float128 x )

Calculate cosh<sup>_−_1</sup> _x_ , the nonnegative inverse hyperbolic cosine of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

Result will be in the interval [0, + _∞_ ].

   - __nv_fp128_acosh(1) returns 0.

   - __nv_fp128_acosh( x ) returns NaN for x in the interval [ _−∞_ , 1).

   - __nv_fp128_acosh( + _∞_ ) returns + _∞_ .

   - __nv_fp128_acosh(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_add** ( __float128 x, __float128 y )

Compute _x_ + _y_ , the sum of the two floating-point inputs using round-to-nearest-even rounding mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Chapter 10. FP128 Quad Precision Mathematical Functions**

**354**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

Returns x + y .

   - __nv_fp128_add( x , y ) is equivalent to __nv_fp128_add( y , x ).

   - __nv_fp128_add( x , _±∞_ ) returns _±∞_ for finite x .

   - __nv_fp128_add( _±∞_ , _±∞_ ) returns _±∞_ .

   - __nv_fp128_add( _±∞_ , _∓∞_ ) returns NaN.

   - __nv_fp128_add( _±_ 0 , _±_ 0 ) returns _±_ 0 .

   - __nv_fp128_add( x , -x ) returns +0 for finite x , including _±_ 0 .

   - If either argument is NaN, NaN is returned.

- __device__ __float128 **__nv_fp128_asin** ( __float128 x )

Calculate sin<sup>_−_1</sup> _x_ , the arc sine of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

The principal value of the arc sine of the input argument x . Result will be in radians, in the interval [- _π_ /2 , + _π_ /2 ] for x inside [-1, +1].

   - __nv_fp128_asin( _±_ 0 ) returns _±_ 0 .

   - __nv_fp128_asin( x ) returns NaN for x outside [-1, +1].

   - __nv_fp128_asin(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_asinh** ( __float128 x )

Calculate sinh<sup>_−_1</sup> _x_ , the inverse hyperbolic sine of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

- __nv_fp128_asinh( _±_ 0 ) returns _±_ 0 .

- __nv_fp128_asinh( _±∞_ ) returns _±∞_ .

**10.1. Functions**

**355**

**CUDA Math API Reference Manual, Release 13.5**

▶ __nv_fp128_asinh(NaN) returns NaN.

__device__ __float128 **__nv_fp128_atan** ( __float128 x )

Calculate tan<sup>_−_1</sup> _x_ , the arc tangent of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

The principal value of the arc tangent of the input argument x . Result will be in radians, in the interval [- _π_ /2 , + _π_ /2 ].

- __nv_fp128_atan( _±_ 0 ) returns _±_ 0 .

- __nv_fp128_atan( _±∞_ ) returns _±π_ /2.

- __nv_fp128_atan(NaN) returns NaN.

__device__ __float128 **__nv_fp128_atanh** ( __float128 x )

Calculate tanh<sup>_−_1</sup> _x_ , the inverse hyperbolic tangent of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

   - __nv_fp128_atanh( _±_ 0 ) returns _±_ 0 .

   - __nv_fp128_atanh( _±_ 1 ) returns _±∞_ .

   - __nv_fp128_atanh( x ) returns NaN for x outside interval [-1, 1].

   - __nv_fp128_atanh(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_ceil** ( __float128 x )

Calculate _⌈x⌉_ , the smallest integer greater than or equal to x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

**Chapter 10. FP128 Quad Precision Mathematical Functions**

**356**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

   - _⌈x⌉_ expressed as a floating-point number.

   - __nv_fp128_ceil( _±∞_ ) returns _±∞_ .

   - __nv_fp128_ceil( _±_ 0 ) returns _±_ 0 .

   - __nv_fp128_ceil(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_copysign** ( __float128 x, __float128 y )

Create value with the magnitude of the first argument x , and the sign of the second argument y .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

   - __nv_fp128_copysign(NaN, y ) returns a NaN with the sign of y .

- __device__ __float128 **__nv_fp128_cos** ( __float128 x )

Calculate cos _x_ , the cosine of the input argument (measured in radians).

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

cos _x_ .

   - __nv_fp128_cos( _±_ 0 ) returns 1 .

   - __nv_fp128_cos( _±∞_ ) returns NaN.

   - __nv_fp128_cos(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_cosh** ( __float128 x )

Calculate cosh _x_ , the hyperbolic cosine of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

**10.1. Functions**

**357**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

      - __nv_fp128_cosh( _±_ 0 ) returns 1.

      - __nv_fp128_cosh( _±∞_ ) returns + _∞_ .

      - __nv_fp128_cosh(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_div** ( __float128 x, __float128 y )

   - Compute<sup>_<u>x</u>_</sup> _y_<sup>, the quotient of the two floating-point inputs using round-to-nearest-even rounding</sup> mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

   - sign of the quotient x / y is XOR of the signs of x and y when neither inputs nor result are NaN.

   - __nv_fp128_div( _±_ 0 , _±_ 0 ) returns NaN.

   - __nv_fp128_div( _±∞_ , _±∞_ ) returns NaN.

   - __nv_fp128_div( x , _±∞_ ) returns 0 of appropriate sign for finite x .

   - __nv_fp128_div( _±∞_ , y ) returns _∞_ of appropriate sign for finite y .

   - __nv_fp128_div( x , _±_ 0 ) returns _∞_ of appropriate sign for x _̸_ = 0 .

   - __nv_fp128_div( _±_ 0 , y ) returns 0 of appropriate sign for y _̸_ = 0 .

   - If either argument is NaN, NaN is returned.

- __device__ __float128 **__nv_fp128_exp** ( __float128 x )

Calculate _e_<sup>_x_</sup> , the base _e_ exponential of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

- __nv_fp128_exp( _±_ 0 ) returns 1.

- __nv_fp128_exp( _−∞_ ) returns +0.

- __nv_fp128_exp( + _∞_ ) returns + _∞_ .

**Chapter 10. FP128 Quad Precision Mathematical Functions**

**358**

**CUDA Math API Reference Manual, Release 13.5**

   - __nv_fp128_exp(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_exp10** ( __float128 x )

Calculate 10<sup>_x_</sup> , the base 10 exponential of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

   - __nv_fp128_exp10( _±_ 0 ) returns 1.

   - __nv_fp128_exp10( _−∞_ ) returns +0.

   - __nv_fp128_exp10( + _∞_ ) returns + _∞_ .

   - __nv_fp128_exp10(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_exp2** ( __float128 x )

Calculate 2<sup>_x_</sup> , the base 2 exponential of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

   - __nv_fp128_exp2( _±_ 0 ) returns 1.

   - __nv_fp128_exp2( _−∞_ ) returns +0.

   - __nv_fp128_exp2( + _∞_ ) returns + _∞_ .

   - __nv_fp128_exp2(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_expm1** ( __float128 x )

Calculate _e_<sup>_x_</sup> _−_ 1 , the base e exponential of the input argument, minus 1.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

**10.1. Functions**

**359**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

- __nv_fp128_expm1( _±_ 0 ) returns _±_ 0 .

- __nv_fp128_expm1( _−∞_ ) returns -1.

- __nv_fp128_expm1( + _∞_ ) returns + _∞_ .

- __nv_fp128_expm1(NaN) returns NaN.

__device__ __float128 **__nv_fp128_fabs** ( __float128 x )

Calculate _|x|_ , the absolute value of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

      - __nv_fp128_fabs( _±∞_ ) returns + _∞_ .

      - __nv_fp128_fabs( _±_ 0 ) returns +0.

      - __nv_fp128_fabs(NaN) returns an unspecified NaN.

- __device__ __float128 **__nv_fp128_fdim** ( __float128 x, __float128 y )

   - Compute the positive difference between x and y .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

   - __nv_fp128_fdim( x , y ) returns x - y if _x > y_ .

   - __nv_fp128_fdim( x , y ) returns +0 if _x ≤ y_ .

   - If either argument is NaN, NaN is returned.

- __device__ __float128 **__nv_fp128_floor** ( __float128 x )

Calculate _⌊x⌋_ , the largest integer less than or equal to x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Chapter 10. FP128 Quad Precision Mathematical Functions**

**360**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

   - _⌊x⌋_ expressed as a floating-point number.

   - __nv_fp128_floor( _±∞_ ) returns _±∞_ .

   - __nv_fp128_floor( _±_ 0 ) returns _±_ 0 .

   - __nv_fp128_floor(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_fma** ( __float128 x, __float128 y, __float128 z )

Compute _x × y_ + _z_ as a single operation using round-to-nearest-even rounding mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

The value of _x × y_ + _z_ as a single ternary operation, rounded once using round-tonearest, ties-to-even rounding mode.

   - __nv_fp128_fma( _±∞_ , _±_ 0 , z ) returns NaN.

   - __nv_fp128_fma( _±_ 0 , _±∞_ , z ) returns NaN.

   - __nv_fp128_fma( x , y , _−∞_ ) returns NaN if _x × y_ is an exact + _∞_ .

   - __nv_fp128_fma( x , y , + _∞_ ) returns NaN if _x × y_ is an exact _−∞_ .

   - __nv_fp128_fma( x , y , _±_ 0 ) returns _±_ 0 if _x × y_ is exact _±_ 0 .

   - __nv_fp128_fma( x , y , _∓_ 0 ) returns +0 if _x × y_ is exact _±_ 0 .

   - __nv_fp128_fma( x , y , z ) returns +0 if _x × y_ + _z_ is exactly zero and _z̸_ = 0 .

   - If either argument is NaN, NaN is returned.

- __device__ __float128 **__nv_fp128_fmax** ( __float128 x, __float128 y )

Determine the maximum numeric value of the arguments.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

The maximum numeric value of the arguments x and y . Treats NaN arguments as missing data.

**10.1. Functions**

**361**

**CUDA Math API Reference Manual, Release 13.5**

   - If both arguments are NaN, returns NaN.

   - If one argument is NaN, returns the numeric argument.

- __device__ __float128 **__nv_fp128_fmin** ( __float128 x, __float128 y )

Determine the minimum numeric value of the arguments.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

The minimum numeric value of the arguments x and y . Treats NaN arguments as missing data.

   - If both arguments are NaN, returns NaN.

   - If one argument is NaN, returns the numeric argument.

- __device__ __float128 **__nv_fp128_fmod** ( __float128 x, __float128 y )

Calculate the floating-point remainder of x / y .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

The floating-point remainder of the division operation x / y calculated by this function is exactly the value x - n*y , where n is x / y with its fractional part truncated.

   - The computed value will have the same sign as x , and its magnitude will be less than the magnitude of y .

   - __nv_fp128_fmod( _±_ 0 , y ) returns _±_ 0 if y is not zero.

   - __nv_fp128_fmod( x , _±∞_ ) returns x if x is finite.

   - __nv_fp128_fmod( x , y ) returns NaN if x is _±∞_ or y is zero.

   - If either argument is NaN, NaN is returned.

- __device__ __float128 **__nv_fp128_frexp** ( __float128 x, int *nptr )

Extract mantissa and exponent of the floating-point input argument.

Decompose the floating-point value x into a component m for the normalized fraction element and an integral term n for the exponent. The absolute value of m will be greater than or equal to 0.5 and less than 1.0 or it will be equal to 0; _x_ = _m ·_ 2<sup>_n_</sup> . The integer exponent n will be stored in the location to which nptr points.

**Chapter 10. FP128 Quad Precision Mathematical Functions**

**362**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

The fractional component m .

- __nv_fp128_frexp( _±_ 0 , nptr ) returns _±_ 0 and stores zero in the location pointed to by nptr .

- __nv_fp128_frexp( _±∞_ , nptr ) returns _±∞_ and stores an unspecified value in the location to which nptr points.

- __nv_fp128_frexp(NaN, nptr ) returns a NaN and stores an unspecified value in the location to which nptr points.

__device__ __float128 **__nv_fp128_hypot** ( __float128 x, __float128 y )

Calculate ~~√~~ _x_<sup>2</sup> + _y_<sup>2</sup> , the square root of the sum of squares of two arguments.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

The length of the hypotenuse of a right triangle whose two sides have lengths _|x|_ and _|y|_ without undue overflow or underflow.

   - __nv_fp128_hypot( x , y ), __nv_fp128_hypot( y , x ), and __nv_fp128_hypot( x , -y ) are equivalent.

   - __nv_fp128_hypot( x , _±_ 0 ) is equivalent to __nv_fp128_fabs( x ).

   - __nv_fp128_hypot( _±∞_ , y ) returns + _∞_ , even if y is a NaN.

   - __nv_fp128_hypot(NaN, y ) returns NaN, when y is not _±∞_ .

- __device__ int **__nv_fp128_ilogb** ( __float128 x )

Compute the unbiased integer exponent of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

**10.1. Functions**

**363**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

   - If successful, returns the unbiased exponent of the argument.

   - __nv_fp128_ilogb( _±_ 0 ) returns INT_MIN .

   - __nv_fp128_ilogb(NaN) returns INT_MIN .

   - __nv_fp128_ilogb( _±∞_ ) returns INT_MAX .

   - Note: above behavior does not take into account FP_ILOGB0 nor FP_ILOGBNAN .

- __device__ int **__nv_fp128_isnan** ( __float128 x )

Determine whether the input argument is a NaN.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

A nonzero value if and only if x is a NaN value.

- __device__ int **__nv_fp128_isunordered** ( __float128 x, __float128 y ) Determine whether the pair of inputs is unordered.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

      - nonzero value if at least one of the input values is a NaN.

      - zero otherwise.

- __device__ __float128 **__nv_fp128_ldexp** ( __float128 x, int exp )

   - Calculate the value of _x ·_ 2<sup>_exp_</sup> .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

- __nv_fp128_ldexp( _±_ 0 , exp ) returns _±_ 0 .

- __nv_fp128_ldexp( x , 0) returns x .

- __nv_fp128_ldexp( _±∞_ , exp ) returns _±∞_ .

- __nv_fp128_ldexp(NaN, exp ) returns NaN.

**Chapter 10. FP128 Quad Precision Mathematical Functions**

**364**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ __float128 **__nv_fp128_log** ( __float128 x )

Calculate log _e x_ , the base _e_ logarithm of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

- __nv_fp128_log( _±_ 0 ) returns _−∞_ .

- __nv_fp128_log(1) returns +0.

- __nv_fp128_log( x ) returns NaN for x < 0.

- __nv_fp128_log( + _∞_ ) returns + _∞_ .

- __nv_fp128_log(NaN) returns NaN.

__device__ __float128 **__nv_fp128_log10** ( __float128 x )

Calculate log 10 _x_ , the base 10 logarithm of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

   - __nv_fp128_log10( _±_ 0 ) returns _−∞_ .

   - __nv_fp128_log10(1) returns +0.

   - __nv_fp128_log10( x ) returns NaN for x < 0.

   - __nv_fp128_log10( + _∞_ ) returns + _∞_ .

   - __nv_fp128_log10(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_log1p** ( __float128 x )

Calculate the value of log _e_ (1 + _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

**10.1. Functions**

**365**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

- __nv_fp128_log1p( _±_ 0 ) returns _±_ 0 .

- __nv_fp128_log1p(-1) returns _−∞_ .

- __nv_fp128_log1p( x ) returns NaN for x < -1.

- __nv_fp128_log1p( + _∞_ ) returns + _∞_ .

- __nv_fp128_log1p(NaN) returns NaN.

__device__ __float128 **__nv_fp128_log2** ( __float128 x )

Calculate log 2 _x_ , the base 2 logarithm of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

   - __nv_fp128_log2( _±_ 0 ) returns _−∞_ .

   - __nv_fp128_log2(1) returns +0.

   - __nv_fp128_log2( x ) returns NaN for x < 0.

   - __nv_fp128_log2( + _∞_ ) returns + _∞_ .

   - __nv_fp128_log2(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_modf** ( __float128 x, __float128 *iptr )

Break down the input argument into fractional and integral parts.

Break down the argument x into fractional and integral parts. The integral part is stored in floating-point format in the location to which iptr points. Fractional and integral parts are given the same sign as the argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

- __nv_fp128_modf( _±x_ , iptr ) returns a result with the same sign as x .

- __nv_fp128_modf( _±∞_ , iptr ) returns _±_ 0 and stores _±∞_ in the object pointed to by iptr .

**Chapter 10. FP128 Quad Precision Mathematical Functions**

**366**

**CUDA Math API Reference Manual, Release 13.5**

- __nv_fp128_modf(NaN, iptr ) stores a NaN in the object pointed to by iptr and returns a NaN.

__device__ __float128 **__nv_fp128_mul** ( __float128 x, __float128 y )

- Compute _x·y_ , the product of the two floating-point inputs using round-to-nearest-even rounding mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

Returns x * y .

- sign of the product x * y is XOR of the signs of x and y when neither inputs nor result are NaN.

- __nv_fp128_mul( x , y ) is equivalent to __nv_fp128_mul( y , x ).

- __nv_fp128_mul( x , _±∞_ ) returns _∞_ of appropriate sign for x _̸_ = 0 .

- __nv_fp128_mul( _±_ 0 , _±∞_ ) returns NaN.

- __nv_fp128_mul( _±_ 0 , y ) returns 0 of appropriate sign for finite y .

- If either argument is NaN, NaN is returned.

__device__ __float128 **__nv_fp128_pow** ( __float128 x, __float128 y )

Calculate the value of _x_<sup>_y_</sup> , first argument to the power of second argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

- __nv_fp128_pow( _±_ 0 , y ) returns _±∞_ for y an odd integer less than 0.

- __nv_fp128_pow( _±_ 0 , y ) returns + _∞_ for y less than 0 and not an odd integer.

- __nv_fp128_pow( _±_ 0 , y ) returns _±_ 0 for y an odd integer greater than 0.

- __nv_fp128_pow( _±_ 0 , y ) returns +0 for y > 0 and not an odd integer.

- __nv_fp128_pow(-1, _±∞_ ) returns 1.

- __nv_fp128_pow(+1, y ) returns 1 for any y , even a NaN.

- __nv_fp128_pow( x , _±_ 0 ) returns 1 for any x , even a NaN.

- __nv_fp128_pow( x , y ) returns a NaN for finite x < 0 and finite non-integer y .

**10.1. Functions**

**367**

**CUDA Math API Reference Manual, Release 13.5**

   - __nv_fp128_pow( x , _−∞_ ) returns + _∞_ for _|x| <_ 1 .

   - __nv_fp128_pow( x , _−∞_ ) returns +0 for _|x| >_ 1 .

   - __nv_fp128_pow( x , + _∞_ ) returns +0 for _|x| <_ 1 .

   - __nv_fp128_pow( x , + _∞_ ) returns + _∞_ for _|x| >_ 1 .

   - __nv_fp128_pow( _−∞_ , y ) returns -0 for y an odd integer less than 0.

   - __nv_fp128_pow( _−∞_ , y ) returns +0 for y < 0 and not an odd integer.

   - __nv_fp128_pow( _−∞_ , y ) returns _−∞_ for y an odd integer greater than 0.

   - __nv_fp128_pow( _−∞_ , y ) returns + _∞_ for y > 0 and not an odd integer.

   - __nv_fp128_pow( + _∞_ , y ) returns +0 for y < 0.

   - __nv_fp128_pow( + _∞_ , y ) returns + _∞_ for y > 0.

   - __nv_fp128_pow( x , y ) returns NaN if either x or y or both are NaN and x _̸_ = +1 and y _̸_ = _±_ 0 .

- __device__ __float128 **__nv_fp128_remainder** ( __float128 x, __float128 y ) Compute the floating-point remainder function.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

The floating-point remainder r of dividing x by y for nonzero y is defined as _r_ = _x − ny_ . The value n is the integer value nearest<sup>_<u>x</u>_</sup> _y_<sup>.In the halfway cases when</sup><sup>_|n−_</sup><sup>_<u>x</u>_</sup> _y_<sup>_|_=</sup> 2<sup><u>1</u></sup> , the even n value is chosen.

   - __nv_fp128_remainder( x , _±_ 0 ) returns NaN.

   - __nv_fp128_remainder( _±∞_ , y ) returns NaN.

   - __nv_fp128_remainder( x , _±∞_ ) returns x for finite x .

   - If either argument is NaN, NaN is returned.

- __device__ __float128 **__nv_fp128_rint** ( __float128 x )

Round to nearest integer value in floating-point format, with halfway cases rounded to the nearest even integer value.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

**Chapter 10. FP128 Quad Precision Mathematical Functions**

**368**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

- __nv_fp128_rint( _±_ 0 ) returns _±_ 0 .

- __nv_fp128_rint( _±∞_ ) returns _±∞_ .

- __nv_fp128_rint(NaN) returns NaN.

__device__ __float128 **__nv_fp128_round** ( __float128 x )

Round to nearest integer value in floating-point format, with halfway cases rounded away from zero.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

   - __nv_fp128_round( _±_ 0 ) returns _±_ 0 .

   - __nv_fp128_round( _±∞_ ) returns _±∞_ .

   - __nv_fp128_round(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_sin** ( __float128 x )

Calculate sin _x_ , the sine of the input argument (measured in radians).

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

sin _x_ .

   - __nv_fp128_sin( _±_ 0 ) returns _±_ 0 .

   - __nv_fp128_sin( _±∞_ ) returns NaN.

   - __nv_fp128_sin(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_sinh** ( __float128 x )

Calculate sinh _x_ , the hyperbolic sine of the input argument.

Calculate sinh _x_ , the hyperbolic sine of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**10.1. Functions**

**369**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

- __nv_fp128_sinh( _±_ 0 ) returns _±_ 0 .

- __nv_fp128_sinh( _±∞_ ) returns _±∞_ .

- __nv_fp128_sinh(NaN) returns NaN.

__device__ __float128 **__nv_fp128_sqrt** ( __float128 x )

Calculate<sup>_~~√~~_</sup> _<u>x</u>_ <u>, the square root of the input argument.</u>

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

_~~√~~_ _<u>x</u>_ <u>.</u>

- __nv_fp128_sqrt( _±_ 0 ) returns _±_ 0 .

- __nv_fp128_sqrt( + _∞_ ) returns + _∞_ .

- __nv_fp128_sqrt( x ) returns NaN if x is less than 0.

- __nv_fp128_sqrt(NaN) returns NaN.

__device__ __float128 **__nv_fp128_sub** ( __float128 x, __float128 y )

Compute _x − y_ , the difference of the two floating-point inputs using round-to-nearest-even rounding mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

Returns x - y .

- __nv_fp128_sub( _±∞_ , y ) returns _±∞_ for finite y .

- __nv_fp128_sub( x , _±∞_ ) returns _∓∞_ for finite x .

- __nv_fp128_sub( _±∞_ , _±∞_ ) returns NaN.

- __nv_fp128_sub( _±∞_ , _∓∞_ ) returns _±∞_ .

- __nv_fp128_sub( _±_ 0 , _∓_ 0 ) returns _±_ 0 .

**Chapter 10. FP128 Quad Precision Mathematical Functions**

**370**

**CUDA Math API Reference Manual, Release 13.5**

   - __nv_fp128_sub( x , x ) returns +0 for finite x , including _±_ 0 .

   - If either argument is NaN, NaN is returned.

- __device__ __float128 **__nv_fp128_tan** ( __float128 x )

Calculate tan _x_ , the tangent of the input argument (measured in radians).

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

tan _x_ .

   - __nv_fp128_tan( _±_ 0 ) returns _±_ 0 .

   - __nv_fp128_tan( _±∞_ ) returns NaN.

   - __nv_fp128_tan(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_tanh** ( __float128 x )

Calculate tanh _x_ , the hyperbolic tangent of the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

### **Returns**

   - __nv_fp128_tanh( _±_ 0 ) returns _±_ 0 .

   - __nv_fp128_tanh( _±∞_ ) returns _±_ 1 .

   - __nv_fp128_tanh(NaN) returns NaN.

- __device__ __float128 **__nv_fp128_trunc** ( __float128 x ) Truncate input argument to the integral part.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Quad-Precision Floating-Point Functions section.

**Note:** FP128 device computations require compute capability >= 10.0.

**10.1. Functions**

**371**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

Rounded x to the nearest integer value in floating-point format, that does not exceed x in magnitude.

- __nv_fp128_trunc( _±_ 0 ) returns _±_ 0 .

- __nv_fp128_trunc( _±∞_ ) returns _±∞_ .

- __nv_fp128_trunc(NaN) returns NaN.

**Chapter 10. FP128 Quad Precision Mathematical Functions**

**372**
