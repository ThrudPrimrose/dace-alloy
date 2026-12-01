---
name: docs-md-sm90-47-single-precision-mathematical-functions
description: "CUDA Math API: Single Precision Mathematical Functions (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA Math API: Single Precision Mathematical Functions while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 6. Single Precision Mathematical Functions

This section describes single precision mathematical functions.

To use these functions, you do not need to include any additional header file in your program.

### **Functions**

- **__device__ float** **_acosf_ (float x)**

Calculate the arc cosine of the input argument.

- **__device__ float** **_acoshf_ (float x)** Calculate the nonnegative inverse hyperbolic cosine of the input argument.

- **__device__ float** **_asinf_ (float x)**

Calculate the arc sine of the input argument.

- **__device__ float** **_asinhf_ (float x)**

Calculate the inverse hyperbolic sine of the input argument.

- **__device__ float** **_atan2f_ (float y, float x)**

Calculate the arc tangent of the ratio of first and second input arguments.

- **__device__ float** **_atanf_ (float x)**

Calculate the arc tangent of the input argument.

- **__device__ float** **_atanhf_ (float x)** Calculate the inverse hyperbolic tangent of the input argument.

- **__device__ float** **_cbrtf_ (float x)** Calculate the cube root of the input argument.

- **__device__ float** **_ceilf_ (float x)**

Calculate ceiling of the input argument.

- **__device__ float** **_copysignf_ (float x, float y)** Create value with given magnitude, copying sign of second value.

- **__device__ float** **_cosf_ (float x)** Calculate the cosine of the input argument.

- **__device__ float** **_coshf_ (float x)**

Calculate the hyperbolic cosine of the input argument.

- **__device__ float** **_cospif_ (float x)**

Calculate the cosine of the input argument _×π_ .

**237**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ float** **_cyl_bessel_i0f_ (float x)**

   - Calculate the value of the regular modified cylindrical Bessel function of order 0 for the input argument.

- **__device__ float** **_cyl_bessel_i1f_ (float x)**

Calculate the value of the regular modified cylindrical Bessel function of order 1 for the input argument.

- **__device__ float** **_erfcf_ (float x)**

Calculate the complementary error function of the input argument.

- **__device__ float** **_erfcinvf_ (float x)**

Calculate the inverse complementary error function of the input argument.

- **__device__ float** **_erfcxf_ (float x)**

Calculate the scaled complementary error function of the input argument.

- **__device__ float** **_erff_ (float x)**

Calculate the error function of the input argument.

- **__device__ float** **_erfinvf_ (float x)**

Calculate the inverse error function of the input argument.

- **__device__ float** **_exp10f_ (float x)**

Calculate the base 10 exponential of the input argument.

- **__device__ float** **_exp2f_ (float x)**

Calculate the base 2 exponential of the input argument.

- **__device__ float** **_expf_ (float x)**

Calculate the base _e_ exponential of the input argument.

- **__device__ float** **_expm1f_ (float x)** Calculate the base _e_ exponential of the input argument, minus 1.

- **__device__ float** **_fabsf_ (float x)** Calculate the absolute value of the input argument.

- **__device__ float** **_fdimf_ (float x, float y)** Compute the positive difference between x and y .

- **__device__ float** **_fdividef_ (float x, float y)** Divide two floating-point values.

- **__device__ float** **_floorf_ (float x)** Calculate the largest integer less than or equal to x .

- **__device__ float** **_fmaf_ (float x, float y, float z)** Compute _x × y_ + _z_ as a single operation.

- **__device__ float** **_fmaxf_ (float x, float y)** Determine the maximum numeric value of the arguments.

- **__device__ float** **_fminf_ (float x, float y)** Determine the minimum numeric value of the arguments.

- **__device__ float** **_fmodf_ (float x, float y)** Calculate the floating-point remainder of x / y .

- **__device__ float** **_frexpf_ (float x, int *nptr)** Extract mantissa and exponent of a floating-point value.

- **__device__ float** **_hypotf_ (float x, float y)** Calculate the square root of the sum of squares of two arguments.

**Chapter 6. Single Precision Mathematical Functions**

**238**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ int** **_ilogbf_ (float x)**

Compute the unbiased integer exponent of the argument.

- **__device__ __RETURN_TYPE** **_isfinite_ (float a)** Determine whether argument is finite.

- **__device__ __RETURN_TYPE** **_isinf_ (float a)** Determine whether argument is infinite.

- **__device__ __RETURN_TYPE** **_isnan_ (float a)** Determine whether argument is a NaN.

- **__device__ float** **_j0f_ (float x)**

Calculate the value of the Bessel function of the first kind of order 0 for the input argument.

- **__device__ float** **_j1f_ (float x)**

Calculate the value of the Bessel function of the first kind of order 1 for the input argument.

- **__device__ float** **_jnf_ (int n, float x)**

Calculate the value of the Bessel function of the first kind of order n for the input argument.

- **__device__ float** **_ldexpf_ (float x, int exp)** Calculate the value of _x ·_ 2<sup>_exp_</sup> .

**__device__ float** **_lgammaf_ (float x)** Calculate the natural logarithm of the absolute value of the gamma function of the input argument.

- **__device__ long long int** **_llrintf_ (float x)** Round input to nearest integer value.

- **__device__ long long int** **_llroundf_ (float x)** Round to nearest integer value.

- **__device__ float** **_log10f_ (float x)**

Calculate the base 10 logarithm of the input argument.

- **__device__ float** **_log1pf_ (float x)** Calculate the value of log _e_ (1 + _x_ ) .

- **__device__ float** **_log2f_ (float x)**

Calculate the base 2 logarithm of the input argument.

- **__device__ float** **_logbf_ (float x)**

Calculate the floating-point representation of the exponent of the input argument.

- **__device__ float** **_logf_ (float x)** Calculate the natural logarithm of the input argument.

- **__device__ long int** **_lrintf_ (float x)** Round input to nearest integer value.

- **__device__ long int** **_lroundf_ (float x)** Round to nearest integer value.

- **__device__ float** **_max_ (const float a, const float b)** Calculate the maximum value of the input float arguments.

- **__device__ float** **_min_ (const float a, const float b)** Calculate the minimum value of the input float arguments.

- **__device__ float** **_modff_ (float x, float *iptr)**

Break down the input argument into fractional and integral parts.

**239**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ float** **_nanf_ (const char *tagp)**

Returns "Not a Number" value.

- **__device__ float** **_nearbyintf_ (float x)** Round the input argument to the nearest integer.

- **__device__ float** **_nextafterf_ (float x, float y)**

Return next representable single-precision floating-point value after argument x in the direction of y .

- **__device__ float** **_norm3df_ (float a, float b, float c)**

Calculate the square root of the sum of squares of three coordinates of the argument.

- **__device__ float** **_norm4df_ (float a, float b, float c, float d)**

Calculate the square root of the sum of squares of four coordinates of the argument.

- **__device__ float** **_normcdff_ (float x)**

Calculate the standard normal cumulative distribution function.

- **__device__ float** **_normcdfinvf_ (float x)**

Calculate the inverse of the standard normal cumulative distribution function.

- **__device__ float** **_normf_ (int dim, float const *p)**

Calculate the square root of the sum of squares of any number of coordinates.

- **__device__ float** **_powf_ (float x, float y)**

Calculate the value of first argument to the power of second argument.

- **__device__ float** **_rcbrtf_ (float x)** Calculate reciprocal cube root function.

- **__device__ float** **_remainderf_ (float x, float y)** Compute single-precision floating-point remainder.

- **__device__ float** **_remquof_ (float x, float y, int *quo)**

Compute single-precision floating-point remainder and part of quotient.

- **__device__ float** **_rhypotf_ (float x, float y)**

Calculate one over the square root of the sum of squares of two arguments.

- **__device__ float** **_rintf_ (float x)**

Round input to nearest integer value in floating-point.

- **__device__ float** **_rnorm3df_ (float a, float b, float c)**

Calculate one over the square root of the sum of squares of three coordinates.

- **__device__ float** **_rnorm4df_ (float a, float b, float c, float d)** Calculate one over the square root of the sum of squares of four coordinates.

- **__device__ float** **_rnormf_ (int dim, float const *p)**

Calculate the reciprocal of square root of the sum of squares of any number of coordinates.

- **__device__ float** **_roundf_ (float x)**

Round to nearest integer value in floating-point.

- **__device__ float** **_rsqrtf_ (float x)**

Calculate the reciprocal of the square root of the input argument.

- **__device__ float** **_scalblnf_ (float x, long int n)** Scale floating-point input by integer power of two.

- **__device__ float** **_scalbnf_ (float x, int n)**

Scale floating-point input by integer power of two.

**Chapter 6. Single Precision Mathematical Functions**

**240**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ __RETURN_TYPE** **_signbit_ (float a)** Return the sign bit of the input.

- **__device__ void** **_sincosf_ (float x, float *sptr, float *cptr)** Calculate the sine and cosine of the first input argument.

- **__device__ void** **_sincospif_ (float x, float *sptr, float *cptr)** Calculate the sine and cosine of the first input argument _×π_ .

- **__device__ float** **_sinf_ (float x)**

Calculate the sine of the input argument.

- **__device__ float** **_sinhf_ (float x)** Calculate the hyperbolic sine of the input argument.

- **__device__ float** **_sinpif_ (float x)**

Calculate the sine of the input argument _×π_ .

- **__device__ float** **_sqrtf_ (float x)**

Calculate the square root of the input argument.

- **__device__ float** **_tanf_ (float x)**

Calculate the tangent of the input argument.

- **__device__ float** **_tanhf_ (float x)**

Calculate the hyperbolic tangent of the input argument.

- **__device__ float** **_tgammaf_ (float x)** Calculate the gamma function of the input argument.

- **__device__ float** **_truncf_ (float x)** Truncate input argument to the integral part.

- **__device__ float** **_y0f_ (float x)**

   - Calculate the value of the Bessel function of the second kind of order 0 for the input argument.

- **__device__ float** **_y1f_ (float x)** Calculate the value of the Bessel function of the second kind of order 1 for the input argument.

- **__device__ float** **_ynf_ (int n, float x)** Calculate the value of the Bessel function of the second kind of order n for the input argument.

## 6.1. Functions

### __device__ float **acosf** ( float x )

Calculate the arc cosine of the input argument.

Calculate the principal value of the arc cosine of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Result will be in radians, in the interval [0, _π_ ] for x inside [-1, +1].

▶ acosf(1) returns +0.

**6.1. Functions**

**241**

**CUDA Math API Reference Manual, Release 13.5**

   - acosf( x ) returns NaN for x outside [-1, +1].

   - acosf(NaN) returns NaN.

- __device__ float **acoshf** ( float x )

Calculate the nonnegative inverse hyperbolic cosine of the input argument.

Calculate the nonnegative inverse hyperbolic cosine of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Result will be in the interval [0, + _∞_ ].

   - acoshf(1) returns 0.

   - acoshf( x ) returns NaN for x in the interval [ _−∞_ , 1).

   - acoshf( + _∞_ ) returns + _∞_ .

   - acoshf(NaN) returns NaN.

- __device__ float **asinf** ( float x )

Calculate the arc sine of the input argument.

Calculate the principal value of the arc sine of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Result will be in radians, in the interval [- _π_ /2 , + _π_ /2 ] for x inside [-1, +1].

   - asinf( _±_ 0 ) returns _±_ 0 .

   - asinf( x ) returns NaN for x outside [-1, +1].

   - asinf(NaN) returns NaN.

- __device__ float **asinhf** ( float x )

Calculate the inverse hyperbolic sine of the input argument.

Calculate the inverse hyperbolic sine of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

- asinhf( _±_ 0 ) returns _±_ 0 .

- asinhf( _±∞_ ) returns _±∞_ .

- asinhf(NaN) returns NaN.

**Chapter 6. Single Precision Mathematical Functions**

**242**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ float **atan2f** ( float y, float x )

Calculate the arc tangent of the ratio of first and second input arguments.

Calculate the principal value of the arc tangent of the ratio of first and second input arguments y / x . The quadrant of the result is determined by the signs of inputs y and x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Result will be in radians, in the interval [- _π_ , + _π_ ].

- atan2f( _±_ 0 , -0) returns _±π_ .

- atan2f( _±_ 0 , +0) returns _±_ 0 .

- atan2f( _±_ 0 , x ) returns _±π_ for x < 0.

- atan2f( _±_ 0 , x ) returns _±_ 0 for x > 0.

- atan2f( y , _±_ 0 ) returns _−π_ /2 for y < 0.

- atan2f( y , _±_ 0 ) returns _π_ /2 for y > 0.

- atan2f( _±y_ , _−∞_ ) returns _±π_ for finite y > 0.

- atan2f( _±y_ , + _∞_ ) returns _±_ 0 for finite y > 0.

- atan2f( _±∞_ , x ) returns _±π_ /2 for finite x .

- atan2f( _±∞_ , _−∞_ ) returns _±_ 3 _π_ /4.

- atan2f( _±∞_ , + _∞_ ) returns _±π_ /4.

- If either argument is NaN, NaN is returned.

### __device__ float **atanf** ( float x )

Calculate the arc tangent of the input argument.

Calculate the principal value of the arc tangent of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Result will be in radians, in the interval [- _π_ /2 , + _π_ /2 ].

   - atanf( _±_ 0 ) returns _±_ 0 .

   - atanf( _±∞_ ) returns _±π_ /2.

   - atanf(NaN) returns NaN.

- __device__ float **atanhf** ( float x )

Calculate the inverse hyperbolic tangent of the input argument.

Calculate the inverse hyperbolic tangent of the input argument x .

**6.1. Functions**

**243**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

- atanhf( _±_ 0 ) returns _±_ 0 .

- atanhf( _±_ 1 ) returns _±∞_ .

- atanhf( x ) returns NaN for x outside interval [-1, 1].

- atanhf(NaN) returns NaN.

### __device__ float **cbrtf** ( float x )

Calculate the cube root of the input argument.

Calculate the cube root of x , _x_<sup>1/3</sup> .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns _x_<sup>1/3</sup> .

- cbrtf( _±_ 0 ) returns _±_ 0 .

- cbrtf( _±∞_ ) returns _±∞_ .

- cbrtf(NaN) returns NaN.

### __device__ float **ceilf** ( float x )

Calculate ceiling of the input argument.

Compute the smallest integer value not less than x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns _⌈x⌉_ expressed as a floating-point number.

   - ceilf( _±_ 0 ) returns _±_ 0 .

   - ceilf( _±∞_ ) returns _±∞_ .

   - ceilf(NaN) returns NaN.

- __device__ float **copysignf** ( float x, float y )

Create value with given magnitude, copying sign of second value.

Create a floating-point value with the magnitude x and the sign of y .

### **Returns**

**Chapter 6. Single Precision Mathematical Functions**

**244**

**CUDA Math API Reference Manual, Release 13.5**

   - a value with the magnitude of x and the sign of y .

   - copysignf(NaN, y ) returns a NaN with the sign of y .

- __device__ float **cosf** ( float x )

Calculate the cosine of the input argument.

Calculate the cosine of the input argument x (measured in radians).

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

**Note:** This function is affected by the use_fast_math compiler flag. See the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section for a complete list of functions affected.

### **Returns**

   - cosf( _±_ 0 ) returns 1.

   - cosf( _±∞_ ) returns NaN.

   - cosf(NaN) returns NaN.

- __device__ float **coshf** ( float x )

Calculate the hyperbolic cosine of the input argument.

Calculate the hyperbolic cosine of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

   - coshf( _±_ 0 ) returns 1.

   - coshf( _±∞_ ) returns + _∞_ .

   - coshf(NaN) returns NaN.

- __device__ float **cospif** ( float x )

Calculate the cosine of the input argument _×π_ .

Calculate the cosine of x _×π_ (measured in radians), where x is the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

**6.1. Functions**

**245**

**CUDA Math API Reference Manual, Release 13.5**

- cospif( _±_ 0 ) returns 1.

- cospif( _±∞_ ) returns NaN.

- cospif(NaN) returns NaN.

### __device__ float **cyl_bessel_i0f** ( float x )

Calculate the value of the regular modified cylindrical Bessel function of order 0 for the input argument.

Calculate the value of the regular modified cylindrical Bessel function of order 0 for the input argument x , _I_ 0( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the regular modified cylindrical Bessel function of order 0.

- cyl_bessel_i0f( _±_ 0 ) returns +1.

- cyl_bessel_i0f( _±∞_ ) returns + _∞_ .

- cyl_bessel_i0f(NaN) returns NaN.

### __device__ float **cyl_bessel_i1f** ( float x )

Calculate the value of the regular modified cylindrical Bessel function of order 1 for the input argument.

Calculate the value of the regular modified cylindrical Bessel function of order 1 for the input argument x , _I_ 1( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the regular modified cylindrical Bessel function of order 1.

   - cyl_bessel_i1f( _±_ 0 ) returns _±_ 0 .

   - cyl_bessel_i1f( _±∞_ ) returns _±∞_ .

   - cyl_bessel_i1f(NaN) returns NaN.

- __device__ float **erfcf** ( float x )

Calculate the complementary error function of the input argument.

Calculate the complementary error function of the input argument x , 1 - erf( x ).

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

**Chapter 6. Single Precision Mathematical Functions**

**246**

**CUDA Math API Reference Manual, Release 13.5**

   - erfcf( _−∞_ ) returns 2.

   - erfcf( + _∞_ ) returns +0.

   - erfcf(NaN) returns NaN.

- __device__ float **erfcinvf** ( float x )

Calculate the inverse complementary error function of the input argument.

Calculate the inverse complementary error function erfc<sup>_−_1</sup> ( x ), of the input argument x in the interval [0, 2].

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

   - erfcinvf( _±_ 0 ) returns + _∞_ .

   - erfcinvf(2) returns _−∞_ .

   - erfcinvf( x ) returns NaN for x outside [0, 2].

   - erfcinvf(NaN) returns NaN.

- __device__ float **erfcxf** ( float x )

Calculate the scaled complementary error function of the input argument.

Calculate the scaled complementary error function of the input argument x , _e_<sup>_x_2</sup> _·_ erfc ( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

   - erfcxf( _−∞_ ) returns + _∞_ .

   - erfcxf( + _∞_ ) returns +0.

   - erfcxf(NaN) returns NaN.

- __device__ float **erff** ( float x )

Calculate the error function of the input argument.

Calculate the value of the error function for the input argument x , _~~√~~_ <u>2</u> _<u>π</u>_ ∫0 _x_<sup>_e−t_2</sup><sup>_dt_.</sup>

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

- erff( _±_ 0 ) returns _±_ 0 .

**6.1. Functions**

**247**

**CUDA Math API Reference Manual, Release 13.5**

   - erff( _±∞_ ) returns _±_ 1 .

   - erff(NaN) returns NaN.

- __device__ float **erfinvf** ( float x )

Calculate the inverse error function of the input argument.

Calculate the inverse error function erf<sup>_−_1</sup> ( x ), of the input argument x in the interval [-1, 1].

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

   - erfinvf( _±_ 0 ) returns _±_ 0 .

   - erfinvf(1) returns + _∞_ .

   - erfinvf(-1) returns _−∞_ .

   - erfinvf( x ) returns NaN for x outside [-1, +1].

   - erfinvf(NaN) returns NaN.

- __device__ float **exp10f** ( float x )

Calculate the base 10 exponential of the input argument.

Calculate 10<sup>_x_</sup> , the base 10 exponential of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

**Note:** This function is affected by the use_fast_math compiler flag. See the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section for a complete list of functions affected.

### **Returns**

   - exp10f( _±_ 0 ) returns 1.

   - exp10f( _−∞_ ) returns +0.

   - exp10f( + _∞_ ) returns + _∞_ .

   - exp10f(NaN) returns NaN.

- __device__ float **exp2f** ( float x )

Calculate the base 2 exponential of the input argument.

Calculate 2<sup>_x_</sup> , the base 2 exponential of the input argument x .

**Chapter 6. Single Precision Mathematical Functions**

**248**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

   - exp2f( _±_ 0 ) returns 1.

   - exp2f( _−∞_ ) returns +0.

   - exp2f( + _∞_ ) returns + _∞_ .

   - exp2f(NaN) returns NaN.

- __device__ float **expf** ( float x )

Calculate the base _e_ exponential of the input argument.

Calculate _e_<sup>_x_</sup> , the base _e_ exponential of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

**Note:** This function is affected by the use_fast_math compiler flag. See the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section for a complete list of functions affected.

### **Returns**

   - expf( _±_ 0 ) returns 1.

   - expf( _−∞_ ) returns +0.

   - expf( + _∞_ ) returns + _∞_ .

   - expf(NaN) returns NaN.

- __device__ float **expm1f** ( float x )

Calculate the base _e_ exponential of the input argument, minus 1.

Calculate _e_<sup>_x_</sup> -1, the base _e_ exponential of the input argument x , minus 1.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

- expm1f( _±_ 0 ) returns _±_ 0 .

- expm1f( _−∞_ ) returns -1.

- expm1f( + _∞_ ) returns + _∞_ .

**6.1. Functions**

**249**

**CUDA Math API Reference Manual, Release 13.5**

   - expm1f(NaN) returns NaN.

- __device__ float **fabsf** ( float x )

Calculate the absolute value of the input argument.

Calculate the absolute value of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the absolute value of the input argument.

   - fabsf( _±∞_ ) returns + _∞_ .

   - fabsf( _±_ 0 ) returns +0.

   - fabsf(NaN) returns an unspecified NaN.

- __device__ float **fdimf** ( float x, float y )

Compute the positive difference between x and y .

Compute the positive difference between x and y . The positive difference is x - y when x > y and +0 otherwise.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the positive difference between x and y .

   - fdimf( x , y ) returns x - y if x > y .

   - fdimf( x , y ) returns +0 if x _≤_ y .

   - If either argument is NaN, NaN is returned.

- __device__ float **fdividef** ( float x, float y )

Divide two floating-point values.

Compute x divided by y .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

**Note:** This function is affected by the use_fast_math compiler flag. See the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section for a complete list of functions affected.

### **Returns**

Returns x / y .

**Chapter 6. Single Precision Mathematical Functions**

**250**

**CUDA Math API Reference Manual, Release 13.5**

- Follows the regular division operation behavior by default.

- If -use_fast_math is specified and is not amended by an explicit -prec_div=true , uses ___fdividef()_ for higher performance

__device__ float **floorf** ( float x )

Calculate the largest integer less than or equal to x .

Calculate the largest integer value which is less than or equal to x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns _⌊x⌋_ expressed as a floating-point number.

- floorf( _±∞_ ) returns _±∞_ .

- floorf( _±_ 0 ) returns _±_ 0 .

- floorf(NaN) returns NaN.

__device__ float **fmaf** ( float x, float y, float z )

Compute _x × y_ + _z_ as a single operation.

Compute the value of _x × y_ + _z_ as a single ternary operation. After computing the value to infinite precision, the value is rounded once using round-to-nearest, ties-to-even rounding mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the rounded value of _x × y_ + _z_ as a single operation.

- fmaf( _±∞_ , _±_ 0 , z ) returns NaN.

- fmaf( _±_ 0 , _±∞_ , z ) returns NaN.

- fmaf( x , y , _−∞_ ) returns NaN if _x × y_ is an exact + _∞_ .

- fmaf( x , y , + _∞_ ) returns NaN if _x × y_ is an exact _−∞_ .

- fmaf( x , y , _±_ 0 ) returns _±_ 0 if _x × y_ is exact _±_ 0 .

- fmaf( x , y , _∓_ 0 ) returns +0 if _x × y_ is exact _±_ 0 .

- fmaf( x , y , z ) returns +0 if _x × y_ + _z_ is exactly zero and _z̸_ = 0 .

- If either argument is NaN, NaN is returned.

__device__ float **fmaxf** ( float x, float y )

Determine the maximum numeric value of the arguments.

Determines the maximum numeric value of the arguments x and y . Treats NaN arguments as missing data. If one argument is a NaN and the other is legitimate numeric value, the numeric value is chosen.

**6.1. Functions**

**251**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the maximum numeric value of the arguments x and y .

   - If both arguments are NaN, returns NaN.

   - If one argument is NaN, returns the numeric argument.

- __device__ float **fminf** ( float x, float y )

Determine the minimum numeric value of the arguments.

Determines the minimum numeric value of the arguments x and y . Treats NaN arguments as missing data. If one argument is a NaN and the other is legitimate numeric value, the numeric value is chosen.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the minimum numeric value of the arguments x and y .

   - If both arguments are NaN, returns NaN.

   - If one argument is NaN, returns the numeric argument.

- __device__ float **fmodf** ( float x, float y )

Calculate the floating-point remainder of x / y .

Calculate the floating-point remainder of x / y . The floating-point remainder of the division operation x / y calculated by this function is exactly the value x - n*y , where n is x / y with its fractional part truncated. The computed value will have the same sign as x , and its magnitude will be less than the magnitude of y .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

- Returns the floating-point remainder of x / y .

- fmodf( _±_ 0 , y ) returns _±_ 0 if y is not zero.

- fmodf( x , _±∞_ ) returns x if x is finite.

- fmodf( x , y ) returns NaN if x is _±∞_ or y is zero.

- If either argument is NaN, NaN is returned.

**Chapter 6. Single Precision Mathematical Functions**

**252**

**CUDA Math API Reference Manual, Release 13.5**

__device__ float **frexpf** ( float x, int *nptr )

Extract mantissa and exponent of a floating-point value.

Decomposes the floating-point value x into a component m for the normalized fraction element and another term n for the exponent. The absolute value of m will be greater than or equal to 0.5 and less than 1.0 or it will be equal to 0; _x_ = _m ·_ 2<sup>_n_</sup> . The integer exponent n will be stored in the location to which nptr points.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the fractional component m .

   - frexpf( _±_ 0 , nptr ) returns _±_ 0 and stores zero in the location pointed to by nptr .

   - frexpf( _±∞_ , nptr ) returns _±∞_ and stores an unspecified value in the location to which nptr points.

   - frexpf(NaN, y ) returns a NaN and stores an unspecified value in the location to which nptr points.

- __device__ float **hypotf** ( float x, float y )

Calculate the square root of the sum of squares of two arguments.

Calculates the length of the hypotenuse of a right triangle whose two sides have lengths x and y without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the length of the hypotenuse

~~√~~ _x_<sup>2</sup> + _y_<sup>2</sup> .

   - hypotf( x , y ), hypotf( y , x ), and hypotf( x , -y ) are equivalent.

   - hypotf( x , _±_ 0 ) is equivalent to fabsf( x ).

   - hypotf( _±∞_ , y ) returns + _∞_ , even if y is a NaN.

   - hypotf(NaN, y ) returns NaN, when y is not _±∞_ .

- __device__ int **ilogbf** ( float x )

Compute the unbiased integer exponent of the argument.

Calculates the unbiased integer exponent of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

- If successful, returns the unbiased exponent of the argument.

**6.1. Functions**

**253**

**CUDA Math API Reference Manual, Release 13.5**

- ilogbf( _±_ 0 ) returns INT_MIN .

- ilogbf(NaN) returns INT_MIN .

- ilogbf( _±∞_ ) returns INT_MAX .

- Note: above behavior does not take into account FP_ILOGB0 nor FP_ILOGBNAN .

### __device__ __RETURN_TYPE **isfinite** ( float a )

Determine whether argument is finite.

Determine whether the floating-point value a is a finite value (zero, subnormal, or normal and not infinity or NaN).

### **Returns**

   - With Visual Studio 2013 host compiler: __RETURN_TYPE is ‘bool’. Returns true if and only if a is a finite value.

   - With other host compilers: __RETURN_TYPE is ‘int’. Returns a nonzero value if and only if a is a finite value.

- __device__ __RETURN_TYPE **isinf** ( float a )

Determine whether argument is infinite.

Determine whether the floating-point value a is an infinite value (positive or negative).

### **Returns**

   - With Visual Studio 2013 host compiler: __RETURN_TYPE is ‘bool’. Returns true if and only if a is an infinite value.

   - With other host compilers: __RETURN_TYPE is ‘int’. Returns a nonzero value if and only if a is an infinite value.

- __device__ __RETURN_TYPE **isnan** ( float a )

Determine whether argument is a NaN.

Determine whether the floating-point value a is a NaN.

### **Returns**

   - With Visual Studio 2013 host compiler: __RETURN_TYPE is ‘bool’. Returns true if and only if a is a NaN value.

   - With other host compilers: __RETURN_TYPE is ‘int’. Returns a nonzero value if and only if a is a NaN value.

- __device__ float **j0f** ( float x )

Calculate the value of the Bessel function of the first kind of order 0 for the input argument.

Calculate the value of the Bessel function of the first kind of order 0 for the input argument x , _J_ 0( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

**Chapter 6. Single Precision Mathematical Functions**

**254**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

Returns the value of the Bessel function of the first kind of order 0.

   - j0f( _±∞_ ) returns +0.

   - j0f(NaN) returns NaN.

- __device__ float **j1f** ( float x )

Calculate the value of the Bessel function of the first kind of order 1 for the input argument.

Calculate the value of the Bessel function of the first kind of order 1 for the input argument x , _J_ 1( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the Bessel function of the first kind of order 1.

   - j1f( _±_ 0 ) returns _±_ 0 .

   - j1f( _±∞_ ) returns _±_ 0 .

   - j1f(NaN) returns NaN.

- __device__ float **jnf** ( int n, float x )

Calculate the value of the Bessel function of the first kind of order n for the input argument.

Calculate the value of the Bessel function of the first kind of order n for the input argument x , _Jn_ ( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the Bessel function of the first kind of order n .

   - jnf( n , NaN) returns NaN.

   - jnf( n , x ) returns NaN for n < 0.

   - jnf( n , + _∞_ ) returns +0.

- __device__ float **ldexpf** ( float x, int exp )

Calculate the value of _x ·_ 2<sup>_exp_</sup> .

Calculate the value of _x ·_ 2<sup>_exp_</sup> of the input arguments x and exp .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

- ldexpf( x , exp ) is equivalent to scalbnf( x , exp ).

**6.1. Functions**

**255**

**CUDA Math API Reference Manual, Release 13.5**

### __device__ float **lgammaf** ( float x )

Calculate the natural logarithm of the absolute value of the gamma function of the input argument.

Calculate the natural logarithm of the absolute value of the gamma function of the input argument x , namely the value of log _e |_ Γ( _x_ ) _|_

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

   - lgammaf(1) returns +0.

   - lgammaf(2) returns +0.

   - lgammaf( x ) returns + _∞_ if x _≤_ 0 and x is an integer.

   - lgammaf( _−∞_ ) returns + _∞_ .

   - lgammaf( + _∞_ ) returns + _∞_ .

   - lgammaf(NaN) returns NaN.

- __device__ long long int **llrintf** ( float x )

Round input to nearest integer value.

Round x to the nearest integer value, with halfway cases rounded to the nearest even integer value. If the result is outside the range of the return type, the behavior is undefined.

### **Returns**

Returns rounded integer value.

- __device__ long long int **llroundf** ( float x )

Round to nearest integer value.

Round x to the nearest integer value, with halfway cases rounded away from zero. If the result is outside the range of the return type, the behavior is undefined.

**Note:** This function may be slower than alternate rounding methods. See _llrintf()_ .

### **Returns**

Returns rounded integer value.

- __device__ float **log10f** ( float x )

Calculate the base 10 logarithm of the input argument.

Calculate the base 10 logarithm of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

**Chapter 6. Single Precision Mathematical Functions**

**256**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** This function is affected by the use_fast_math compiler flag. See the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section for a complete list of functions affected.

### **Returns**

- log10f( _±_ 0 ) returns _−∞_ .

- log10f(1) returns +0.

- log10f( x ) returns NaN for x < 0.

- log10f( + _∞_ ) returns + _∞_ .

- log10f(NaN) returns NaN.

### __device__ float **log1pf** ( float x )

Calculate the value of log _e_ (1 + _x_ ) .

Calculate the value of log _e_ (1 + _x_ ) of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

   - log1pf( _±_ 0 ) returns _±_ 0 .

   - log1pf(-1) returns _−∞_ .

   - log1pf( x ) returns NaN for x < -1.

   - log1pf( + _∞_ ) returns + _∞_ .

   - log1pf(NaN) returns NaN.

- __device__ float **log2f** ( float x )

Calculate the base 2 logarithm of the input argument.

Calculate the base 2 logarithm of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

**Note:** This function is affected by the use_fast_math compiler flag. See the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section for a complete list of functions affected.

### **Returns**

**6.1. Functions**

**257**

**CUDA Math API Reference Manual, Release 13.5**

   - log2f( _±_ 0 ) returns _−∞_ .

   - log2f(1) returns +0.

   - log2f( x ) returns NaN for x < 0.

   - log2f( + _∞_ ) returns + _∞_ .

   - log2f(NaN) returns NaN.

- __device__ float **logbf** ( float x )

Calculate the floating-point representation of the exponent of the input argument.

Calculate the floating-point representation of the exponent of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

   - logbf( _±_ 0 ) returns _−∞_ .

   - logbf( _±∞_ ) returns + _∞_ .

   - logbf(NaN) returns NaN.

- __device__ float **logf** ( float x )

Calculate the natural logarithm of the input argument.

Calculate the natural logarithm of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

**Note:** This function is affected by the use_fast_math compiler flag. See the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section for a complete list of functions affected.

### **Returns**

- logf( _±_ 0 ) returns _−∞_ .

- logf(1) returns +0.

- logf( x ) returns NaN for x < 0.

- logf( + _∞_ ) returns + _∞_ .

- logf(NaN) returns NaN.

**Chapter 6. Single Precision Mathematical Functions**

**258**

**CUDA Math API Reference Manual, Release 13.5**

### __device__ long int **lrintf** ( float x )

Round input to nearest integer value.

Round x to the nearest integer value, with halfway cases rounded to the nearest even integer value. If the result is outside the range of the return type, the behavior is undefined.

### **Returns**

Returns rounded integer value.

__device__ long int **lroundf** ( float x )

Round to nearest integer value.

Round x to the nearest integer value, with halfway cases rounded away from zero. If the result is outside the range of the return type, the behavior is undefined.

**Note:** This function may be slower than alternate rounding methods. See _lrintf()_ .

### **Returns**

Returns rounded integer value.

- __device__ float **max** ( const float a, const float b )

Calculate the maximum value of the input float arguments.

Calculate the maximum value of the arguments a and b . Behavior is equivalent to _fmaxf()_ function.

Note, this is different from std: : specification

- __device__ float **min** ( const float a, const float b )

Calculate the minimum value of the input float arguments.

Calculate the minimum value of the arguments a and b . Behavior is equivalent to _fminf()_ function.

Note, this is different from std: : specification

- __device__ float **modff** ( float x, float *iptr )

Break down the input argument into fractional and integral parts.

Break down the argument x into fractional and integral parts. The integral part is stored in the argument iptr . Fractional and integral parts are given the same sign as the argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

- modff( _±x_ , iptr ) returns a result with the same sign as x .

- modff( _±∞_ , iptr ) returns _±_ 0 and stores _±∞_ in the object pointed to by iptr .

- modff(NaN, iptr ) stores a NaN in the object pointed to by iptr and returns a NaN.

**6.1. Functions**

**259**

**CUDA Math API Reference Manual, Release 13.5**

__device__ float **nanf** ( const char *tagp )

Returns “Not a Number” value.

Return a representation of a quiet NaN. Argument tagp selects one of the possible representations.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

- nanf( tagp ) returns NaN.

### __device__ float **nearbyintf** ( float x )

Round the input argument to the nearest integer.

Round argument x to an integer value in single precision floating-point format. Uses round to nearest rounding, with ties rounding to even.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

   - nearbyintf( _±_ 0 ) returns _±_ 0 .

   - nearbyintf( _±∞_ ) returns _±∞_ .

   - nearbyintf(NaN) returns NaN.

- __device__ float **nextafterf** ( float x, float y )

Return next representable single-precision floating-point value after argument x in the direction of y .

Calculate the next representable single-precision floating-point value following x in the direction of y . For example, if y is greater than x , _nextafterf()_ returns the smallest representable number greater than x

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

- nextafterf( x , y ) = y if x equals y .

- nextafterf( x , y ) = NaN if either x or y are NaN.

**Chapter 6. Single Precision Mathematical Functions**

**260**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ float **norm3df** ( float a, float b, float c )

Calculate the square root of the sum of squares of three coordinates of the argument.

Calculates the length of three dimensional vector in Euclidean space without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the length of the 3D vector

_~~√~~ a_<sup>2</sup> + _b_<sup>2</sup> + _c_<sup>2</sup> .

   - In the presence of an exactly infinite coordinate + _∞_ is returned, even if there are NaNs.

   - returns +0, when all coordinates are _±_ 0 .

   - returns NaN, when at least one of the coordinates is NaN and none are infinite.

- __device__ float **norm4df** ( float a, float b, float c, float d )

Calculate the square root of the sum of squares of four coordinates of the argument.

Calculates the length of four dimensional vector in Euclidean space without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the length of the 4D vector

_~~√~~ a_<sup>2</sup> + _b_<sup>2</sup> + _c_<sup>2</sup> + _d_<sup>2</sup> .

   - In the presence of an exactly infinite coordinate + _∞_ is returned, even if there are NaNs.

   - returns +0, when all coordinates are _±_ 0 .

   - returns NaN, when at least one of the coordinates is NaN and none are infinite.

- __device__ float **normcdff** ( float x )

Calculate the standard normal cumulative distribution function.

Calculate the cumulative distribution function of the standard normal distribution for input argument x , Φ( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

- normcdff( + _∞_ ) returns 1.

- normcdff( _−∞_ ) returns +0.

- normcdff(NaN) returns NaN.

**6.1. Functions**

**261**

**CUDA Math API Reference Manual, Release 13.5**

__device__ float **normcdfinvf** ( float x )

Calculate the inverse of the standard normal cumulative distribution function.

Calculate the inverse of the standard normal cumulative distribution function for input argument x , Φ<sup>_−_1</sup> ( _x_ ) . The function is defined for input values in the interval (0 _,_ 1) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

   - normcdfinvf( _±_ 0 ) returns _−∞_ .

   - normcdfinvf(1) returns + _∞_ .

   - normcdfinvf( x ) returns NaN if x is not in the interval [0,1].

   - normcdfinvf(NaN) returns NaN.

- __device__ float **normf** ( int dim, float const *p )

Calculate the square root of the sum of squares of any number of coordinates.

Calculates the length of a vector p , dimension of which is passed as an argument without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the length of the dim-D vector ~~√∑~~ _dimi_ =0 _−_ 1 _p_<sup>2</sup> _i_<sup>.</sup>

   - In the presence of an exactly infinite coordinate + _∞_ is returned, even if there are NaNs.

   - returns +0, when all coordinates are _±_ 0 .

   - returns NaN, when at least one of the coordinates is NaN and none are infinite.

- __device__ float **powf** ( float x, float y )

Calculate the value of first argument to the power of second argument.

Calculate the value of x to the power of y .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

**Note:** This function is affected by the use_fast_math compiler flag. See the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section for a complete list of functions affected.

**Chapter 6. Single Precision Mathematical Functions**

**262**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

   - powf( _±_ 0 , y ) returns _±∞_ for y an odd integer less than 0.

   - powf( _±_ 0 , y ) returns + _∞_ for y less than 0 and not an odd integer.

   - powf( _±_ 0 , y ) returns _±_ 0 for y an odd integer greater than 0.

   - powf( _±_ 0 , y ) returns +0 for y > 0 and not an odd integer.

   - powf(-1, _±∞_ ) returns 1.

   - powf(+1, y ) returns 1 for any y , even a NaN.

   - powf( x , _±_ 0 ) returns 1 for any x , even a NaN.

   - powf( x , y ) returns a NaN for finite x < 0 and finite non-integer y .

   - powf( x , _−∞_ ) returns + _∞_ for _|x| <_ 1 .

   - powf( x , _−∞_ ) returns +0 for _|x| >_ 1 .

   - powf( x , + _∞_ ) returns +0 for _|x| <_ 1 .

   - powf( x , + _∞_ ) returns + _∞_ for _|x| >_ 1 .

   - powf( _−∞_ , y ) returns -0 for y an odd integer less than 0.

   - powf( _−∞_ , y ) returns +0 for y < 0 and not an odd integer.

   - powf( _−∞_ , y ) returns _−∞_ for y an odd integer greater than 0.

   - powf( _−∞_ , y ) returns + _∞_ for y > 0 and not an odd integer.

   - powf( + _∞_ , y ) returns +0 for y < 0.

   - powf( + _∞_ , y ) returns + _∞_ for y > 0.

   - powf( x , y ) returns NaN if either x or y or both are NaN and x _̸_ = +1 and y _̸_ = _±_ 0 .

- __device__ float **rcbrtf** ( float x )

Calculate reciprocal cube root function.

Calculate reciprocal cube root function of x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

- rcbrtf( _±_ 0 ) returns _±∞_ .

- rcbrtf( _±∞_ ) returns _±_ 0 .

- rcbrtf(NaN) returns NaN.

__device__ float **remainderf** ( float x, float y )

Compute single-precision floating-point remainder.

Compute single-precision floating-point remainder r of dividing x by y for nonzero y . Thus _r_ = _x − ny_ . The value n is the integer value nearest<sup>_<u>x</u>_</sup> _y_<sup>.In the case when</sup><sup>_|n −_</sup><sup>_<u>x</u>_</sup> _y_<sup>_|_=</sup> 2<sup><u>1</u>, the evennvalue</sup> is chosen.

**6.1. Functions**

**263**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

   - remainderf( x , _±_ 0 ) returns NaN.

   - remainderf( _±∞_ , y ) returns NaN.

   - remainderf( x , _±∞_ ) returns x for finite x .

   - If either argument is NaN, NaN is returned.

- __device__ float **remquof** ( float x, float y, int *quo )

Compute single-precision floating-point remainder and part of quotient.

Compute a single-precision floating-point remainder in the same way as the _remainderf()_ function. Argument quo returns part of quotient upon division of x by y . Value quo has the same sign as<sup>_<u>x</u>_</sup> _y_<sup>and may not be the exact quotient but agrees with the exact quotient in the low order</sup> 3 bits.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the remainder.

   - remquof( x , _±_ 0 , quo ) returns NaN and stores an unspecified value in the location to which quo points.

   - remquof( _±∞_ , y , quo ) returns NaN and stores an unspecified value in the location to which quo points.

   - remquof( x , y , quo ) returns NaN and stores an unspecified value in the location to which quo points if either of x or y is NaN.

   - remquof( x , _±∞_ , quo ) returns x and stores zero in the location to which quo points for finite x .

- __device__ float **rhypotf** ( float x, float y )

Calculate one over the square root of the sum of squares of two arguments.

Calculates one over the length of the hypotenuse of a right triangle whose two sides have lengths x and y without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns one over the length of the hypotenuse

<u>1</u> _~~√~~ x_<sup>2</sup> + _y_<sup>2.</sup>

- rhypotf( x , y ), rhypotf( y , x ), and rhypotf( x , -y ) are equivalent.

**Chapter 6. Single Precision Mathematical Functions**

**264**

**CUDA Math API Reference Manual, Release 13.5**

- rhypotf( _±∞_ , y ) returns +0, even if y is a NaN.

- rhypotf( _±_ 0 _, ±_ 0 ) returns + _∞_ .

- rhypotf(NaN, y ) returns NaN, when y is not _±∞_ .

### __device__ float **rintf** ( float x )

Round input to nearest integer value in floating-point.

Round x to the nearest integer value in floating-point format, with halfway cases rounded to the nearest even integer value.

### **Returns**

Returns rounded integer value.

   - rintf( _±_ 0 ) returns _±_ 0 .

   - rintf( _±∞_ ) returns _±∞_ .

   - rintf(NaN) returns NaN.

- __device__ float **rnorm3df** ( float a, float b, float c )

Calculate one over the square root of the sum of squares of three coordinates.

Calculates one over the length of three dimension vector in Euclidean space without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns one over the length of the 3D vector

<u>1</u> _~~√~~ a_<sup>2</sup> + _b_<sup>2</sup> + _c_<sup>2.</sup>

   - In the presence of an exactly infinite coordinate +0 is returned, even if there are NaNs.

   - returns + _∞_ , when all coordinates are _±_ 0 .

   - returns NaN, when at least one of the coordinates is NaN and none are infinite.

- __device__ float **rnorm4df** ( float a, float b, float c, float d )

Calculate one over the square root of the sum of squares of four coordinates.

Calculates one over the length of four dimension vector in Euclidean space without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns one over the length of the 4D vector

<u>1</u> _~~√~~ a_<sup>2</sup> + _b_<sup>2</sup> + _c_<sup>2</sup> + _d_<sup>2.</sup>

- In the presence of an exactly infinite coordinate +0 is returned, even if there are NaNs.

- returns + _∞_ , when all coordinates are _±_ 0 .

- returns NaN, when at least one of the coordinates is NaN and none are infinite.

**6.1. Functions**

**265**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ float **rnormf** ( int dim, float const *p )

Calculate the reciprocal of square root of the sum of squares of any number of coordinates.

Calculates one over the length of vector p , dimension of which is passed as an argument, in Euclidean space without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns one over the length of the vector

<u>1</u> _~~√~~_ ~~∑~~ _dimi_ =0 _−_ 1 _p_<sup>2</sup> _i_ .

   - In the presence of an exactly infinite coordinate +0 is returned, even if there are NaNs.

   - returns + _∞_ , when all coordinates are _±_ 0 .

   - returns NaN, when at least one of the coordinates is NaN and none are infinite.

- __device__ float **roundf** ( float x )

Round to nearest integer value in floating-point.

Round x to the nearest integer value in floating-point format, with halfway cases rounded away from zero.

**Note:** This function may be slower than alternate rounding methods. See _rintf()_ .

### **Returns**

Returns rounded integer value.

   - roundf( _±_ 0 ) returns _±_ 0 .

   - roundf( _±∞_ ) returns _±∞_ .

   - roundf(NaN) returns NaN.

- __device__ float **rsqrtf** ( float x )

Calculate the reciprocal of the square root of the input argument.

Calculate the reciprocal of the nonnegative square root of x , 1/<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns 1/<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

- rsqrtf( + _∞_ ) returns +0.

- rsqrtf( _±_ 0 ) returns _±∞_ .

- rsqrtf( x ) returns NaN if x is less than 0.

- rsqrtf(NaN) returns NaN.

**Chapter 6. Single Precision Mathematical Functions**

**266**

**CUDA Math API Reference Manual, Release 13.5**

__device__ float **scalblnf** ( float x, long int n )

Scale floating-point input by integer power of two.

Scale x by 2<sup>_n_</sup> by efficient manipulation of the floating-point exponent.

### **Returns**

Returns x * 2<sup>_n_</sup> .

▶ scalblnf( _±_ 0 , n ) returns _±_ 0 .

▶ scalblnf( x , 0) returns x .

- scalblnf( _±∞_ , n ) returns _±∞_ .

- scalblnf(NaN, n ) returns NaN.

__device__ float **scalbnf** ( float x, int n )

Scale floating-point input by integer power of two.

Scale x by 2<sup>_n_</sup> by efficient manipulation of the floating-point exponent.

### **Returns**

Returns x * 2<sup>_n_</sup> .

▶ scalbnf( _±_ 0 , n ) returns _±_ 0 .

- scalbnf( x , 0) returns x .

- scalbnf( _±∞_ , n ) returns _±∞_ .

- scalbnf(NaN, n ) returns NaN.

__device__ __RETURN_TYPE **signbit** ( float a )

Return the sign bit of the input.

Determine whether the floating-point value a is negative.

### **Returns**

Reports the sign bit of all values including infinities, zeros, and NaNs.

   - With Visual Studio 2013 host compiler: __RETURN_TYPE is ‘bool’. Returns true if and only if a is negative.

   - With other host compilers: __RETURN_TYPE is ‘int’. Returns a nonzero value if and only if a is negative.

- __device__ void **sincosf** ( float x, float *sptr, float *cptr )

Calculate the sine and cosine of the first input argument.

Calculate the sine and cosine of the first input argument x (measured in radians). The results for sine and cosine are written into the second argument, sptr , and, respectively, third argument, cptr .

### **See also:**

_sinf()_ and _cosf()_ .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

**6.1. Functions**

**267**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** This function is affected by the use_fast_math compiler flag. See the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section for a complete list of functions affected.

- __device__ void **sincospif** ( float x, float *sptr, float *cptr )

Calculate the sine and cosine of the first input argument _×π_ .

Calculate the sine and cosine of the first input argument, x (measured in radians), _×π_ . The results for sine and cosine are written into the second argument, sptr , and, respectively, third argument, cptr .

### **See also:**

_sinpif()_ and _cospif()_ .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

- __device__ float **sinf** ( float x )

Calculate the sine of the input argument.

Calculate the sine of the input argument x (measured in radians).

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

**Note:** This function is affected by the use_fast_math compiler flag. See the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section for a complete list of functions affected.

### **Returns**

   - sinf( _±_ 0 ) returns _±_ 0 .

   - sinf( _±∞_ ) returns NaN.

   - sinf(NaN) returns NaN.

- __device__ float **sinhf** ( float x )

Calculate the hyperbolic sine of the input argument.

Calculate the hyperbolic sine of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

**Chapter 6. Single Precision Mathematical Functions**

**268**

**CUDA Math API Reference Manual, Release 13.5**

- sinhf( _±_ 0 ) returns _±_ 0 .

- sinhf( _±∞_ ) returns _±∞_ .

- sinhf(NaN) returns NaN.

### __device__ float **sinpif** ( float x )

Calculate the sine of the input argument _×π_ .

Calculate the sine of x _×π_ (measured in radians), where x is the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

   - sinpif( _±_ 0 ) returns _±_ 0 .

   - sinpif( _±∞_ ) returns NaN.

   - sinpif(NaN) returns NaN.

- __device__ float **sqrtf** ( float x )

Calculate the square root of the input argument.

Calculate the nonnegative square root of x ,<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

   - sqrtf( _±_ 0 ) returns _±_ 0 .

   - sqrtf( + _∞_ ) returns + _∞_ .

   - sqrtf( x ) returns NaN if x is less than 0.

   - sqrtf(NaN) returns NaN.

- __device__ float **tanf** ( float x )

Calculate the tangent of the input argument.

Calculate the tangent of the input argument x (measured in radians).

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

**Note:** This function is affected by the use_fast_math compiler flag. See the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section for a complete list of functions affected.

**6.1. Functions**

**269**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

   - tanf( _±_ 0 ) returns _±_ 0 .

   - tanf( _±∞_ ) returns NaN.

   - tanf(NaN) returns NaN.

- __device__ float **tanhf** ( float x )

Calculate the hyperbolic tangent of the input argument.

Calculate the hyperbolic tangent of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

   - tanhf( _±_ 0 ) returns _±_ 0 .

   - tanhf( _±∞_ ) returns _±_ 1 .

   - tanhf(NaN) returns NaN.

- __device__ float **tgammaf** ( float x )

Calculate the gamma function of the input argument.

Calculate the gamma function of the input argument x , namely the value of Γ( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

   - tgammaf( _±_ 0 ) returns _±∞_ .

   - tgammaf( x ) returns NaN if x < 0 and x is an integer.

   - tgammaf( _−∞_ ) returns NaN.

   - tgammaf( + _∞_ ) returns + _∞_ .

   - tgammaf(NaN) returns NaN.

- __device__ float **truncf** ( float x )

Truncate input argument to the integral part.

Round x to the nearest integer value that does not exceed x in magnitude.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

**Chapter 6. Single Precision Mathematical Functions**

**270**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

Returns truncated integer value.

   - truncf( _±_ 0 ) returns _±_ 0 .

   - truncf( _±∞_ ) returns _±∞_ .

   - truncf(NaN) returns NaN.

- __device__ float **y0f** ( float x )

Calculate the value of the Bessel function of the second kind of order 0 for the input argument.

Calculate the value of the Bessel function of the second kind of order 0 for the input argument x , _Y_ 0( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the Bessel function of the second kind of order 0.

   - y0f( _±_ 0 ) returns _−∞_ .

   - y0f( x ) returns NaN for x < 0.

   - y0f( + _∞_ ) returns +0.

   - y0f(NaN) returns NaN.

- __device__ float **y1f** ( float x )

Calculate the value of the Bessel function of the second kind of order 1 for the input argument. Calculate the value of the Bessel function of the second kind of order 1 for the input argument x , _Y_ 1( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the Bessel function of the second kind of order 1.

   - y1f( _±_ 0 ) returns _−∞_ .

   - y1f( x ) returns NaN for x < 0.

   - y1f( + _∞_ ) returns +0.

   - y1f(NaN) returns NaN.

- __device__ float **ynf** ( int n, float x )

Calculate the value of the Bessel function of the second kind of order n for the input argument.

Calculate the value of the Bessel function of the second kind of order n for the input argument x , _Yn_ ( _x_ ) .

**6.1. Functions**

**271**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Single-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the Bessel function of the second kind of order n .

- ynf( n , x ) returns NaN for n < 0.

- ynf( n , _±_ 0 ) returns _−∞_ .

- ynf( n , x ) returns NaN for x < 0.

- ynf( n , + _∞_ ) returns +0.

- ynf( n , NaN) returns NaN.

**Chapter 6. Single Precision Mathematical Functions**

**272**
