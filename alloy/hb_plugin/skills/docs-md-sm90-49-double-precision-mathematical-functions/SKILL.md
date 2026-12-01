---
name: docs-md-sm90-49-double-precision-mathematical-functions
description: "CUDA Math API: Double Precision Mathematical Functions (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA Math API: Double Precision Mathematical Functions while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 8. Double Precision Mathematical Functions

This section describes double precision mathematical functions.

To use these functions, you do not need to include any additional header file in your program.

### **Functions**

- **__device__ double** **_acos_ (double x)**

Calculate the arc cosine of the input argument.

- **__device__ double** **_acosh_ (double x)** Calculate the nonnegative inverse hyperbolic cosine of the input argument.

- **__device__ double** **_asin_ (double x)**

Calculate the arc sine of the input argument.

- **__device__ double** **_asinh_ (double x)**

Calculate the inverse hyperbolic sine of the input argument.

- **__device__ double** **_atan_ (double x)**

Calculate the arc tangent of the input argument.

- **__device__ double** **_atan2_ (double y, double x)**

Calculate the arc tangent of the ratio of first and second input arguments.

- **__device__ double** **_atanh_ (double x)**

Calculate the inverse hyperbolic tangent of the input argument.

- **__device__ double** **_cbrt_ (double x)**

Calculate the cube root of the input argument.

- **__device__ double** **_ceil_ (double x)**

Calculate ceiling of the input argument.

- **__device__ double** **_copysign_ (double x, double y)**

Create value with given magnitude, copying sign of second value.

- **__device__ double** **_cos_ (double x)**

Calculate the cosine of the input argument.

- **__device__ double** **_cosh_ (double x)**

Calculate the hyperbolic cosine of the input argument.

- **__device__ double** **_cospi_ (double x)**

Calculate the cosine of the input argument _×π_ .

**299**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ double** **_cyl_bessel_i0_ (double x)**

Calculate the value of the regular modified cylindrical Bessel function of order 0 for the input argument.

- **__device__ double** **_cyl_bessel_i1_ (double x)**

Calculate the value of the regular modified cylindrical Bessel function of order 1 for the input argument.

- **__device__ double** **_erf_ (double x)**

Calculate the error function of the input argument.

- **__device__ double** **_erfc_ (double x)**

Calculate the complementary error function of the input argument.

- **__device__ double** **_erfcinv_ (double x)**

Calculate the inverse complementary error function of the input argument.

- **__device__ double** **_erfcx_ (double x)**

Calculate the scaled complementary error function of the input argument.

- **__device__ double** **_erfinv_ (double x)**

Calculate the inverse error function of the input argument.

- **__device__ double** **_exp_ (double x)**

Calculate the base _e_ exponential of the input argument.

- **__device__ double** **_exp10_ (double x)**

Calculate the base 10 exponential of the input argument.

- **__device__ double** **_exp2_ (double x)**

Calculate the base 2 exponential of the input argument.

- **__device__ double** **_expm1_ (double x)** Calculate the base _e_ exponential of the input argument, minus 1.

- **__device__ double** **_fabs_ (double x)** Calculate the absolute value of the input argument.

- **__device__ double** **_fdim_ (double x, double y)** Compute the positive difference between x and y .

- **__device__ double** **_floor_ (double x)** Calculate the largest integer less than or equal to x .

- **__device__ double** **_fma_ (double x, double y, double z)** Compute _x × y_ + _z_ as a single operation.

- **__device__ double** **_fmax_ (double, double)**

Determine the maximum numeric value of the arguments.

- **__device__ double** **_fmin_ (double x, double y)** Determine the minimum numeric value of the arguments.

- **__device__ double** **_fmod_ (double x, double y)** Calculate the double-precision floating-point remainder of x / y .

- **__device__ double** **_frexp_ (double x, int *nptr)** Extract mantissa and exponent of a floating-point value.

- **__device__ double** **_hypot_ (double x, double y)** Calculate the square root of the sum of squares of two arguments.

- **__device__ int** **_ilogb_ (double x)**

Compute the unbiased integer exponent of the argument.

**Chapter 8. Double Precision Mathematical Functions**

**300**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ __RETURN_TYPE** **_isfinite_ (double a)** Determine whether argument is finite.

- **__device__ __RETURN_TYPE** **_isinf_ (double a)** Determine whether argument is infinite.

- **__device__ __RETURN_TYPE** **_isnan_ (double a)** Determine whether argument is a NaN.

- **__device__ double** **_j0_ (double x)**

   - Calculate the value of the Bessel function of the first kind of order 0 for the input argument.

- **__device__ double** **_j1_ (double x)**

Calculate the value of the Bessel function of the first kind of order 1 for the input argument.

- **__device__ double** **_jn_ (int n, double x)**

Calculate the value of the Bessel function of the first kind of order n for the input argument.

- **__device__ double** **_ldexp_ (double x, int exp)** Calculate the value of _x ·_ 2<sup>_exp_</sup> .

**__device__ double** **_lgamma_ (double x)** Calculate the natural logarithm of the absolute value of the gamma function of the input argument.

- **__device__ long long int** **_llrint_ (double x)** Round input to nearest integer value.

- **__device__ long long int** **_llround_ (double x)** Round to nearest integer value.

- **__device__ double** **_log_ (double x)** Calculate the base _e_ logarithm of the input argument.

- **__device__ double** **_log10_ (double x)** Calculate the base 10 logarithm of the input argument.

- **__device__ double** **_log1p_ (double x)** Calculate the value of log _e_ (1 + _x_ ) .

- **__device__ double** **_log2_ (double x)**

   - Calculate the base 2 logarithm of the input argument.

- **__device__ double** **_logb_ (double x)**

Calculate the floating-point representation of the exponent of the input argument.

- **__device__ long int** **_lrint_ (double x)** Round input to nearest integer value.

- **__device__ long int** **_lround_ (double x)** Round to nearest integer value.

- **__device__ double** **_max_ (const float a, const double b)** Calculate the maximum value of the input float and double arguments.

- **__device__ double** **_max_ (const double a, const float b)** Calculate the maximum value of the input double and float arguments.

- **__device__ double** **_max_ (const double a, const double b)** Calculate the maximum value of the input double arguments.

- **__device__ double** **_min_ (const float a, const double b)**

Calculate the minimum value of the input float and double arguments.

**301**

### **CUDA Math API Reference Manual, Release 13.5**

- **__device__ double** **_min_ (const double a, const double b)**

Calculate the minimum value of the input double arguments.

- **__device__ double** **_min_ (const double a, const float b)**

Calculate the minimum value of the input double and float arguments.

- **__device__ double** **_modf_ (double x, double *iptr)**

Break down the input argument into fractional and integral parts.

- **__device__ double** **_nan_ (const char *tagp)** Returns "Not a Number" value.

- **__device__ double** **_nearbyint_ (double x)**

Round the input argument to the nearest integer.

**__device__ double** **_nextafter_ (double x, double y)** Return next representable double-precision floating-point value after argument x in the direction of y .

- **__device__ double** **_norm_ (int dim, double const *p)**

Calculate the square root of the sum of squares of any number of coordinates.

- **__device__ double** **_norm3d_ (double a, double b, double c)**

Calculate the square root of the sum of squares of three coordinates of the argument.

- **__device__ double** **_norm4d_ (double a, double b, double c, double d)** Calculate the square root of the sum of squares of four coordinates of the argument.

- **__device__ double** **_normcdf_ (double x)** Calculate the standard normal cumulative distribution function.

- **__device__ double** **_normcdfinv_ (double x)**

   - Calculate the inverse of the standard normal cumulative distribution function.

- **__device__ double** **_pow_ (double x, double y)**

Calculate the value of first argument to the power of second argument.

- **__device__ double** **_rcbrt_ (double x)** Calculate reciprocal cube root function.

- **__device__ double** **_remainder_ (double x, double y)** Compute double-precision floating-point remainder.

- **__device__ double** **_remquo_ (double x, double y, int *quo)** Compute double-precision floating-point remainder and part of quotient.

- **__device__ double** **_rhypot_ (double x, double y)** Calculate one over the square root of the sum of squares of two arguments.

- **__device__ double** **_rint_ (double x)** Round to nearest integer value in floating-point.

- **__device__ double** **_rnorm_ (int dim, double const *p)**

   - Calculate the reciprocal of square root of the sum of squares of any number of coordinates.

- **__device__ double** **_rnorm3d_ (double a, double b, double c)** Calculate one over the square root of the sum of squares of three coordinates.

- **__device__ double** **_rnorm4d_ (double a, double b, double c, double d)** Calculate one over the square root of the sum of squares of four coordinates.

- **__device__ double** **_round_ (double x)**

Round to nearest integer value in floating-point.

**Chapter 8. Double Precision Mathematical Functions**

**302**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ double** **_rsqrt_ (double x)**

Calculate the reciprocal of the square root of the input argument.

- **__device__ double** **_scalbln_ (double x, long int n)** Scale floating-point input by integer power of two.

- **__device__ double** **_scalbn_ (double x, int n)** Scale floating-point input by integer power of two.

- **__device__ __RETURN_TYPE** **_signbit_ (double a)** Return the sign bit of the input.

- **__device__ double** **_sin_ (double x)**

Calculate the sine of the input argument.

- **__device__ void** **_sincos_ (double x, double *sptr, double *cptr)** Calculate the sine and cosine of the first input argument.

- **__device__ void** **_sincospi_ (double x, double *sptr, double *cptr)** Calculate the sine and cosine of the first input argument _×π_ .

- **__device__ double** **_sinh_ (double x)**

Calculate the hyperbolic sine of the input argument.

- **__device__ double** **_sinpi_ (double x)** Calculate the sine of the input argument _×π_ .

- **__device__ double** **_sqrt_ (double x)** Calculate the square root of the input argument.

- **__device__ double** **_tan_ (double x)**

Calculate the tangent of the input argument.

- **__device__ double** **_tanh_ (double x)**

Calculate the hyperbolic tangent of the input argument.

- **__device__ double** **_tgamma_ (double x)** Calculate the gamma function of the input argument.

- **__device__ double** **_trunc_ (double x)** Truncate input argument to the integral part.

- **__device__ double** **_y0_ (double x)**

   - Calculate the value of the Bessel function of the second kind of order 0 for the input argument.

- **__device__ double** **_y1_ (double x)**

Calculate the value of the Bessel function of the second kind of order 1 for the input argument.

- **__device__ double** **_yn_ (int n, double x)**

Calculate the value of the Bessel function of the second kind of order n for the input argument.

**303**

**CUDA Math API Reference Manual, Release 13.5**

## 8.1. Functions

__device__ double **acos** ( double x )

Calculate the arc cosine of the input argument.

Calculate the principal value of the arc cosine of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Result will be in radians, in the interval [0, _π_ ] for x inside [-1, +1].

- acos(1) returns +0.

- acos( x ) returns NaN for x outside [-1, +1].

- acos(NaN) returns NaN.

### __device__ double **acosh** ( double x )

Calculate the nonnegative inverse hyperbolic cosine of the input argument.

Calculate the nonnegative inverse hyperbolic cosine of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Result will be in the interval [0, + _∞_ ].

   - acosh(1) returns 0.

   - acosh( x ) returns NaN for x in the interval [ _−∞_ , 1).

   - acosh( + _∞_ ) returns + _∞_ .

   - acosh(NaN) returns NaN.

- __device__ double **asin** ( double x )

Calculate the arc sine of the input argument.

Calculate the principal value of the arc sine of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Result will be in radians, in the interval [- _π_ /2, + _π_ /2] for x inside [-1, +1].

- asin( _±_ 0 ) returns _±_ 0 .

- asin( x ) returns NaN for x outside [-1, +1].

- asin(NaN) returns NaN.

**Chapter 8. Double Precision Mathematical Functions**

**304**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ double **asinh** ( double x )

Calculate the inverse hyperbolic sine of the input argument.

Calculate the inverse hyperbolic sine of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - asinh( _±_ 0 ) returns _±_ 0 .

   - asinh( _±∞_ ) returns _±∞_ .

   - asinh(NaN) returns NaN.

- __device__ double **atan** ( double x )

Calculate the arc tangent of the input argument.

Calculate the principal value of the arc tangent of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Result will be in radians, in the interval [- _π_ /2, + _π_ /2].

   - atan( _±_ 0 ) returns _±_ 0 .

   - atan( _±∞_ ) returns _±π_ /2.

   - atan(NaN) returns NaN.

- __device__ double **atan2** ( double y, double x )

Calculate the arc tangent of the ratio of first and second input arguments.

Calculate the principal value of the arc tangent of the ratio of first and second input arguments y / x . The quadrant of the result is determined by the signs of inputs y and x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Result will be in radians, in the interval [- _π_ , + _π_ ].

- atan2( _±_ 0 , -0) returns _±π_ .

- atan2( _±_ 0 , +0) returns _±_ 0 .

- atan2( _±_ 0 , x ) returns _±π_ for x < 0.

- atan2( _±_ 0 , x ) returns _±_ 0 for x > 0.

- atan2( y , _±_ 0 ) returns _−π_ /2 for y < 0.

**8.1. Functions**

**305**

**CUDA Math API Reference Manual, Release 13.5**

- atan2( y , _±_ 0 ) returns _π_ /2 for y > 0.

- atan2( _±y_ , _−∞_ ) returns _±π_ for finite y > 0.

- atan2( _±y_ , + _∞_ ) returns _±_ 0 for finite y > 0.

- atan2( _±∞_ , x ) returns _±π_ /2 for finite x .

- atan2( _±∞_ , _−∞_ ) returns _±_ 3 _π_ /4.

- atan2( _±∞_ , + _∞_ ) returns _±π_ /4.

- If either argument is NaN, NaN is returned.

### __device__ double **atanh** ( double x )

Calculate the inverse hyperbolic tangent of the input argument.

Calculate the inverse hyperbolic tangent of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - atanh( _±_ 0 ) returns _±_ 0 .

   - atanh( _±_ 1 ) returns _±∞_ .

   - atanh( x ) returns NaN for x outside interval [-1, 1].

   - atanh(NaN) returns NaN.

- __device__ double **cbrt** ( double x )

Calculate the cube root of the input argument.

Calculate the cube root of x , _x_<sup>1/3</sup> .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns _x_<sup>1/3</sup> .

- cbrt( _±_ 0 ) returns _±_ 0 .

- cbrt( _±∞_ ) returns _±∞_ .

- cbrt(NaN) returns NaN.

__device__ double **ceil** ( double x )

Calculate ceiling of the input argument.

Compute the smallest integer value not less than x .

### **Returns**

Returns _⌈x⌉_ expressed as a floating-point number.

▶ ceil( _±_ 0 ) returns _±_ 0 .

**Chapter 8. Double Precision Mathematical Functions**

**306**

**CUDA Math API Reference Manual, Release 13.5**

   - ceil( _±∞_ ) returns _±∞_ .

   - ceil(NaN) returns NaN.

- __device__ double **copysign** ( double x, double y )

Create value with given magnitude, copying sign of second value.

Create a floating-point value with the magnitude x and the sign of y .

### **Returns**

   - a value with the magnitude of x and the sign of y .

   - copysign(NaN, y ) returns a NaN with the sign of y .

- __device__ double **cos** ( double x )

Calculate the cosine of the input argument.

Calculate the cosine of the input argument x (measured in radians).

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - cos( _±_ 0 ) returns 1.

   - cos( _±∞_ ) returns NaN.

   - cos(NaN) returns NaN.

- __device__ double **cosh** ( double x )

Calculate the hyperbolic cosine of the input argument.

Calculate the hyperbolic cosine of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - cosh( _±_ 0 ) returns 1.

   - cosh( _±∞_ ) returns + _∞_ .

   - cosh(NaN) returns NaN.

- __device__ double **cospi** ( double x )

Calculate the cosine of the input argument _×π_ .

Calculate the cosine of x _×π_ (measured in radians), where x is the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

**8.1. Functions**

**307**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

- cospi( _±_ 0 ) returns 1.

- cospi( _±∞_ ) returns NaN.

- cospi(NaN) returns NaN.

__device__ double **cyl_bessel_i0** ( double x )

Calculate the value of the regular modified cylindrical Bessel function of order 0 for the input argument.

Calculate the value of the regular modified cylindrical Bessel function of order 0 for the input argument x , _I_ 0( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the regular modified cylindrical Bessel function of order 0.

   - cyl_bessel_i0( _±_ 0 ) returns +1.

   - cyl_bessel_i0( _±∞_ ) returns + _∞_ .

   - cyl_bessel_i0(NaN) returns NaN.

- __device__ double **cyl_bessel_i1** ( double x )

Calculate the value of the regular modified cylindrical Bessel function of order 1 for the input argument.

Calculate the value of the regular modified cylindrical Bessel function of order 1 for the input argument x , _I_ 1( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the regular modified cylindrical Bessel function of order 1.

   - cyl_bessel_i1( _±_ 0 ) returns _±_ 0 .

   - cyl_bessel_i1( _±∞_ ) returns _±∞_ .

   - cyl_bessel_i1(NaN) returns NaN.

- __device__ double **erf** ( double x )

Calculate the error function of the input argument.

Calculate the value of the error function for the input argument x ,

_~~√~~_ <u>2</u> _<u>π</u>_ ∫0 _x_<sup>_e−t_2</sup><sup>_dt_.</sup>

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

**Chapter 8. Double Precision Mathematical Functions**

**308**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

   - erf( _±_ 0 ) returns _±_ 0 .

   - erf( _±∞_ ) returns _±_ 1 .

   - erf(NaN) returns NaN.

- __device__ double **erfc** ( double x )

Calculate the complementary error function of the input argument.

Calculate the complementary error function of the input argument x , 1 - erf( x ).

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - erfc( _−∞_ ) returns 2.

   - erfc( + _∞_ ) returns +0.

   - erfc(NaN) returns NaN.

- __device__ double **erfcinv** ( double x )

Calculate the inverse complementary error function of the input argument.

Calculate the inverse complementary error function erfc<sup>_−_1</sup> ( x ), of the input argument x in the interval [0, 2].

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - erfcinv( _±_ 0 ) returns + _∞_ .

   - erfcinv(2) returns _−∞_ .

   - erfcinv( x ) returns NaN for x outside [0, 2].

   - erfcinv(NaN) returns NaN.

- __device__ double **erfcx** ( double x )

Calculate the scaled complementary error function of the input argument.

Calculate the scaled complementary error function of the input argument x , _e_<sup>_x_2</sup> _·_ erfc ( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

**8.1. Functions**

**309**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

   - erfcx( _−∞_ ) returns + _∞_ .

   - erfcx( + _∞_ ) returns +0.

   - erfcx(NaN) returns NaN.

- __device__ double **erfinv** ( double x )

Calculate the inverse error function of the input argument.

Calculate the inverse error function erf<sup>_−_1</sup> ( x ), of the input argument x in the interval [-1, 1].

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - erfinv( _±_ 0 ) returns _±_ 0 .

   - erfinv(1) returns + _∞_ .

   - erfinv(-1) returns _−∞_ .

   - erfinv( x ) returns NaN for x outside [-1, +1].

   - erfinv(NaN) returns NaN.

- __device__ double **exp** ( double x )

Calculate the base _e_ exponential of the input argument.

Calculate _e_<sup>_x_</sup> , the base _e_ exponential of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - exp( _±_ 0 ) returns 1.

   - exp( _−∞_ ) returns +0.

   - exp( + _∞_ ) returns + _∞_ .

   - exp(NaN) returns NaN.

- __device__ double **exp10** ( double x )

Calculate the base 10 exponential of the input argument.

Calculate 10<sup>_x_</sup> , the base 10 exponential of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

**Chapter 8. Double Precision Mathematical Functions**

**310**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

- exp10( _±_ 0 ) returns 1.

- exp10( _−∞_ ) returns +0.

- exp10( + _∞_ ) returns + _∞_ .

- exp10(NaN) returns NaN.

__device__ double **exp2** ( double x )

Calculate the base 2 exponential of the input argument.

Calculate 2<sup>_x_</sup> , the base 2 exponential of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - exp2( _±_ 0 ) returns 1.

   - exp2( _−∞_ ) returns +0.

   - exp2( + _∞_ ) returns + _∞_ .

   - exp2(NaN) returns NaN.

- __device__ double **expm1** ( double x )

Calculate the base _e_ exponential of the input argument, minus 1.

Calculate _e_<sup>_x_</sup> -1, the base _e_ exponential of the input argument x , minus 1.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - expm1( _±_ 0 ) returns _±_ 0 .

   - expm1( _−∞_ ) returns -1.

   - expm1( + _∞_ ) returns + _∞_ .

   - expm1(NaN) returns NaN.

- __device__ double **fabs** ( double x )

Calculate the absolute value of the input argument.

Calculate the absolute value of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

**8.1. Functions**

**311**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

Returns the absolute value of the input argument.

   - fabs( _±∞_ ) returns + _∞_ .

   - fabs( _±_ 0 ) returns +0.

   - fabs(NaN) returns an unspecified NaN.

- __device__ double **fdim** ( double x, double y )

Compute the positive difference between x and y .

Compute the positive difference between x and y . The positive difference is x - y when x > y and +0 otherwise.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the positive difference between x and y .

   - fdim( x , y ) returns x - y if x > y .

   - fdim( x , y ) returns +0 if x _≤_ y .

   - If either argument is NaN, NaN is returned.

- __device__ double **floor** ( double x )

Calculate the largest integer less than or equal to x .

Calculates the largest integer value which is less than or equal to x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns _⌊x⌋_ expressed as a floating-point number.

   - floor( _±∞_ ) returns _±∞_ .

   - floor( _±_ 0 ) returns _±_ 0 .

   - floor(NaN) returns NaN.

- __device__ double **fma** ( double x, double y, double z )

Compute _x × y_ + _z_ as a single operation.

Compute the value of _x × y_ + _z_ as a single ternary operation. After computing the value to infinite precision, the value is rounded once using round-to-nearest, ties-to-even rounding mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the rounded value of _x × y_ + _z_ as a single operation.

**Chapter 8. Double Precision Mathematical Functions**

**312**

**CUDA Math API Reference Manual, Release 13.5**

- fma( _±∞_ , _±_ 0 , z ) returns NaN.

- fma( _±_ 0 , _±∞_ , z ) returns NaN.

- fma( x , y , _−∞_ ) returns NaN if _x × y_ is an exact + _∞_ .

- fma( x , y , + _∞_ ) returns NaN if _x × y_ is an exact _−∞_ .

- fma( x , y , _±_ 0 ) returns _±_ 0 if _x × y_ is exact _±_ 0 .

- fma( x , y , _∓_ 0 ) returns +0 if _x × y_ is exact _±_ 0 .

- fma( x , y , z ) returns +0 if _x × y_ + _z_ is exactly zero and _z̸_ = 0 .

- If either argument is NaN, NaN is returned.

__device__ double **fmax** ( double, double )

Determine the maximum numeric value of the arguments.

Determines the maximum numeric value of the arguments x and y . Treats NaN arguments as missing data. If one argument is a NaN and the other is legitimate numeric value, the numeric value is chosen.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the maximum numeric value of the arguments x and y .

   - If both arguments are NaN, returns NaN.

   - If one argument is NaN, returns the numeric argument.

- __device__ double **fmin** ( double x, double y )

Determine the minimum numeric value of the arguments.

Determines the minimum numeric value of the arguments x and y . Treats NaN arguments as missing data. If one argument is a NaN and the other is legitimate numeric value, the numeric value is chosen.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the minimum numeric value of the arguments x and y .

   - If both arguments are NaN, returns NaN.

   - If one argument is NaN, returns the numeric argument.

- __device__ double **fmod** ( double x, double y )

Calculate the double-precision floating-point remainder of x / y .

Calculate the double-precision floating-point remainder of x / y . The floating-point remainder of the division operation x / y calculated by this function is exactly the value x - n*y , where n is x / y with its fractional part truncated. The computed value will have the same sign as x , and its magnitude will be less than the magnitude of y .

**8.1. Functions**

**313**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - Returns the floating-point remainder of x / y .

   - fmod( _±_ 0 , y ) returns _±_ 0 if y is not zero.

   - fmod( x , _±∞_ ) returns x if x is finite.

   - fmod( x , y ) returns NaN if x is _±∞_ or y is zero.

   - If either argument is NaN, NaN is returned.

- __device__ double **frexp** ( double x, int *nptr )

Extract mantissa and exponent of a floating-point value.

Decompose the floating-point value x into a component m for the normalized fraction element and another term n for the exponent. The absolute value of m will be greater than or equal to 0.5 and less than 1.0 or it will be equal to 0; _x_ = _m ·_ 2<sup>_n_</sup> . The integer exponent n will be stored in the location to which nptr points.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the fractional component m .

   - frexp( _±_ 0 , nptr ) returns _±_ 0 and stores zero in the location pointed to by nptr .

   - frexp( _±∞_ , nptr ) returns _±∞_ and stores an unspecified value in the location to which nptr points.

   - frexp(NaN, y ) returns a NaN and stores an unspecified value in the location to which nptr points.

- __device__ double **hypot** ( double x, double y )

Calculate the square root of the sum of squares of two arguments.

Calculate the length of the hypotenuse of a right triangle whose two sides have lengths x and y without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the length of the hypotenuse ~~√~~ _x_<sup>2</sup> + _y_<sup>2</sup> .

- hypot( x , y ), hypot( y , x ), and hypot( x , -y ) are equivalent.

- hypot( x , _±_ 0 ) is equivalent to fabs( x ).

- hypot( _±∞_ , y ) returns + _∞_ , even if y is a NaN.

**Chapter 8. Double Precision Mathematical Functions**

**314**

**CUDA Math API Reference Manual, Release 13.5**

   - hypot(NaN, y ) returns NaN, when y is not _±∞_ .

- __device__ int **ilogb** ( double x )

Compute the unbiased integer exponent of the argument.

Calculates the unbiased integer exponent of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - If successful, returns the unbiased exponent of the argument.

   - ilogb( _±_ 0 ) returns INT_MIN .

   - ilogb(NaN) returns INT_MIN .

   - ilogb( _±∞_ ) returns INT_MAX .

   - Note: above behavior does not take into account FP_ILOGB0 nor FP_ILOGBNAN .

- __device__ __RETURN_TYPE **isfinite** ( double a )

Determine whether argument is finite.

Determine whether the floating-point value a is a finite value (zero, subnormal, or normal and not infinity or NaN).

### **Returns**

   - With Visual Studio 2013 host compiler: __RETURN_TYPE is ‘bool’. Returns true if and only if a is a finite value.

   - With other host compilers: __RETURN_TYPE is ‘int’. Returns a nonzero value if and only if a is a finite value.

- __device__ __RETURN_TYPE **isinf** ( double a )

Determine whether argument is infinite.

Determine whether the floating-point value a is an infinite value (positive or negative).

### **Returns**

   - With Visual Studio 2013 host compiler: Returns true if and only if a is an infinite value.

   - With other host compilers: Returns a nonzero value if and only if a is an infinite value.

- __device__ __RETURN_TYPE **isnan** ( double a )

Determine whether argument is a NaN.

Determine whether the floating-point value a is a NaN.

### **Returns**

**8.1. Functions**

**315**

**CUDA Math API Reference Manual, Release 13.5**

   - With Visual Studio 2013 host compiler: __RETURN_TYPE is ‘bool’. Returns true if and only if a is a NaN value.

   - With other host compilers: __RETURN_TYPE is ‘int’. Returns a nonzero value if and only if a is a NaN value.

- __device__ double **j0** ( double x )

Calculate the value of the Bessel function of the first kind of order 0 for the input argument.

Calculate the value of the Bessel function of the first kind of order 0 for the input argument x , _J_ 0( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the Bessel function of the first kind of order 0.

   - j0( _±∞_ ) returns +0.

   - j0(NaN) returns NaN.

- __device__ double **j1** ( double x )

Calculate the value of the Bessel function of the first kind of order 1 for the input argument.

Calculate the value of the Bessel function of the first kind of order 1 for the input argument x , _J_ 1( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the Bessel function of the first kind of order 1.

   - j1( _±_ 0 ) returns _±_ 0 .

   - j1( _±∞_ ) returns _±_ 0 .

   - j1(NaN) returns NaN.

- __device__ double **jn** ( int n, double x )

Calculate the value of the Bessel function of the first kind of order n for the input argument.

Calculate the value of the Bessel function of the first kind of order n for the input argument x , _Jn_ ( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the Bessel function of the first kind of order n .

- jn( n , NaN) returns NaN.

- jn( n , x ) returns NaN for n < 0.

**Chapter 8. Double Precision Mathematical Functions**

**316**

**CUDA Math API Reference Manual, Release 13.5**

   - jn( n , + _∞_ ) returns +0.

- __device__ double **ldexp** ( double x, int exp )

Calculate the value of _x ·_ 2<sup>_exp_</sup> .

Calculate the value of _x ·_ 2<sup>_exp_</sup> of the input arguments x and exp .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - ldexp( x , exp ) is equivalent to scalbn( x , exp ).

- __device__ double **lgamma** ( double x )

Calculate the natural logarithm of the absolute value of the gamma function of the input argument.

Calculate the natural logarithm of the absolute value of the gamma function of the input argument x , namely the value of log _e |_ Γ( _x_ ) _|_

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - lgamma(1) returns +0.

   - lgamma(2) returns +0.

   - lgamma( x ) returns + _∞_ if x _≤_ 0 and x is an integer.

   - lgamma( _−∞_ ) returns + _∞_ .

   - lgamma( + _∞_ ) returns + _∞_ .

   - lgamma(NaN) returns NaN.

- __device__ long long int **llrint** ( double x )

Round input to nearest integer value.

Round x to the nearest integer value, with halfway cases rounded to the nearest even integer value. If the result is outside the range of the return type, the behavior is undefined.

### **Returns**

Returns rounded integer value.

- __device__ long long int **llround** ( double x )

Round to nearest integer value.

Round x to the nearest integer value, with halfway cases rounded away from zero. If the result is outside the range of the return type, the behavior is undefined.

**8.1. Functions**

**317**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** This function may be slower than alternate rounding methods. See _llrint()_ .

### **Returns**

Returns rounded integer value.

__device__ double **log** ( double x )

Calculate the base _e_ logarithm of the input argument.

Calculate the base _e_ logarithm of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - log( _±_ 0 ) returns _−∞_ .

   - log(1) returns +0.

   - log( x ) returns NaN for x < 0.

   - log( + _∞_ ) returns + _∞_ .

   - log(NaN) returns NaN.

- __device__ double **log10** ( double x )

Calculate the base 10 logarithm of the input argument.

Calculate the base 10 logarithm of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

- log10( _±_ 0 ) returns _−∞_ .

- log10(1) returns +0.

- log10( x ) returns NaN for x < 0.

- log10( + _∞_ ) returns + _∞_ .

- log10(NaN) returns NaN.

__device__ double **log1p** ( double x )

Calculate the value of log _e_ (1 + _x_ ) .

Calculate the value of log _e_ (1 + _x_ ) of the input argument x .

**Chapter 8. Double Precision Mathematical Functions**

**318**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - log1p( _±_ 0 ) returns _±_ 0 .

   - log1p(-1) returns _−∞_ .

   - log1p( x ) returns NaN for x < -1.

   - log1p( + _∞_ ) returns + _∞_ .

   - log1p(NaN) returns NaN.

- __device__ double **log2** ( double x )

Calculate the base 2 logarithm of the input argument.

Calculate the base 2 logarithm of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - log2( _±_ 0 ) returns _−∞_ .

   - log2(1) returns +0.

   - log2( x ) returns NaN for x < 0.

   - log2( + _∞_ ) returns + _∞_ .

   - log2(NaN) returns NaN.

- __device__ double **logb** ( double x )

Calculate the floating-point representation of the exponent of the input argument.

Calculate the floating-point representation of the exponent of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

- logb( _±_ 0 ) returns _−∞_ .

- logb( _±∞_ ) returns + _∞_ .

- logb(NaN) returns NaN.

**8.1. Functions**

**319**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ long int **lrint** ( double x )

Round input to nearest integer value.

Round x to the nearest integer value, with halfway cases rounded to the nearest even integer value. If the result is outside the range of the return type, the behavior is undefined.

### **Returns**

Returns rounded integer value.

__device__ long int **lround** ( double x )

Round to nearest integer value.

Round x to the nearest integer value, with halfway cases rounded away from zero. If the result is outside the range of the return type, the behavior is undefined.

**Note:** This function may be slower than alternate rounding methods. See _lrint()_ .

### **Returns**

Returns rounded integer value.

- __device__ double **max** ( const float a, const double b )

Calculate the maximum value of the input float and double arguments.

Convert float argument a to double , followed by _fmax()_ .

Note, this is different from std: : specification

- __device__ double **max** ( const double a, const float b )

Calculate the maximum value of the input double and float arguments.

Convert float argument b to double , followed by _fmax()_ .

Note, this is different from std: : specification

- __device__ double **max** ( const double a, const double b )

Calculate the maximum value of the input double arguments.

Calculate the maximum value of the arguments a and b . Behavior is equivalent to _fmax()_ function.

Note, this is different from std: : specification

- __device__ double **min** ( const float a, const double b )

Calculate the minimum value of the input float and double arguments.

Convert float argument a to double , followed by _fmin()_ .

Note, this is different from std: : specification

- __device__ double **min** ( const double a, const double b )

Calculate the minimum value of the input double arguments.

Calculate the minimum value of the arguments a and b . Behavior is equivalent to _fmin()_ function.

Note, this is different from std: : specification

- __device__ double **min** ( const double a, const float b )

Calculate the minimum value of the input double and float arguments.

Convert float argument b to double , followed by _fmin()_ .

Note, this is different from std: : specification

**Chapter 8. Double Precision Mathematical Functions**

**320**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ double **modf** ( double x, double *iptr )

Break down the input argument into fractional and integral parts.

Break down the argument x into fractional and integral parts. The integral part is stored in the argument iptr . Fractional and integral parts are given the same sign as the argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - modf( _±x_ , iptr ) returns a result with the same sign as x .

   - modf( _±∞_ , iptr ) returns _±_ 0 and stores _±∞_ in the object pointed to by iptr .

   - modf(NaN, iptr ) stores a NaN in the object pointed to by iptr and returns a NaN.

- __device__ double **nan** ( const char *tagp )

Returns “Not a Number” value.

Return a representation of a quiet NaN. Argument tagp selects one of the possible representations.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - nan( tagp ) returns NaN.

- __device__ double **nearbyint** ( double x )

Round the input argument to the nearest integer.

Round argument x to an integer value in double precision floating-point format. Uses round to nearest rounding, with ties rounding to even.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

- nearbyint( _±_ 0 ) returns _±_ 0 .

- nearbyint( _±∞_ ) returns _±∞_ .

- nearbyint(NaN) returns NaN.

**8.1. Functions**

**321**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ double **nextafter** ( double x, double y )

Return next representable double-precision floating-point value after argument x in the direction of y .

Calculate the next representable double-precision floating-point value following x in the direction of y . For example, if y is greater than x , _nextafter()_ returns the smallest representable number greater than x

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - nextafter( x , y ) = y if x equals y .

   - nextafter( x , y ) = NaN if either x or y are NaN.

- __device__ double **norm** ( int dim, double const *p )

Calculate the square root of the sum of squares of any number of coordinates.

Calculate the length of a vector p, dimension of which is passed as an argument without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the length of the dim-D vector ~~√∑~~ _dimi_ =0 _−_ 1 _p_<sup>2</sup> _i_<sup>.</sup>

   - In the presence of an exactly infinite coordinate + _∞_ is returned, even if there are NaNs.

   - returns +0, when all coordinates are _±_ 0 .

   - returns NaN, when at least one of the coordinates is NaN and none are infinite.

- __device__ double **norm3d** ( double a, double b, double c )

Calculate the square root of the sum of squares of three coordinates of the argument.

Calculate the length of three dimensional vector in Euclidean space without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the length of 3D vector _~~√~~ a_<sup>2</sup> + _b_<sup>2</sup> + _c_<sup>2</sup> .

- In the presence of an exactly infinite coordinate + _∞_ is returned, even if there are NaNs.

- returns +0, when all coordinates are _±_ 0 .

**Chapter 8. Double Precision Mathematical Functions**

**322**

**CUDA Math API Reference Manual, Release 13.5**

   - returns NaN, when at least one of the coordinates is NaN and none are infinite.

- __device__ double **norm4d** ( double a, double b, double c, double d )

Calculate the square root of the sum of squares of four coordinates of the argument.

Calculate the length of four dimensional vector in Euclidean space without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the length of 4D vector

_~~√~~ a_<sup>2</sup> + _b_<sup>2</sup> + _c_<sup>2</sup> + _d_<sup>2</sup> .

   - In the presence of an exactly infinite coordinate + _∞_ is returned, even if there are NaNs.

   - returns +0, when all coordinates are _±_ 0 .

   - returns NaN, when at least one of the coordinates is NaN and none are infinite.

- __device__ double **normcdf** ( double x )

Calculate the standard normal cumulative distribution function.

Calculate the cumulative distribution function of the standard normal distribution for input argument x , Φ( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - normcdf( + _∞_ ) returns 1.

   - normcdf( _−∞_ ) returns +0.

   - normcdf(NaN) returns NaN.

- __device__ double **normcdfinv** ( double x )

Calculate the inverse of the standard normal cumulative distribution function.

Calculate the inverse of the standard normal cumulative distribution function for input argument x , Φ<sup>_−_1</sup> ( _x_ ) . The function is defined for input values in the interval (0 _,_ 1) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

- normcdfinv( _±_ 0 ) returns _−∞_ .

- normcdfinv(1) returns + _∞_ .

**8.1. Functions**

**323**

**CUDA Math API Reference Manual, Release 13.5**

- normcdfinv( x ) returns NaN if x is not in the interval [0,1].

- normcdfinv(NaN) returns NaN.

__device__ double **pow** ( double x, double y )

Calculate the value of first argument to the power of second argument.

Calculate the value of x to the power of y .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

- pow( _±_ 0 , y ) returns _±∞_ for y an odd integer less than 0.

- pow( _±_ 0 , y ) returns + _∞_ for y less than 0 and not an odd integer.

- pow( _±_ 0 , y ) returns _±_ 0 for y an odd integer greater than 0.

- pow( _±_ 0 , y ) returns +0 for y > 0 and not an odd integer.

- pow(-1, _±∞_ ) returns 1.

- pow(+1, y ) returns 1 for any y , even a NaN.

- pow( x , _±_ 0 ) returns 1 for any x , even a NaN.

- pow( x , y ) returns a NaN for finite x < 0 and finite non-integer y .

- pow( x , _−∞_ ) returns + _∞_ for _|x| <_ 1 .

- pow( x , _−∞_ ) returns +0 for _|x| >_ 1 .

- pow( x , + _∞_ ) returns +0 for _|x| <_ 1 .

- pow( x , + _∞_ ) returns + _∞_ for _|x| >_ 1 .

- pow( _−∞_ , y ) returns -0 for y an odd integer less than 0.

- pow( _−∞_ , y ) returns +0 for y < 0 and not an odd integer.

- pow( _−∞_ , y ) returns _−∞_ for y an odd integer greater than 0.

- pow( _−∞_ , y ) returns + _∞_ for y > 0 and not an odd integer.

- pow( + _∞_ , y ) returns +0 for y < 0.

- pow( + _∞_ , y ) returns + _∞_ for y > 0.

- pow( x , y ) returns NaN if either x or y or both are NaN and x _̸_ = +1 and y _̸_ = _±_ 0 .

__device__ double **rcbrt** ( double x )

Calculate reciprocal cube root function.

Calculate reciprocal cube root function of x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

**Chapter 8. Double Precision Mathematical Functions**

**324**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

   - rcbrt( _±_ 0 ) returns _±∞_ .

   - rcbrt( _±∞_ ) returns _±_ 0 .

   - rcbrt(NaN) returns NaN.

- __device__ double **remainder** ( double x, double y )

Compute double-precision floating-point remainder.

Compute double-precision floating-point remainder r of dividing x by y for nonzero y . Thus _r_ = _x − ny_ . The value n is the integer value nearest<sup>_<u>x</u>_</sup> _y_<sup>.In the case when</sup><sup>_|n −_</sup><sup>_<u>x</u>_</sup> _y_<sup>_|_=</sup> 2<sup><u>1</u>, the evennvalue</sup> is chosen.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - remainder( x , _±_ 0 ) returns NaN.

   - remainder( _±∞_ , y ) returns NaN.

   - remainder( x , _±∞_ ) returns x for finite x .

   - If either argument is NaN, NaN is returned.

- __device__ double **remquo** ( double x, double y, int *quo )

Compute double-precision floating-point remainder and part of quotient.

Compute a double-precision floating-point remainder in the same way as the _remainder()_ function. Argument quo returns part of quotient upon division of x by y . Value quo has the same sign as<sup>_<u>x</u>_</sup> _y_<sup>and may not be the exact quotient but agrees with the exact quotient in the low order</sup> 3 bits.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the remainder.

- remquo( x , _±_ 0 , quo ) returns NaN and stores an unspecified value in the location to which quo points.

- remquo( _±∞_ , y , quo ) returns NaN and stores an unspecified value in the location to which quo points.

- remquo( x , y , quo ) returns NaN and stores an unspecified value in the location to which quo points if either of x or y is NaN.

- remquo( x , _±∞_ , quo ) returns x and stores zero in the location to which quo points for finite x .

**8.1. Functions**

**325**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ double **rhypot** ( double x, double y )

Calculate one over the square root of the sum of squares of two arguments.

Calculate one over the length of the hypotenuse of a right triangle whose two sides have lengths x and y without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns one over the length of the hypotenuse

<u>1</u> _~~√~~ x_<sup>2</sup> + _y_<sup>2.</sup>

   - rhypot( x , y ), rhypot( y , x ), and rhypot( x , -y ) are equivalent.

   - rhypot( _±∞_ , y ) returns +0, even if y is a NaN.

   - rhypot( _±_ 0 _, ±_ 0 ) returns + _∞_ .

   - rhypot(NaN, y ) returns NaN, when y is not _±∞_ .

- __device__ double **rint** ( double x )

Round to nearest integer value in floating-point.

Round x to the nearest integer value in floating-point format, with halfway cases rounded to the nearest even integer value.

### **Returns**

Returns rounded integer value.

   - rint( _±_ 0 ) returns _±_ 0 .

   - rint( _±∞_ ) returns _±∞_ .

   - rint(NaN) returns NaN.

- __device__ double **rnorm** ( int dim, double const *p )

Calculate the reciprocal of square root of the sum of squares of any number of coordinates.

Calculates one over the length of vector p , dimension of which is passed as an argument, in Euclidean space without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns one over the length of the vector

<u>1</u> _~~√~~_ ~~∑~~ _dimi_ =0 _−_ 1 _p_<sup>2</sup> _i_ .

- In the presence of an exactly infinite coordinate +0 is returned, even if there are NaNs.

- returns + _∞_ , when all coordinates are _±_ 0 .

- returns NaN, when at least one of the coordinates is NaN and none are infinite.

**Chapter 8. Double Precision Mathematical Functions**

**326**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ double **rnorm3d** ( double a, double b, double c )

Calculate one over the square root of the sum of squares of three coordinates.

Calculate one over the length of three dimensional vector in Euclidean space without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns one over the length of the 3D vector

<u>1</u> _~~√~~ a_<sup>2</sup> + _b_<sup>2</sup> + _c_<sup>2.</sup>

   - In the presence of an exactly infinite coordinate +0 is returned, even if there are NaNs.

   - returns + _∞_ , when all coordinates are _±_ 0 .

   - returns NaN, when at least one of the coordinates is NaN and none are infinite.

- __device__ double **rnorm4d** ( double a, double b, double c, double d )

Calculate one over the square root of the sum of squares of four coordinates.

Calculate one over the length of four dimensional vector in Euclidean space without undue overflow or underflow.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns one over the length of the 4D vector

<u>1</u> _~~√~~ a_<sup>2</sup> + _b_<sup>2</sup> + _c_<sup>2</sup> + _d_<sup>2.</sup>

   - In the presence of an exactly infinite coordinate +0 is returned, even if there are NaNs.

   - returns + _∞_ , when all coordinates are _±_ 0 .

   - returns NaN, when at least one of the coordinates is NaN and none are infinite.

- __device__ double **round** ( double x )

Round to nearest integer value in floating-point.

Round x to the nearest integer value in floating-point format, with halfway cases rounded away from zero.

**Note:** This function may be slower than alternate rounding methods. See _rint()_ .

### **Returns**

Returns rounded integer value.

- round( _±_ 0 ) returns _±_ 0 .

- round( _±∞_ ) returns _±∞_ .

- round(NaN) returns NaN.

**8.1. Functions**

**327**

**CUDA Math API Reference Manual, Release 13.5**

__device__ double **rsqrt** ( double x )

Calculate the reciprocal of the square root of the input argument.

Calculate the reciprocal of the nonnegative square root of x , 1/<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns 1/<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

- rsqrt( + _∞_ ) returns +0.

- ▶ rsqrt( _±_ 0 ) returns _±∞_ .

- rsqrt( x ) returns NaN if x is less than 0.

- rsqrt(NaN) returns NaN.

__device__ double **scalbln** ( double x, long int n )

Scale floating-point input by integer power of two.

Scale x by 2<sup>_n_</sup> by efficient manipulation of the floating-point exponent.

### **Returns**

Returns x * 2<sup>_n_</sup> . ▶ scalbln( _±_ 0 , n ) returns _±_ 0 . ▶ scalbln( x , 0) returns x .

- scalbln( _±∞_ , n ) returns _±∞_ .

- scalbln(NaN, n ) returns NaN.

__device__ double **scalbn** ( double x, int n )

Scale floating-point input by integer power of two.

Scale x by 2<sup>_n_</sup> by efficient manipulation of the floating-point exponent.

### **Returns**

Returns x * 2<sup>_n_</sup> .

▶ scalbn( _±_ 0 , n ) returns _±_ 0 . ▶ scalbn( x , 0) returns x .

- scalbn( _±∞_ , n ) returns _±∞_ .

- scalbn(NaN, n ) returns NaN.

__device__ __RETURN_TYPE **signbit** ( double a )

Return the sign bit of the input.

Determine whether the floating-point value a is negative.

### **Returns**

Reports the sign bit of all values including infinities, zeros, and NaNs.

- With Visual Studio 2013 host compiler: __RETURN_TYPE is ‘bool’. Returns true if and only if a is negative.

**Chapter 8. Double Precision Mathematical Functions**

**328**

**CUDA Math API Reference Manual, Release 13.5**

   - With other host compilers: __RETURN_TYPE is ‘int’. Returns a nonzero value if and only if a is negative.

- __device__ double **sin** ( double x )

Calculate the sine of the input argument.

Calculate the sine of the input argument x (measured in radians).

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - sin( _±_ 0 ) returns _±_ 0 .

   - sin( _±∞_ ) returns NaN.

   - sin(NaN) returns NaN.

- __device__ void **sincos** ( double x, double *sptr, double *cptr )

Calculate the sine and cosine of the first input argument.

Calculate the sine and cosine of the first input argument x (measured in radians). The results for sine and cosine are written into the second argument, sptr , and, respectively, third argument, cptr .

### **See also:**

_sin()_ and _cos()_ .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

- __device__ void **sincospi** ( double x, double *sptr, double *cptr )

Calculate the sine and cosine of the first input argument _×π_ .

Calculate the sine and cosine of the first input argument, x (measured in radians), _×π_ . The results for sine and cosine are written into the second argument, sptr , and, respectively, third argument, cptr .

### **See also:**

_sinpi()_ and _cospi()_ .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

- __device__ double **sinh** ( double x )

Calculate the hyperbolic sine of the input argument.

Calculate the hyperbolic sine of the input argument x .

**8.1. Functions**

**329**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - sinh( _±_ 0 ) returns _±_ 0 .

   - sinh( _±∞_ ) returns _±∞_ .

   - sinh(NaN) returns NaN.

- __device__ double **sinpi** ( double x )

Calculate the sine of the input argument _×π_ .

Calculate the sine of x _×π_ (measured in radians), where x is the input argument.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - sinpi( _±_ 0 ) returns _±_ 0 .

   - sinpi( _±∞_ ) returns NaN.

   - sinpi(NaN) returns NaN.

- __device__ double **sqrt** ( double x )

Calculate the square root of the input argument.

Calculate the nonnegative square root of x ,<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

   - sqrt( _±_ 0 ) returns _±_ 0 .

   - sqrt( + _∞_ ) returns + _∞_ .

   - sqrt( x ) returns NaN if x is less than 0.

   - sqrt(NaN) returns NaN.

- __device__ double **tan** ( double x )

Calculate the tangent of the input argument.

Calculate the tangent of the input argument x (measured in radians).

**Chapter 8. Double Precision Mathematical Functions**

**330**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - tan( _±_ 0 ) returns _±_ 0 .

   - tan( _±∞_ ) returns NaN.

   - tan(NaN) returns NaN.

- __device__ double **tanh** ( double x )

Calculate the hyperbolic tangent of the input argument.

Calculate the hyperbolic tangent of the input argument x .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - tanh( _±_ 0 ) returns _±_ 0 .

   - tanh( _±∞_ ) returns _±_ 1 .

   - tanh(NaN) returns NaN.

- __device__ double **tgamma** ( double x )

Calculate the gamma function of the input argument.

Calculate the gamma function of the input argument x , namely the value of Γ( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

   - tgamma( _±_ 0 ) returns _±∞_ .

   - tgamma( x ) returns NaN if x < 0 and x is an integer.

   - tgamma( _−∞_ ) returns NaN.

   - tgamma( + _∞_ ) returns + _∞_ .

   - tgamma(NaN) returns NaN.

- __device__ double **trunc** ( double x )

Truncate input argument to the integral part.

Round x to the nearest integer value that does not exceed x in magnitude.

**8.1. Functions**

**331**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns truncated integer value.

   - trunc( _±_ 0 ) returns _±_ 0 .

   - trunc( _±∞_ ) returns _±∞_ .

   - trunc(NaN) returns NaN.

- __device__ double **y0** ( double x )

Calculate the value of the Bessel function of the second kind of order 0 for the input argument.

Calculate the value of the Bessel function of the second kind of order 0 for the input argument x , _Y_ 0( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the Bessel function of the second kind of order 0.

   - y0( _±_ 0 ) returns _−∞_ .

   - y0( x ) returns NaN for x < 0.

   - y0( + _∞_ ) returns +0.

   - y0(NaN) returns NaN.

- __device__ double **y1** ( double x )

Calculate the value of the Bessel function of the second kind of order 1 for the input argument.

Calculate the value of the Bessel function of the second kind of order 1 for the input argument x , _Y_ 1( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the Bessel function of the second kind of order 1.

- y1( _±_ 0 ) returns _−∞_ .

- y1( x ) returns NaN for x < 0.

- y1( + _∞_ ) returns +0.

- y1(NaN) returns NaN.

**Chapter 8. Double Precision Mathematical Functions**

**332**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ double **yn** ( int n, double x )

Calculate the value of the Bessel function of the second kind of order n for the input argument. Calculate the value of the Bessel function of the second kind of order n for the input argument x , _Yn_ ( _x_ ) .

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Double-Precision Floating-Point Functions section.

### **Returns**

Returns the value of the Bessel function of the second kind of order n .

- yn( n , x ) returns NaN for n < 0.

- yn( n , _±_ 0 ) returns _−∞_ .

- yn( n , x ) returns NaN for x < 0.

- yn( n , + _∞_ ) returns +0.

- yn( n , NaN) returns NaN.

**8.1. Functions**

**333**

**CUDA Math API Reference Manual, Release 13.5**

**Chapter 8. Double Precision Mathematical Functions**

**334**
