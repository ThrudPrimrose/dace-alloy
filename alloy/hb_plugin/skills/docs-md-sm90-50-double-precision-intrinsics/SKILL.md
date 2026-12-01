---
name: docs-md-sm90-50-double-precision-intrinsics
description: "CUDA Math API: Double Precision Intrinsics (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA Math API: Double Precision Intrinsics while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 9. Double Precision Intrinsics

This section describes double precision intrinsic functions that are only supported in device code. To use these functions, you do not need to include any additional header file in your program.

### **Functions**

- **__device__ double** **___dadd_rd_ (double x, double y)** Add two floating-point values in round-down mode.

- **__device__ double** **___dadd_rn_ (double x, double y)** Add two floating-point values in round-to-nearest-even mode.

- **__device__ double** **___dadd_ru_ (double x, double y)** Add two floating-point values in round-up mode.

- **__device__ double** **___dadd_rz_ (double x, double y)** Add two floating-point values in round-towards-zero mode.

- **__device__ double** **___ddiv_rd_ (double x, double y)** Divide two floating-point values in round-down mode.

- **__device__ double** **___ddiv_rn_ (double x, double y)** Divide two floating-point values in round-to-nearest-even mode.

- **__device__ double** **___ddiv_ru_ (double x, double y)** Divide two floating-point values in round-up mode.

- **__device__ double** **___ddiv_rz_ (double x, double y)** Divide two floating-point values in round-towards-zero mode.

- **__device__ double** **___dmul_rd_ (double x, double y)** Multiply two floating-point values in round-down mode.

- **__device__ double** **___dmul_rn_ (double x, double y)** Multiply two floating-point values in round-to-nearest-even mode.

- **__device__ double** **___dmul_ru_ (double x, double y)** Multiply two floating-point values in round-up mode.

- **__device__ double** **___dmul_rz_ (double x, double y)** Multiply two floating-point values in round-towards-zero mode.

- **__device__ double** **___drcp_rd_ (double x)** Compute _x_<sup><u>1</u>in round-down mode.</sup>

- **__device__ double** **___drcp_rn_ (double x)** Compute _x_<sup><u>1</u>in round-to-nearest-even mode.</sup>

**335**

**CUDA Math API Reference Manual, Release 13.5**

- **__device__ double** **___drcp_ru_ (double x)** Compute _x_<sup><u>1</u>in round-up mode.</sup>

- **__device__ double** **___drcp_rz_ (double x)** Compute _x_<sup><u>1</u>in round-towards-zero mode.</sup>

- **__device__ double** **___dsqrt_rd_ (double x)** Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-down mode.

- **__device__ double** **___dsqrt_rn_ (double x)** Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-to-nearest-even mode.

- **__device__ double** **___dsqrt_ru_ (double x)** Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-up mode.

- **__device__ double** **___dsqrt_rz_ (double x)** Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-towards-zero mode.

- **__device__ double** **___dsub_rd_ (double x, double y)** Subtract two floating-point values in round-down mode.

- **__device__ double** **___dsub_rn_ (double x, double y)** Subtract two floating-point values in round-to-nearest-even mode.

- **__device__ double** **___dsub_ru_ (double x, double y)** Subtract two floating-point values in round-up mode.

- **__device__ double** **___dsub_rz_ (double x, double y)** Subtract two floating-point values in round-towards-zero mode.

- **__device__ double** **___fma_rd_ (double x, double y, double z)** Compute _x × y_ + _z_ as a single operation in round-down mode.

- **__device__ double** **___fma_rn_ (double x, double y, double z)** Compute _x × y_ + _z_ as a single operation in round-to-nearest-even mode.

- **__device__ double** **___fma_ru_ (double x, double y, double z)** Compute _x × y_ + _z_ as a single operation in round-up mode.

- **__device__ double** **___fma_rz_ (double x, double y, double z)** Compute _x × y_ + _z_ as a single operation in round-towards-zero mode.

## 9.1. Functions

- __device__ double **__dadd_rd** ( double x, double y )

Add two floating-point values in round-down mode.

Adds two floating-point values x and y in round-down (to negative infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

**Chapter 9. Double Precision Intrinsics**

**336**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

Returns x + y .

- __dadd_rd( x , y ) is equivalent to __dadd_rd( y , x ).

- __dadd_rd( x , _±∞_ ) returns _±∞_ for finite x .

- __dadd_rd( _±∞_ , _±∞_ ) returns _±∞_ .

- __dadd_rd( _±∞_ , _∓∞_ ) returns NaN.

- __dadd_rd( _±_ 0 , _±_ 0 ) returns _±_ 0 .

- __dadd_rd( x , -x ) returns _−_ 0 for finite x , including _±_ 0 .

- If either argument is NaN, NaN is returned.

__device__ double **__dadd_rn** ( double x, double y )

Add two floating-point values in round-to-nearest-even mode.

Adds two floating-point values x and y in round-to-nearest-even mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x + y .

   - __dadd_rn( x , y ) is equivalent to __dadd_rn( y , x ).

   - __dadd_rn( x , _±∞_ ) returns _±∞_ for finite x .

   - __dadd_rn( _±∞_ , _±∞_ ) returns _±∞_ .

   - __dadd_rn( _±∞_ , _∓∞_ ) returns NaN.

   - __dadd_rn( _±_ 0 , _±_ 0 ) returns _±_ 0 .

   - __dadd_rn( x , -x ) returns +0 for finite x , including _±_ 0 .

   - If either argument is NaN, NaN is returned.

- __device__ double **__dadd_ru** ( double x, double y )

Add two floating-point values in round-up mode.

Adds two floating-point values x and y in round-up (to positive infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

**9.1. Functions**

**337**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

Returns x + y .

- __dadd_ru( x , y ) is equivalent to __dadd_ru( y , x ).

- __dadd_ru( x , _±∞_ ) returns _±∞_ for finite x .

- __dadd_ru( _±∞_ , _±∞_ ) returns _±∞_ .

- __dadd_ru( _±∞_ , _∓∞_ ) returns NaN.

- __dadd_ru( _±_ 0 , _±_ 0 ) returns _±_ 0 .

- __dadd_ru( x , -x ) returns +0 for finite x , including _±_ 0 .

- If either argument is NaN, NaN is returned.

__device__ double **__dadd_rz** ( double x, double y )

Add two floating-point values in round-towards-zero mode.

Adds two floating-point values x and y in round-towards-zero mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x + y .

   - __dadd_rz( x , y ) is equivalent to __dadd_rz( y , x ).

   - __dadd_rz( x , _±∞_ ) returns _±∞_ for finite x .

   - __dadd_rz( _±∞_ , _±∞_ ) returns _±∞_ .

   - __dadd_rz( _±∞_ , _∓∞_ ) returns NaN.

   - __dadd_rz( _±_ 0 , _±_ 0 ) returns _±_ 0 .

   - __dadd_rz( x , -x ) returns +0 for finite x , including _±_ 0 .

   - If either argument is NaN, NaN is returned.

- __device__ double **__ddiv_rd** ( double x, double y )

Divide two floating-point values in round-down mode.

Divides two floating-point values x by y in round-down (to negative infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Requires compute capability >= 2.0.

**Chapter 9. Double Precision Intrinsics**

**338**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

Returns x / y .

   - sign of the quotient x / y is XOR of the signs of x and y when neither inputs nor result are NaN.

   - __ddiv_rd( _±_ 0 , _±_ 0 ) returns NaN.

   - __ddiv_rd( _±∞_ , _±∞_ ) returns NaN.

   - __ddiv_rd( x , _±∞_ ) returns 0 of appropriate sign for finite x .

   - __ddiv_rd( _±∞_ , y ) returns _∞_ of appropriate sign for finite y .

   - __ddiv_rd( x , _±_ 0 ) returns _∞_ of appropriate sign for x _̸_ = 0 .

   - __ddiv_rd( _±_ 0 , y ) returns 0 of appropriate sign for y _̸_ = 0 .

   - If either argument is NaN, NaN is returned.

- __device__ double **__ddiv_rn** ( double x, double y )

Divide two floating-point values in round-to-nearest-even mode.

Divides two floating-point values x by y in round-to-nearest-even mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Requires compute capability >= 2.0.

### **Returns**

Returns x / y .

   - sign of the quotient x / y is XOR of the signs of x and y when neither inputs nor result are NaN.

   - __ddiv_rn( _±_ 0 , _±_ 0 ) returns NaN.

   - __ddiv_rn( _±∞_ , _±∞_ ) returns NaN.

   - __ddiv_rn( x , _±∞_ ) returns 0 of appropriate sign for finite x .

   - __ddiv_rn( _±∞_ , y ) returns _∞_ of appropriate sign for finite y .

   - __ddiv_rn( x , _±_ 0 ) returns _∞_ of appropriate sign for x _̸_ = 0 .

   - __ddiv_rn( _±_ 0 , y ) returns 0 of appropriate sign for y _̸_ = 0 .

   - If either argument is NaN, NaN is returned.

- __device__ double **__ddiv_ru** ( double x, double y )

Divide two floating-point values in round-up mode.

Divides two floating-point values x by y in round-up (to positive infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**9.1. Functions**

**339**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** Requires compute capability >= 2.0.

### **Returns**

Returns x / y .

   - sign of the quotient x / y is XOR of the signs of x and y when neither inputs nor result are NaN.

   - __ddiv_ru( _±_ 0 , _±_ 0 ) returns NaN.

   - __ddiv_ru( _±∞_ , _±∞_ ) returns NaN.

   - __ddiv_ru( x , _±∞_ ) returns 0 of appropriate sign for finite x .

   - __ddiv_ru( _±∞_ , y ) returns _∞_ of appropriate sign for finite y .

   - __ddiv_ru( x , _±_ 0 ) returns _∞_ of appropriate sign for x _̸_ = 0 .

   - __ddiv_ru( _±_ 0 , y ) returns 0 of appropriate sign for y _̸_ = 0 .

   - If either argument is NaN, NaN is returned.

- __device__ double **__ddiv_rz** ( double x, double y )

Divide two floating-point values in round-towards-zero mode.

Divides two floating-point values x by y in round-towards-zero mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Requires compute capability >= 2.0.

### **Returns**

Returns x / y .

   - sign of the quotient x / y is XOR of the signs of x and y when neither inputs nor result are NaN.

   - __ddiv_rz( _±_ 0 , _±_ 0 ) returns NaN.

   - __ddiv_rz( _±∞_ , _±∞_ ) returns NaN.

   - __ddiv_rz( x , _±∞_ ) returns 0 of appropriate sign for finite x .

   - __ddiv_rz( _±∞_ , y ) returns _∞_ of appropriate sign for finite y .

   - __ddiv_rz( x , _±_ 0 ) returns _∞_ of appropriate sign for x _̸_ = 0 .

   - __ddiv_rz( _±_ 0 , y ) returns 0 of appropriate sign for y _̸_ = 0 .

   - If either argument is NaN, NaN is returned.

- __device__ double **__dmul_rd** ( double x, double y )

Multiply two floating-point values in round-down mode.

Multiplies two floating-point values x and y in round-down (to negative infinity) mode.

**Chapter 9. Double Precision Intrinsics**

**340**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x * y .

- sign of the product x * y is XOR of the signs of x and y when neither inputs nor result are NaN.

- __dmul_rd( x , y ) is equivalent to __dmul_rd( y , x ).

- __dmul_rd( x , _±∞_ ) returns _∞_ of appropriate sign for x _̸_ = 0 .

- __dmul_rd( _±_ 0 , _±∞_ ) returns NaN.

- __dmul_rd( _±_ 0 , y ) returns 0 of appropriate sign for finite y .

- If either argument is NaN, NaN is returned.

__device__ double **__dmul_rn** ( double x, double y )

Multiply two floating-point values in round-to-nearest-even mode.

Multiplies two floating-point values x and y in round-to-nearest-even mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x * y .

- sign of the product x * y is XOR of the signs of x and y when neither inputs nor result are NaN.

- __dmul_rn( x , y ) is equivalent to __dmul_rn( y , x ).

- __dmul_rn( x , _±∞_ ) returns _∞_ of appropriate sign for x _̸_ = 0 .

- __dmul_rn( _±_ 0 , _±∞_ ) returns NaN.

- __dmul_rn( _±_ 0 , y ) returns 0 of appropriate sign for finite y .

- If either argument is NaN, NaN is returned.

__device__ double **__dmul_ru** ( double x, double y )

Multiply two floating-point values in round-up mode.

Multiplies two floating-point values x and y in round-up (to positive infinity) mode.

**9.1. Functions**

**341**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x * y .

   - sign of the product x * y is XOR of the signs of x and y when neither inputs nor result are NaN.

   - __dmul_ru( x , y ) is equivalent to __dmul_ru( y , x ).

   - __dmul_ru( x , _±∞_ ) returns _∞_ of appropriate sign for x _̸_ = 0 .

   - __dmul_ru( _±_ 0 , _±∞_ ) returns NaN.

   - __dmul_ru( _±_ 0 , y ) returns 0 of appropriate sign for finite y .

   - If either argument is NaN, NaN is returned.

- __device__ double **__dmul_rz** ( double x, double y )

Multiply two floating-point values in round-towards-zero mode.

Multiplies two floating-point values x and y in round-towards-zero mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x * y .

   - sign of the product x * y is XOR of the signs of x and y when neither inputs nor result are NaN.

   - __dmul_rz( x , y ) is equivalent to __dmul_rz( y , x ).

   - __dmul_rz( x , _±∞_ ) returns _∞_ of appropriate sign for x _̸_ = 0 .

   - __dmul_rz( _±_ 0 , _±∞_ ) returns NaN.

   - __dmul_rz( _±_ 0 , y ) returns 0 of appropriate sign for finite y .

   - If either argument is NaN, NaN is returned.

- __device__ double **__drcp_rd** ( double x )

Compute _x_<sup><u>1</u>in round-down mode.</sup>

Compute the reciprocal of x in round-down (to negative infinity) mode.

**Chapter 9. Double Precision Intrinsics**

**342**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Requires compute capability >= 2.0.

### **Returns**

Returns<sup><u>1</u></sup> _x_<sup>.</sup>

__device__ double **__drcp_rn** ( double x )

Compute _x_<sup><u>1</u>in round-to-nearest-even mode.</sup>

Compute the reciprocal of x in round-to-nearest-even mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Requires compute capability >= 2.0.

### **Returns**

Returns<sup><u>1</u></sup> _x_<sup>.</sup>

__device__ double **__drcp_ru** ( double x )

Compute _x_<sup><u>1</u>in round-up mode.</sup>

Compute the reciprocal of x in round-up (to positive infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Requires compute capability >= 2.0.

### **Returns**

Returns<sup><u>1</u></sup> _x_<sup>.</sup>

__device__ double **__drcp_rz** ( double x )

Compute _x_<sup><u>1</u>in round-towards-zero mode.</sup>

Compute the reciprocal of x in round-towards-zero mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**9.1. Functions**

**343**

**CUDA Math API Reference Manual, Release 13.5**

**Note:** Requires compute capability >= 2.0.

### **Returns**

Returns<sup><u>1</u></sup> _x_<sup>.</sup>

- __device__ double **__dsqrt_rd** ( double x )

   - Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-down mode.

Compute the square root of x in round-down (to negative infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Requires compute capability >= 2.0.

### **Returns**

Returns<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

- __device__ double **__dsqrt_rn** ( double x )

Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-to-nearest-even mode.

Compute the square root of x in round-to-nearest-even mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Requires compute capability >= 2.0.

### **Returns**

Returns<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

- __device__ double **__dsqrt_ru** ( double x )

Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-up mode.

Compute the square root of x in round-up (to positive infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Requires compute capability >= 2.0.

### **Returns**

Returns<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

**Chapter 9. Double Precision Intrinsics**

**344**

**CUDA Math API Reference Manual, Release 13.5**

- __device__ double **__dsqrt_rz** ( double x )

Compute<sup>_~~√~~_</sup> _<u>x</u>_ in round-towards-zero mode.

Compute the square root of x in round-towards-zero mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** Requires compute capability >= 2.0.

### **Returns**

Returns<sup>_~~√~~_</sup> _<u>x</u>_ <u>.</u>

- __device__ double **__dsub_rd** ( double x, double y )

Subtract two floating-point values in round-down mode.

Subtracts two floating-point values x and y in round-down (to negative infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x - y .

   - __dsub_rd( _±∞_ , y ) returns _±∞_ for finite y .

   - __dsub_rd( x , _±∞_ ) returns _∓∞_ for finite x .

   - __dsub_rd( _±∞_ , _±∞_ ) returns NaN.

   - __dsub_rd( _±∞_ , _∓∞_ ) returns _±∞_ .

   - __dsub_rd( _±_ 0 , _∓_ 0 ) returns _±_ 0 .

   - __dsub_rd( x , x ) returns _−_ 0 for finite x , including _±_ 0 .

   - If either argument is NaN, NaN is returned.

- __device__ double **__dsub_rn** ( double x, double y )

Subtract two floating-point values in round-to-nearest-even mode.

Subtracts two floating-point values x and y in round-to-nearest-even mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

**9.1. Functions**

**345**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

Returns x - y .

▶ __dsub_rn( _±∞_ , y ) returns _±∞_ for finite y .

- __dsub_rn( x , _±∞_ ) returns _∓∞_ for finite x .

- __dsub_rn( _±∞_ , _±∞_ ) returns NaN.

- __dsub_rn( _±∞_ , _∓∞_ ) returns _±∞_ .

- __dsub_rn( _±_ 0 , _∓_ 0 ) returns _±_ 0 .

- __dsub_rn( x , x ) returns +0 for finite x , including _±_ 0 .

- If either argument is NaN, NaN is returned.

__device__ double **__dsub_ru** ( double x, double y )

Subtract two floating-point values in round-up mode.

Subtracts two floating-point values x and y in round-up (to positive infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

### **Returns**

Returns x - y .

▶ __dsub_ru( _±∞_ , y ) returns _±∞_ for finite y .

- __dsub_ru( x , _±∞_ ) returns _∓∞_ for finite x .

- __dsub_ru( _±∞_ , _±∞_ ) returns NaN.

- __dsub_ru( _±∞_ , _∓∞_ ) returns _±∞_ .

- __dsub_ru( _±_ 0 , _∓_ 0 ) returns _±_ 0 .

- __dsub_ru( x , x ) returns +0 for finite x , including _±_ 0 .

- If either argument is NaN, NaN is returned.

__device__ double **__dsub_rz** ( double x, double y )

Subtract two floating-point values in round-towards-zero mode.

Subtracts two floating-point values x and y in round-towards-zero mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

**Note:** This operation will never be merged into a single multiply-add instruction.

**Chapter 9. Double Precision Intrinsics**

**346**

**CUDA Math API Reference Manual, Release 13.5**

### **Returns**

Returns x - y .

▶ __dsub_rz( _±∞_ , y ) returns _±∞_ for finite y .

▶ __dsub_rz( x , _±∞_ ) returns _∓∞_ for finite x .

▶ __dsub_rz( _±∞_ , _±∞_ ) returns NaN.

- __dsub_rz( _±∞_ , _∓∞_ ) returns _±∞_ .

- __dsub_rz( _±_ 0 , _∓_ 0 ) returns _±_ 0 .

▶ __dsub_rz( x , x ) returns +0 for finite x , including _±_ 0 .

- If either argument is NaN, NaN is returned.

__device__ double **__fma_rd** ( double x, double y, double z )

Compute _x × y_ + _z_ as a single operation in round-down mode.

Computes the value of _x × y_ + _z_ as a single ternary operation, rounding the result once in rounddown (to negative infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns the rounded value of _x × y_ + _z_ as a single operation.

▶ __fma_rd( _±∞_ , _±_ 0 , z ) returns NaN. ▶ __fma_rd( _±_ 0 , _±∞_ , z ) returns NaN. ▶ __fma_rd( x , y , _−∞_ ) returns NaN if _x × y_ is an exact + _∞_ .

- __fma_rd( x , y , + _∞_ ) returns NaN if _x × y_ is an exact _−∞_ .

- __fma_rd( x , y , _±_ 0 ) returns _±_ 0 if _x × y_ is exact _±_ 0 .

- ▶ __fma_rd( x , y , _∓_ 0 ) returns _−_ 0 if _x × y_ is exact _±_ 0 .

- __fma_rd( x , y , z ) returns _−_ 0 if _x × y_ + _z_ is exactly zero and _z̸_ = 0 .

- If any argument is NaN, NaN is returned.

__device__ double **__fma_rn** ( double x, double y, double z )

Compute _x × y_ + _z_ as a single operation in round-to-nearest-even mode.

Computes the value of _x × y_ + _z_ as a single ternary operation, rounding the result once in roundto-nearest-even mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns the rounded value of _x × y_ + _z_ as a single operation.

- __fma_rn( _±∞_ , _±_ 0 , z ) returns NaN.

- __fma_rn( _±_ 0 , _±∞_ , z ) returns NaN.

**9.1. Functions**

**347**

**CUDA Math API Reference Manual, Release 13.5**

▶ __fma_rn( x , y , _−∞_ ) returns NaN if _x × y_ is an exact + _∞_ .

▶ __fma_rn( x , y , + _∞_ ) returns NaN if _x × y_ is an exact _−∞_ .

▶ __fma_rn( x , y , _±_ 0 ) returns _±_ 0 if _x × y_ is exact _±_ 0 .

▶ __fma_rn( x , y , _∓_ 0 ) returns +0 if _x × y_ is exact _±_ 0 .

▶ __fma_rn( x , y , z ) returns +0 if _x × y_ + _z_ is exactly zero and _z̸_ = 0 .

▶ If any argument is NaN, NaN is returned.

__device__ double **__fma_ru** ( double x, double y, double z )

Compute _x × y_ + _z_ as a single operation in round-up mode.

Computes the value of _x×y_ + _z_ as a single ternary operation, rounding the result once in round-up (to positive infinity) mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns the rounded value of _x × y_ + _z_ as a single operation.

▶ __fma_ru( _±∞_ , _±_ 0 , z ) returns NaN. ▶ __fma_ru( _±_ 0 , _±∞_ , z ) returns NaN. ▶ __fma_ru( x , y , _−∞_ ) returns NaN if _x × y_ is an exact + _∞_ . ▶ __fma_ru( x , y , + _∞_ ) returns NaN if _x × y_ is an exact _−∞_ . ▶ __fma_ru( x , y , _±_ 0 ) returns _±_ 0 if _x × y_ is exact _±_ 0 . ▶ __fma_ru( x , y , _∓_ 0 ) returns +0 if _x × y_ is exact _±_ 0 .

▶ __fma_ru( x , y , z ) returns +0 if _x × y_ + _z_ is exactly zero and _z̸_ = 0 .

▶ If any argument is NaN, NaN is returned.

__device__ double **__fma_rz** ( double x, double y, double z )

Compute _x × y_ + _z_ as a single operation in round-towards-zero mode.

Computes the value of _x × y_ + _z_ as a single ternary operation, rounding the result once in roundtowards-zero mode.

**Note:** For accuracy information, see the CUDA C++ Programming Guide, Mathematical Functions Appendix, Intrinsic Functions section.

### **Returns**

Returns the rounded value of _x × y_ + _z_ as a single operation.

- __fma_rz( _±∞_ , _±_ 0 , z ) returns NaN.

- __fma_rz( _±_ 0 , _±∞_ , z ) returns NaN.

- __fma_rz( x , y , _−∞_ ) returns NaN if _x × y_ is an exact + _∞_ .

- __fma_rz( x , y , + _∞_ ) returns NaN if _x × y_ is an exact _−∞_ .

**Chapter 9. Double Precision Intrinsics**

**348**

**CUDA Math API Reference Manual, Release 13.5**

- __fma_rz( x , y , _±_ 0 ) returns _±_ 0 if _x × y_ is exact _±_ 0 .

- __fma_rz( x , y , _∓_ 0 ) returns +0 if _x × y_ is exact _±_ 0 .

- __fma_rz( x , y , z ) returns +0 if _x × y_ + _z_ is exactly zero and _z̸_ = 0 .

- If any argument is NaN, NaN is returned.

**9.1. Functions**

**349**

**CUDA Math API Reference Manual, Release 13.5**

**Chapter 9. Double Precision Intrinsics**

**350**
