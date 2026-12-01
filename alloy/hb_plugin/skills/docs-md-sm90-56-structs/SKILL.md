---
name: docs-md-sm90-56-structs
description: "CUDA Math API: Structs (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA Math API: Structs while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 15. Structs

## 15.1. __half

struct **__half**

___half_ data type

This structure implements the datatype for storing half-precision floating-point numbers. The structure implements assignment, arithmetic and comparison operators, and type conversions. 16 bits are being used in total: 1 sign bit, 5 bits for the exponent, and the significand is being stored in 10 bits. The total precision is 11 bits. There are 15361 representable numbers within the interval [0.0, 1.0], endpoints included. On average we have log10(2**11) ~ 3.311 decimal digits.

The objective here is to provide IEEE754-compliant implementation of binary16 type and arithmetic with limitations due to device HW not supporting floating-point exceptions.

### **Public Functions**

- **__half** () = default Constructor by default.

Empty default constructor, result is uninitialized.

- __host__ __device__ inline constexpr **__half** ( const ___half_raw_ &hr ) Constructor from ___half_raw_ .

- __host__ __device__ __tile__ explicit **__half** ( const ___nv_bfloat16_ f ) Construct ___half_ from ___nv_bfloat16_ input using default round-to-nearest-even rounding mode.

Need to include the header file cuda_bf16.h

- __host__ __device__ __tile__ inline **__half** ( const double f )

Construct ___half_ from double input using default round-to-nearest-even rounding mode.

### **See also:**

___double2half(double)_ for further details.

- __host__ __device__ __tile__ inline **__half** ( const float f )

Construct ___half_ from float input using default round-to-nearest-even rounding mode.

**435**

**CUDA Math API Reference Manual, Release 13.5**

### **See also:**

___float2half(float)_ for further details.

__host__ __device__ __tile__ inline **__half** ( const int val ) Construct ___half_ from int input using default round-to-nearest-even rounding mode. __host__ __device__ __tile__ inline **__half** ( const long long val ) Construct ___half_ from long long input using default round-to-nearest-even rounding mode.

__host__ __device__ __tile__ inline **__half** ( const long val ) Construct ___half_ from long input using default round-to-nearest-even rounding mode. __host__ __device__ __tile__ inline **__half** ( const short val ) Construct ___half_ from short integer input using default round-to-nearest-even rounding mode. __host__ __device__ __tile__ inline **__half** ( const unsigned int val ) Construct ___half_ from unsigned int input using default round-to-nearest-even rounding mode. __host__ __device__ __tile__ inline **__half** ( const unsigned long long val ) Construct ___half_ from unsigned long long input using default round-to-nearest-even rounding mode.

__host__ __device__ __tile__ inline **__half** ( const unsigned long val ) Construct ___half_ from unsigned long input using default round-to-nearest-even rounding mode. __host__ __device__ __tile__ inline **__half** ( const unsigned short val ) Construct ___half_ from unsigned short integer input using default round-to-nearest-even rounding mode.

__host__ __device__ **operator** **___half_raw_** () const Type cast to ___half_raw_ operator.

__host__ __device__ **operator** **___half_raw_** () volatile const Type cast to ___half_raw_ operator with volatile input. __host__ __device__ __tile__ inline **operator bool** () const Conversion operator to bool data type.

+0 and -0 inputs convert to false . Non-zero inputs convert to true .

__host__ __device__ __tile__ inline **operator char** () const Conversion operator to an implementation defined char data type.

Using round-toward-zero rounding mode.

Detects signedness of the char type and proceeds accordingly, see further details in ___half2char_rz(__half)_ and ___half2uchar_rz(__half)_ .

__host__ __device__ __tile__ **operator float** () const

Type cast to float operator.

**Chapter 15. Structs**

**436**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ __tile__ **operator int** () const Conversion operator to int data type.

Using round-toward-zero rounding mode.

### **See also:**

___half2int_rz(__half)_ for further details.

__host__ __device__ __tile__ inline **operator long** () const Conversion operator to long data type.

Using round-toward-zero rounding mode.

Detects size of the long type and proceeds accordingly, see further details in ___half2int_rz(__half)_ and ___half2ll_rz(__half)_ .

__host__ __device__ __tile__ **operator long long** () const Conversion operator to long long data type.

Using round-toward-zero rounding mode.

### **See also:**

___half2ll_rz(__half)_ for further details.

__host__ __device__ __tile__ **operator short** () const Conversion operator to short data type.

Using round-toward-zero rounding mode.

### **See also:**

___half2short_rz(__half)_ for further details.

__host__ __device__ __tile__ **operator signed char** () const Conversion operator to signed char data type.

Using round-toward-zero rounding mode.

### **See also:**

___half2char_rz(__half)_ for further details.

__host__ __device__ __tile__ **operator unsigned char** () const Conversion operator to unsigned char data type.

Using round-toward-zero rounding mode.

### **See also:**

___half2uchar_rz(__half)_ for further details.

**15.1. __half**

**437**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device__ __tile__ **operator unsigned int** () const

Conversion operator to unsigned int data type.

Using round-toward-zero rounding mode.

### **See also:**

___half2uint_rz(__half)_ for further details.

__host__ __device__ __tile__ inline **operator unsigned long** () const

Conversion operator to unsigned long data type.

Using round-toward-zero rounding mode.

Detects size of the unsigned long type and proceeds accordingly, see further details in ___half2uint_rz(__half)_ and ___half2ull_rz(__half)_ .

__host__ __device__ __tile__ **operator unsigned long long** () const

Conversion operator to unsigned long long data type.

Using round-toward-zero rounding mode.

### **See also:**

___half2ull_rz(__half)_ for further details.

__host__ __device__ __tile__ **operator unsigned short** () const

Conversion operator to unsigned short data type.

Using round-toward-zero rounding mode.

### **See also:**

___half2ushort_rz(__half)_ for further details.

- __host__ __device_ __half_ & **operator=** ( const ___half_raw_ &hr )

Assignment operator from ___half_raw_ .

- __host__ __device__ volatile ___half_ & **operator=** ( const ___half_raw_ &hr ) volatile

Assignment operator from ___half_raw_ to volatile ___half_ .

- __host__ __device__ __tile_ __half_ & **operator=** ( const double f )

Type cast to ___half_ assignment operator from double input using default round-tonearest-even rounding mode.

### **See also:**

___double2half(double)_ for further details.

__host__ __device__ __tile_ __half_ & **operator=** ( const float f )

Type cast to ___half_ assignment operator from float input using default round-to-nearesteven rounding mode.

### **See also:**

___float2half(float)_ for further details.

**Chapter 15. Structs**

**438**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ __tile_ __half_ & **operator=** ( const int val )

Type cast from int assignment operator, using default round-to-nearest-even rounding mode.

__host__ __device__ __tile_ __half_ & **operator=** ( const long long val ) Type cast from long long assignment operator, using default round-to-nearest-even rounding mode.

- __host__ __device__ __tile_ __half_ & **operator=** ( const short val )

Type cast from short assignment operator, using default round-to-nearest-even rounding mode.

- __host__ __device__ __tile_ __half_ & **operator=** ( const unsigned int val )

Type cast from unsigned int assignment operator, using default round-to-nearest-even rounding mode.

- __host__ __device__ __tile_ __half_ & **operator=** ( const unsigned long long val ) Type cast from unsigned long long assignment operator, using default round-to-nearesteven rounding mode.

- __host__ __device__ __tile_ __half_ & **operator=** ( const unsigned short val )

   - Type cast from unsigned short assignment operator, using default round-to-nearest-even rounding mode.

- __host__ __device__ volatile ___half_ & **operator=** ( volatile const ___half_raw_ &hr ) volatile Assignment operator from volatile ___half_raw_ to volatile ___half_ .

## 15.2. __half2

struct **__half2**

___half2_ data type

This structure implements the datatype for storing two half-precision floating-point numbers. The structure implements assignment, arithmetic and comparison operators, and type conversions.

- NOTE: ___half2_ is visible to non-nvcc host compilers

**Public Functions**

- **__half2** () = default

Constructor by default.

Empty default constructor, result is uninitialized.

- __host__ __device__ inline constexpr **__half2** ( const ___half_ &a, const ___half_ &b ) Constructor from two ___half_ variables.

- __host__ __device__ inline **__half2** ( const ___half2_ &&src ) Move constructor, available for C++11 and later dialects.

**15.2. __half2**

**439**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device__ inline **__half2** ( const ___half2_ &src ) Copy constructor. __host__ __device__ inline **__half2** ( const ___half2_raw_ &h2r ) Constructor from ___half2_raw_ . __host__ __device__ **operator** **___half2_raw_** () const Conversion operator to ___half2_raw_ . __host__ __device_ __half2_ & **operator=** ( const ___half2_ &&src ) Move assignment operator, available for C++11 and later dialects. __host__ __device_ __half2_ & **operator=** ( const ___half2_ &src ) Copy assignment operator.

__host__ __device_ __half2_ & **operator=** ( const ___half2_raw_ &h2r ) Assignment operator from ___half2_raw_ .

### **Public Members**

___half_ **x** Storage field holding lower ___half_ part. ___half_ **y** Storage field holding upper ___half_ part.

## 15.3. __half2_raw

### struct **__half2_raw**

___half2_raw_ data type

Type allows static initialization of half2 until it becomes a built-in type.

- Note: this initialization is as a bit-field representation of half2 , and not a conversion from short2 to half2 . Such representation will be deprecated in a future version of CUDA.

- Note: this is visible to non-nvcc compilers, including C-only compilations

### **Public Members**

### unsigned short **x**

Storage field contains bits of the lower half part.

### unsigned short **y**

Storage field contains bits of the upper half part.

**Chapter 15. Structs**

**440**

**CUDA Math API Reference Manual, Release 13.5**

## 15.4. __half_raw

### struct **__half_raw**

___half_raw_ data type

Type allows static initialization of half until it becomes a built-in type.

- Note: this initialization is as a bit-field representation of half , and not a conversion from short to half . Such representation will be deprecated in a future version of CUDA.

- Note: this is visible to non-nvcc compilers, including C-only compilations

### **Public Members**

### unsigned short **x**

Storage field contains bit representation of the half floating-point number.

## 15.5. __nv_bfloat16

### struct **__nv_bfloat16**

nv_bfloat16 datatype

This structure implements the datatype for storing nv_bfloat16 floating-point numbers. The structure implements assignment operators and type conversions. 16 bits are being used in total: 1 sign bit, 8 bits for the exponent, and the significand is being stored in 7 bits. The total precision is 8 bits.

### **Public Functions**

- **__nv_bfloat16** () = default

Constructor by default.

Empty default constructor, result is uninitialized.

- __host__ __device__ __tile__ inline explicit **__nv_bfloat16** ( const ___half_ f )

Construct ___nv_bfloat16_ from ___half_ input using default round-to-nearest-even rounding mode.

- __host__ __device__ inline constexpr **__nv_bfloat16** ( const ___nv_bfloat16_raw_ &hr ) Constructor from ___nv_bfloat16_raw_ .

- __host__ __device__ __tile__ inline **__nv_bfloat16** ( const double f )

   - Construct ___nv_bfloat16_ from double input using default round-to-nearest-even rounding mode.

**15.4. __half_raw**

**441**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device__ __tile__ inline **__nv_bfloat16** ( const float f ) Construct ___nv_bfloat16_ from float input using default round-to-nearest-even rounding mode.

__host__ __device__ __tile__ inline **__nv_bfloat16** ( const long val ) Construct ___nv_bfloat16_ from long input using default round-to-nearest-even rounding mode.

__host__ __device__ __tile__ inline **__nv_bfloat16** ( const unsigned long val ) Construct ___nv_bfloat16_ from unsigned long input using default round-to-nearest-even rounding mode.

__host__ __device__ __tile__ inline **__nv_bfloat16** ( int val ) Construct ___nv_bfloat16_ from int input using default round-to-nearest-even rounding mode.

__host__ __device__ __tile__ inline **__nv_bfloat16** ( long long val ) Construct ___nv_bfloat16_ from long long input using default round-to-nearest-even rounding mode.

__host__ __device__ __tile__ inline **__nv_bfloat16** ( short val ) Construct ___nv_bfloat16_ from short integer input using default round-to-nearest-even rounding mode.

__host__ __device__ __tile__ inline **__nv_bfloat16** ( unsigned int val ) Construct ___nv_bfloat16_ from unsigned int input using default round-to-nearest-even rounding mode.

__host__ __device__ __tile__ inline **__nv_bfloat16** ( unsigned long long val ) Construct ___nv_bfloat16_ from unsigned long long input using default round-tonearest-even rounding mode.

__host__ __device__ __tile__ inline **__nv_bfloat16** ( unsigned short val ) Construct ___nv_bfloat16_ from unsigned short integer input using default round-tonearest-even rounding mode.

__host__ __device__ **operator** **___nv_bfloat16_raw_** () const Type cast to ___nv_bfloat16_raw_ operator.

__host__ __device__ **operator** **___nv_bfloat16_raw_** () volatile const Type cast to ___nv_bfloat16_raw_ operator with volatile input.

__host__ __device__ __tile__ inline **operator bool** () const Conversion operator to bool data type.

+0 and -0 inputs convert to false . Non-zero inputs convert to true .

__host__ __device__ __tile__ inline **operator char** () const Conversion operator to an implementation defined char data type.

Using round-toward-zero rounding mode.

Detects signedness of the char type and proceeds accordingly, see further details in signed and unsigned char operators.

- __host__ __device__ __tile__ **operator float** () const Type cast to float operator.

**Chapter 15. Structs**

**442**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ __tile__ **operator int** () const Conversion operator to int data type.

Using round-toward-zero rounding mode.

See ___bfloat162int_rz(__nv_bfloat16)_ for further details

- __host__ __device__ __tile__ inline **operator long** () const Conversion operator to long data type.

Using round-toward-zero rounding mode.

- __host__ __device__ __tile__ **operator long long** () const Conversion operator to long long data type.

Using round-toward-zero rounding mode.

See ___bfloat162ll_rz(__nv_bfloat16)_ for further details

- __host__ __device__ __tile__ **operator short** () const Conversion operator to short data type.

Using round-toward-zero rounding mode.

See ___bfloat162short_rz(__nv_bfloat16)_ for further details

- __host__ __device__ __tile__ **operator signed char** () const Conversion operator to signed char data type.

Using round-toward-zero rounding mode.

See ___bfloat162char_rz(__nv_bfloat16)_ for further details

- __host__ __device__ __tile__ **operator unsigned char** () const Conversion operator to unsigned char data type.

Using round-toward-zero rounding mode.

See ___bfloat162uchar_rz(__nv_bfloat16)_ for further details

- __host__ __device__ __tile__ **operator unsigned int** () const Conversion operator to unsigned int data type.

Using round-toward-zero rounding mode.

See ___bfloat162uint_rz(__nv_bfloat16)_ for further details

- __host__ __device__ __tile__ inline **operator unsigned long** () const Conversion operator to unsigned long data type.

Using round-toward-zero rounding mode.

- __host__ __device__ __tile__ **operator unsigned long long** () const Conversion operator to unsigned long long data type.

Using round-toward-zero rounding mode.

See ___bfloat162ull_rz(__nv_bfloat16)_ for further details

- __host__ __device__ __tile__ **operator unsigned short** () const Conversion operator to unsigned short data type.

Using round-toward-zero rounding mode.

See ___bfloat162ushort_rz(__nv_bfloat16)_ for further details

**15.5. __nv_bfloat16**

**443**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device_ __nv_bfloat16_ & **operator=** ( const ___nv_bfloat16_raw_ &hr ) Assignment operator from ___nv_bfloat16_raw_ .

- __host__ __device__ volatile ___nv_bfloat16_ & **operator=** ( const ___nv_bfloat16_raw_ &hr ) volatile Assignment operator from ___nv_bfloat16_raw_ to volatile ___nv_bfloat16_ .

- __host__ __device__ __tile_ __nv_bfloat16_ & **operator=** ( const double f )

Type cast to ___nv_bfloat16_ assignment operator from double input using default roundto-nearest-even rounding mode.

- __host__ __device__ __tile_ __nv_bfloat16_ & **operator=** ( const float f )

Type cast to ___nv_bfloat16_ assignment operator from float input using default roundto-nearest-even rounding mode.

- __host__ __device__ volatile ___nv_bfloat16_ & **operator=** ( volatile const ___nv_bfloat16_raw_ &hr ) volatile

Assignment operator from volatile ___nv_bfloat16_raw_ to volatile ___nv_bfloat16_ .

- __host__ __device__ __tile_ __nv_bfloat16_ & **operator=** ( int val )

Type cast from int assignment operator, using default round-to-nearest-even rounding mode.

__host__ __device__ __tile_ __nv_bfloat16_ & **operator=** ( long long val )

Type cast from long long assignment operator, using default round-to-nearest-even rounding mode.

- __host__ __device__ __tile_ __nv_bfloat16_ & **operator=** ( short val )

Type cast from short assignment operator, using default round-to-nearest-even rounding mode.

- __host__ __device__ __tile_ __nv_bfloat16_ & **operator=** ( unsigned int val )

Type cast from unsigned int assignment operator, using default round-to-nearest-even rounding mode.

- __host__ __device__ __tile_ __nv_bfloat16_ & **operator=** ( unsigned long long val )

Type cast from unsigned long long assignment operator, using default round-to-nearesteven rounding mode.

__host__ __device__ __tile_ __nv_bfloat16_ & **operator=** ( unsigned short val )

Type cast from unsigned short assignment operator, using default round-to-nearest-even rounding mode.

## 15.6. __nv_bfloat162

struct **__nv_bfloat162**

nv_bfloat162 datatype

This structure implements the datatype for storing two nv_bfloat16 floating-point numbers. The structure implements assignment, arithmetic and comparison operators, and type conversions.

- NOTE: ___nv_bfloat162_ is visible to non-nvcc host compilers

**Chapter 15. Structs**

**444**

**CUDA Math API Reference Manual, Release 13.5**

### **Public Functions**

**__nv_bfloat162** () = default Constructor by default.

Empty default constructor, result is uninitialized.

__host__ __device__ **__nv_bfloat162** ( ___nv_bfloat162_ &&src )

Move constructor, available for C++11 and later dialects.

__host__ __device__ inline constexpr **__nv_bfloat162** ( const ___nv_bfloat16_ &a, const ___nv_bfloat16_ &b )

Constructor from two ___nv_bfloat16_ variables.

__host__ __device__ **__nv_bfloat162** ( const ___nv_bfloat162_ &src ) Copy constructor.

__host__ __device__ **__nv_bfloat162** ( const ___nv_bfloat162_raw_ &h2r ) Constructor from ___nv_bfloat162_raw_ .

__host__ __device__ **operator** **___nv_bfloat162_raw_** () const Conversion operator to ___nv_bfloat162_raw_ .

__host__ __device_ __nv_bfloat162_ & **operator=** ( ___nv_bfloat162_ &&src )

Move assignment operator, available for C++11 and later dialects.

__host__ __device_ __nv_bfloat162_ & **operator=** ( const ___nv_bfloat162_ &src ) Copy assignment operator.

__host__ __device_ __nv_bfloat162_ & **operator=** ( const ___nv_bfloat162_raw_ &h2r ) Assignment operator from ___nv_bfloat162_raw_ .

### **Public Members**

___nv_bfloat16_ **x**

Storage field holding lower ___nv_bfloat16_ part.

___nv_bfloat16_ **y**

Storage field holding upper ___nv_bfloat16_ part.

## 15.7. __nv_bfloat162_raw

struct **__nv_bfloat162_raw**

___nv_bfloat162_raw_ data type

Type allows static initialization of nv_bfloat162 until it becomes a built-in type.

- Note: this initialization is as a bit-field representation of nv_bfloat162 , and not a conversion from short2 to nv_bfloat162 . Such representation will be deprecated in a future version of CUDA.

**15.7. __nv_bfloat162_raw**

**445**

**CUDA Math API Reference Manual, Release 13.5**

▶ Note: this is visible to non-nvcc compilers, including C-only compilations

### **Public Members**

unsigned short **x**

Storage field contains bits of the lower nv_bfloat16 part.

### unsigned short **y**

Storage field contains bits of the upper nv_bfloat16 part.

## 15.8. __nv_bfloat16_raw

### struct **__nv_bfloat16_raw**

___nv_bfloat16_raw_ data type

Type allows static initialization of nv_bfloat16 until it becomes a built-in type.

- Note: this initialization is as a bit-field representation of nv_bfloat16 , and not a conversion from short to nv_bfloat16 . Such representation will be deprecated in a future version of CUDA.

- Note: this is visible to non-nvcc compilers, including C-only compilations

### **Public Members**

unsigned short **x**

Storage field contains bit representation of the nv_bfloat16 floating-point number.

## 15.9. __nv_fp4_e2m1

### struct **__nv_fp4_e2m1**

___nv_fp4_e2m1_ datatype

This structure implements the datatype for handling fp4 floating-point numbers of e2m1 kind: with 1 sign, 2 exponent, 1 implicit and 1 explicit mantissa bits. This encoding does not support Inf/NaN.

The structure implements converting constructors and operators.

**Chapter 15. Structs**

**446**

**CUDA Math API Reference Manual, Release 13.5**

### **Public Functions**

- __host__ __device__ inline **__nv_fp4_e2m1** () Constructor by default.

- __host__ __device__ __tile__ inline explicit **__nv_fp4_e2m1** ( const ___half_ f ) Constructor from ___half_ data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

- __host__ __device__ __tile__ inline explicit **__nv_fp4_e2m1** ( const ___nv_bfloat16_ f ) Constructor from ___nv_bfloat16_ data type, relies on __NV_SATFINITE behavior for outof-range values and cudaRoundNearest rounding mode.

- __host__ __device__ __tile__ inline explicit **__nv_fp4_e2m1** ( const double f ) Constructor from double data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

- __host__ __device__ __tile__ inline explicit **__nv_fp4_e2m1** ( const float f )

Constructor from float data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

- __host__ __device__ __tile__ inline explicit **__nv_fp4_e2m1** ( const int val ) Constructor from int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp4_e2m1** ( const long int val ) Constructor from long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp4_e2m1** ( const long long int val ) Constructor from long long int data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- __host__ __device__ __tile__ inline explicit **__nv_fp4_e2m1** ( const short int val ) Constructor from short int data type.

- __host__ __device__ __tile__ inline explicit **__nv_fp4_e2m1** ( const unsigned int val ) Constructor from unsigned int data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- __host__ __device__ __tile__ inline explicit **__nv_fp4_e2m1** ( const unsigned long int val ) Constructor from unsigned long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp4_e2m1** ( const unsigned long long int val ) Constructor from unsigned long long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp4_e2m1** ( const unsigned short int val ) Constructor from unsigned short int data type, relies on __NV_SATFINITE behavior for out-of-range values.

**15.9. __nv_fp4_e2m1**

**447**

**CUDA Math API Reference Manual, Release 13.5**

### **Public Members**

___nv_fp4_storage_t_ **__x**

Storage variable contains the fp4 floating-point data.

## 15.10. __nv_fp4x2_e2m1

struct **__nv_fp4x2_e2m1**

___nv_fp4x2_e2m1_ datatype

This structure implements the datatype for handling two fp4 floating-point numbers of e2m1 kind each.

The structure implements converting constructors and operators.

### **Public Functions**

__host__ __device__ inline **__nv_fp4x2_e2m1** () Constructor by default.

__host__ __device__ inline explicit **__nv_fp4x2_e2m1** ( const ___half2_ f ) Constructor from ___half2_ data type, relies on __NV_SATFINITE behavior for out-of-range values.

__host__ __device__ inline explicit **__nv_fp4x2_e2m1** ( const ___nv_bfloat162_ f ) Constructor from ___nv_bfloat162_ data type, relies on __NV_SATFINITE behavior for outof-range values.

__host__ __device__ inline explicit **__nv_fp4x2_e2m1** ( const double2 f )

Constructor from double2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

__host__ __device__ inline explicit **__nv_fp4x2_e2m1** ( const float2 f ) Constructor from float2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

### **Public Members**

___nv_fp4x2_storage_t_ **__x**

Storage variable contains the vector of two fp4 floating-point data values.

**Chapter 15. Structs**

**448**

**CUDA Math API Reference Manual, Release 13.5**

## 15.11. __nv_fp4x4_e2m1

struct **__nv_fp4x4_e2m1**

___nv_fp4x4_e2m1_ datatype

This structure implements the datatype for handling four fp4 floating-point numbers of e2m1 kind each.

The structure implements converting constructors and operators.

### **Public Functions**

- __host__ __device__ inline **__nv_fp4x4_e2m1** () Constructor by default.

- __host__ __device__ inline explicit **__nv_fp4x4_e2m1** ( const ___half2_ flo, const ___half2_ fhi ) Constructor from a pair of ___half2_ data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp4x4_e2m1** ( const ___nv_bfloat162_ flo, const ___nv_bfloat162_ fhi )

Constructor from a pair of ___nv_bfloat162_ data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp4x4_e2m1** ( const double4 f ) Constructor from double4 vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- __host__ __device__ inline explicit **__nv_fp4x4_e2m1** ( const double4_16a f ) Constructor from double4_16a vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp4x4_e2m1** ( const double4_32a f ) Constructor from double4_32a vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp4x4_e2m1** ( const float4 f ) Constructor from float4 vector data type, relies on __NV_SATFINITE behavior for out-ofrange values.

### **Public Members**

- ___nv_fp4x4_storage_t_ **__x**

Storage variable contains the vector of four fp4 floating-point data values.

**15.11. __nv_fp4x4_e2m1**

**449**

**CUDA Math API Reference Manual, Release 13.5**

## 15.12. __nv_fp6_e2m3

### struct **__nv_fp6_e2m3**

___nv_fp6_e2m3_ datatype

This structure implements the datatype for storing fp6 floating-point numbers of e2m3 kind: with 1 sign, 2 exponent, 1 implicit and 3 explicit mantissa bits. This encoding does not support Inf/NaN.

The structure implements converting constructors and operators.

### **Public Functions**

__host__ __device__ inline **__nv_fp6_e2m3** () Constructor by default.

__host__ __device__ inline explicit **__nv_fp6_e2m3** ( const ___half_ f )

Constructor from ___half_ data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

__host__ __device__ inline explicit **__nv_fp6_e2m3** ( const ___nv_bfloat16_ f )

Constructor from ___nv_bfloat16_ data type, relies on __NV_SATFINITE behavior for outof-range values and cudaRoundNearest rounding mode.

__host__ __device__ inline explicit **__nv_fp6_e2m3** ( const double f )

Constructor from double data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

__host__ __device__ inline explicit **__nv_fp6_e2m3** ( const float f )

Constructor from float data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

__host__ __device__ inline explicit **__nv_fp6_e2m3** ( const int val )

Constructor from int data type, relies on __NV_SATFINITE behavior for out-of-range values.

__host__ __device__ inline explicit **__nv_fp6_e2m3** ( const long int val ) Constructor from long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

__host__ __device__ inline explicit **__nv_fp6_e2m3** ( const long long int val ) Constructor from long long int data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- __host__ __device__ inline explicit **__nv_fp6_e2m3** ( const short int val ) Constructor from short int data type.

- __host__ __device__ inline explicit **__nv_fp6_e2m3** ( const unsigned int val ) Constructor from unsigned int data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- __host__ __device__ inline explicit **__nv_fp6_e2m3** ( const unsigned long int val ) Constructor from unsigned long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

**Chapter 15. Structs**

**450**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ inline explicit **__nv_fp6_e2m3** ( const unsigned long long int val ) Constructor from unsigned long long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp6_e2m3** ( const unsigned short int val ) Constructor from unsigned short int data type, relies on __NV_SATFINITE behavior for out-of-range values.

### **Public Members**

___nv_fp6_storage_t_ **__x**

Storage variable contains the fp6 floating-point data.

## 15.13. __nv_fp6_e3m2

struct **__nv_fp6_e3m2**

___nv_fp6_e3m2_ datatype

This structure implements the datatype for handling fp6 floating-point numbers of e3m2 kind: with 1 sign, 3 exponent, 1 implicit and 2 explicit mantissa bits. This encoding does not support Inf/NaN.

The structure implements converting constructors and operators.

### **Public Functions**

- __host__ __device__ inline **__nv_fp6_e3m2** () Constructor by default.

- __host__ __device__ inline explicit **__nv_fp6_e3m2** ( const ___half_ f ) Constructor from ___half_ data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

- __host__ __device__ inline explicit **__nv_fp6_e3m2** ( const ___nv_bfloat16_ f )

   - Constructor from ___nv_bfloat16_ data type, relies on __NV_SATFINITE behavior for outof-range values and cudaRoundNearest rounding mode.

- __host__ __device__ inline explicit **__nv_fp6_e3m2** ( const double f )

   - Constructor from double data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

- __host__ __device__ inline explicit **__nv_fp6_e3m2** ( const float f ) Constructor from float data type, relies on __NV_SATFINITE behavior for out-of-range values and cudaRoundNearest rounding mode.

- __host__ __device__ inline explicit **__nv_fp6_e3m2** ( const int val ) Constructor from int data type, relies on __NV_SATFINITE behavior for out-of-range values.

**15.13. __nv_fp6_e3m2**

**451**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device__ inline explicit **__nv_fp6_e3m2** ( const long int val ) Constructor from long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp6_e3m2** ( const long long int val ) Constructor from long long int data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- __host__ __device__ inline explicit **__nv_fp6_e3m2** ( const short int val ) Constructor from short int data type.

- __host__ __device__ inline explicit **__nv_fp6_e3m2** ( const unsigned int val ) Constructor from unsigned int data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- __host__ __device__ inline explicit **__nv_fp6_e3m2** ( const unsigned long int val ) Constructor from unsigned long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp6_e3m2** ( const unsigned long long int val ) Constructor from unsigned long long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp6_e3m2** ( const unsigned short int val ) Constructor from unsigned short int data type, relies on __NV_SATFINITE behavior for out-of-range values.

### **Public Members**

___nv_fp6_storage_t_ **__x**

Storage variable contains the fp6 floating-point data.

## 15.14. __nv_fp6x2_e2m3

### struct **__nv_fp6x2_e2m3**

___nv_fp6x2_e2m3_ datatype

This structure implements the datatype for handling two fp6 floating-point numbers of e2m3 kind each.

The structure implements converting constructors and operators.

**Chapter 15. Structs**

**452**

**CUDA Math API Reference Manual, Release 13.5**

### **Public Functions**

__host__ __device__ inline **__nv_fp6x2_e2m3** () Constructor by default.

__host__ __device__ inline explicit **__nv_fp6x2_e2m3** ( const ___half2_ f ) Constructor from ___half2_ data type, relies on __NV_SATFINITE behavior for out-of-range values.

__host__ __device__ inline explicit **__nv_fp6x2_e2m3** ( const ___nv_bfloat162_ f ) Constructor from ___nv_bfloat162_ data type, relies on __NV_SATFINITE behavior for outof-range values.

__host__ __device__ inline explicit **__nv_fp6x2_e2m3** ( const double2 f ) Constructor from double2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp6x2_e2m3** ( const float2 f )

Constructor from float2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

### **Public Members**

___nv_fp6x2_storage_t_ **__x**

Storage variable contains the vector of two fp6 floating-point data values.

## 15.15. __nv_fp6x2_e3m2

struct **__nv_fp6x2_e3m2**

___nv_fp6x2_e3m2_ datatype

This structure implements the datatype for handling two fp6 floating-point numbers of e3m2 kind each.

The structure implements converting constructors and operators.

### **Public Functions**

__host__ __device__ inline **__nv_fp6x2_e3m2** () Constructor by default.

- __host__ __device__ inline explicit **__nv_fp6x2_e3m2** ( const ___half2_ f ) Constructor from ___half2_ data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp6x2_e3m2** ( const ___nv_bfloat162_ f ) Constructor from ___nv_bfloat162_ data type, relies on __NV_SATFINITE behavior for outof-range values.

**15.15. __nv_fp6x2_e3m2**

**453**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ inline explicit **__nv_fp6x2_e3m2** ( const double2 f ) Constructor from double2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp6x2_e3m2** ( const float2 f ) Constructor from float2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

### **Public Members**

___nv_fp6x2_storage_t_ **__x**

Storage variable contains the vector of two fp6 floating-point data values.

## 15.16. __nv_fp6x4_e2m3

### struct **__nv_fp6x4_e2m3**

___nv_fp6x4_e2m3_ datatype

This structure implements the datatype for handling four fp6 floating-point numbers of e2m3 kind each.

The structure implements converting constructors and operators.

### **Public Functions**

- __host__ __device__ inline **__nv_fp6x4_e2m3** () Constructor by default.

- __host__ __device__ inline explicit **__nv_fp6x4_e2m3** ( const ___half2_ flo, const ___half2_ fhi ) Constructor from a pair of ___half2_ data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp6x4_e2m3** ( const ___nv_bfloat162_ flo, const ___nv_bfloat162_ fhi )

Constructor from a pair of ___nv_bfloat162_ data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp6x4_e2m3** ( const double4 f ) Constructor from double4 vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- __host__ __device__ inline explicit **__nv_fp6x4_e2m3** ( const double4_16a f ) Constructor from double4_16a vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp6x4_e2m3** ( const double4_32a f ) Constructor from double4_32a vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

**Chapter 15. Structs**

**454**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ inline explicit **__nv_fp6x4_e2m3** ( const float4 f )

Constructor from float4 vector data type, relies on __NV_SATFINITE behavior for out-ofrange values.

### **Public Members**

___nv_fp6x4_storage_t_ **__x**

Storage variable contains the vector of four fp6 floating-point data values.

## 15.17. __nv_fp6x4_e3m2

### struct **__nv_fp6x4_e3m2**

___nv_fp6x4_e3m2_ datatype

This structure implements the datatype for handling four fp6 floating-point numbers of e3m2 kind each.

The structure implements converting constructors and operators.

### **Public Functions**

__host__ __device__ inline **__nv_fp6x4_e3m2** () Constructor by default.

__host__ __device__ inline explicit **__nv_fp6x4_e3m2** ( const ___half2_ flo, const ___half2_ fhi ) Constructor from a pair of ___half2_ data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp6x4_e3m2** ( const ___nv_bfloat162_ flo, const ___nv_bfloat162_ fhi )

Constructor from a pair of ___nv_bfloat162_ data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp6x4_e3m2** ( const double4 f )

Constructor from double4 vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- __host__ __device__ inline explicit **__nv_fp6x4_e3m2** ( const double4_16a f ) Constructor from double4_16a vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp6x4_e3m2** ( const double4_32a f ) Constructor from double4_32a vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp6x4_e3m2** ( const float4 f ) Constructor from float4 vector data type, relies on __NV_SATFINITE behavior for out-ofrange values.

**15.17. __nv_fp6x4_e3m2**

**455**

**CUDA Math API Reference Manual, Release 13.5**

### **Public Members**

___nv_fp6x4_storage_t_ **__x**

Storage variable contains the vector of four fp6 floating-point data values.

## 15.18. __nv_fp8_e4m3

struct **__nv_fp8_e4m3**

___nv_fp8_e4m3_ datatype

This structure implements the datatype for storing fp8 floating-point numbers of e4m3 kind: with 1 sign, 4 exponent, 1 implicit and 3 explicit mantissa bits. The encoding doesn’t support Infinity. NaNs are limited to 0x7F and 0xFF values.

The structure implements converting constructors and operators.

### **Public Functions**

**__nv_fp8_e4m3** () = default

Constructor by default.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e4m3** ( const ___half_ f ) Constructor from ___half_ data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e4m3** ( const ___nv_bfloat16_ f ) Constructor from ___nv_bfloat16_ data type, relies on __NV_SATFINITE behavior for outof-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e4m3** ( const double f ) Constructor from double data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e4m3** ( const float f ) Constructor from float data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e4m3** ( const int val ) Constructor from int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e4m3** ( const long int val ) Constructor from long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e4m3** ( const long long int val ) Constructor from long long int data type, relies on __NV_SATFINITE behavior for out-ofrange values.

**Chapter 15. Structs**

**456**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e4m3** ( const short int val ) Constructor from short int data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e4m3** ( const unsigned int val ) Constructor from unsigned int data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e4m3** ( const unsigned long int val ) Constructor from unsigned long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e4m3** ( const unsigned long long int val ) Constructor from unsigned long long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e4m3** ( const unsigned short int val ) Constructor from unsigned short int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **operator** **___half_** () const Conversion operator to ___half_ data type.

- __host__ __device__ __tile__ inline explicit **operator** **___nv_bfloat16_** () const Conversion operator to ___nv_bfloat16_ data type.

- __host__ __device__ __tile__ inline explicit **operator bool** () const Conversion operator to bool data type.

   - +0 and -0 inputs convert to false . Non-zero inputs convert to true .

- __host__ __device__ __tile__ inline explicit **operator char** () const Conversion operator to an implementation defined char data type.

   - Detects signedness of the char type and proceeds accordingly, see further details in signed and unsigned char operators.

Clamps inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator double** () const Conversion operator to double data type.

- __host__ __device__ __tile__ inline explicit **operator float** () const Conversion operator to float data type.

- __host__ __device__ __tile__ inline explicit **operator int** () const Conversion operator to int data type.

NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator long int** () const Conversion operator to long int data type.

Clamps too large inputs to the output range. NaN inputs convert to zero if output type is 32-bit. NaN inputs convert to 0x8000000000000000ULL if output type is 64-bit.

- __host__ __device__ __tile__ inline explicit **operator long long int** () const Conversion operator to long long int data type.

NaN inputs convert to 0x8000000000000000LL .

**15.18. __nv_fp8_e4m3**

**457**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ __tile__ inline explicit **operator short int** () const Conversion operator to short int data type.

NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator signed char** () const Conversion operator to signed char data type.

Clamps too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator unsigned char** () const Conversion operator to unsigned char data type.

Clamps negative and too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator unsigned int** () const Conversion operator to unsigned int data type.

Clamps negative inputs to zero. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator unsigned long int** () const Conversion operator to unsigned long int data type.

Clamps negative and too large inputs to the output range. NaN inputs convert to zero if output type is 32-bit. NaN inputs convert to 0x8000000000000000ULL if output type is 64-bit.

- __host__ __device__ __tile__ inline explicit **operator unsigned long long int** () const

Conversion operator to unsigned long long int data type.

Clamps negative inputs to zero. NaN inputs convert to 0x8000000000000000ULL .

- __host__ __device__ __tile__ inline explicit **operator unsigned short int** () const Conversion operator to unsigned short int data type.

Clamps negative inputs to zero. NaN inputs convert to zero .

### **Public Members**

- ___nv_fp8_storage_t_ **__x**

Storage variable contains the fp8 floating-point data.

## 15.19. __nv_fp8_e5m2

### struct **__nv_fp8_e5m2**

___nv_fp8_e5m2_ datatype

This structure implements the datatype for handling fp8 floating-point numbers of e5m2 kind: with 1 sign, 5 exponent, 1 implicit and 2 explicit mantissa bits.

The structure implements converting constructors and operators.

**Chapter 15. Structs**

**458**

**CUDA Math API Reference Manual, Release 13.5**

### **Public Functions**

**__nv_fp8_e5m2** () = default Constructor by default.

__host__ __device__ __tile__ inline explicit **__nv_fp8_e5m2** ( const ___half_ f ) Constructor from ___half_ data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e5m2** ( const ___nv_bfloat16_ f ) Constructor from ___nv_bfloat16_ data type, relies on __NV_SATFINITE behavior for outof-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e5m2** ( const double f ) Constructor from double data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e5m2** ( const float f ) Constructor from float data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e5m2** ( const int val ) Constructor from int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e5m2** ( const long int val ) Constructor from long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e5m2** ( const long long int val ) Constructor from long long int data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e5m2** ( const short int val ) Constructor from short int data type.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e5m2** ( const unsigned int val ) Constructor from unsigned int data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e5m2** ( const unsigned long int val ) Constructor from unsigned long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e5m2** ( const unsigned long long int val ) Constructor from unsigned long long int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e5m2** ( const unsigned short int val ) Constructor from unsigned short int data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ __tile__ inline explicit **operator** **___half_** () const Conversion operator to ___half_ data type.

- __host__ __device__ __tile__ inline explicit **operator** **___nv_bfloat16_** () const Conversion operator to ___nv_bfloat16_ data type.

**15.19. __nv_fp8_e5m2**

**459**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ __tile__ inline explicit **operator bool** () const Conversion operator to bool data type.

+0 and -0 inputs convert to false . Non-zero inputs convert to true .

- __host__ __device__ __tile__ inline explicit **operator char** () const Conversion operator to an implementation defined char data type.

Detects signedness of the char type and proceeds accordingly, see further details in signed and unsigned char operators.

Clamps inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator double** () const Conversion operator to double data type.

- __host__ __device__ __tile__ inline explicit **operator float** () const Conversion operator to float data type.

- __host__ __device__ __tile__ inline explicit **operator int** () const Conversion operator to int data type.

Clamps too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator long int** () const Conversion operator to long int data type.

Clamps too large inputs to the output range. NaN inputs convert to zero if output type is 32-bit. NaN inputs convert to 0x8000000000000000ULL if output type is 64-bit.

- __host__ __device__ __tile__ inline explicit **operator long long int** () const Conversion operator to long long int data type.

Clamps too large inputs to the output range. NaN inputs convert to 0x8000000000000000LL .

- __host__ __device__ __tile__ inline explicit **operator short int** () const Conversion operator to short int data type.

Clamps too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator signed char** () const Conversion operator to signed char data type.

Clamps too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator unsigned char** () const Conversion operator to unsigned char data type.

Clamps negative and too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator unsigned int** () const Conversion operator to unsigned int data type.

Clamps negative and too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator unsigned long int** () const Conversion operator to unsigned long int data type.

Clamps negative and too large inputs to the output range. NaN inputs convert to zero if output type is 32-bit. NaN inputs convert to 0x8000000000000000ULL if output type is 64-bit.

**Chapter 15. Structs**

**460**

**CUDA Math API Reference Manual, Release 13.5**

__host__ __device__ __tile__ inline explicit **operator unsigned long long int** () const

Conversion operator to unsigned long long int data type.

Clamps negative and too large inputs to the output range. NaN inputs convert to 0x8000000000000000ULL .

- __host__ __device__ __tile__ inline explicit **operator unsigned short int** () const Conversion operator to unsigned short int data type.

Clamps negative and too large inputs to the output range. NaN inputs convert to zero .

### **Public Members**

___nv_fp8_storage_t_ **__x**

Storage variable contains the fp8 floating-point data.

## 15.20. __nv_fp8_e8m0

### struct **__nv_fp8_e8m0**

___nv_fp8_e8m0_ datatype

This structure implements the datatype for handling 8-bit scale factors of e8m0 kind: interpreted as powers of two with biased exponent. Bias equals 127, so numbers 0 through 254 represent 2^-127 through 2^127. Number 0xFF = 255 is reserved for NaN.

The structure implements converting constructors and operators.

### **Public Functions**

**__nv_fp8_e8m0** () = default

Constructor by default.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e8m0** ( const ___half_ f ) Constructor from ___half_ data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundPosInf for rounding.

### **See also:**

___nv_cvt_float_to_e8m0_ for further details

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e8m0** ( const ___nv_bfloat16_ f )

Constructor from ___nv_bfloat16_ data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundPosInf for rounding.

### **See also:**

- ___nv_cvt_bfloat16raw_to_e8m0_ for further details

**15.20. __nv_fp8_e8m0**

**461**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e8m0** ( const double f )

Constructor from double data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundPosInf for rounding.

### **See also:**

___nv_cvt_double_to_e8m0_ for further details

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e8m0** ( const float f )

   - Constructor from float data type, relies on __NV_SATFINITE behavior behavior for large input values and cudaRoundPosInf for rounding.

### **See also:**

___nv_cvt_float_to_e8m0_ for further details

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e8m0** ( const int val )

Constructor from int data type, relies on cudaRoundPosInf rounding.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e8m0** ( const long int val ) Constructor from long int data type, relies on cudaRoundPosInf rounding.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e8m0** ( const long long int val ) Constructor from long long int data type, relies on cudaRoundPosInf rounding.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e8m0** ( const short int val )

   - Constructor from short int data type, relies on cudaRoundPosInf rounding.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e8m0** ( const unsigned int val ) Constructor from unsigned int data type, relies on cudaRoundPosInf rounding.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e8m0** ( const unsigned long int val ) Constructor from unsigned long int data type, relies on cudaRoundPosInf rounding.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e8m0** ( const unsigned long long int val ) Constructor from unsigned long long int data type, relies on cudaRoundPosInf rounding.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_e8m0** ( const unsigned short int val ) Constructor from unsigned short int data type, relies on cudaRoundPosInf rounding.

- __host__ __device__ __tile__ inline explicit **operator** **___half_** () const Conversion operator to ___half_ data type.

- __host__ __device__ __tile__ inline explicit **operator** **___nv_bfloat16_** () const Conversion operator to ___nv_bfloat16_ data type.

- __host__ __device__ __tile__ inline explicit **operator bool** () const Conversion operator to bool data type.

All values in input range are non-zero, so result is always true .

- __host__ __device__ __tile__ inline explicit **operator char** () const Conversion operator to an implementation defined char data type.

Detects signedness of the char type and proceeds accordingly, see further details in signed and unsigned char operators.

**Chapter 15. Structs**

**462**

**CUDA Math API Reference Manual, Release 13.5**

Clamps inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator double** () const Conversion operator to double data type.

- __host__ __device__ __tile__ inline explicit **operator float** () const Conversion operator to float data type.

- __host__ __device__ __tile__ inline explicit **operator int** () const Conversion operator to int data type.

Clamps too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator long int** () const Conversion operator to long int data type.

Clamps too large inputs to the output range. NaN inputs convert to zero if output type is 32-bit. NaN inputs convert to 0x8000000000000000ULL if output type is 64-bit.

__host__ __device__ __tile__ inline explicit **operator long long int** () const Conversion operator to long long int data type.

Clamps too large inputs to the output range. NaN inputs convert to 0x8000000000000000LL .

- __host__ __device__ __tile__ inline explicit **operator short int** () const Conversion operator to short int data type. Clamps too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator signed char** () const Conversion operator to signed char data type.

Clamps too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator unsigned char** () const Conversion operator to unsigned char data type. Clamps too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator unsigned int** () const Conversion operator to unsigned int data type.

Clamps too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator unsigned long int** () const Conversion operator to unsigned long int data type.

   - Clamps too large inputs to the output range. NaN inputs convert to zero if output type is 32-bit. NaN inputs convert to 0x8000000000000000ULL if output type is 64-bit.

__host__ __device__ __tile__ inline explicit **operator unsigned long long int** () const

Conversion operator to unsigned long long int data type.

Clamps too large inputs to the output range. NaN inputs convert to 0x8000000000000000ULL .

- __host__ __device__ __tile__ inline explicit **operator unsigned short int** () const Conversion operator to unsigned short int data type.

Clamps too large inputs to the output range. NaN inputs convert to zero .

**15.20. __nv_fp8_e8m0**

**463**

**CUDA Math API Reference Manual, Release 13.5**

### **Public Members**

___nv_fp8_storage_t_ **__x**

Storage variable contains the 8-bit scale data.

## 15.21. __nv_fp8_ue5m3

struct **__nv_fp8_ue5m3**

___nv_fp8_ue5m3_ datatype

This structure implements the datatype for handling fp8 floating-point numbers of ue5m3 kind: with no sign, 5 exponent, 1 implicit and 3 explicit mantissa bits. The encoding doesn’t support Infinity. NaNs are limited to 0xFF values.

The structure implements converting constructors and operators.

### **Public Functions**

**__nv_fp8_ue5m3** () = default

Constructor by default.

__host__ __device__ __tile__ inline explicit **__nv_fp8_ue5m3** ( const ___half_ f ) Constructor from ___half_ data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

### **See also:**

___nv_cvt_halfraw_to_ue5m3_ for further details

- __host__ __device__ __tile__ inline explicit **__nv_fp8_ue5m3** ( const ___nv_bfloat16_ f )

Constructor from ___nv_bfloat16_ data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

### **See also:**

___nv_cvt_bfloat16raw_to_ue5m3_ for further details

- __host__ __device__ __tile__ inline explicit **__nv_fp8_ue5m3** ( const double f )

Constructor from double data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

### **See also:**

- ___nv_cvt_double_to_ue5m3_ for further details

**Chapter 15. Structs**

**464**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ __tile__ inline explicit **__nv_fp8_ue5m3** ( const float f ) Constructor from float data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

**See also:**

___nv_cvt_float_to_ue5m3_ for further details

- __host__ __device__ __tile__ inline explicit **__nv_fp8_ue5m3** ( const int val ) Constructor from int data type, relies on cudaRoundNearest rounding.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_ue5m3** ( const long int val ) Constructor from long int data type, relies on cudaRoundNearest rounding.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_ue5m3** ( const long long int val ) Constructor from long long int data type, relies on cudaRoundNearest rounding.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_ue5m3** ( const short int val ) Constructor from short int data type, relies on cudaRoundNearest rounding.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_ue5m3** ( const unsigned int val ) Constructor from unsigned int data type, relies on cudaRoundNearest rounding.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_ue5m3** ( const unsigned long int val ) Constructor from unsigned long int data type, relies on cudaRoundNearest rounding.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_ue5m3** ( const unsigned long long int val ) Constructor from unsigned long long int data type, relies on cudaRoundNearest rounding.

- __host__ __device__ __tile__ inline explicit **__nv_fp8_ue5m3** ( const unsigned short int val ) Constructor from unsigned short int data type, relies on cudaRoundNearest rounding.

- __host__ __device__ __tile__ inline explicit **operator** **___half_** () const Conversion operator to ___half_ data type.

- __host__ __device__ __tile__ inline explicit **operator** **___nv_bfloat16_** () const Conversion operator to ___nv_bfloat16_ data type.

- __host__ __device__ __tile__ inline explicit **operator bool** () const Conversion operator to bool data type.

Zero converts false , all other values, including NaN, convert true .

- __host__ __device__ __tile__ inline explicit **operator char** () const Conversion operator to an implementation defined char data type.

Detects signedness of the char type and proceeds accordingly, see further details in signed and unsigned char operators.

Clamps inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator double** () const Conversion operator to double data type.

- __host__ __device__ __tile__ inline explicit **operator float** () const Conversion operator to float data type.

**15.21. __nv_fp8_ue5m3**

**465**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ __tile__ inline explicit **operator int** () const Conversion operator to int data type.

NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator long int** () const Conversion operator to long int data type.

   - NaN inputs convert to zero if output type is 32-bit. NaN inputs convert to

   - 0x8000000000000000ULL if output type is 64-bit.

- __host__ __device__ __tile__ inline explicit **operator long long int** () const Conversion operator to long long int data type.

NaN inputs convert to 0x8000000000000000LL .

- __host__ __device__ __tile__ inline explicit **operator short int** () const Conversion operator to short int data type.

Clamps too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator signed char** () const Conversion operator to signed char data type.

Clamps too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator unsigned char** () const Conversion operator to unsigned char data type. Clamps too large inputs to the output range. NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator unsigned int** () const Conversion operator to unsigned int data type.

NaN inputs convert to zero .

- __host__ __device__ __tile__ inline explicit **operator unsigned long int** () const Conversion operator to unsigned long int data type.

NaN inputs convert to zero if output type is 32-bit. NaN inputs convert to 0x8000000000000000ULL if output type is 64-bit.

- __host__ __device__ __tile__ inline explicit **operator unsigned long long int** () const

Conversion operator to unsigned long long int data type.

NaN inputs convert to 0x8000000000000000ULL .

- __host__ __device__ __tile__ inline explicit **operator unsigned short int** () const Conversion operator to unsigned short int data type.

Clamps too large inputs to the output range. NaN inputs convert to zero .

**Chapter 15. Structs**

**466**

**CUDA Math API Reference Manual, Release 13.5**

**Public Members**

___nv_fp8_storage_t_ **__x**

Storage variable contains the fp8 floating-point data.

## 15.22. __nv_fp8x2_e4m3

struct **__nv_fp8x2_e4m3**

___nv_fp8x2_e4m3_ datatype

This structure implements the datatype for storage and operations on the vector of two fp8 values of e4m3 kind each: with 1 sign, 4 exponent, 1 implicit and 3 explicit mantissa bits. The encoding doesn’t support Infinity. NaNs are limited to 0x7F and 0xFF values.

### **Public Functions**

**__nv_fp8x2_e4m3** () = default Constructor by default.

__host__ __device__ inline explicit **__nv_fp8x2_e4m3** ( const ___half2_ f )

Constructor from ___half2_ data type, relies on __NV_SATFINITE behavior for out-of-range values.

__host__ __device__ inline explicit **__nv_fp8x2_e4m3** ( const ___nv_bfloat162_ f ) Constructor from ___nv_bfloat162_ data type, relies on __NV_SATFINITE behavior for outof-range values.

__host__ __device__ inline explicit **__nv_fp8x2_e4m3** ( const double2 f )

Constructor from double2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

__host__ __device__ inline explicit **__nv_fp8x2_e4m3** ( const float2 f )

Constructor from float2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

__host__ __device__ inline explicit **operator** **___half2_** () const Conversion operator to ___half2_ data type.

__host__ __device__ inline explicit **operator** **___nv_bfloat162_** () const Conversion operator to ___nv_bfloat162_ data type.

__host__ __device__ inline explicit **operator float2** () const Conversion operator to float2 data type.

**15.22. __nv_fp8x2_e4m3**

**467**

**CUDA Math API Reference Manual, Release 13.5**

**Public Members**

___nv_fp8x2_storage_t_ **__x**

Storage variable contains the vector of two fp8 floating-point data values.

## 15.23. __nv_fp8x2_e5m2

struct **__nv_fp8x2_e5m2**

___nv_fp8x2_e5m2_ datatype

This structure implements the datatype for handling two fp8 floating-point numbers of e5m2 kind each: with 1 sign, 5 exponent, 1 implicit and 2 explicit mantissa bits.

The structure implements converting constructors and operators.

### **Public Functions**

**__nv_fp8x2_e5m2** () = default Constructor by default.

__host__ __device__ inline explicit **__nv_fp8x2_e5m2** ( const ___half2_ f ) Constructor from ___half2_ data type, relies on __NV_SATFINITE behavior for out-of-range values.

__host__ __device__ inline explicit **__nv_fp8x2_e5m2** ( const ___nv_bfloat162_ f ) Constructor from ___nv_bfloat162_ data type, relies on __NV_SATFINITE behavior for outof-range values.

__host__ __device__ inline explicit **__nv_fp8x2_e5m2** ( const double2 f ) Constructor from double2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

__host__ __device__ inline explicit **__nv_fp8x2_e5m2** ( const float2 f ) Constructor from float2 data type, relies on __NV_SATFINITE behavior for out-of-range values. __host__ __device__ inline explicit **operator** **___half2_** () const Conversion operator to ___half2_ data type. __host__ __device__ inline explicit **operator** **___nv_bfloat162_** () const Conversion operator to ___nv_bfloat162_ data type. __host__ __device__ inline explicit **operator float2** () const Conversion operator to float2 data type.

**Chapter 15. Structs**

**468**

**CUDA Math API Reference Manual, Release 13.5**

**Public Members**

___nv_fp8x2_storage_t_ **__x**

Storage variable contains the vector of two fp8 floating-point data values.

## 15.24. __nv_fp8x2_e8m0

struct **__nv_fp8x2_e8m0**

___nv_fp8x2_e8m0_ datatype

This structure implements the datatype for storage and operations on the vector of two scale factors of e8m0 kind each.

### **Public Functions**

**__nv_fp8x2_e8m0** () = default Constructor by default.

__host__ __device__ inline explicit **__nv_fp8x2_e8m0** ( const ___half2_ f ) Constructor from ___half2_ data type, relies on __NV_SATFINITE behavior for out-of-range values.

__host__ __device__ inline explicit **__nv_fp8x2_e8m0** ( const ___nv_bfloat162_ f ) Constructor from ___nv_bfloat162_ data type, relies on __NV_SATFINITE behavior for outof-range values.

__host__ __device__ inline explicit **__nv_fp8x2_e8m0** ( const double2 f ) Constructor from double2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

__host__ __device__ inline explicit **__nv_fp8x2_e8m0** ( const float2 f ) Constructor from float2 data type, relies on __NV_SATFINITE behavior for out-of-range values.

__host__ __device__ inline explicit **operator** **___half2_** () const Conversion operator to ___half2_ data type. __host__ __device__ inline explicit **operator** **___nv_bfloat162_** () const Conversion operator to ___nv_bfloat162_ data type.

__host__ __device__ inline explicit **operator float2** () const Conversion operator to float2 data type.

**15.24. __nv_fp8x2_e8m0**

**469**

**CUDA Math API Reference Manual, Release 13.5**

### **Public Members**

___nv_fp8x2_storage_t_ **__x**

Storage variable contains the vector of two scale factor values.

## 15.25. __nv_fp8x2_ue5m3

struct **__nv_fp8x2_ue5m3**

___nv_fp8x2_ue5m3_ datatype

This structure implements the datatype for storage and operations on the vector of two fp8 values of ue5m3 kind each: with no sign, 5 exponent, 1 implicit and 3 explicit mantissa bits. The encoding doesn’t support Infinity. NaNs are limited to 0xFF values.

### **Public Functions**

**__nv_fp8x2_ue5m3** () = default

Constructor by default.

- __host__ __device__ inline explicit **__nv_fp8x2_ue5m3** ( const ___half2_ f )

Constructor from ___half2_ data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

### **See also:**

___nv_cvt_halfraw_to_ue5m3_ for further details

- __host__ __device__ inline explicit **__nv_fp8x2_ue5m3** ( const ___nv_bfloat162_ f )

Constructor from ___nv_bfloat162_ data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

### **See also:**

___nv_cvt_bfloat16raw_to_ue5m3_ for further details

- __host__ __device__ inline explicit **__nv_fp8x2_ue5m3** ( const double2 f )

Constructor from double2 data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

### **See also:**

___nv_cvt_double_to_ue5m3_ for further details

- __host__ __device__ inline explicit **__nv_fp8x2_ue5m3** ( const float2 f )

Constructor from float2 data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

**Chapter 15. Structs**

**470**

**CUDA Math API Reference Manual, Release 13.5**

### **See also:**

___nv_cvt_float_to_ue5m3_ for further details

- __host__ __device__ inline explicit **operator** **___half2_** () const Conversion operator to ___half2_ data type.

- __host__ __device__ inline explicit **operator** **___nv_bfloat162_** () const Conversion operator to ___nv_bfloat162_ data type.

- __host__ __device__ inline explicit **operator float2** () const Conversion operator to float2 data type.

### **Public Members**

___nv_fp8x2_storage_t_ **__x**

Storage variable contains the vector of two fp8 floating-point data values.

## 15.26. __nv_fp8x4_e4m3

### struct **__nv_fp8x4_e4m3**

___nv_fp8x4_e4m3_ datatype

This structure implements the datatype for storage and operations on the vector of four fp8 values of e4m3 kind each: with 1 sign, 4 exponent, 1 implicit and 3 explicit mantissa bits. The encoding doesn’t support Infinity. NaNs are limited to 0x7F and 0xFF values.

### **Public Functions**

- **__nv_fp8x4_e4m3** () = default

Constructor by default.

- __host__ __device__ inline explicit **__nv_fp8x4_e4m3** ( const ___half2_ flo, const ___half2_ fhi ) Constructor from a pair of ___half2_ data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp8x4_e4m3** ( const ___nv_bfloat162_ flo, const ___nv_bfloat162_ fhi )

Constructor from a pair of ___nv_bfloat162_ data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp8x4_e4m3** ( const double4 f ) Constructor from double4 vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- __host__ __device__ inline explicit **__nv_fp8x4_e4m3** ( const double4_16a f ) Constructor from double4_16a vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

**15.26. __nv_fp8x4_e4m3**

**471**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ inline explicit **__nv_fp8x4_e4m3** ( const double4_32a f ) Constructor from double4_32a vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

__host__ __device__ inline explicit **__nv_fp8x4_e4m3** ( const float4 f ) Constructor from float4 vector data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- __host__ __device__ inline explicit **operator float4** () const Conversion operator to float4 vector data type.

### **Public Members**

___nv_fp8x4_storage_t_ **__x**

Storage variable contains the vector of four fp8 floating-point data values.

## 15.27. __nv_fp8x4_e5m2

### struct **__nv_fp8x4_e5m2**

___nv_fp8x4_e5m2_ datatype

This structure implements the datatype for handling four fp8 floating-point numbers of e5m2 kind each: with 1 sign, 5 exponent, 1 implicit and 2 explicit mantissa bits.

The structure implements converting constructors and operators.

### **Public Functions**

- **__nv_fp8x4_e5m2** () = default

   - Constructor by default.

- __host__ __device__ inline explicit **__nv_fp8x4_e5m2** ( const ___half2_ flo, const ___half2_ fhi ) Constructor from a pair of ___half2_ data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp8x4_e5m2** ( const ___nv_bfloat162_ flo, const ___nv_bfloat162_ fhi )

Constructor from a pair of ___nv_bfloat162_ data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp8x4_e5m2** ( const double4 f ) Constructor from double4 vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- __host__ __device__ inline explicit **__nv_fp8x4_e5m2** ( const double4_16a f ) Constructor from double4_16a vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

**Chapter 15. Structs**

**472**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ inline explicit **__nv_fp8x4_e5m2** ( const double4_32a f ) Constructor from double4_32a vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp8x4_e5m2** ( const float4 f ) Constructor from float4 vector data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- __host__ __device__ inline explicit **operator float4** () const Conversion operator to float4 vector data type.

### **Public Members**

___nv_fp8x4_storage_t_ **__x**

Storage variable contains the vector of four fp8 floating-point data values.

## 15.28. __nv_fp8x4_e8m0

struct **__nv_fp8x4_e8m0**

___nv_fp8x4_e8m0_ datatype

This structure implements the datatype for storage and operations on the vector of scale factors of e8m0 kind each.

### **Public Functions**

- **__nv_fp8x4_e8m0** () = default Constructor by default.

- __host__ __device__ inline explicit **__nv_fp8x4_e8m0** ( const ___half2_ flo, const ___half2_ fhi ) Constructor from a pair of ___half2_ data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp8x4_e8m0** ( const ___nv_bfloat162_ flo, const ___nv_bfloat162_ fhi )

Constructor from a pair of ___nv_bfloat162_ data type values, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp8x4_e8m0** ( const double4 f ) Constructor from double4 vector data type, relies on __NV_SATFINITE behavior for outof-range values.

- __host__ __device__ inline explicit **__nv_fp8x4_e8m0** ( const double4_16a f ) Constructor from double4_16a vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

- __host__ __device__ inline explicit **__nv_fp8x4_e8m0** ( const double4_32a f ) Constructor from double4_32a vector data type, relies on __NV_SATFINITE behavior for out-of-range values.

**15.28. __nv_fp8x4_e8m0**

**473**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ inline explicit **__nv_fp8x4_e8m0** ( const float4 f )

Constructor from float4 vector data type, relies on __NV_SATFINITE behavior for out-ofrange values.

- __host__ __device__ inline explicit **operator float4** () const

Conversion operator to float4 vector data type.

### **Public Members**

___nv_fp8x4_storage_t_ **__x**

Storage variable contains the vector of four scale factor values.

## 15.29. __nv_fp8x4_ue5m3

### struct **__nv_fp8x4_ue5m3**

___nv_fp8x4_ue5m3_ datatype

This structure implements the datatype for storage and operations on the vector of four fp8 values of ue5m3 kind each: with no sign, 5 exponent, 1 implicit and 3 explicit mantissa bits. The encoding doesn’t support Infinity. NaNs are limited to 0xFF values.

### **Public Functions**

**__nv_fp8x4_ue5m3** () = default

Constructor by default.

- __host__ __device__ inline explicit **__nv_fp8x4_ue5m3** ( const ___half2_ flo, const ___half2_ fhi ) Constructor from a pair of ___half2_ data type values, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

### **See also:**

___nv_cvt_float_to_ue5m3_ for further details

- __host__ __device__ inline explicit **__nv_fp8x4_ue5m3** ( const ___nv_bfloat162_ flo, const ___nv_bfloat162_ fhi )

Constructor from a pair of ___nv_bfloat162_ data type values, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

### **See also:**

___nv_cvt_bfloat16raw_to_ue5m3_ for further details

**Chapter 15. Structs**

**474**

**CUDA Math API Reference Manual, Release 13.5**

- __host__ __device__ inline explicit **__nv_fp8x4_ue5m3** ( const double4 f )

Constructor from double4 vector data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

### **See also:**

___nv_cvt_double_to_ue5m3_ for further details

- __host__ __device__ inline explicit **__nv_fp8x4_ue5m3** ( const double4_16a f )

Constructor from double4_16a vector data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

### **See also:**

___nv_cvt_double_to_ue5m3_ for further details

- __host__ __device__ inline explicit **__nv_fp8x4_ue5m3** ( const double4_32a f )

Constructor from double4_32a vector data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

### **See also:**

___nv_cvt_double_to_ue5m3_ for further details

- __host__ __device__ inline explicit **__nv_fp8x4_ue5m3** ( const float4 f )

Constructor from float4 vector data type, relies on __NV_SATFINITE behavior for large input values and cudaRoundNearest for rounding.

### **See also:**

___nv_cvt_float_to_ue5m3_ for further details

- __host__ __device__ inline explicit **operator float4** () const

Conversion operator to float4 vector data type.

### **Public Members**

___nv_fp8x4_storage_t_ **__x**

Storage variable contains the vector of four fp8 floating-point data values.

## 15.30. __nv_tf32

### struct **__nv_tf32**

___nv_tf32_ datatype

This structure implements the datatype for storing Tensor Float 32 numbers. This format uses 19 bits to represent its value: 1 sign bit, 8 bits for the exponent, and 10 bits of precision for the

**15.30. __nv_tf32**

**475**

**CUDA Math API Reference Manual, Release 13.5**

mantissa. The storage size of this type is 32 bits in total and it requires a 4-byte alignment. The arrangement of the value bits within the 32 bits of storage is unspecified.

This type is implemented in the cuda_tf32.h header. Currently, the ___nv_tf32_ type may only be used in tile code. It provides scalar constructors and conversion operators for basic numeric types. ___nv_tf32_ may also be used as the element of a tile (e.g. cuda::tiles::tile<__nv_tf32, cuda::tiles::shape<4>> ) and passed to CUDA Tile C++ APIs. The supported CUDA Tile C++ APIs include conversions to other numeric types, memory operations, and matrix multiplication. For details on these operations, please see the CUDA Tile C++ API Reference.

### **Public Functions**

- __tile__ inline **__nv_tf32** () Constructor by default.

Empty default constructor, result is uninitialized.

- __tile__ explicit **__nv_tf32** ( ___half_ x )

   - Construct ___nv_tf32_ from ___half_ input using default round-to-nearest-even rounding mode.

- __tile__ explicit **__nv_tf32** ( ___nv_bfloat16_ x ) Construct ___nv_tf32_ from ___nv_bfloat16_ input using default round-to-nearest-even rounding mode.

- __tile__ explicit **__nv_tf32** ( double x ) Construct ___nv_tf32_ from double input using default round-to-nearest-even rounding mode.

- __tile__ explicit **__nv_tf32** ( float x )

Construct ___nv_tf32_ from float input using default round-to-nearest-even rounding mode.

- __tile__ explicit **__nv_tf32** ( int x )

Construct ___nv_tf32_ from int input using default round-to-nearest-even rounding mode.

- __tile__ explicit **__nv_tf32** ( long int x )

   - Construct ___nv_tf32_ from long int input using default round-to-nearest-even rounding mode.

- __tile__ explicit **__nv_tf32** ( long long int x )

   - Construct ___nv_tf32_ from long long int input using default round-to-nearest-even rounding mode.

- __tile__ explicit **__nv_tf32** ( short int x )

Construct ___nv_tf32_ from short int input using default round-to-nearest-even rounding mode.

- __tile__ explicit **__nv_tf32** ( unsigned int x )

   - Construct ___nv_tf32_ from unsigned int input using default round-to-nearest-even rounding mode.

- __tile__ explicit **__nv_tf32** ( unsigned long int x )

   - Construct ___nv_tf32_ from unsigned long int input using default round-to-nearest-even rounding mode.

**Chapter 15. Structs**

**476**

**CUDA Math API Reference Manual, Release 13.5**

- __tile__ explicit **__nv_tf32** ( unsigned long long int x )

Construct ___nv_tf32_ from unsigned long long int input using default round-to-nearesteven rounding mode.

- __tile__ explicit **__nv_tf32** ( unsigned short int x )

Construct ___nv_tf32_ from unsigned short int input using default round-to-nearesteven rounding mode.

__tile__ explicit **operator** **___half_** () const Conversion operator to ___half_ data type using default round-to-nearest-even rounding mode.

- __tile__ explicit **operator** **___nv_bfloat16_** () const Conversion operator to ___nv_bfloat16_ data type using default round-to-nearest-even rounding mode.

- __tile__ explicit **operator bool** () const

Conversion operator to bool data type.

+0 and -0 inputs convert to false . Non-zero inputs, including NaN, convert to true .

- __tile__ explicit **operator char** () const

Conversion operator to an implementation-defined char data type.

Finite inputs are truncated toward zero. Behavior is undefined for NaN, infinities, and finite inputs whose result after truncation toward zero is outside the representable range of the destination type.

- __tile__ explicit **operator double** () const Conversion operator to double data type.

- __tile__ explicit **operator float** () const Conversion operator to float data type.

- __tile__ explicit **operator int** () const Conversion operator to int data type.

Finite inputs are truncated toward zero. Behavior is undefined for NaN, infinities, and finite inputs whose result after truncation toward zero is outside the representable range of the destination type.

- __tile__ explicit **operator long int** () const Conversion operator to long int data type.

Finite inputs are truncated toward zero. Behavior is undefined for NaN, infinities, and finite inputs whose result after truncation toward zero is outside the representable range of the destination type.

- __tile__ explicit **operator long long int** () const

Conversion operator to long long int data type.

Finite inputs are truncated toward zero. Behavior is undefined for NaN, infinities, and finite inputs whose result after truncation toward zero is outside the representable range of the destination type.

- __tile__ explicit **operator short int** () const Conversion operator to short int data type.

**15.30. __nv_tf32**

**477**

**CUDA Math API Reference Manual, Release 13.5**

Finite inputs are truncated toward zero. Behavior is undefined for NaN, infinities, and finite inputs whose result after truncation toward zero is outside the representable range of the destination type.

- __tile__ explicit **operator signed char** () const

Conversion operator to signed char data type.

Finite inputs are truncated toward zero. Behavior is undefined for NaN, infinities, and finite inputs whose result after truncation toward zero is outside the representable range of the destination type.

### __tile__ explicit **operator unsigned char** () const

Conversion operator to unsigned char data type.

Finite inputs are truncated toward zero. Behavior is undefined for NaN, infinities, and finite inputs whose result after truncation toward zero is outside the representable range of the destination type.

### __tile__ explicit **operator unsigned int** () const

Conversion operator to unsigned int data type.

Finite inputs are truncated toward zero. Behavior is undefined for NaN, infinities, and finite inputs whose result after truncation toward zero is outside the representable range of the destination type.

### __tile__ explicit **operator unsigned long int** () const

Conversion operator to unsigned long int data type.

Finite inputs are truncated toward zero. Behavior is undefined for NaN, infinities, and finite inputs whose result after truncation toward zero is outside the representable range of the destination type.

### __tile__ explicit **operator unsigned long long int** () const

Conversion operator to unsigned long long int data type.

Finite inputs are truncated toward zero. Behavior is undefined for NaN, infinities, and finite inputs whose result after truncation toward zero is outside the representable range of the destination type.

### __tile__ explicit **operator unsigned short int** () const

Conversion operator to unsigned short int data type.

Finite inputs are truncated toward zero. Behavior is undefined for NaN, infinities, and finite inputs whose result after truncation toward zero is outside the representable range of the destination type.

**___half_** ___half_ data type **___half2_** ___half2_ data type **___half2_raw_** ___half2_raw_ data type **___half_raw_** ___half_raw_ data type **___nv_bfloat16_** nv_bfloat16 datatype

**Chapter 15. Structs**

**478**

**CUDA Math API Reference Manual, Release 13.5**

### **___nv_bfloat162_**

nv_bfloat162 datatype

**___nv_bfloat162_raw_** ___nv_bfloat162_raw_ data type

- **___nv_bfloat16_raw_** ___nv_bfloat16_raw_ data type

- **___nv_fp4_e2m1_** ___nv_fp4_e2m1_ datatype

- **___nv_fp4x2_e2m1_** ___nv_fp4x2_e2m1_ datatype

- **___nv_fp4x4_e2m1_** ___nv_fp4x4_e2m1_ datatype

- **___nv_fp6_e2m3_** ___nv_fp6_e2m3_ datatype

- **___nv_fp6_e3m2_** ___nv_fp6_e3m2_ datatype

- **___nv_fp6x2_e2m3_** ___nv_fp6x2_e2m3_ datatype

- **___nv_fp6x2_e3m2_** ___nv_fp6x2_e3m2_ datatype

- **___nv_fp6x4_e2m3_** ___nv_fp6x4_e2m3_ datatype

- **___nv_fp6x4_e3m2_**

   - ___nv_fp6x4_e3m2_ datatype

- **___nv_fp8_e4m3_** ___nv_fp8_e4m3_ datatype

- **___nv_fp8_e5m2_** ___nv_fp8_e5m2_ datatype

- **___nv_fp8_e8m0_** ___nv_fp8_e8m0_ datatype

- **___nv_fp8_ue5m3_**

   - ___nv_fp8_ue5m3_ datatype

- **___nv_fp8x2_e4m3_** ___nv_fp8x2_e4m3_ datatype

- **___nv_fp8x2_e5m2_** ___nv_fp8x2_e5m2_ datatype

- **___nv_fp8x2_e8m0_**

   - ___nv_fp8x2_e8m0_ datatype

- **___nv_fp8x2_ue5m3_**

   - ___nv_fp8x2_ue5m3_ datatype

- **___nv_fp8x4_e4m3_**

   - ___nv_fp8x4_e4m3_ datatype

**15.30. __nv_tf32**

**479**

**CUDA Math API Reference Manual, Release 13.5**

### **___nv_fp8x4_e5m2_**

___nv_fp8x4_e5m2_ datatype

- **___nv_fp8x4_e8m0_**

   - ___nv_fp8x4_e8m0_ datatype

- **___nv_fp8x4_ue5m3_**

   - ___nv_fp8x4_ue5m3_ datatype

**___nv_tf32_**

- ___nv_tf32_ datatype

**Chapter 15. Structs**

**480**
