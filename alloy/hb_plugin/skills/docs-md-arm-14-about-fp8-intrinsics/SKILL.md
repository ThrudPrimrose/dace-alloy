---
name: docs-md-arm-14-about-fp8-intrinsics
description: "Arm ACLE: About FP8 intrinsics (vendor documentation for Arm NEON, SVE and SME)."
when: "you need Arm ACLE: About FP8 intrinsics while writing a kernel for Arm NEON, SVE and SME."
---

# About FP8 intrinsics

The specification for FP8 intrinsics is in
[**Beta** state](#support-levels).

Each 8-bit floating point intrinsic call has a parameter to define the format
and scale of the operands, and the overflow behavior, as applicable to each
operation. This parameter is typically declared as `fpm_t fpm`.

```c
  typedef uint64_t fpm_t;
```

The bits of an argument to an `fpm` parameter are interpreted as follows:

| **Bit range** | **Name**       | **Meaning**                                                        |
| ------------- | -------------- | ------------------------------------------------------------------ |
| 0-2           | `src1_format`  | first source operand format:  0 - FP8 E5M2, 1 - FP8 E4M3           |
| 3-5           | `src2_format`  | second source operand format: 0 - FP8 E5M2, 1 - FP8 E4M3           |
| 6-8           | `dst_format`   | destination format: 0  - FP8 E5M2, 1 - FP8 E4M3                    |
| 9-13          |                | must be zero                                                       |
| 14            | `overflow_mul` | overflow behavior for multiplication instructions:                 |
|               |                |   0 - generate infinity, 1 - generate maximum normal number        |
| 15            | `overflow_cvt` | overflow behavior for conversion instructions:                     |
|               |                |   0 - generate infinity or NaN, 1 - generate maximum normal number |
| 16-22         | `lscale`       | downscaling value                                                  |
| 23            |                | must be zero                                                       |
| 24-31         | `nscale`       | scaling value for conversions                                      |
| 32-37         | `lscale2`      | downscaling value for conversions of the second input stream       |
| 38-63         |                | must be zero                                                       |

Bit patterns other than those described in this table are invalid. Passing an invalid value as an argument
to an FP8 intrinsic results in undefined behavior.

The ACLE declares several helper types and intrinsics to
facilitate construction of `fpm` arguments. The helper intrinsics do not have
side effects and their return values depend only on their parameters.

Passing an out of range argument to a helper intrinsic results in the intrinsic
returning an indeterminate value. Passing such an indeterminate value as
an argument to an FP8 intrinsic results in undefined behavior.

The helper types and intrinsics are available after including any of
[`<arm_neon.h>`](#arm_neon.h), [`<arm_sve.h>`](#arm_sve.h), or
[`<arm_sme.h>`](#arm_sme.h).

Note: where a helper intrinsic description refers to updating the FP8 mode it
means the intrinsic only modifies the bits of the input `fpm_t` parameter that
correspond to the new mode and returns the resulting value. No side effects, such
as changing processor state, occur.

Individual FP8 intrinsics are described in their respective
Advanced SIMD (Neon), SVE, and SME sections.

## Support enumerations

```c
enum __ARM_FPM_FORMAT {
  __ARM_FPM_E5M2,
  __ARM_FPM_E4M3,
};

enum __ARM_FPM_OVERFLOW {
  __ARM_FPM_INFNAN,
  __ARM_FPM_SATURATE,
};
```

## Helper intrinsics

```c
  fpm_t __arm_fpm_init();
```
Initializes a value, suitable for use as an `fpm` argument in FP8 mode.
The value corresponds to a mode of operation where:
  * The source and destination operands are interpreted as E5M2.
  * Overflow behavior is to yield infinity or NaN, depending on operation.
  * No scaling occurs.

```c
  fpm_t __arm_set_fpm_src1_format(fpm_t fpm, enum __ARM_FPM_FORMAT format);
  fpm_t __arm_set_fpm_src2_format(fpm_t fpm, enum __ARM_FPM_FORMAT format);
```
Updates the FP8 mode to set the first or the second source operand format,
respectively.

```c
  fpm_t __arm_set_fpm_dst_format(fpm_t fpm,  enum __ARM_FPM_FORMAT format);
```
Updates the FP8 mode to set the destination format.

```c
  fpm_t __arm_set_fpm_overflow_cvt(fpm_t fpm, enum __ARM_FPM_OVERFLOW behavior);
```
Updates the FP8 mode to set the overflow behavior for conversion operations.

``` c
  fpm_t __arm_set_fpm_overflow_mul(fpm_t fpm, enum __ARM_FPM_OVERFLOW behavior);
```
Updates the FP8 mode to set the overflow behavior for multiplicative
operations.

``` c
  fpm_t __arm_set_fpm_lscale(fpm_t fpm, uint64_t scale);
```
Updates the FP8 mode to set the downscaling value subtracted from:
* The product or the sum-of-products exponent, for multiplication instructions
  with FP8 operands.
* The result exponent, for instructions converting the first FP8
  input data stream to other floating-point formats.

The valid range for the `scale` parameter is [0, 127], inclusive.

``` c
  fpm_t __arm_set_fpm_lscale2(fpm_t fpm, uint64_t scale);
```
Updates the FP8 mode to set the downscaling value subtracted from the
result exponent for instructions converting the second FP8 input data
stream to other floating-point formats.

The valid range for the `scale` parameter is [0, 63], inclusive.

``` c
  fpm_t __arm_set_fpm_nscale(fpm_t fpm,  int64_t scale);
```
Updates the FP8 mode to set the scaling value added to the operand's
exponent for instructions converting other floating-point formats to an
FP8 format.

The valid range for the `scale` parameter is [-128, 127], inclusive.
