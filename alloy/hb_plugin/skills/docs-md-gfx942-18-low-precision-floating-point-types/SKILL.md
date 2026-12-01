---
name: docs-md-gfx942-18-low-precision-floating-point-types
description: "AMD Matrix Core Programming on CDNA3: Low-Precision Floating-Point Types (vendor documentation for AMD gfx942 (CDNA3))."
when: "when you need AMD Matrix Core Programming on CDNA3: Low-Precision Floating-Point Types while writing a kernel for AMD gfx942 (CDNA3)."
---

## Low-Precision Floating-Point Types

A binary representation of a floating-point number consists of `n` bits, where `m` of `n` bits represent the mantissa, 1 bit determines the sign and `n-m-1` bits represent the exponent. The following image illustrates the binary format of a floating-point number and how the exponent and mantissa are calculated based on its binary representation.

```{image} ./images/binary_format_2.png
:label: binary_repr
:alt: fp_binary_repr
:width: 60%
:align: center
:max-width: 700px
```

<p style="text-align:center">
<em>Figure 1: Binary representation of a floating-point number.</em>
</p>

Floating-point types are characterized by the number of bits used for the exponent and for the mantissa. Increasing the exponent width extends the range of representable values, while increasing the mantissa width improves precision. Since all floating-point types include the sign bit, a shorthand notation typically specifies only the exponent and mantissa widths. For example, the E4M3 type is an 8-bit floating-point type with 4-bit exponent and 3-bit mantissa. Additionally, a floating-point type is specified by exponent bias - a number that is subtracted from the exponent during conversion from binary format to real value. Given the exponent width, mantissa width, and exponent bias, one can convert the binary representation of a floating-point type (except E8M0) into its real value using the following equation:

```{image} ./images/g81.png
:label: fp_cvt
:alt: fp_cvt
:width: 50%
:align: center
:max-width: 500px
```

<p style="text-align:center">
<em>Figure 2: Conversion to real value from binary representation for floating-point numbers.</em>
</p>

Please note that the equation takes different forms depending on whether the exponent is zero or not. Often, certain exponent and mantissa values are reserved for special values (e.g. `NaN`, `Infinity`), which limits the range of representable real numbers. For example, the FP16 type has 5-bit exponent with a nominal range of `[0, 1, ... 2^5-1] = [0, 1, ... 31]`. However, the exponent value `E = 31` is reserved for `NaN` (if the mantissa `M != 0`) and `infinity` (if the mantissa `M = 0`). Therefore, the largest exponent value that can represent a real number is `E = 30`.

The following table summarizes low-precision types commonly used in modern AI/ML workloads:

<p align="center">

| Width | Shorthand  | Exp. bias   | Range | Zero | NaN | Infinity
| -------- | :------: |  :-------: |  ------- | :-------: | :-------: | :-------: |
| 16-Bit |  |   |   |   |
|  | E5M10 (FP16)  | 15  |  ±65504 | S 00000 0000000000 | S 11111 xxxxxxxxxx | S 11111 0000000000
|  | E8M7 (BF16)    | 127 |  ±3.3895 * 10^38 | S 00000000 0000000 | S 11111111 xxxxxxx | S 11111111 0000000
| 8-Bit |   |   |   |   |
|   | E4M3FN (FP8, OCP)  | 7   | ±448 | S 0000 000 | S 1111 111 | n/a
|   | E4M3FNUZ (FP8)      | 8   |  ±240 | 0 0000 000 | 1 0000 000 | n/a
|   | E5M2 (BF8, OCP)    | 15  |  ±57344 | S 00000 00 | S 11111 {01, 10 11} | S 11111 00
|   | E5M2FNUZ (BF8)      | 16  |  ±57344 | 0 00000 00 | S 00000 00 | n/a
|   | E8M0          | 127 | 2^(±127) | n/a | 11111111  | n/a
| 6-Bit |   |   |   |   |
|   | E2M3          | 1   |   ±7.5 | S 00 000 | n/a | n/a
|   | E3M2 (BF6)    | 3   |   ±28 | S 000 00 | n/a | n/a
| 4-Bit  |     |   |  |  | |
|  | E2M1 (FP4)    | 1  | ±6 | S 00 0 | n/a | n/a

</p>

Please note that the E4M3 type has two variants: E4M3FN and E4M3FNUZ. Both E4M3FN and E4M3FNUZ use 4 bits for the exponent and 3 bits for the mantissa. They use different exponent biases and differ in the special values they can represent. Neither variant supports infinities, which is why their notations include FN (FiNite). However, E4M3FN supports `+0`, `-0`, `+NaN` and `-Nan`, while E4M3FNUZ supports only `+0` and `NaN`, hence `UZ` (Unsigned Zero). The image below demonstrates how to convert a binary sequence into a real value, using E4M3FNUZ type as an example:

```{image} ./images/e4m3fnuz.png
:label: e4m3fnuz
:alt: e4m3fnuz
:width: 60%
:align: center
:max-width: 550px
```

<p style="text-align:center">
<em>Figure 3: E4M3FNUZ encoding details.</em>
</p>

FP8 types are divided into E4M3 and E5M2 formats. The E5M2 format is sometimes referred to as BF8, similar to BF16, where exponent width is larger compared to FP16. Similar to E4M3, E5M2 is further subdivided into two variants: E5M2 (OCP) and E5M2FNUZ. The AMD CDNA™3 architecture uses FNUZ variants for both E4M3 and E5M2, whereas the CDNA™4 architecture uses E4M3FN and E5M2 (OCP) variants. E4M3FN and E5M2 are standardized formats defined by the Open Compute Project (OCP). For detailed specifications, see the [OCP Microscaling Formats (MX) Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) and the [ONNX documentation](https://onnx.ai/onnx/technical/float8.html). For visualization of FP8 values and their binary representations please refer to the [FP8 Data table](https://asawicki.info/articles/fp8_tables.php). Additionally, see the chapter ["Low-precision floating-point types"](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/low_fp_types.html) in the AMD ROCm™ documentation for details on using low-precision types in HIP.

There is a special 8-bit format, E8M0, which is not used as a standard element data type but instead serves as a scale factor for microscaling types and block-scaled MFMA operations (discussed later in this article). Its value is calculated according to the equation below:

```{image} ./images/e8m0.png
:label: e8m0
:alt: e8m0
:width: 35%
:align: center
:max-width: 400px
```

<p style="text-align:center">
<em>Figure 4: E8M0 encoding details.</em>
</p>

The exponent value `E = 255` is reserved for `NaN` values, limiting the range of representable real numbers to `[2^-127 ... 2^127]`.

Similar to FP8, FP6 has two formats: E2M3 and E3M2. The latter, E3M2, is often referred to as BF6 due to its larger exponent width compared to E2M3.
