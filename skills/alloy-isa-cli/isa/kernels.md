# Math kernels — functions as intrinsics (generated, do not edit)

Every function comes as a ladder of C functions built from intrinsics; copy one into the loop's translation unit and the call disappears. Get them with `python -m alloy.isa kernel <isa> <function> <dtype>`; add `--max-ulp N` or `--max-abs E` for the cheapest one that holds a bound.

- **strict**: libm's answer on every special input: NaN, infinities, signed zeros, subnormals and huge arguments are correct, and lanes the vector path cannot hold take one cold branch to scalar libm. Other inputs are within the listed ulp: strict guarantees the domain.
- **relaxed**: no branch. Holds under the contract below and gives garbage outside it. Pick it when the inputs are known finite and in range.
- **fast**: `relaxed` at a lower degree, about half the digits. Pick it when the result feeds a tolerance, an activation, or a first guess.
- **mid3, mid2, mid1**: the rungs between `relaxed` and `fast`, `relaxed`'s program at lower degrees. A function has only the rungs whose degree differs, numbered from the cheapest up.

`strict` is a compile error under `-ffast-math` or `-fassociative-math`: reassociation undoes its error compensation; so is every `log1p`, which has no kernel under reassociation: call the library there. The `relaxed` `pow` carries its logarithm as a double word and refuses the same way: take the next rung down there. The other `relaxed` and `fast` kernels build under both at up to 2.5 times the listed error. `relaxed` and `fast` do not preserve the sign of a zero, and a kernel's division may raise FP flags on valid input. A rung below `relaxed` misses a bounded function's bound by up to its absolute error: its `cos(0)` may be 0.99999999998 or 1.00000000000007, so clamp before `acos` or `sqrt(1 - c*c)`.

Inline them only when the loop has other work: the gain over a library call is the call and its spills. It is not universal: `atan` and AVX2 `sinh` lose to the libraries, and SVML `exp` and `pow` are about even. All kernels beat scalar libm by 4x to 13x. `python -m alloy.isa time <isa> <function> <dtype>` measures every rung and the library calls on the machine at hand. ULP is the worst error against a wider libm: over every input of the range for a one-argument f32 kernel (marked `all`), sampled for the others, where it is not a proven bound.

| function | dtype | level | ulp | inputs | intrinsics (avx512) | branch | contract |
|---|---|---|---:|---|---:|---|---|
| sin | f64 | strict | 2.6 | sampled | 62 | cold | any input; vector path for finite, \|x\| <= 1.04858e+06 |
| sin | f64 | relaxed | 1.55 | sampled | 32 | none | finite, \|x\| <= 1.04858e+06 |
| sin | f64 | mid2 | 3.06 | sampled | 30 | none | finite, \|x\| <= 1.04858e+06 |
| sin | f64 | mid1 | 617 | sampled | 28 | none | finite, \|x\| <= 1.04858e+06 |
| sin | f64 | fast | 2.12e+05 | sampled | 24 | none | finite, \|x\| <= 1.04858e+06 |
| sin | f32 | strict | 2.98 | all | 54 | cold | any input; vector path for finite, \|x\| <= 8192 |
| sin | f32 | relaxed | 1.8 | all | 24 | none | finite, \|x\| <= 8192 |
| sin | f32 | mid1 | 20.5 | all | 22 | none | finite, \|x\| <= 8192 |
| sin | f32 | fast | 688 | all | 20 | none | finite, \|x\| <= 8192 |
| cos | f64 | strict | 2.61 | sampled | 70 | cold | any input; vector path for finite, \|x\| <= 1.04858e+06 |
| cos | f64 | relaxed | 1.71 | sampled | 38 | none | finite, \|x\| <= 1.04858e+06 |
| cos | f64 | mid2 | 2.98 | sampled | 36 | none | finite, \|x\| <= 1.04858e+06 |
| cos | f64 | mid1 | 617 | sampled | 34 | none | finite, \|x\| <= 1.04858e+06 |
| cos | f64 | fast | 2.12e+05 | sampled | 30 | none | finite, \|x\| <= 1.04858e+06 |
| cos | f32 | strict | 2.9 | all | 62 | cold | any input; vector path for finite, \|x\| <= 8192 |
| cos | f32 | relaxed | 1.79 | all | 30 | none | finite, \|x\| <= 8192 |
| cos | f32 | mid1 | 20.5 | all | 28 | none | finite, \|x\| <= 8192 |
| cos | f32 | fast | 688 | all | 26 | none | finite, \|x\| <= 8192 |
| tan | f64 | strict | 1.64 | sampled | 77 | cold | any input; vector path for finite, \|x\| <= 1.04858e+06 |
| tan | f64 | relaxed | 3.77 | sampled | 47 | none | finite, \|x\| <= 1.04858e+06 |
| tan | f64 | mid3 | 291 | sampled | 43 | none | finite, \|x\| <= 1.04858e+06 |
| tan | f64 | mid2 | 4.07e+03 | sampled | 41 | none | finite, \|x\| <= 1.04858e+06 |
| tan | f64 | mid1 | 8.01e+05 | sampled | 37 | none | finite, \|x\| <= 1.04858e+06 |
| tan | f64 | fast | 1.58e+08 | sampled | 31 | none | finite, \|x\| <= 1.04858e+06 |
| tan | f32 | strict | 1.74 | all | 63 | cold | any input; vector path for finite, \|x\| <= 8192 |
| tan | f32 | relaxed | 2.75 | all | 33 | none | finite, \|x\| <= 8192 |
| tan | f32 | mid2 | 5.85 | all | 31 | none | finite, \|x\| <= 8192 |
| tan | f32 | mid1 | 61.2 | all | 29 | none | finite, \|x\| <= 8192 |
| tan | f32 | fast | 985 | all | 25 | none | finite, \|x\| <= 8192 |
| exp | f64 | strict | 0.842 | sampled | 51 | cold | any input; vector path for finite, \|x\| <= 700 |
| exp | f64 | relaxed | 0.914 | sampled | 38 | none | finite, \|x\| <= 700 |
| exp | f64 | mid3 | 3.17 | sampled | 36 | none | finite, \|x\| <= 700 |
| exp | f64 | mid2 | 9.58e+03 | sampled | 32 | none | finite, \|x\| <= 700 |
| exp | f64 | mid1 | 4.47e+05 | sampled | 30 | none | finite, \|x\| <= 700 |
| exp | f64 | fast | 2.43e+07 | sampled | 28 | none | finite, \|x\| <= 700 |
| exp | f32 | strict | 0.879 | all | 41 | cold | any input; vector path for finite, \|x\| <= 87 |
| exp | f32 | relaxed | 0.89 | all | 28 | none | finite, \|x\| <= 87 |
| exp | f32 | mid1 | 2.25 | all | 26 | none | finite, \|x\| <= 87 |
| exp | f32 | fast | 72.8 | all | 24 | none | finite, \|x\| <= 87 |
| exp2 | f64 | strict | 0.868 | sampled | 48 | cold | any input; vector path for finite, \|x\| <= 1009.9 |
| exp2 | f64 | relaxed | 0.984 | sampled | 35 | none | finite, \|x\| <= 1009.9 |
| exp2 | f64 | mid3 | 2.66 | sampled | 33 | none | finite, \|x\| <= 1009.9 |
| exp2 | f64 | mid2 | 7.5e+03 | sampled | 29 | none | finite, \|x\| <= 1009.9 |
| exp2 | f64 | mid1 | 4e+05 | sampled | 27 | none | finite, \|x\| <= 1009.9 |
| exp2 | f64 | fast | 1.75e+07 | sampled | 25 | none | finite, \|x\| <= 1009.9 |
| exp2 | f32 | strict | 0.954 | all | 36 | cold | any input; vector path for finite, \|x\| <= 125.51 |
| exp2 | f32 | relaxed | 2.11 | all | 23 | none | finite, \|x\| <= 125.51 |
| exp2 | f32 | fast | 45 | all | 21 | none | finite, \|x\| <= 125.51 |
| exp10 | f64 | strict | 1.08 | sampled | 48 | cold | any input; vector path for finite, \|x\| <= 304.01 |
| exp10 | f64 | relaxed | 1.02 | sampled | 35 | none | finite, \|x\| <= 304.01 |
| exp10 | f64 | mid3 | 2.71 | sampled | 33 | none | finite, \|x\| <= 304.01 |
| exp10 | f64 | mid2 | 7.5e+03 | sampled | 29 | none | finite, \|x\| <= 304.01 |
| exp10 | f64 | mid1 | 4e+05 | sampled | 27 | none | finite, \|x\| <= 304.01 |
| exp10 | f64 | fast | 1.75e+07 | sampled | 25 | none | finite, \|x\| <= 304.01 |
| exp10 | f32 | strict | 1.04 | all | 36 | cold | any input; vector path for finite, \|x\| <= 37.784 |
| exp10 | f32 | relaxed | 2.19 | all | 23 | none | finite, \|x\| <= 37.784 |
| exp10 | f32 | fast | 45 | all | 21 | none | finite, \|x\| <= 37.784 |
| expm1 | f64 | strict | 1.44 | sampled | 58 | cold | any input; vector path for finite, -40 <= x <= 700 |
| expm1 | f64 | relaxed | 1.62 | sampled | 40 | none | finite, -40 <= x <= 700 |
| expm1 | f64 | mid3 | 16.8 | sampled | 38 | none | finite, -40 <= x <= 700 |
| expm1 | f64 | mid2 | 879 | sampled | 36 | none | finite, -40 <= x <= 700 |
| expm1 | f64 | mid1 | 5.62e+04 | sampled | 34 | none | finite, -40 <= x <= 700 |
| expm1 | f64 | fast | 2.51e+06 | sampled | 32 | none | finite, -40 <= x <= 700 |
| expm1 | f32 | strict | 1.49 | all | 48 | cold | any input; vector path for finite, -18 <= x <= 87 |
| expm1 | f32 | relaxed | 1.56 | all | 30 | none | finite, -18 <= x <= 87 |
| expm1 | f32 | fast | 9.48 | all | 28 | none | finite, -18 <= x <= 87 |
| log | f64 | strict | 0.856 | sampled | 53 | cold | any input; vector path for finite, positive, normal |
| log | f64 | relaxed | 0.856 | sampled | 38 | none | finite, positive, normal |
| log | f64 | mid3 | 2.32 | sampled | 36 | none | finite, positive, normal |
| log | f64 | mid2 | 276 | sampled | 34 | none | finite, positive, normal |
| log | f64 | mid1 | 3.63e+04 | sampled | 32 | none | finite, positive, normal |
| log | f64 | fast | 7.44e+06 | sampled | 30 | none | finite, positive, normal |
| log | f32 | strict | 0.897 | all | 45 | cold | any input; vector path for finite, positive, normal |
| log | f32 | relaxed | 0.911 | all | 30 | none | finite, positive, normal |
| log | f32 | fast | 2.94 | all | 28 | none | finite, positive, normal |
| log2 | f64 | strict | 1.24 | sampled | 56 | cold | any input; vector path for finite, positive, normal |
| log2 | f64 | relaxed | 1.18 | sampled | 41 | none | finite, positive, normal |
| log2 | f64 | mid3 | 2.63 | sampled | 39 | none | finite, positive, normal |
| log2 | f64 | mid2 | 279 | sampled | 37 | none | finite, positive, normal |
| log2 | f64 | mid1 | 4.46e+04 | sampled | 35 | none | finite, positive, normal |
| log2 | f64 | fast | 6.96e+06 | sampled | 33 | none | finite, positive, normal |
| log2 | f32 | strict | 1.38 | all | 48 | cold | any input; vector path for finite, positive, normal |
| log2 | f32 | relaxed | 1.38 | all | 33 | none | finite, positive, normal |
| log2 | f32 | fast | 3.38 | all | 31 | none | finite, positive, normal |
| log10 | f64 | strict | 1.2 | sampled | 59 | cold | any input; vector path for finite, positive, normal |
| log10 | f64 | relaxed | 1.2 | sampled | 44 | none | finite, positive, normal |
| log10 | f64 | mid3 | 2.56 | sampled | 42 | none | finite, positive, normal |
| log10 | f64 | mid2 | 279 | sampled | 40 | none | finite, positive, normal |
| log10 | f64 | mid1 | 4.38e+04 | sampled | 38 | none | finite, positive, normal |
| log10 | f64 | fast | 6.54e+06 | sampled | 36 | none | finite, positive, normal |
| log10 | f32 | strict | 1.4 | all | 51 | cold | any input; vector path for finite, positive, normal |
| log10 | f32 | relaxed | 1.41 | all | 36 | none | finite, positive, normal |
| log10 | f32 | fast | 3.81 | all | 34 | none | finite, positive, normal |
| log1p | f64 | strict | 0.837 | sampled | 63 | cold | any input; vector path for finite, x > -1 |
| log1p | f64 | relaxed | 0.836 | sampled | 45 | none | finite, x > -1 |
| log1p | f64 | mid3 | 2.34 | sampled | 43 | none | finite, x > -1 |
| log1p | f64 | mid2 | 276 | sampled | 41 | none | finite, x > -1 |
| log1p | f64 | mid1 | 3.63e+04 | sampled | 39 | none | finite, x > -1 |
| log1p | f64 | fast | 7.44e+06 | sampled | 37 | none | finite, x > -1 |
| log1p | f32 | strict | 0.965 | all | 55 | cold | any input; vector path for finite, x > -1 |
| log1p | f32 | relaxed | 0.971 | all | 37 | none | finite, x > -1 |
| log1p | f32 | fast | 3.01 | all | 35 | none | finite, x > -1 |
| pow | f64 | strict | 1.35 | sampled | 125 | cold | any input; vector path for x positive normal, finite y, \|y*log(x)\| in exp range |
| pow | f64 | relaxed | 1.39 | sampled | 100 | none | x positive normal, finite y, \|y*log(x)\| in exp range |
| pow | f64 | mid3 | 506 | sampled | 73 | none | x positive normal, finite y, \|y*log(x)\| in exp range |
| pow | f64 | mid2 | 1.17e+04 | sampled | 67 | none | x positive normal, finite y, \|y*log(x)\| in exp range |
| pow | f64 | mid1 | 7.8e+05 | sampled | 63 | none | x positive normal, finite y, \|y*log(x)\| in exp range |
| pow | f64 | fast | 7.89e+07 | sampled | 59 | none | x positive normal, finite y, \|y*log(x)\| in exp range |
| pow | f32 | strict | 1.29 | sampled | 107 | cold | any input; vector path for x positive normal, finite y, \|y*log(x)\| in exp range |
| pow | f32 | relaxed | 1.31 | sampled | 82 | none | x positive normal, finite y, \|y*log(x)\| in exp range |
| pow | f32 | mid2 | 108 | sampled | 59 | none | x positive normal, finite y, \|y*log(x)\| in exp range |
| pow | f32 | mid1 | 108 | sampled | 55 | none | x positive normal, finite y, \|y*log(x)\| in exp range |
| pow | f32 | fast | 137 | sampled | 53 | none | x positive normal, finite y, \|y*log(x)\| in exp range |
| fmod | f64 | strict | 0 | sampled | 29 | cold | any input; vector path for finite x, finite non-zero y, \|x/y\| < 2^52 |
| fmod | f64 | relaxed | 0 | sampled | 15 | none | finite x, finite non-zero y, \|x/y\| < 2^52 |
| fmod | f64 | fast | 9.37e+15 | sampled | 3 | none | finite x, finite non-zero y, \|x/y\| < 2^52; near a multiple of y it can be off by \|y\| and take the wrong sign |
| fmod | f32 | strict | 0 | sampled | 29 | cold | any input; vector path for finite x, finite non-zero y, \|x/y\| < 2^23 |
| fmod | f32 | relaxed | 0 | sampled | 15 | none | finite x, finite non-zero y, \|x/y\| < 2^23 |
| fmod | f32 | fast | 1.76e+07 | sampled | 3 | none | finite x, finite non-zero y, \|x/y\| < 2^23; near a multiple of y it can be off by \|y\| and take the wrong sign |
| atan | f64 | strict | 1.44 | sampled | 62 | none | any input; vector path for any input |
| atan | f64 | relaxed | 1.45 | sampled | 60 | none | any input |
| atan | f64 | mid3 | 10.1 | sampled | 56 | none | any input |
| atan | f64 | mid2 | 2.1e+03 | sampled | 50 | none | any input |
| atan | f64 | mid1 | 5.55e+05 | sampled | 44 | none | any input |
| atan | f64 | fast | 2.3e+07 | sampled | 40 | none | any input |
| atan | f32 | strict | 1.33 | all | 40 | none | any input; vector path for any input |
| atan | f32 | relaxed | 1.39 | all | 38 | none | any input |
| atan | f32 | mid3 | 2.67 | all | 36 | none | any input |
| atan | f32 | mid2 | 10.6 | all | 34 | none | any input |
| atan | f32 | mid1 | 77.8 | all | 32 | none | any input |
| atan | f32 | fast | 591 | all | 30 | none | any input |
| asin | f64 | strict | 2.08 | sampled | 52 | none | any input; vector path for \|x\| <= 1 or NaN out |
| asin | f64 | relaxed | 2.08 | sampled | 50 | none | \|x\| <= 1 or NaN out |
| asin | f64 | mid3 | 4.12 | sampled | 46 | none | \|x\| <= 1 or NaN out |
| asin | f64 | mid2 | 558 | sampled | 42 | none | \|x\| <= 1 or NaN out |
| asin | f64 | mid1 | 1.52e+05 | sampled | 38 | none | \|x\| <= 1 or NaN out |
| asin | f64 | fast | 4.56e+07 | sampled | 34 | none | \|x\| <= 1 or NaN out |
| asin | f32 | strict | 2.29 | all | 36 | none | any input; vector path for \|x\| <= 1 or NaN out |
| asin | f32 | relaxed | 2.37 | all | 34 | none | \|x\| <= 1 or NaN out |
| asin | f32 | mid1 | 3.81 | all | 32 | none | \|x\| <= 1 or NaN out |
| asin | f32 | fast | 32.3 | all | 30 | none | \|x\| <= 1 or NaN out |
| acos | f64 | strict | 1.08 | sampled | 60 | none | any input; vector path for \|x\| <= 1 or NaN out |
| acos | f64 | relaxed | 1.08 | sampled | 58 | none | \|x\| <= 1 or NaN out |
| acos | f64 | mid3 | 3.02 | sampled | 54 | none | \|x\| <= 1 or NaN out |
| acos | f64 | mid2 | 533 | sampled | 50 | none | \|x\| <= 1 or NaN out |
| acos | f64 | mid1 | 1.4e+05 | sampled | 46 | none | \|x\| <= 1 or NaN out |
| acos | f64 | fast | 4.36e+07 | sampled | 42 | none | \|x\| <= 1 or NaN out |
| acos | f32 | strict | 1.06 | all | 44 | none | any input; vector path for \|x\| <= 1 or NaN out |
| acos | f32 | relaxed | 1.13 | all | 42 | none | \|x\| <= 1 or NaN out |
| acos | f32 | mid1 | 2.5 | all | 40 | none | \|x\| <= 1 or NaN out |
| acos | f32 | fast | 29.1 | all | 38 | none | \|x\| <= 1 or NaN out |
| sinh | f64 | strict | 1.56 | sampled | 83 | cold | any input; vector path for finite, \|x\| <= 700 |
| sinh | f64 | relaxed | 1.56 | sampled | 68 | none | finite, \|x\| <= 700 |
| sinh | f64 | mid3 | 3.84 | sampled | 66 | none | finite, \|x\| <= 700 |
| sinh | f64 | mid2 | 1.04e+04 | sampled | 60 | none | finite, \|x\| <= 700 |
| sinh | f64 | mid1 | 4.83e+05 | sampled | 56 | none | finite, \|x\| <= 700 |
| sinh | f64 | fast | 2.65e+07 | sampled | 54 | none | finite, \|x\| <= 700 |
| sinh | f32 | strict | 1.62 | all | 67 | cold | any input; vector path for finite, \|x\| <= 87 |
| sinh | f32 | relaxed | 1.62 | all | 52 | none | finite, \|x\| <= 87 |
| sinh | f32 | mid1 | 117 | all | 48 | none | finite, \|x\| <= 87 |
| sinh | f32 | fast | 117 | all | 46 | none | finite, \|x\| <= 87 |
| cosh | f64 | strict | 1.22 | sampled | 56 | cold | any input; vector path for finite, \|x\| <= 700 |
| cosh | f64 | relaxed | 1.27 | sampled | 43 | none | finite, \|x\| <= 700 |
| cosh | f64 | mid3 | 3.57 | sampled | 41 | none | finite, \|x\| <= 700 |
| cosh | f64 | mid2 | 9.58e+03 | sampled | 37 | none | finite, \|x\| <= 700 |
| cosh | f64 | mid1 | 4.47e+05 | sampled | 35 | none | finite, \|x\| <= 700 |
| cosh | f64 | fast | 2.43e+07 | sampled | 33 | none | finite, \|x\| <= 700 |
| cosh | f32 | strict | 1.33 | all | 46 | cold | any input; vector path for finite, \|x\| <= 87 |
| cosh | f32 | relaxed | 1.36 | all | 33 | none | finite, \|x\| <= 87 |
| cosh | f32 | mid1 | 2.74 | all | 31 | none | finite, \|x\| <= 87 |
| cosh | f32 | fast | 73.3 | all | 29 | none | finite, \|x\| <= 87 |
| tanh | f64 | strict | 2.23 | sampled | 57 | none | any input; vector path for finite |
| tanh | f64 | relaxed | 2.26 | sampled | 55 | none | finite |
| tanh | f64 | mid3 | 12.2 | sampled | 53 | none | finite |
| tanh | f64 | mid2 | 595 | sampled | 51 | none | finite |
| tanh | f64 | mid1 | 4.59e+04 | sampled | 49 | none | finite |
| tanh | f64 | fast | 1.77e+06 | sampled | 47 | none | finite |
| tanh | f32 | strict | 2.42 | all | 47 | none | any input; vector path for finite |
| tanh | f32 | relaxed | 2.61 | all | 45 | none | finite |
| tanh | f32 | fast | 8.15 | all | 43 | none | finite |

## Example: `exp`, f64, relaxed, AVX2

```c
static inline __m256d alloy_exp_f64_relaxed(__m256d x) {
    __m256d q = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(1.4426950408889634)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d rh = _mm256_fnmadd_pd(q, _mm256_set1_pd(0.6931471805599453), x);
    __m256d r = _mm256_fnmadd_pd(q, _mm256_set1_pd(2.3190468138462996e-17), rh);
    __m256d t = _mm256_mul_pd(r, r);
    __m256d p = _mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_set1_pd(2.499896073724044e-08), r, _mm256_set1_pd(2.763168685442278e-07)), r, _mm256_set1_pd(2.755759729968463e-06)), r, _mm256_set1_pd(2.480148935437509e-05)), r, _mm256_set1_pd(0.00019841269486020185)), r, _mm256_set1_pd(0.001388888894691698)), r, _mm256_set1_pd(0.008333333333507734)), r, _mm256_set1_pd(0.04166666666651917)), r, _mm256_set1_pd(0.16666666666666385)), r, _mm256_set1_pd(0.5000000000000012));
    __m256d m = _mm256_add_pd(_mm256_set1_pd(1.0), _mm256_add_pd(rh, _mm256_fnmadd_pd(q, _mm256_set1_pd(2.3190468138462996e-17), _mm256_mul_pd(t, p))));
    __m256d e = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(m), _mm256_slli_epi64(_mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(q, _mm256_set1_pd(0x1.8p52))), _mm256_castpd_si256(_mm256_set1_pd(0x1.8p52))), 52)));
    return e;
}
```
