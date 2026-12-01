---
name: docs-md-arm-00-index
description: "The index of the Arm NEON, SVE and SME vendor documentation: each page's sections and their line numbers."
when: "you look for a section of the Arm NEON, SVE and SME documentation, before reading a page."
---

<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Arm NEON, SVE and SME documentation: index

The 22 pages below are the vendor documentation for Arm NEON, SVE and SME, one chapter each. A page is the skill
of its name: the benchmark stages it as `skills/<name>.md`, a docs tree holds it as `<name>/SKILL.md`; both
are the same text, so `L<n>` is line n of either (`docs read <name>/SKILL.md FROM TO`, or a read from that line).
Each line is a section and the sections under it.

## docs-md-arm-01-introduction (46 lines)
- L37 Portable binary objects

## docs-md-arm-02-c-language-extensions (588 lines)
- L9 Data types: L47 Implementation-defined type properties
- L68 Predefined macros
- L76 Keyword attributes
- L145 Intrinsics: L173 Constant arguments to intrinsics
- L182 Header files: L225 `<arm_acle.h>`; L240 `<arm_fp16.h>`; L255 `<arm_bf16.h>`; L277 `<arm_neon.h>`; L300 `<arm_sve.h>`; L325 `<arm_neon_sve_bridge.h>`; L342 `<arm_mve.h>`; L364 `<arm_sme.h>`;
    L387 Predefined feature macros and header files
- L420 Attributes
- L426 Implementation strategies: L436 Half-precision floating-point; L511 Relationship between `__fp16` and ISO/IEC TS 18661; L561 Half-precision brain floating-point; L584 Modal 8-bit floating-point

## docs-md-arm-03-architecture-and-cpu-names (83 lines)
- L9 Introduction
- L21 Architecture names: L23 CPU architecture; L58 FPU architecture
- L77 CPU names

## docs-md-arm-04-feature-test-macros (1357 lines)
- L9 Introduction
- L36 Testing for Arm C Language Extensions
- L41 Endianness
- L49 Instruction set architecture and features: L77 Arm architecture level; L97 Instruction set architecture (A32/T32/A64); L116 Architectural profile (A, R, M or pre-Cortex);
    L135 Unaligned access supported in hardware; L148 LDREX/STREX; L185 CLZ; L193 Q (saturation) flag; L208 DSP instructions; L219 Saturation instructions; L230 32-bit SIMD instructions;
    L245 Hardware integer divide; L260 CRC32 extension; L267 Random Number Generation Extension; L274 Branch Target Identification; L284 Pointer Authentication; L311 Guarded Control Stack;
    L320 Large System Extensions; L327 Load and Store Consistency Pair instructions; L333 Armv8.7-A Load/Store 64 Byte extension;
    L342 memcpy family of memory operations standardization instructions - MOPS; L355 RCPC; L376 128-bit system registers; L386 Producer-consumer data placement hints; L392 Contention Management hints
- L397 Floating-point and vector hardware: L399 Hardware floating point; L439 Half-precision (16-bit) floating-point format; L453 Half-precision argument and result; L458 Vector extensions;
    L609 16-bit floating-point extensions; L730 Cryptographic extensions; L821 Floating-point absolute minimum and maximum extension; L827 FPRCVT extension; L834 Lookup table extensions;
    L844 Modal 8-bit floating point extensions; L886 Other floating-point and vector extensions
- L1101 Floating-point model
- L1137 Procedure call standard
- L1155 Position-independent code
- L1169 Coprocessor intrinsics
- L1183 Custom Datapath Extension
- L1202 Mapping of object build attributes to predefines
- L1226 Summary of predefined macros

## docs-md-arm-05-attributes-and-pragmas (713 lines)
- L9 Attribute syntax
- L30 Hardware/software floating-point calling convention
- L57 Target selection
- L82 Function Multi Versioning: L171 Target version strings; L197 Name mangling; L228 Mapping; L321 Function Multi Versioning feature availability; L413 Dependencies; L482 Selection
- L505 Weak linkage: L513 Patchable constants
- L519 Alignment: L525 Alignment attribute; L556 Alignment of static objects; L582 Alignment of stack objects; L603 Procedure calls; L628 Alignment of C heap storage;
    L649 Alignment of C++ heap allocation
- L687 Scalable Vector Extension procedure call standard attribute
- L704 Other attributes

## docs-md-arm-06-synchronization-barrier-and-hint-intrins (469 lines)
- L9 Introduction
- L19 Atomic update primitives: L21 C/C++ standard atomic primitives; L28 IA-64/GCC atomic update primitives
- L38 Memory barriers: L120 Examples
- L167 Hints
- L243 Swap
- L300 Memory prefetch intrinsics: L309 Data prefetch; L423 Instruction prefetch; L449 Intent to read prefetch
- L459 NOP

## docs-md-arm-07-data-processing-intrinsics (1232 lines)
- L28 Programmer's model of global state: L30 The Q (saturation) flag; L91 The GE flags; L106 Floating-point environment
- L121 Miscellaneous data-processing intrinsics: L207 Examples
- L235 16-bit multiplications
- L286 Saturating intrinsics: L288 Width-specified saturation intrinsics; L312 Saturating addition and subtraction intrinsics; L341 Accumulating multiplications; L393 Examples
- L411 32-bit SIMD Operations: L415 Availability; L433 Data types for 32-bit SIMD intrinsics; L452 Use of the Q flag by 32-bit SIMD intrinsics; L470 Parallel 16-bit saturation;
    L493 Packing and unpacking; L527 Parallel selection; L543 Parallel 8-bit addition and subtraction; L623 Sum of 8-bit absolute differences; L644 Parallel 16-bit addition and subtraction;
    L813 Parallel 16-bit multiplication; L924 Examples
- L944 Floating-point data-processing intrinsics
- L1022 Random number generation intrinsics
- L1055 CRC32 intrinsics
- L1111 Load/store 64 Byte intrinsics
- L1167 Atomic store with hints intrinsics
- L1203 Atomic fetch with hints intrinsics

## docs-md-arm-08-custom-datapath-extension (116 lines)
- L20 CDE intrinsics

## docs-md-arm-09-memory-tagging-intrinsics (131 lines)
- L7 Memory tagging
- L41 Terms and implementation details
- L50 MTE intrinsics

## docs-md-arm-10-guarded-control-stack-intrinsics (59 lines)
- L7 Intrinsics

## docs-md-arm-11-state-management (466 lines)
- L13 Introduction
- L82 Ways of sharing state
- L207 `__arm_agnostic`
- L232 Mapping to the Procedure Call Standard
- L261 Function definitions
- L289 Inline assembly
- L402 Implementation notes

## docs-md-arm-12-system-register-access (276 lines)
- L9 Special register intrinsics
- L88 Special register designations: L97 AArch32 32-bit coprocessor register; L131 AArch32 32-bit system register; L150 AArch32 64-bit coprocessor register; L171 AArch64 system register;
    L186 AArch64 processor state field
- L192 Coprocessor Intrinsics: L194 AArch32 coprocessor intrinsics; L206 AArch32 Data-processing coprocessor intrinsics; L232 AArch32 Integer to coprocessor transfer intrinsics
- L253 Unspecified behavior

## docs-md-arm-13-instruction-generation (179 lines)
- L9 Instruction generation, arranged by instruction

## docs-md-arm-14-about-fp8-intrinsics (136 lines)
- L61 Support enumerations
- L75 Helper intrinsics

## docs-md-arm-15-advanced-simd-neon-intrinsics (487 lines)
- L9 Introduction: L32 Concepts; L68 Vector data types; L98 Advanced SIMD Scalar data types; L105 Vector array data types; L124 Scalar data types;
    L145 16-bit floating-point arithmetic scalar intrinsics; L170 16-bit brain floating-point arithmetic scalar intrinsics; L203 Operations on data types;
    L236 Compatibility with other vector programming models
- L267 Availability of Advanced SIMD intrinsics and Extensions: L269 Availability of Advanced SIMD intrinsics; L289 Availability of 16-bit floating-point vector interchange types;
    L307 Availability of fused multiply-accumulate intrinsics; L325 Availability of Armv8.1-A Advanced SIMD intrinsics; L342 Availability of 16-bit floating-point arithmetic intrinsics;
    L373 Availability of 16-bit brain floating-point arithmetic intrinsics; L407 Availability of Armv8.4-A Advanced SIMD intrinsics; L421 Availability of Dot Product intrinsics;
    L437 Availability of Armv8.5-A floating-point rounding intrinsics; L451 Availability of Armv8.6-A Integer Matrix Multiply intrinsics
- L460 Specification of Advanced SIMD intrinsics
- L473 Undefined behavior
- L482 Alignment assertions

## docs-md-arm-16-sve-language-extensions-and-intrinsics (3230 lines)
- L9 SVE introduction
- L31 SVE types: L33 Overview of SVE types; L77 Sizeless types; L398 Scalar types defined by `<arm_sve.h>`; L419 SVE vector types; L513 SVE predicate types; L532 Fixed-length SVE types
- L1096 SVE enum declarations
- L1145 SVE intrinsics: L1147 SVE naming convention; L1320 Overloaded aliases of SVE intrinsics; L1365 SVE addressing modes; L1479 SVE operations involving vectors and scalars;
    L1516 Immediate arguments to SVE intrinsics; L1528 Faults and exceptions in SVE intrinsics; L1567 First-faulting and non-faulting loads; L1671 SVE reinterpret intrinsics;
    L1691 List of SVE intrinsics; L1703 Mapping of SVE instructions to intrinsics; L2658 SVE2 BFloat16 data-processing instructions.;
    L2789 SVE BFloat16 floating-point adjust exponent vectors instructions.; L2809 SVE2 floating-point matrix multiply-accumulate instructions.; L2843 SVE2.1 instruction intrinsics;
    L3114 SVE2 maximum and minimum absolute value; L3150 SVE2 lookup table; L3179 SVE2.3 lookup table; L3195 SVE2 Multi-vector AES and 128-bit polynomial multiply long instructions

## docs-md-arm-17-sme-language-extensions-and-intrinsics (4756 lines)
- L13 Controlling the use of streaming mode: L15 Introduction to streaming and non-streaming mode; L101 Changing streaming mode locally; L142 Managing streaming mode across function boundaries;
    L286 Effect of streaming mode on VL; L336 Streaming callers and streaming callees; L365 Changes in streaming mode; L399 Calling restrictions related to streaming mode;
    L492 `asm` restrictions related to streaming mode
- L514 ZA storage
- L550 ZT0 Lookup Table
- L562 SME keyword attributes: L643 SME keyword attributes related to streaming mode; L715 C++ mangling of SME keywords
- L774 SME types: L776 Predicate-as-counter; L796 Multi-vector predicates
- L812 SME functions and intrinsics: L829 SME PSTATE functions; L876 SME ZA state assertions; L898 SME instruction intrinsics; L1415 SME2 instruction intrinsics; L3080 SME2.1 instruction intrinsics;
    L3225 SME2.2 instruction intrinsics; L3260 Streaming-compatible versions of standard routines; L3280 SVE2.1 and SME2 instruction intrinsics; L3812 SVE2.2 and SME2.2 instruction intrinsics;
    L3903 SVE2.3 and SME2.3 instruction intrinsics; L4004 SME2 maximum and minimum absolute value; L4029 SME2 lookup table; L4057 SVE2 and SME2 modal 8-bit floating-point intrinsics;
    L4242 SME2 modal 8-bit floating-point intrinsics; L4435 SME2 mop4 intrinsics; L4724 SME2.3 lookup table

## docs-md-arm-18-m-profile-vector-extension-mve-intrinsic (290 lines)
- L22 Concepts
- L129 Scalar shift intrinsics
- L136 Namespace
- L143 Intrinsic polymorphism
- L154 Vector data types
- L163 Vector array data types
- L177 Scalar data types
- L186 Operations on data types
- L219 Compatibility with other vector programming models
- L249 Availability of M-profile Vector Extension intrinsics: L268 Specification of M-profile Vector Extension intrinsics; L281 Undefined behavior; L286 Alignment assertions

## docs-md-arm-19-memcpy-family-of-operations-intrinsics-m (46 lines)
- L9 Introduction

## docs-md-arm-20-architectural-extension-bridges (92 lines)
- L9 Neon-SVE Bridge: L17 `svset_neonq`; L52 `svget_neonq`; L73 `svdup_neonq`

## docs-md-arm-21-future-directions (116 lines)
- L9 Extensions under consideration: L11 Procedure calls and the Q / GE bits; L24 DSP library functions; L30 Returning a value in registers; L43 Custom calling conventions;
    L57 Traps: system calls, breakpoints, ...; L80 Mixed-endian data; L87 Memory access with non-temporal hints
- L99 Features not considered for support: L101 VFP vector mode; L108 Bit-banded memory access

## docs-md-arm-22-list-of-intrinsics (6091 lines)
- L11 Basic intrinsics: L15 Vector arithmetic; L1109 Compare; L1426 Shift; L1867 Data type conversion; L2456 Move; L2524 Scalar arithmetic; L2736 Logical; L2876 Bit manipulation;
    L2977 Vector manipulation; L3643 Load; L4122 Store; L4465 Table lookup
- L4637 Crypto: L4639 Cryptography; L4670 Vector arithmetic
- L4693 CRC32: L4695 Cryptography
- L4710 sqrdmlah intrinsics (From ARMv8.1-A): L4712 Vector arithmetic
- L4762 fp16 scalar intrinsics (available through <arm_fp16.h> from ARMv8.2-A): L4764 Vector arithmetic; L4877 Compare; L4963 Data type conversion; L5018 Logical
- L5026 fp16 vector intrinsics (from ARMv8.2-A): L5028 Vector arithmetic; L5232 Compare; L5332 Data type conversion; L5371 Logical
- L5380 Additional intrinsics added in ACLE 3.0 for data processing (Always available): L5382 Bit manipulation; L5391 Vector manipulation; L5453 Move
- L5462 Dot Product intrinsics added for ARMv8.2-a and newer. Requires the +dotprod architecture extension.: L5464 Vector arithmetic
- L5483 Armv8.4-a intrinsics.: L5485 Cryptography; L5515 Logical
- L5555 FP16 Armv8.4-a: L5557 Vector arithmetic
- L5590 Complex operations from Armv8.3-a: L5592 Complex arithmetic
- L5675 Floating-point rounding intrinsics from Armv8.5-A: L5677 Vector arithmetic
- L5700 Matrix multiplication intrinsics from Armv8.6-A: L5702 Vector arithmetic
- L5727 Bfloat16 intrinsics Requires the +bf16 architecture extension.: L5729 Vector manipulation; L5781 Load; L5818 Store; L5847 Data type conversion; L5929 Vector arithmetic; L5957 Scalar arithmetic
- L5968 Modal 8-bit floating-point intrinsics: L5970 Data type conversion; L5993 Vector arithmetic
- L6047 Matrix multiplication intrinsics from Armv9.6-A: L6049 Vector arithmetic
- L6058 Half-precision dot product to single-precision instructions from Armv9.7-A. Requires the +f16f32dot architecture extension.: L6060 Vector arithmetic
- L6073 Half-precision matrix multiply accumulating to single-precision instruction from Armv9.7-A. Requires the +f16f32mm architecture extension.: L6075 Vector arithmetic
- L6083 Non-widening half-precision matrix multiply instruction. Requires the +f16mm architecture extension.: L6085 Vector arithmetic
