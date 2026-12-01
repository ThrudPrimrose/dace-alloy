---
name: docs-md-softhier-00-index
description: "The index of the SoftHier v1 vendor documentation: each page's sections and their line numbers."
when: "you look for a section of the SoftHier v1 documentation, before reading a page."
---

<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# SoftHier v1 documentation: index

The 2 pages below are the vendor documentation for SoftHier v1, one chapter each. A page is the skill
of its name: the benchmark stages it as `skills/<name>.md`, a docs tree holds it as `<name>/SKILL.md`; both
are the same text, so `L<n>` is line n of either (`docs read <name>/SKILL.md FROM TO`, or a read from that line).
Each line is a section and the sections under it.

## docs-md-softhier-01-all (4799 lines)
- L120 1. Introduction
- L129 2. Implementation-defined Constant Parameters
- L150 3. Vector Extension Programmer's Model: L169 3.1. Vector Registers; L175 3.2. Vector Context Status in mstatus; L191 3.3. Vector Context Status in vsstatus;
    L206 3.4. Vector type register, vtype; L389 3.5. Vector Length Register vl; L397 3.6. Vector Byte Length vlenb; L405 3.7. Vector Start Index CSR vstart;
    L436 3.8. Vector Fixed-Point Rounding Mode Register vxrm; L465 3.9. Vector Fixed-Point Saturation Flag vxsat; L471 3.10. Vector Control and Status Register vcsr;
    L483 3.11. State of Vector Extension at Reset
- L497 4. Mapping of Vector Elements to Vector Register State: L505 4.1. Mapping for LMUL = 1; L550 4.2. Mapping for LMUL < 1; L565 4.3. Mapping for LMUL > 1;
    L614 4.4. Mapping across Mixed-Width Operations; L654 4.5. Mask Register Layout
- L661 5. Vector Instruction Formats: L741 5.1. Scalar Operands; L753 5.2. Vector Operands; L780 5.3. Vector Masking; L816 5.4. Prestart, Active, Inactive, Body, and Tail Element Definitions
- L852 6. Configuration-Setting Instructions ( vsetvli /vsetivli /vsetvl ): L878 6.1. vtype encoding; L933 6.2. AVL encoding; L962 6.3. Constraints on Setting vl;
    L992 6.4. Example of stripmining and changes to SEW
- L1021 7. Vector Loads and Stores: L1025 7.1. Vector Load/Store Instruction Encoding; L1072 7.2. Vector Load/Store Addressing Modes; L1149 7.3. Vector Load/Store Width Encoding;
    L1188 7.4. Vector Unit-Stride Instructions; L1218 7.5. Vector Strided Instructions; L1248 7.6. Vector Indexed Instructions; L1286 7.7. Unit-stride Fault-Only-First Loads;
    L1336 7.8. Vector Load/Store Segment Instructions; L1488 7.9. Vector Load/Store Whole Register Instructions
- L1560 8. Vector Memory Alignment Constraints
- L1571 9. Vector Memory Consistency Model
- L1590 10. Vector Arithmetic Instruction Formats: L1620 10.1. Vector Arithmetic Instruction encoding; L1708 10.2. Widening Vector Arithmetic Instructions;
    L1737 10.3. Narrowing Vector Arithmetic Instructions
- L1761 11. Vector Integer Arithmetic Instructions: L1765 11.1. Vector Single-Width Integer Add and Subtract; L1784 11.2. Vector Widening Integer Add/Subtract;
    L1831 11.4. Vector Integer Add-with-Carry / Subtract-with-Borrow Instructions; L1900 11.5. Vector Bitwise Logical Instructions; L1917 11.6. Vector Single-Width Shift Instructions;
    L1935 11.7. Vector Narrowing Integer Right Shift Instructions; L1952 11.8. Vector Integer Compare Instructions; L2101 11.9. Vector Integer Min/Max Instructions;
    L2120 11.10. Vector Single-Width Integer Multiply Instructions; L2153 11.11. Vector Integer Divide Instructions; L2174 11.12. Vector Widening Integer Multiply Instructions;
    L2191 11.13. Vector Single-Width Integer Multiply-Add Instructions; L2214 11.14. Vector Widening Integer Multiply-Add Instructions; L2241 11.15. Vector Integer Merge Instructions;
    L2254 11.16. Vector Integer Move Instructions
- L2271 12. Vector Fixed-Point Arithmetic Instructions: L2279 12.1. Vector Single-Width Saturating Add and Subtract; L2309 12.2. Vector Single-Width Averaging Add and Subtract;
    L2342 12.3. Vector Single-Width Fractional Multiply with Rounding and Saturation; L2357 12.4. Vector Single-Width Scaling Shift Instructions;
    L2372 12.5. Vector Narrowing Fixed-Point Clip Instructions
- L2405 13. Vector Floating-Point Instructions: L2423 13.1. Vector Floating-Point Exception Flags; L2427 13.2. Vector Single-Width Floating-Point Add/Subtract Instructions;
    L2439 13.3. Vector Widening Floating-Point Add/Subtract Instructions; L2455 13.4. Vector Single-Width Floating-Point Multiply/Divide Instructions;
    L2468 13.5. Vector Widening Floating-Point Multiply; L2476 13.6. Vector Single-Width Floating-Point Fused Multiply-Add Instructions;
    L2510 13.7. Vector Widening Floating-Point Fused Multiply-Add Instructions; L2538 13.8. Vector Floating-Point Square-Root Instruction;
    L2547 13.9. Vector Floating-Point Reciprocal Square-Root Estimate Instruction; L2734 13.10. Vector Floating-Point Reciprocal Estimate Instruction;
    L2934 13.11. Vector Floating-Point MIN/MAX Instructions; L2948 13.12. Vector Floating-Point Sign-Injection Instructions; L2963 13.13. Vector Floating-Point Compare Instructions;
    L3023 13.14. Vector Floating-Point Classify Instruction; L3036 13.15. Vector Floating-Point Merge Instruction; L3046 13.16. Vector Floating-Point Move Instruction;
    L3056 13.17. Single-Width Floating-Point/Integer Type-Convert Instructions; L3073 13.18. Widening Floating-Point/Integer Type-Convert Instructions;
    L3092 13.19. Narrowing Floating-Point/Integer Type-Convert Instructions
- L3109 14. Vector Reduction Operations: L3129 14.1. Vector Single-Width Integer Reduction Instructions; L3145 14.2. Vector Widening Integer Reduction Instructions;
    L3164 14.3. Vector Single-Width Floating-Point Reduction Instructions; L3213 14.4. Vector Widening Floating-Point Reduction Instructions
- L3230 15. Vector Mask Instructions: L3234 15.1. Vector Mask-Register Logical Instructions; L3296 15.2. Vector count population in mask vcpop.m; L3318 15.3. vfirst find-first-set mask bit;
    L3362 15.5. vmsif.m set-including-first mask bit; L3389 15.6. vmsof.m set-only-first mask bit; L3413 15.7. Example using vector mask instructions; L3469 15.8. Vector Iota Instruction;
    L3544 15.9. Vector Element Index Instruction
- L3562 16. Vector Permutation Instructions: L3566 16.1. Integer Scalar Move Instructions; L3585 16.2. Floating-Point Scalar Move Instructions; L3604 16.3. Vector Slide Instructions;
    L3727 16.4. Vector Register Gather Instructions; L3753 16.5. Vector Compress Instruction; L3811 16.6. Whole Vector Register Move
- L3839 17. Exception Handling: L3845 17.1. Precise vector traps; L3867 17.2. Imprecise vector traps; L3877 17.3. Selectable precise/imprecise traps; L3884 17.4. Swappable traps
- L3893 18. Standard Vector Extensions: L3899 18.1. Zvl*: Minimum Vector Length Standard Extensions; L3926 18.2. Zve*: Vector Extensions for Embedded Processors;
    L3971 18.3. V: Vector Extension for Application Processors
- L4003 19. Vector Instruction Listing

## docs-md-softhier-02-softhier-sdk (3796 lines)
- L9 README.md
- L410 runtime/runtime/include/flex_alloc.h
- L742 runtime/runtime/include/flex_annotation.h
- L972 runtime/runtime/include/flex_cluster_arch.h
- L1045 runtime/runtime/include/flex_cluster_arch.inc
- L1114 runtime/runtime/include/flex_dma_pattern.h
- L1533 runtime/runtime/include/flex_dump.h
- L1607 runtime/runtime/include/flex_group_barrier.h
- L1793 runtime/runtime/include/flex_libfp16.h
- L2099 runtime/runtime/include/flex_libfp8.h
- L2257 runtime/runtime/include/flex_printf.h
- L3124 runtime/runtime/include/flex_redmule.h
- L3296 runtime/runtime/include/flex_runtime.h
- L3744 runtime/runtime/include/flex_transpose_engine.h
