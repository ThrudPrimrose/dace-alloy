---
name: docs-md-gfx942-00-index
description: "The index of the AMD gfx942 (CDNA3) vendor documentation: each page's sections and their line numbers."
when: "you look for a section of the AMD gfx942 (CDNA3) documentation, before reading a page."
---

<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# AMD gfx942 (CDNA3) documentation: index

The 19 pages below are the vendor documentation for AMD gfx942 (CDNA3), one chapter each. A page is the skill
of its name: the benchmark stages it as `skills/<name>.md`, a docs tree holds it as `<name>/SKILL.md`; both
are the same text, so `L<n>` is line n of either (`docs read <name>/SKILL.md FROM TO`, or a read from that line).
Each line is a section and the sections under it.

## docs-md-gfx942-01-chapter-1-introduction (68 lines)
- L48 1.1. Terminology

## docs-md-gfx942-02-chapter-2-program-organization (77 lines)
- L33 2.1. Compute Shaders
- L37 2.2. Data Sharing: L50 2.2.1. Local Data Share (LDS); L54 2.2.2. Global Wave Sync (GWS)
- L58 2.3. Device Memory

## docs-md-gfx942-03-chapter-3-kernel-state (435 lines)
- L13 3.1. State Overview
- L60 3.2. Program Counter (PC)
- L68 3.3. EXECute Mask
- L78 3.4. Status registers
- L122 3.5. Mode register
- L154 3.6. GPRs and LDS: L158 3.6.1. Out-of-Range behavior; L213 3.6.2. SGPR Allocation and storage; L217 3.6.3. SGPR Alignment; L227 3.6.4. VGPR Allocation and Alignment;
    L242 3.6.5. LDS Allocation and Clamping
- L248 3.7. M0 Memory Descriptor
- L262 3.8. SCC: Scalar Condition code
- L270 3.9. Vector Compares: VCC and VCCZ
- L293 3.10. Trap and Exception registers: L327 3.10.1. Trap Status register
- L344 3.11. Memory Violations
- L373 3.12. Hardware ID Registers
- L408 3.13. GPR Initialization

## docs-md-gfx942-04-chapter-4-program-flow-control (222 lines)
- L13 4.1. Program Control
- L33 4.2. Branching
- L68 4.3. Workgroups
- L72 4.4. Data Dependency Resolution
- L121 4.5. Manually Inserted Wait States (NOPs)
- L180 4.6. Arbitrary Divergent Control Flow

## docs-md-gfx942-05-chapter-5-scalar-alu-operations (355 lines)
- L13 5.1. SALU Instruction Formats
- L41 5.2. Scalar ALU Operands
- L141 5.3. Scalar Condition Code (SCC)
- L155 5.4. Integer Arithmetic Instructions
- L191 5.5. Conditional Instructions
- L205 5.6. Comparison Instructions
- L221 5.7. Bit-Wise Instructions
- L275 5.8. Access Instructions

## docs-md-gfx942-06-chapter-6-vector-alu-operations (428 lines)
- L13 6.1. Microcode Encodings
- L54 6.2. Operands: L58 6.2.1. Instruction Inputs; L109 6.2.2. Instruction Outputs; L178 6.2.3. Out-of-Range GPRs
- L184 6.3. Instructions
- L307 6.4. Denormalized and Rounding Modes
- L327 6.5. ALU Clamp Bit Usage
- L331 6.6. VGPR Indexing: L335 6.6.1. Indexing Instructions; L369 6.6.2. VGPR Indexing Details
- L389 6.7. Packed Math

## docs-md-gfx942-07-chapter-7-matrix-arithmetic-instructions (823 lines)
- L23 7.1. Matrix fused-multiply-add (MFMA): L42 7.1.1. Notation; L82 7.1.2. List of Dense MFMA instructions; L139 7.1.3. Usage examples; L303 7.1.4. General input and output layout;
    L401 7.1.5. Broadcasting values
- L478 7.2. BF8 and FP8 Formats and Conversions
- L564 7.3. Floating-point handling details and formats
- L582 7.4. Sparse Matrices: L636 7.4.1. Details of Sparsity Structure
- L737 7.5. Dependency Resolution: Required Independent Instructions

## docs-md-gfx942-08-chapter-8-scalar-memory-operations (154 lines)
- L15 8.1. Microcode Encoding
- L45 8.2. Operations: L47 8.2.1. S_LOAD_DWORD, S_STORE_DWORD; L105 8.2.2. Scalar Atomic Operations; L109 8.2.3. S_DCACHE_INV, S_DCACHE_WB; L113 8.2.4. S_MEMTIME; L122 8.2.5. S_MEMREALTIME
- L126 8.3. Dependency Checking
- L138 8.4. Alignment and Bounds Checking

## docs-md-gfx942-09-chapter-9-vector-memory-operations (587 lines)
- L21 9.1. Vector Memory Buffer Instructions: L50 9.1.1. Simplified Buffer Addressing; L56 9.1.2. Buffer Instructions; L108 9.1.3. VGPR Usage; L138 9.1.4. Buffer Data; L173 9.1.5. Buffer Addressing;
    L302 9.1.6. 16-bit Memory Operations; L314 9.1.7. Alignment; L318 9.1.8. Buffer Resource; L355 9.1.9. Memory Buffer Load to LDS; L380 9.1.10. Memory Scope and Temporal Control;
    L476 9.1.11. Data Formats
- L485 9.2. Float Memory Atomics: L494 9.2.1. Rounding of Float Atomics; L498 9.2.2. Denormal (Subnormal) Handling; L540 9.2.3. NaN Handling

## docs-md-gfx942-10-chapter-10-flat-memory-instructions (208 lines)
- L13 10.1. Flat Memory Instruction
- L114 10.2. Instructions: L122 10.2.1. Ordering; L126 10.2.2. Important Timing Consideration
- L130 10.3. Addressing: L149 10.3.1. Atomics
- L157 10.4. Global
- L173 10.5. Scratch
- L196 10.6. Data
- L200 10.7. Scratch Space (Private)

## docs-md-gfx942-11-chapter-11-data-share-operations (141 lines)
- L13 11.1. Overview
- L34 11.2. Dataflow in Memory Hierarchy
- L44 11.3. LDS Access: L48 11.3.1. Data Share Indexed and Atomic Access
- L133 11.4. GWS Programming Restriction

## docs-md-gfx942-12-chapter-12-instructions (15110 lines)
- L57 12.1. SOP2 Instructions
- L516 12.2. SOPK Instructions
- L686 12.3. SOP1 Instructions
- L1280 12.4. SOPC Instructions
- L1455 12.5. SOPP Instructions: L1745 12.5.1. Send Message
- L1760 12.6. SMEM Instructions
- L2578 12.7. VOP2 Instructions: L3239 12.7.1. VOP2 using VOP3 encoding
- L3247 12.8. VOP1 Instructions: L4253 12.8.1. VOP1 using VOP3 encoding
- L4261 12.9. VOPC Instructions: L6088 12.9.1. VOPC using VOP3A encoding
- L6100 12.10. VOP3P Instructions
- L7217 12.11. VOP3A & VOP3B Instructions
- L11809 12.12. LDS & GWS Instructions
- L13087 12.13. MUBUF Instructions
- L13714 12.14. MTBUF Instructions
- L13865 12.15. FLAT, Scratch and Global Instructions: L13875 12.15.1. Flat Instructions; L14352 12.15.2. Scratch Instructions; L14544 12.15.3. Global Instructions
- L15013 12.16. Instruction Limitations: L15015 12.16.1. DPP; L15081 12.16.2. SDWA

## docs-md-gfx942-13-chapter-13-microcode-formats (2164 lines)
- L78 13.1. Scalar ALU and Control Formats: L80 13.1.1. SOP2; L182 13.1.2. SOPK; L234 13.1.3. SOP1; L335 13.1.4. SOPC; L419 13.1.5. SOPP
- L459 13.2. Scalar Memory Format: L461 13.2.1. SMEM
- L549 13.3. Vector ALU Formats: L551 13.3.1. VOP2; L659 13.3.2. VOP1; L773 13.3.3. VOPC; L1004 13.3.4. VOP3A; L1340 13.3.5. VOP3B; L1445 13.3.6. VOP3P; L1614 13.3.7. SDWA; L1650 13.3.8. SDWAB;
    L1686 13.3.9. DPP
- L1742 13.4. LDS and GWS format: L1744 13.4.1. DS
- L1855 13.5. Vector Memory Buffer Formats: L1867 13.5.1. MTBUF; L1931 13.5.2. MUBUF
- L2012 13.6. Flat Formats: L2018 13.6.1. FLAT; L2098 13.6.2. GLOBAL; L2137 13.6.3. SCRATCH

## docs-md-gfx942-14-matrix-cores (31 lines)

## docs-md-gfx942-15-low-precision-floating-point-types (94 lines)

## docs-md-gfx942-16-matrix-fused-multiply-add-mfma-instructi (48 lines)

## docs-md-gfx942-17-compiler-intrinsics (30 lines)

## docs-md-gfx942-18-examples (354 lines)
- L11 __builtin_amdgcn_mfma_f32_32x32x2f32
- L71 __builtin_amdgcn_mfma_f32_16x16x16f16
- L120 __builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8
- L171 __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f8
- L273 __builtin_amdgcn_mfma_scale_f32_32x32x64_f4f4

## docs-md-gfx942-19-summary (14 lines)
