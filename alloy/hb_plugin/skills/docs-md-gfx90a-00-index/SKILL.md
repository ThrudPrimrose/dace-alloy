---
name: docs-md-gfx90a-00-index
description: "The index of the AMD gfx90a (CDNA2) vendor documentation: each page's sections and their line numbers."
when: "you look for a section of the AMD gfx90a (CDNA2) documentation, before reading a page."
---

<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# AMD gfx90a (CDNA2) documentation: index

The 13 pages below are the vendor documentation for AMD gfx90a (CDNA2), one chapter each. A page is the skill
of its name: the benchmark stages it as `skills/<name>.md`, a docs tree holds it as `<name>/SKILL.md`; both
are the same text, so `L<n>` is line n of either (`docs read <name>/SKILL.md FROM TO`, or a read from that line).
Each line is a section and the sections under it.

## docs-md-gfx90a-01-chapter-1-introduction (81 lines)
- L48 1.1. Terminology

## docs-md-gfx90a-02-chapter-2-program-organization (77 lines)
- L33 2.1. Compute Shaders
- L44 2.2. Data Sharing: L52 2.2.1. Local Data Share (LDS); L61 2.2.2. Global Wave Sync (GDS/GWS)
- L65 2.3. Device Memory

## docs-md-gfx90a-03-chapter-3-kernel-state (407 lines)
- L13 3.1. State Overview
- L56 3.2. Program Counter (PC)
- L64 3.3. EXECute Mask
- L79 3.4. Status registers
- L112 3.5. Mode register
- L147 3.6. GPRs and LDS: L151 3.6.1. Out-of-Range behavior; L208 3.6.2. SGPR Allocation and storage; L212 3.6.3. SGPR Alignment; L222 3.6.4. VGPR Allocation and Alignment;
    L239 3.6.5. LDS Allocation and Clamping
- L245 3.7. M0 Memory Descriptor
- L270 3.8. SCC: Scalar Condition code
- L278 3.9. Vector Compares: VCC and VCCZ
- L303 3.10. Trap and Exception registers: L337 3.10.1. Trap Status register
- L354 3.11. Memory Violations
- L385 3.12. Hardware ID Registers

## docs-md-gfx90a-04-chapter-4-program-flow-control (182 lines)
- L13 4.1. Program Control
- L32 4.2. Branching
- L66 4.3. Workgroups
- L70 4.4. Data Dependency Resolution
- L115 4.5. Manually Inserted Wait States (NOPs)
- L152 4.6. Arbitrary Divergent Control Flow

## docs-md-gfx90a-05-chapter-5-scalar-alu-operations (359 lines)
- L13 5.1. SALU Instruction Formats
- L41 5.2. Scalar ALU Operands
- L146 5.3. Scalar Condition Code (SCC)
- L160 5.4. Integer Arithmetic Instructions
- L191 5.5. Conditional Instructions
- L205 5.6. Comparison Instructions
- L222 5.7. Bit-Wise Instructions
- L279 5.8. Access Instructions

## docs-md-gfx90a-06-chapter-6-vector-alu-operations (384 lines)
- L15 6.1. Microcode Encodings
- L56 6.2. Operands: L60 6.2.1. Instruction Inputs; L105 6.2.2. Instruction Outputs; L175 6.2.3. Out-of-Range GPRs
- L181 6.3. Instructions
- L265 6.4. Denormalized and Rounding Modes
- L285 6.5. ALU Clamp Bit Usage
- L289 6.6. VGPR Indexing: L293 6.6.1. Indexing Instructions; L331 6.6.2. VGPR Indexing Details
- L353 6.7. Packed Math

## docs-md-gfx90a-07-chapter-7-matrix-arithmetic-instructions (166 lines)
- L27 7.1. Matrix Arithmetic Opcodes
- L96 7.2. Dependency Resolution: Required NOPs

## docs-md-gfx90a-08-chapter-8-scalar-memory-operations (160 lines)
- L15 8.1. Microcode Encoding
- L44 8.2. Operations: L46 8.2.1. S_LOAD_DWORD, S_STORE_DWORD; L104 8.2.2. Scalar Atomic Operations; L115 8.2.3. S_DCACHE_INV, S_DCACHE_WB; L119 8.2.4. S_MEMTIME; L123 8.2.5. S_MEMREALTIME
- L127 8.3. Dependency Checking
- L139 8.4. Alignment and Bounds Checking

## docs-md-gfx90a-09-chapter-9-vector-memory-operations (813 lines)
- L23 9.1. Vector Memory Buffer Instructions: L54 9.1.1. Simplified Buffer Addressing; L60 9.1.2. Buffer Instructions; L113 9.1.3. VGPR Usage; L145 9.1.4. Buffer Data; L180 9.1.5. Buffer Addressing;
    L311 9.1.6. 16-bit Memory Operations; L323 9.1.7. Alignment; L327 9.1.8. Buffer Resource; L364 9.1.9. Memory Buffer Load to LDS; L391 9.1.10. GLC Bit Explained
- L428 9.2. Vector Memory (VM) Image Instructions: L447 9.2.1. Image Instructions
- L494 9.3. Image Opcodes with No Sampler
- L533 9.4. Image Opcodes with a Sampler: L551 9.4.1. VGPR Usage; L589 9.4.2. Image Resource; L645 9.4.3. Image Sampler; L695 9.4.4. Data Formats;
    L704 9.4.5. Vector Memory Instruction Data Dependencies
- L715 9.5. Float Memory Atomics: L721 9.5.1. Rounding of Float Atomics; L725 9.5.2. Denormal (Subnormal) Handling; L770 9.5.3. NaN Handling

## docs-md-gfx90a-10-chapter-10-flat-memory-instructions (227 lines)
- L13 10.1. Flat Memory Instruction
- L106 10.2. Instructions: L114 10.2.1. Ordering; L118 10.2.2. Important Timing Consideration
- L127 10.3. Addressing: L139 10.3.1. Atomics
- L147 10.4. Global
- L170 10.5. Scratch
- L188 10.6. Memory Error Checking
- L215 10.7. Data
- L219 10.8. Scratch Space (Private)

## docs-md-gfx90a-11-chapter-11-data-share-operations (162 lines)
- L13 11.1. Overview
- L34 11.2. Dataflow in Memory Hierarchy
- L44 11.3. LDS Access: L61 11.3.1. LDS Direct Reads; L69 11.3.2. Data Share Indexed and Atomic Access
- L154 11.4. GWS Programming Restriction

## docs-md-gfx90a-12-chapter-12-instructions (2769 lines)
- L57 12.1. SOP2 Instructions
- L150 12.2. SOPK Instructions
- L199 12.3. SOP1 Instructions
- L352 12.4. SOPC Instructions
- L404 12.5. SOPP Instructions: L475 12.5.1. Send Message
- L490 12.6. SMEM Instructions
- L639 12.7. VOP2 Instructions: L774 12.7.1. VOP2 using VOP3 encoding
- L782 12.8. VOP1 Instructions: L1138 12.8.1. VOP1 using VOP3 encoding
- L1146 12.9. VOPC Instructions: L1537 12.9.1. VOPC using VOP3A encoding
- L1552 12.10. VOP3P Instructions
- L1651 12.11. VOP3A & VOP3B Instructions
- L1912 12.12. LDS & GDS Instructions: L2199 12.12.1. DS_SWIZZLE_B32 Details
- L2208 12.13. MUBUF Instructions
- L2338 12.14. MTBUF Instructions
- L2379 12.15. MIMG Instructions
- L2441 12.16. FLAT, Scratch and Global Instructions: L2452 12.16.1. Flat Instructions; L2542 12.16.2. Scratch Instructions; L2581 12.16.3. Global Instructions
- L2672 12.17. Instruction Limitations: L2674 12.17.1. DPP; L2745 12.17.2. SDWA

## docs-md-gfx90a-13-chapter-13-microcode-formats (2765 lines)
- L85 13.1. Scalar ALU and Control Formats: L87 13.1.1. SOP2; L228 13.1.2. SOPK; L297 13.1.3. SOP1; L433 13.1.4. SOPC; L525 13.1.5. SOPP
- L583 13.2. Scalar Memory Format: L588 13.2.1. SMEM
- L728 13.3. Vector ALU Formats: L730 13.3.1. VOP2; L876 13.3.2. VOP1; L1041 13.3.3. VOPC; L1406 13.3.4. VOP3A; L1612 13.3.5. VOP3B; L1729 13.3.6. VOP3P; L1928 13.3.7. SDWA; L1968 13.3.8. SDWAB;
    L1999 13.3.9. DPP
- L2062 13.4. LDS and GDS format: L2064 13.4.1. DS
- L2252 13.5. Vector Memory Buffer Formats: L2264 13.5.1. MTBUF; L2328 13.5.2. MUBUF
- L2464 13.6. Vector Memory Image Format: L2466 13.6.1. MIMG
- L2543 13.7. Flat Formats: L2549 13.7.1. FLAT; L2652 13.7.2. GLOBAL; L2730 13.7.3. SCRATCH
