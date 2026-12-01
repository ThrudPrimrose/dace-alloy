---
name: docs-md-x86-00-index
description: "The index of the x86 AVX2, AVX-512 and AVX-512 FP16 vendor documentation: each page's sections and their line numbers."
when: "you look for a section of the x86 AVX2, AVX-512 and AVX-512 FP16 documentation, before reading a page."
---

<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# x86 AVX2, AVX-512 and AVX-512 FP16 documentation: index

The 11 pages below are the vendor documentation for x86 AVX2, AVX-512 and AVX-512 FP16, one chapter each. A page is the skill
of its name: the benchmark stages it as `skills/<name>.md`, a docs tree holds it as `<name>/SKILL.md`; both
are the same text, so `L<n>` is line n of either (`docs read <name>/SKILL.md FROM TO`, or a read from that line).
Each line is a section and the sections under it.

## docs-md-x86-01-chapter-1-about-this-manual (411 lines)
- L226 1.2 Overview of Volume 2A, 2B, 2C, and 2D: Instruction Set Reference
- L255 1.3 Notational Conventions: L259 1.3.1 Bit and Byte Order; L271 1.3.2 Reserved Bits and Software Compatibility; L287 1.3.3 Instruction Operands; L309 1.3.4 Hexadecimal and Binary Numbers;
    L316 1.3.5 Segmented Addressing; L332 1.3.6 Exceptions; L342 1.3.7 A New Syntax for CPUID, CR, and MSR Values
- L354 1.4 Related Literature

## docs-md-x86-02-chapter-2-instruction-format (2218 lines)
- L11 2.1 Instruction Format for Protected Mode, real-address Mode, and virtual-8086 mode: L22 2.1.1 Instruction Prefixes; L94 2.1.2 Opcodes; L116 2.1.3 ModR/M and SIB Bytes;
    L136 2.1.4 Displacement and Immediate Bytes; L143 2.1.5 Addressing-Mode Encoding of ModR/M and SIB Bytes
- L235 2.2 IA-32e Mode: L243 2.2.1 REX Prefixes; L415 2.2.2 Additional Encodings for Control and Debug Registers
- L422 2.3 Intel® Advanced Vector Extensions (Intel® AVX): L426 2.3.1 Instruction Format; L453 2.3.2 VEX and the LOCK prefix; L457 2.3.3 VEX and the 66H, F2H, and F3H prefixes;
    L461 2.3.4 VEX and the REX prefix; L466 2.3.5 The VEX Prefix; L593 2.3.6 Instruction Operand Encoding and VEX.vvvv, ModR/M; L696 2.3.7 The Opcode Byte;
    L700 2.3.8 The ModR/M, SIB, and Displacement Bytes; L704 2.3.9 The Third Source Operand (Immediate Byte); L708 2.3.10 Intel® AVX Instructions and the Upper 128-bits of YMM registers;
    L729 2.3.11 Intel® AVX Instruction Length; L733 2.3.12 Vector SIB (VSIB) Memory Addressing
- L774 2.4 Intel® Advanced Matrix Extensions (Intel® AMX)
- L795 2.5 Intel® AVX and Intel® SSE Instruction Exception Specification: L892 2.5.1 Exceptions Type 1 (Aligned Memory Reference);
    L917 2.5.2 Exceptions Type 2 (>=16 Byte Memory Reference, Unaligned); L943 2.5.3 Exceptions Type 3 (<16 Byte Memory Argument);
    L969 2.5.4 Exceptions Type 4 (>=16 Byte Mem Arg, No Alignment, No Floating-point Exceptions); L997 2.5.5 Exceptions Type 5 (<16 Byte Mem Arg and No FP Exceptions);
    L1021 2.5.6 Exceptions Type 6 (VEX-Encoded Instructions without Legacy SSE Analogues); L1043 2.5.7 Exceptions Type 7 (No FP Exceptions, No Memory Arg);
    L1064 2.5.8 Exceptions Type 8 (AVX and No Memory Argument); L1067 2.5.9 Exceptions Type 11 (VEX-only, Mem Arg, No AC, Floating-point Exceptions);
    L1090 2.5.10 Exceptions Type 12 (VEX-only, VSIB Mem Arg, No AC, No Floating-point Exceptions)
- L1115 2.6 VEX Encoding Support for GPR Instructions: L1134 2.6.1 Exceptions Type 13 (VEX-Encoded GPR Instructions)
- L1167 2.7 Intel® AVX-512 Encoding: L1184 2.7.1 Instruction Format and EVEX; L1269 2.7.2 Register Specifier Encoding and EVEX; L1305 2.7.3 Opmask Register Encoding;
    L1333 2.7.4 Masking Support in EVEX; L1361 2.7.5 Compressed Displacement (disp8*N) Support in EVEX; L1414 2.7.6 EVEX Encoding of Broadcast/Rounding/SAE Support;
    L1424 2.7.7 Embedded Broadcast Support in EVEX; L1434 2.7.8 Static Rounding Support in EVEX; L1438 2.7.9 SAE Support in EVEX; L1442 2.7.10 Vector Length Orthogonality;
    L1460 2.7.11 #UD Equations for EVEX; L1576 2.7.12 Device Not Available; L1580 2.7.13 Scalar Instructions
- L1584 2.8 Exception Classifications of EVEX-Encoded instructions: L1683 2.8.1 Exceptions Type E1 and E1NF of EVEX-Encoded Instructions; L1739 2.8.2 Exceptions Type E2 of EVEX-Encoded Instructions;
    L1766 2.8.3 Exceptions Type E3 and E3NF of EVEX-Encoded Instructions; L1818 2.8.4 Exceptions Type E4 and E4NF of EVEX-Encoded Instructions; L1865 2.8.5 Exceptions Type E5 and E5NF;
    L1913 2.8.6 Exceptions Type E6 and E6NF; L1957 2.8.7 Exceptions Type E7NM; L1975 2.8.8 Exceptions Type E9 and E9NF; L2023 2.8.9 Exceptions Type E10 and E10NF;
    L2071 2.8.10 Exception Type E11 (EVEX-only, Mem Arg, No AC, Floating-point Exceptions); L2096 2.8.11 Exception Type E12 and E12NP (VSIB Mem Arg, No AC, No Floating-point Exceptions)
- L2143 2.9 Exception Classifications of Opmask instructions
- L2185 2.10 Intel® AMX Instruction Exception Classes

## docs-md-x86-03-chapter-3-instruction-set-reference-a-l (19325 lines)
- L13 3.1 Interpreting the Instruction Reference Pages: L17 3.1.1 Instruction Format
- L686 3.2 Intel® AMX Considerations: L691 3.2.1 Implementation Parameters; L701 3.2.2 Helper Functions
- L734 3.3 Instructions (A-L): L739 AAA—ASCII Adjust After Addition; L793 AAD—ASCII Adjust AX Before Division; L854 AAM—ASCII Adjust AX After Multiply; L919 AAS—ASCII Adjust AL After Subtraction;
    L971 ADC—Add With Carry; L1070 ADCX—Unsigned Integer Addition of Two Operands With Carry Flag; L1157 ADD—Add; L1249 ADDPD—Add Packed Double Precision Floating-Point Values;
    L1313 ADDPS—Add Packed Single Precision Floating-Point Values; L1377 ADDSD—Add Scalar Double Precision Floating-Point Values; L1437 ADDSS—Add Scalar Single Precision Floating-Point Values;
    L1499 ADDSUBPD—Packed Double Precision Floating-Point Add/Subtract; L1567 ADDSUBPS—Packed Single Precision Floating-Point Add/Subtract;
    L1632 ADOX — Unsigned Integer Addition of Two Operands With Overflow Flag; L1709 AESDEC—Perform One Round of an AES Decryption Flow;
    L1766 AESDEC128KL—Perform Ten Rounds of AES Decryption Flow With Key Locker Using 128-Bit Key; L1815 AESDEC256KL—Perform 14 Rounds of AES Decryption Flow With Key Locker Using 256-Bit Key;
    L1859 AESDECLAST—Perform Last Round of an AES Decryption Flow; L1916 AESDECWIDE128KL—Perform Ten Rounds of AES Decryption Flow With Key Locker on 8 Blocks Using 128-Bit Key;
    L1965 AESDECWIDE256KL—Perform 14 Rounds of AES Decryption Flow With Key Locker on 8 Blocks Using 256-Bit Key; L2014 AESENC—Perform One Round of an AES Encryption Flow;
    L2075 AESENC128KL—Perform Ten Rounds of AES Encryption Flow With Key Locker Using 128-Bit Key; L2119 AESENC256KL—Perform 14 Rounds of AES Encryption Flow With Key Locker Using 256-Bit Key;
    L2164 AESENCLAST—Perform Last Round of an AES Encryption Flow; L2221 AESENCWIDE128KL—Perform Ten Rounds of AES Encryption Flow With Key Locker on 8 Blocks Using 128-Bit Key;
    L2270 AESENCWIDE256KL—Perform 14 Rounds of AES Encryption Flow With Key Locker on 8 Blocks Using 256-Bit Key; L2317 AESIMC—Perform the AES InvMixColumn Transformation;
    L2369 AESKEYGENASSIST—AES Round Key Generation Assist; L2422 AND—Logical AND; L2512 ANDN—Logical AND NOT; L2559 ANDPD—Bitwise Logical AND of Packed Double Precision Floating-Point Values;
    L2619 ANDPS—Bitwise Logical AND of Packed Single Precision Floating-Point Values; L2683 ANDNPD—Bitwise Logical AND NOT of Packed Double Precision Floating-Point Values;
    L2743 ANDNPS—Bitwise Logical AND NOT of Packed Single Precision Floating-Point Values; L2807 ARPL—Adjust RPL Field of Segment Selector; L2873 BEXTR—Bit Field Extract;
    L2921 BLENDPD—Blend Packed Double Precision Floating-Point Values; L2990 BLENDPS—Blend Packed Single Precision Floating-Point Values;
    L3055 BLENDVPD—Variable Blend Packed Double Precision Floating-Point Values; L3118 BLENDVPS—Variable Blend Packed Single Precision Floating-Point Values;
    L3176 BLSI—Extract Lowest Set Isolated Bit; L3223 BLSMSK—Get Mask Up to Lowest Set Bit; L3268 BLSR—Reset Lowest Set Bit; L3316 BNDCL—Check Lower Bound; L3378 BNDCU/BNDCN—Check Upper Bound;
    L3453 BNDLDX—Load Extended Bounds Using Address Translation; L3525 BNDMK—Make Bounds; L3600 BNDMOV—Move Bounds; L3682 BNDSTX—Store Extended Bounds Using Address Translation;
    L3770 BOUND—Check Array Index Against Bounds; L3837 BSF—Bit Scan Forward; L3897 BSR—Bit Scan Reverse; L3957 BSWAP—Byte Swap; L4007 BT—Bit Test; L4087 BTC—Bit Test and Complement;
    L4167 BTR—Bit Test and Reset; L4245 BTS—Bit Test and Set; L4323 BZHI—Zero High Bits Starting with Specified Bit Position; L4371 CALL—Call Procedure;
    L4682 CBW/CWDE/CDQE—Convert Byte to Word/Convert Word to Doubleword/Convert Doubleword to Quadword; L4685 CLAC—Clear AC Flag in EFLAGS Register; L4731 CLC—Clear Carry Flag;
    L4764 CLD—Clear Direction Flag; L4796 CLDEMOTE—Cache Line Demote; L4869 CLFLUSH—Flush Cache Line; L4945 CLFLUSHOPT—Flush Cache Line Optimized; L5008 CLI—Clear Interrupt Flag;
    L5098 CLRSSBSY—Clear Busy Flag in a Supervisor Shadow Stack Token; L5151 CLTS—Clear Task-Switched Flag in CR0; L5208 CLUI—Clear User Interrupt Flag; L5253 CLWB—Cache Line Write Back;
    L5328 CMC—Complement Carry Flag; L5361 CMOVcc—Conditional Move; L5532 CMP—Compare Two Operands; L5628 CMPPD—Compare Packed Double Precision Floating-Point Values;
    L5820 CMPPS—Compare Packed Single Precision Floating-Point Values; L5962 CMPS/CMPSB/CMPSW/CMPSD/CMPSQ—Compare String Operands; L6038 CMPSD—Compare Scalar Double Precision Floating-Point Value;
    L6217 CMPSS—Compare Scalar Single Precision Floating-Point Value; L6380 CMPXCHG—Compare and Exchange; L6464 CMPXCHG8B/CMPXCHG16B—Compare and Exchange Bytes;
    L6534 COMISD—Compare Scalar Ordered Double Precision Floating-Point Values and Set EFLAGS; L6589 COMISS—Compare Scalar Ordered Single Precision Floating-Point Values and Set EFLAGS;
    L6646 CPUID—CPU Identification; L7852 CRC32—Accumulate CRC32 Value; L7944 CVTDQ2PD—Convert Packed Doubleword Integers to Packed Double Precision Floating-Point Values;
    L8025 CVTDQ2PS—Convert Packed Doubleword Integers to Packed Single Precision Floating-Point Values;
    L8100 CVTPD2DQ—Convert Packed Double Precision Floating-Point Values to Packed Doubleword Integers; L8181 CVTPD2PI—Convert Packed Double Precision Floating-Point Values to Packed Dword Integers;
    L8227 CVTPD2PS—Convert Packed Double Precision Floating-Point Values to Packed Single Precision Floating-Point Values;
    L8320 CVTPI2PD—Convert Packed Dword Integers to Packed Double Precision Floating-Point Values; L8372 CVTPI2PS—Convert Packed Dword Integers to Packed Single Precision Floating-Point Values;
    L8417 CVTPS2DQ—Convert Packed Single Precision Floating-Point Values to Packed Signed Doubleword Integer Values;
    L8490 CVTPS2PD—Convert Packed Single Precision Floating-Point Values to Packed Double Precision Floating-Point Values;
    L8572 CVTPS2PI—Convert Packed Single Precision Floating-Point Values to Packed Dword Integers; L8618 CVTSD2SI—Convert Scalar Double Precision Floating-Point Value to Doubleword Integer;
    L8686 CVTSD2SS—Convert Scalar Double Precision Floating-Point Value to Scalar Single Precision Floating-Point Value;
    L8754 CVTSI2SD—Convert Doubleword Integer to Scalar Double Precision Floating-Point Value; L8827 CVTSI2SS—Convert Doubleword Integer to Scalar Single Precision Floating-Point Value;
    L8892 CVTSS2SD—Convert Scalar Single Precision Floating-Point Value to Scalar Double Precision Floating-Point Value;
    L8958 CVTSS2SI—Convert Scalar Single Precision Floating-Point Value to Doubleword Integer;
    L9032 CVTTPD2DQ—Convert with Truncation Packed Double Precision Floating-Point Values to Packed Doubleword Integers;
    L9115 CVTTPD2PI—Convert With Truncation Packed Double Precision Floating-Point Values to Packed Dword Integers;
    L9162 CVTTPS2DQ—Convert With Truncation Packed Single Precision Floating-Point Values to Packed Signed Doubleword Integer Values;
    L9243 CVTTPS2PI—Convert With Truncation Packed Single Precision Floating-Point Values to Packed Dword Integers;
    L9288 CVTTSD2SI—Convert With Truncation Scalar Double Precision Floating-Point Value to Signed Integer;
    L9368 CVTTSS2SI—Convert With Truncation Scalar Single Precision Floating-Point Value to Integer; L9438 CWD/CDQ/CQO—Convert Word to Doubleword/Convert Doubleword to Quadword;
    L9481 DAA—Decimal Adjust AL After Addition; L9521 DAS—Decimal Adjust AL After Subtraction; L9559 DEC—Decrement by 1; L9632 DIV—Unsigned Divide;
    L9718 DIVPD—Divide Packed Double Precision Floating-Point Values; L9780 DIVPS—Divide Packed Single Precision Floating-Point Values;
    L9840 DIVSD—Divide Scalar Double Precision Floating-Point Value; L9902 DIVSS—Divide Scalar Single Precision Floating-Point Values;
    L9964 DPPD—Dot Product of Packed Double Precision Floating-Point Values; L10034 DPPS—Dot Product of Packed Single Precision Floating-Point Values; L10112 EMMS—Empty MMX Technology State;
    L10171 ENCODEKEY128—Encode 128-Bit Key With Key Locker; L10222 ENCODEKEY256—Encode 256-Bit Key With Key Locker; L10273 ENDBR32—Terminate an Indirect Branch in 32-bit and Compatibility Mode;
    L10319 ENDBR64—Terminate an Indirect Branch in 64-bit Mode; L10366 ENTER—Make Stack Frame for Procedure Parameters; L10439 ENQCMD—Enqueue Command; L10537 ENQCMDS—Enqueue Command Supervisor;
    L10628 EXTRACTPS—Extract Packed Floating-Point Values; L10756 F2XM1—Compute 2x–1; L10768 FABS—Absolute Value; L10835 FADD/FADDP/FIADD—Add; L10942 FBLD—Load Binary Coded Decimal;
    L11004 FBSTP—Store BCD Integer and Pop; L11098 FCHS—Change Sign; L11165 FCLEX/FNCLEX—Clear Exceptions; L11228 FCMOVcc—Floating-Point Conditional Move;
    L11299 FCOM/FCOMP/FCOMPP—Compare Floating-Point Values; L11371 FCOMI/FCOMIP/ FUCOMI/FUCOMIP—Compare Floating-Point Values and Set EFLAGS; L11444 FCOS—Cosine;
    L11520 FDECSTP—Decrement Stack-Top Pointer; L11572 FDIV/FDIVP/FIDIV—Divide; L11671 FDIVR/FDIVRP/FIDIVR—Reverse Divide; L11766 FFREE—Free Floating-Point Register;
    L11815 FICOM/FICOMP—Compare Integer; L11911 FILD—Load Integer; L11973 FINCSTP—Increment Stack-Top Pointer; L12024 FINIT/FNINIT—Initialize Floating-Point Unit; L12093 FIST/FISTP—Store Integer;
    L12197 FISTTP—Store Integer With Truncation; L12280 FLD—Load Floating-Point Value; L12337 FLD1/FLDL2T/FLDL2E/FLDPI/FLDLG2/FLDLN2/FLDZ—Load Constant; L12407 FLDCW—Load x87 FPU Control Word;
    L12465 FLDENV—Load x87 FPU Environment; L12527 FMUL/FMULP/FIMUL—Multiply; L12624 FNOP—No Operation; L12669 FPATAN—Partial Arctangent; L12755 FPREM—Partial Remainder;
    L12855 FPREM1—Partial Remainder; L12955 FPTAN—Partial Tangent; L13031 FRNDINT—Round to Integer; L13082 FRSTOR—Restore x87 FPU State; L13144 FSAVE/FNSAVE—Store x87 FPU State; L13226 FSCALE—Scale;
    L13308 FSIN—Sine; L13378 FSINCOS—Sine and Cosine; L13457 FSQRT—Square Root; L13529 FST/FSTP—Store Floating-Point Value; L13607 FSTCW/FNSTCW—Store x87 FPU Control Word;
    L13670 FSTENV/FNSTENV—Store x87 FPU Environment; L13747 FSTSW/FNSTSW—Store x87 FPU Status Word; L13818 FSUB/FSUBP/FISUB—Subtract; L13917 FSUBR/FSUBRP/FISUBR—Reverse Subtract; L14007 FTST—TEST;
    L14074 FUCOM/FUCOMP/FUCOMPP—Unordered Compare Floating-Point Values; L14134 FXAM—Examine Floating-Point; L14202 FXCH—Exchange Register Contents;
    L14243 FXRSTOR—Restore x87 FPU, MMX, XMM, and MXCSR State; L14314 FXSAVE—Save x87 FPU, MMX Technology, and SSE State; L14607 FXTRACT—Extract Exponent and Significand;
    L14660 FYL2X—Compute y * log2x; L14742 FYL2XP1—Compute y * log2(x +1); L14824 GF2P8AFFINEINVQB—Galois Field Affine Transformation Inverse; L14945 GF2P8AFFINEQB—Galois Field Affine Transformation;
    L15012 GF2P8MULB—Galois Field Multiply Bytes; L15083 HADDPD—Packed Double Precision Floating-Point Horizontal Add; L15157 HADDPS—Packed Single Precision Floating-Point Horizontal Add;
    L15239 HLT—Halt; L15296 HRESET—History Reset; L15359 HSUBPD—Packed Double Precision Floating-Point Horizontal Subtract; L15436 HSUBPS—Packed Single Precision Floating-Point Horizontal Subtract;
    L15514 IDIV—Signed Divide; L15606 IMUL—Signed Multiply; L15712 IN—Input From Port; L15792 INC—Increment by 1; L15865 INCSSPD/INCSSPQ—Increment Shadow Stack Pointer;
    L15910 INS/INSB/INSW/INSD—Input from Port to String; L15992 INSERTPS—Insert Scalar Single Precision Floating-Point Value; L16057 INT n/INTO/INT3/INT1—Call to Interrupt Procedure;
    L16380 INVD—Invalidate Internal Caches; L16442 INVLPG—Invalidate TLB Entries; L16508 INVPCID—Invalidate Process-Context Identifier; L16601 IRET/IRETD/IRETQ—Interrupt Return;
    L16720 Jcc—Jump if Condition Is Met; L16909 JMP—Jump; L17098 KADDW/KADDB/KADDQ/KADDD—ADD Two Masks; L17161 KANDW/KANDB/KANDQ/KANDD—Bitwise Logical AND Masks;
    L17221 KANDNW/KANDNB/KANDNQ/KANDND—Bitwise Logical AND NOT Masks; L17281 KMOVW/KMOVB/KMOVQ/KMOVD—Move From and to Mask Registers; L17362 KNOTW/KNOTB/KNOTQ/KNOTD—NOT Mask Register;
    L17422 KORW/KORB/KORQ/KORD—Bitwise Logical OR Masks; L17482 KORTESTW/KORTESTB/KORTESTQ/KORTESTD—OR Masks and Set Flags; L17555 KSHIFTLW/KSHIFTLB/KSHIFTLQ/KSHIFTLD—Shift Left Mask Registers;
    L17626 KSHIFTRW/KSHIFTRB/KSHIFTRQ/KSHIFTRD—Shift Right Mask Registers; L17693 KTESTW/KTESTB/KTESTQ/KTESTD—Packed Bit Test Masks and Set Flags;
    L17768 KUNPCKBW/KUNPCKWD/KUNPCKDQ—Unpack for Mask Registers; L17823 KXNORW/KXNORB/KXNORQ/KXNORD—Bitwise Logical XNOR Masks; L17883 KXORW/KXORB/KXORQ/KXORD—Bitwise Logical XOR Masks;
    L17943 LAHF—Load Status Flags Into AH Register; L18008 LAR—Load Access Rights Byte; L18136 LDDQU—Load Unaligned Integer 128 Bits; L18200 LDMXCSR—Load MXCSR Register;
    L18258 LDS/LES/LFS/LGS/LSS—Load Far Pointer; L18366 LDTILECFG—Load Tile Configuration; L18431 LEA—Load Effective Address; L18499 LEAVE—High Level Procedure Exit; L18573 LFENCE—Load Fence;
    L18615 LGDT/LIDT—Load Global/Interrupt Descriptor Table Register; L18673 LLDT—Load Local Descriptor Table Register; L18759 LMSW—Load Machine Status Word;
    L18825 LOADIWKEY—Load Internal Wrapping Key With Key Locker; L18883 LOCK—Assert LOCK# Signal Prefix; L18957 LODS/LODSB/LODSW/LODSD/LODSQ—Load String;
    L19013 LOOP/LOOPcc—Loop According to ECX Counter; L19075 LSL—Load Segment Limit; L19188 LTR—Load Task Register; L19260 LZCNT—Count the Number of Leading Zero Bits

## docs-md-x86-04-chapter-4-instruction-set-reference-m-u (19583 lines)
- L9 4.1 Imm8 Control Byte Operation for PCMPESTRI / PCMPESTRM / PCMPISTRI / PCMPISTRM: L13 4.1.1 General Description; L36 4.1.2 Source Data Format; L51 4.1.3 Aggregation Operation;
    L80 4.1.4 Polarity; L96 4.1.5 Output Selection; L120 4.1.6 Valid/Invalid Override of Comparisons; L138 4.1.7 Summary of Im8 Control byte; L164 4.1.8 Diagram Comparison and Aggregation Process
- L170 4.2 Common Transformation and Primitive Functions for SHA1XXX and SHA256XXX
- L227 4.3 Instructions (M-U): L232 MASKMOVDQU—Store Selected Bytes of Double Quadword; L307 MASKMOVQ—Store Selected Bytes of Quadword;
    L376 MAXPD—Maximum of Packed Double Precision Floating-Point Values; L448 MAXPS—Maximum of Packed Single Precision Floating-Point Values;
    L514 MAXSD—Return Maximum Scalar Double Precision Floating-Point Value; L590 MAXSS—Return Maximum Scalar Single Precision Floating-Point Value; L662 MFENCE—Memory Fence;
    L706 MINPD—Minimum of Packed Double Precision Floating-Point Values; L774 MINPS—Minimum of Packed Single Precision Floating-Point Values;
    L838 MINSD—Return Minimum Scalar Double Precision Floating-Point Value; L920 MINSS—Return Minimum Scalar Single Precision Floating-Point Value; L994 MONITOR—Set Up Monitor Address;
    L1066 MOV—Move; L1184 MOV—Move to/from Control Registers; L1291 MOV—Move to/from Debug Registers; L1373 MOVAPD—Move Aligned Packed Double Precision Floating-Point Values;
    L1461 MOVAPS—Move Aligned Packed Single Precision Floating-Point Values; L1547 MOVBE—Move Data After Swapping Bytes; L1612 MOVD/MOVQ—Move Doubleword/Move Quadword;
    L1720 MOVDDUP—Replicate Double Precision Floating-Point Values; L1788 MOVDIRI—Move Doubleword as Direct Store; L1855 MOVDIR64B—Move 64 Bytes as Direct Store;
    L1921 MOVDQA,VMOVDQA32/64—Move Aligned Packed Integer Values; L2006 MOVDQU,VMOVDQU8/16/32/64—Move Unaligned Packed Integer Values; L2137 MOVDQ2Q—Move Quadword from XMM to MMX Technology Register;
    L2194 MOVHLPS—Move Packed Single Precision Floating-Point Values High to Low; L2255 MOVHPD—Move High Packed Double Precision Floating-Point Value;
    L2326 MOVHPS—Move High Packed Single Precision Floating-Point Values; L2397 MOVLHPS—Move Packed Single Precision Floating-Point Values Low to High;
    L2456 MOVLPD—Move Low Packed Double Precision Floating-Point Value; L2531 MOVLPS—Move Low Packed Single Precision Floating-Point Values;
    L2600 MOVMSKPD—Extract Packed Double Precision Floating-Point Sign Mask; L2652 MOVMSKPS—Extract Packed Single Precision Floating-Point Sign Mask;
    L2710 MOVNTDQA—Load Double Quadword Non-Temporal Aligned Hint; L2786 MOVNTDQ—Store Packed Integers Using Non-Temporal Hint; L2842 MOVNTI—Store Doubleword Using Non-Temporal Hint;
    L2912 MOVNTPD—Store Packed Double Precision Floating-Point Values Using Non-Temporal Hint; L2964 MOVNTPS—Store Packed Single Precision Floating-Point Values Using Non-Temporal Hint;
    L3020 MOVNTQ—Store of Quadword Using Non-Temporal Hint; L3065 MOVQ—Move Quadword; L3140 MOVQ2DQ—Move Quadword from MMX Technology to XMM Register;
    L3202 MOVS/MOVSB/MOVSW/MOVSD/MOVSQ—Move Data From String to String; L3285 MOVSD—Move or Merge Scalar Double Precision Floating-Point Value;
    L3366 MOVSHDUP—Replicate Single Precision Floating-Point Values; L3426 MOVSLDUP—Replicate Single Precision Floating-Point Values;
    L3484 MOVSS—Move or Merge Scalar Single Precision Floating-Point Value; L3582 MOVSX/MOVSXD—Move With Sign-Extension; L3649 MOVUPD—Move Unaligned Packed Double Precision Floating-Point Values;
    L3735 MOVUPS—Move Unaligned Packed Single Precision Floating-Point Values; L3815 MOVZX—Move With Zero-Extend; L3879 MPSADBW—Compute Multiple Packed Sums of Absolute Difference;
    L4019 MUL—Unsigned Multiply; L4102 MULPD—Multiply Packed Double Precision Floating-Point Values; L4156 MULPS—Multiply Packed Single Precision Floating-Point Values;
    L4210 MULSD—Multiply Scalar Double Precision Floating-Point Value; L4268 MULSS—Multiply Scalar Single Precision Floating-Point Values; L4326 MULX—Unsigned Multiply Without Affecting Flags;
    L4378 MWAIT—Monitor Wait; L4498 NEG—Two's Complement Negation; L4568 NOP—No Operation; L4631 NOT—One's Complement Negation; L4701 OR—Logical Inclusive OR;
    L4791 ORPD—Bitwise Logical OR of Packed Double Precision Floating-Point Values; L4859 ORPS—Bitwise Logical OR of Packed Single Precision Floating-Point Values; L4915 OUT—Output to Port;
    L5003 OUTS/OUTSB/OUTSW/OUTSD—Output String to Port; L5096 PABSB/PABSW/PABSD/PABSQ—Packed Absolute Value; L5243 PACKSSWB/PACKSSDW—Pack With Signed Saturation;
    L5404 PACKUSDW—Pack With Unsigned Saturation; L5498 PACKUSWB—Pack With Unsigned Saturation; L5611 PADDB/PADDW/PADDD/PADDQ—Add Packed Integers;
    L5797 PADDSB/PADDSW—Add Packed Signed Integers with Signed Saturation; L5932 PADDUSB/PADDUSW—Add Packed Unsigned Integers With Unsigned Saturation; L6063 PALIGNR—Packed Align Right;
    L6146 PAND—Logical AND; L6228 PANDN—Logical AND NOT; L6306 PAUSE—Spin Loop Hint; L6345 PAVGB/PAVGW—Average Packed Integers; L6462 PBLENDVB—Variable Blend Packed Bytes;
    L6531 PBLENDW—Blend Packed Words; L6589 PCLMULQDQ—Carry-Less Multiplication Quadword; L6660 PCMPEQB/PCMPEQW/PCMPEQD— Compare Packed Data for Equal;
    L6799 PCMPEQQ—Compare Packed Qword Data for Equal; L6865 PCMPESTRI—Packed Compare Explicit Length Strings, Return Index; L6945 PCMPESTRM—Packed Compare Explicit Length Strings, Return Mask;
    L7027 PCMPGTB/PCMPGTW/PCMPGTD—Compare Packed Signed Integers for Greater Than; L7159 PCMPGTQ—Compare Packed Data for Greater Than;
    L7221 PCMPISTRI—Packed Compare Implicit Length Strings, Return Index; L7304 PCMPISTRM—Packed Compare Implicit Length Strings, Return Mask; L7387 PCONFIG—Platform Configuration;
    L7625 PDEP—Parallel Bits Deposit; L7686 PEXT—Parallel Bits Extract; L7743 PEXTRB/PEXTRD/PEXTRQ—Extract Byte/Dword/Qword; L7803 PEXTRW—Extract Word; L7884 PHADDW/PHADDD—Packed Horizontal Add;
    L7975 PHADDSW—Packed Horizontal Add and Saturate; L8049 PHMINPOSUW—Packed Horizontal Word Minimum; L8100 PHSUBW/PHSUBD—Packed Horizontal Subtract;
    L8185 PHSUBSW—Packed Horizontal Subtract and Saturate; L8259 PINSRB/PINSRD/PINSRQ—Insert Byte/Dword/Qword; L8332 PINSRW—Insert Word;
    L8403 PMADDUBSW—Multiply and Add Packed Signed and Unsigned Bytes; L8494 PMADDWD—Multiply and Add Packed Integers; L8590 PMAXSB/PMAXSW/PMAXSD/PMAXSQ—Maximum of Packed Signed Integers;
    L8686 PMAXUB/PMAXUW—Maximum of Packed Unsigned Integers; L8759 PMAXUD/PMAXUQ—Maximum of Packed Unsigned Integers; L8823 PMINSB/PMINSW—Minimum of Packed Signed Integers;
    L8890 PMINSD/PMINSQ—Minimum of Packed Signed Integers; L8956 PMINUB/PMINUW—Minimum of Packed Unsigned Integers; L9029 PMINUD/PMINUQ—Minimum of Packed Unsigned Integers;
    L9089 PMOVMSKB—Move Byte Mask; L9170 PMOVSX—Packed Move With Sign Extend; L9344 PMOVZX—Packed Move With Zero Extend; L9537 PMULDQ—Multiply Packed Doubleword Integers;
    L9589 PMULHRSW—Packed Multiply High With Round and Scale; L9681 PMULHUW—Multiply Packed Unsigned Integers and Store High Result;
    L9768 PMULHW—Multiply Packed Signed Integers and Store High Result; L9846 PMULLD/PMULLQ—Multiply Packed Integers and Store Low Result;
    L9920 PMULLW—Multiply Packed Signed Integers and Store Low Result; L9997 PMULUDQ—Multiply Packed Unsigned Doubleword Integers; L10082 POP—Pop a Value From the Stack;
    L10235 POPA/POPAD—Pop All General-Purpose Registers; L10300 POPCNT—Return the Count of Number of Bits Set to 1; L10360 POPF/POPFD/POPFQ—Pop Stack Into EFLAGS Register;
    L10487 POR—Bitwise Logical OR; L10565 PREFETCHh—Prefetch Data Into Caches; L10632 PREFETCHW—Prefetch Data Into Caches in Anticipation of a Write;
    L10685 PSADBW—Compute Sum of Absolute Differences; L10776 PSHUFB—Packed Shuffle Bytes; L10853 PSHUFD—Shuffle Packed Doublewords; L10934 PSHUFHW—Shuffle Packed High Words;
    L11009 PSHUFLW—Shuffle Packed Low Words; L11084 PSHUFW—Shuffle Packed Words; L11132 PSIGNB/PSIGNW/PSIGND—Packed SIGN; L11218 PSLLDQ—Shift Double Quadword Left Logical;
    L11283 PSLLW/PSLLD/PSLLQ—Shift Packed Data Left Logical; L11481 PSRAW/PSRAD/PSRAQ—Shift Packed Data Right Arithmetic; L11681 PSRLDQ—Shift Double Quadword Right Logical;
    L11754 PSRLW/PSRLD/PSRLQ—Shift Packed Data Right Logical; L11952 PSUBB/PSUBW/PSUBD—Subtract Packed Integers; L12100 PSUBQ—Subtract Packed Quadword Integers;
    L12183 PSUBSB/PSUBSW—Subtract Packed Signed Integers With Signed Saturation; L12296 PSUBUSB/PSUBUSW—Subtract Packed Unsigned Integers With Unsigned Saturation; L12415 PTEST—Logical Compare;
    L12479 PTWRITE—Write Data to a Processor Trace Packet; L12548 PUNPCKHBW/PUNPCKHWD/PUNPCKHDQ/PUNPCKHQDQ— Unpack High Data; L12722 PUNPCKLBW/PUNPCKLWD/PUNPCKLDQ/PUNPCKLQDQ—Unpack Low Data;
    L12892 PUSH—Push Word, Doubleword, or Quadword Onto the Stack; L12992 PUSHA/PUSHAD—Push All General-Purpose Registers; L13063 PUSHF/PUSHFD/PUSHFQ—Push EFLAGS Register Onto the Stack;
    L13118 PXOR—Logical Exclusive OR; L13200 RCL/RCR/ROL/ROR—Rotate; L13347 RCPPS—Compute Reciprocals of Packed Single Precision Floating-Point Values;
    L13410 RCPSS—Compute Reciprocal of Scalar Single Precision Floating-Point Values; L13466 RDFSBASE/RDGSBASE—Read FS/GS Segment Base; L13515 RDMSR—Read From Model Specific Register;
    L13583 RDPID—Read Processor ID; L13637 RDPKRU—Read Protection Key Rights for User Pages; L13693 RDPMC—Read Performance-Monitoring Counters; L13773 RDRAND—Read Random Number;
    L13850 RDSEED—Read Random SEED; L13918 RDSSPD/RDSSPQ—Read Shadow Stack Pointer; L13969 RDTSC—Read Time-Stamp Counter; L14047 RDTSCP—Read Time-Stamp Counter and Processor ID;
    L14115 REP/REPE/REPZ/REPNE/REPNZ—Repeat String Operation Prefix; L14243 RET—Return From Procedure; L14412 RORX — Rotate Right Logical Without Affecting Flags;
    L14457 ROUNDPD—Round Packed Double Precision Floating-Point Values; L14556 ROUNDPS—Round Packed Single Precision Floating-Point Values;
    L14639 ROUNDSD—Round Scalar Double Precision Floating-Point Values; L14705 ROUNDSS—Round Scalar Single Precision Floating-Point Values; L14773 RSM—Resume From System Management Mode;
    L14849 RSQRTPS—Compute Reciprocals of Square Roots of Packed Single Precision Floating-Point Values;
    L14915 RSQRTSS—Compute Reciprocal of Square Root of Scalar Single Precision Floating-Point Value; L14967 RSTORSSP—Restore Saved Shadow Stack Pointer; L15058 SAHF—Store AH Into Flags;
    L15124 SAL/SAR/SHL/SHR—Shift; L15271 SARX/SHLX/SHRX—Shift Without Affecting Flags; L15330 SAVEPREVSSP—Save Previous Shadow Stack Pointer; L15412 SBB—Integer Subtraction With Borrow;
    L15507 SCAS/SCASB/SCASW/SCASD—Scan String; L15589 SENDUIPI—Send User Interprocessor Interrupt; L15663 SERIALIZE—Serialize Instruction Execution; L15700 SETcc—Set Byte on Condition;
    L15828 SETSSBSY—Mark Shadow Stack Busy; L15880 SFENCE—Store Fence; L15919 SGDT—Store Global Descriptor Table Register; L15997 SHA1RNDS4—Perform Four Rounds of SHA1 Operation;
    L16052 SHA1NEXTE—Calculate SHA1 State Variable E After Four Rounds; L16100 SHA1MSG1—Perform an Intermediate Calculation for the Next Four SHA1 Message Dwords;
    L16149 SHA1MSG2—Perform a Final Calculation for the Next Four SHA1 Message Dwords; L16196 SHA256RNDS2—Perform Two Rounds of SHA256 Operation;
    L16238 SHA256MSG1—Perform an Intermediate Calculation for the Next Four SHA256 Message Dwords; L16283 SHA256MSG2—Perform a Final Calculation for the Next Four SHA256 Message Dwords;
    L16330 SHLD—Double Precision Shift Left; L16397 SHRD—Double Precision Shift Right; L16464 SHUFPD—Packed Interleave Shuffle of Pairs of Double Precision Floating-Point Values;
    L16541 SHUFPS—Packed Interleave Shuffle of Quadruplets of Single Precision Floating-Point Values; L16635 SIDT—Store Interrupt Descriptor Table Register;
    L16713 SLDT—Store Local Descriptor Table Register; L16771 SMSW—Store Machine Status Word; L16859 SQRTPD—Square Root of Double Precision Floating-Point Values;
    L16918 SQRTPS—Square Root of Single Precision Floating-Point Values; L16977 SQRTSD—Compute Square Root of Scalar Double Precision Floating-Point Value;
    L17031 SQRTSS—Compute Square Root of Scalar Single Precision Value; L17087 STAC—Set AC Flag in EFLAGS Register; L17133 STC—Set Carry Flag; L17166 STD—Set Direction Flag;
    L17199 STI—Set Interrupt Flag; L17297 STMXCSR—Store MXCSR Register State; L17345 STOS/STOSB/STOSW/STOSD/STOSQ—Store String; L17426 STR—Store Task Register;
    L17489 STTILECFG—Store Tile Configuration; L17537 STUI—Set User Interrupt Flag; L17574 SUB—Subtract; L17666 SUBPD—Subtract Packed Double Precision Floating-Point Values;
    L17732 SUBPS—Subtract Packed Single Precision Floating-Point Values; L17788 SUBSD—Subtract Scalar Double Precision Floating-Point Value;
    L17852 SUBSS—Subtract Scalar Single Precision Floating-Point Value; L17916 SWAPGS—Swap GS Base Register; L17970 SYSCALL—Fast System Call; L18025 SYSENTER—Fast System Call;
    L18138 SYSEXIT—Fast Return from Fast System Call; L18232 SYSRET—Return From Fast System Call; L18290 TDPBF16PS—Dot Product of BF16 Tiles Accumulated into Packed Single Precision Tile;
    L18354 TDPBSSD/TDPBSUD/TDPBUSD/TDPBUUD—Dot Product of Signed/Unsigned Bytes with Dword Accumulation; L18425 TEST—Logical Compare; L18504 TESTUI—Determine User Interrupt Flag;
    L18541 TILELOADD/TILELOADDT1—Load Tile; L18596 TILERELEASE—Release Tile; L18633 TILESTORED—Store Tile; L18686 TILEZERO—Zero Tile; L18733 TPAUSE—Timed PAUSE;
    L18830 TZCNT—Count the Number of Trailing Zero Bits; L18900 UCOMISD—Unordered Compare Scalar Double Precision Floating-Point Values and Set EFLAGS;
    L18959 UCOMISS—Unordered Compare Scalar Single Precision Floating-Point Values and Set EFLAGS; L19016 UD—Undefined Instruction; L19064 UIRET—User-Interrupt Return;
    L19108 UMONITOR—User Level Set Up Monitor Address; L19190 UMWAIT—User Level Monitor Wait; L19286 UNPCKHPD—Unpack and Interleave High Packed Double Precision Floating-Point Values;
    L19343 UNPCKHPS—Unpack and Interleave High Packed Single Precision Floating-Point Values; L19429 UNPCKLPD—Unpack and Interleave Low Packed Double Precision Floating-Point Values;
    L19490 UNPCKLPS—Unpack and Interleave Low Packed Single Precision Floating-Point Values

## docs-md-x86-05-chapter-5-instruction-set-reference-v (17131 lines)
- L9 5.1 Ternary Bit Vector Logic Table
- L90 5.2 Instructions (V): L95 VADDPH—Add Packed FP16 Values; L137 VADDSH—Add Scalar FP16 Values; L185 VALIGND/VALIGNQ—Align Doubleword/Quadword Vectors;
    L229 VBLENDMPD/VBLENDMPS—Blend Float64/Float32 Vectors Using an OpMask Control; L292 VBROADCAST—Load with Broadcast Floating-Point Data; L419 VCMPPH—Compare Packed FP16 Values;
    L479 VCMPSH—Compare Scalar FP16 Values; L539 VCOMISH—Compare Scalar Ordered FP16 Values and Set EFLAGS;
    L588 VCOMPRESSPD—Store Sparse Packed Double Precision Floating-Point Values Into Dense Memory; L648 VCOMPRESSPS—Store Sparse Packed Single Precision Floating-Point Values Into Dense Memory;
    L708 VCVTDQ2PH—Convert Packed Signed Doubleword Integers to Packed FP16 Values; L760 VCVTNE2PS2BF16—Convert Two Packed Single Data to One Packed BF16 Data;
    L810 VCVTNEPS2BF16—Convert Packed Single Data to Packed BF16 Data; L858 VCVTPD2PH—Convert Packed Double Precision FP Values to Packed FP16 Values;
    L908 VCVTPD2QQ—Convert Packed Double Precision Floating-Point Values to Packed Quadword Integers;
    L966 VCVTPD2UDQ—Convert Packed Double Precision Floating-Point Values to Packed Unsigned Doubleword Integers;
    L1058 VCVTPD2UQQ—Convert Packed Double Precision Floating-Point Values to Packed Unsigned Quadword Integers; L1078 VCVTPH2DQ—Convert Packed FP16 Values to Signed Doubleword Integers;
    L1130 VCVTPH2PD—Convert Packed FP16 Values to FP64 Values; L1178 VCVTPH2PS/VCVTPH2PSX—Convert Packed FP16 Values to Single Precision Floating-Point Values;
    L1258 VCVTPH2QQ—Convert Packed FP16 Values to Signed Quadword Integer Values; L1308 VCVTPH2UDQ—Convert Packed FP16 Values to Unsigned Doubleword Integers;
    L1356 VCVTPH2UQQ—Convert Packed FP16 Values to Unsigned Quadword Integers; L1408 VCVTPH2UW—Convert Packed FP16 Values to Unsigned Word Integers;
    L1458 VCVTPH2W—Convert Packed FP16 Values to Signed Word Integers; L1508 VCVTPS2PH—Convert Single-Precision FP Value to 16-bit FP Value;
    L1596 VCVTPS2PHX—Convert Packed Single Precision Floating-Point Values to Packed FP16 Values;
    L1654 VCVTPS2UDQ—Convert Packed Single Precision Floating-Point Values to Packed Unsigned Doubleword Integer Values;
    L1735 VCVTPS2QQ—Convert Packed Single Precision Floating-Point Values to Packed Signed Quadword Integer Values;
    L1789 VCVTPS2UQQ—Convert Packed Single Precision Floating-Point Values to Packed Unsigned Quadword Integer Values;
    L1809 VCVTQQ2PD—Convert Packed Quadword Integers to Packed Double Precision Floating-Point Values; L1849 VCVTQQ2PH—Convert Packed Signed Quadword Integers to Packed FP16 Values;
    L1899 VCVTQQ2PS—Convert Packed Quadword Integers to Packed Single Precision Floating-Point Values; L1945 VCVTSD2SH—Convert Low FP64 Value to an FP16 Value;
    L1995 VCVTSD2USI—Convert Scalar Double Precision Floating-Point Value to Unsigned Doubleword Integer; L2056 VCVTSH2SD—Convert Low FP16 Value to an FP64 Value;
    L2100 VCVTSH2SI—Convert Low FP16 Value to Signed Integer; L2162 VCVTSH2SS—Convert Low FP16 Value to FP32 Value; L2206 VCVTSH2USI—Convert Low FP16 Value to Unsigned Integer;
    L2270 VCVTSI2SH—Convert a Signed Doubleword/Quadword Integer to an FP16 Value; L2333 VCVTSS2SH—Convert Low FP32 Value to an FP16 Value;
    L2383 VCVTSS2USI—Convert Scalar Single Precision Floating-Point Value to Unsigned Doubleword Integer;
    L2450 VCVTTPD2QQ—Convert With Truncation Packed Double Precision Floating-Point Values to Packed Quadword Integers;
    L2498 VCVTTPD2UDQ—Convert With Truncation Packed Double Precision Floating-Point Values to Packed Unsigned Doubleword Integers;
    L2546 VCVTTPD2UQQ—Convert With Truncation Packed Double Precision Floating-Point Values to Packed Unsigned Quadword Integers;
    L2610 VCVTTPH2DQ—Convert with Truncation Packed FP16 Values to Signed Doubleword Integers; L2660 VCVTTPH2QQ—Convert with Truncation Packed FP16 Values to Signed Quadword Integers;
    L2710 VCVTTPH2UDQ—Convert with Truncation Packed FP16 Values to Unsigned Doubleword Integers; L2758 VCVTTPH2UQQ—Convert with Truncation Packed FP16 Values to Unsigned Quadword Integers;
    L2808 VCVTTPH2UW—Convert Packed FP16 Values to Unsigned Word Integers; L2856 VCVTTPH2W—Convert Packed FP16 Values to Signed Word Integers;
    L2906 VCVTTPS2UDQ—Convert With Truncation Packed Single Precision Floating-Point Values to Packed Unsigned Doubleword Integer Values;
    L2952 VCVTTPS2QQ—Convert With Truncation Packed Single Precision Floating-Point Values to Packed Signed Quadword Integer Values;
    L2998 VCVTTPS2UQQ—Convert With Truncation Packed Single Precision Floating-Point Values to Packed Unsigned Quadword Integer Values;
    L3050 VCVTTSD2USI—Convert With Truncation Scalar Double Precision Floating-Point Value to Unsigned Integer; L3104 VCVTTSH2SI—Convert with Truncation Low FP16 Value to a Signed Integer;
    L3156 VCVTTSH2USI—Convert with Truncation Low FP16 Value to an Unsigned Integer; L3208 VCVTTSS2USI—Convert With Truncation Scalar Single Precision Floating-Point Value to Unsigned Integer;
    L3268 VCVTUDQ2PD—Convert Packed Unsigned Doubleword Integers to Packed Double Precision Floating-Point Values; L3318 VCVTUDQ2PH—Convert Packed Unsigned Doubleword Integers to Packed FP16 Values;
    L3374 VCVTUDQ2PS—Convert Packed Unsigned Doubleword Integers to Packed Single Precision Floating-Point Values;
    L3416 VCVTUQQ2PD—Convert Packed Unsigned Quadword Integers to Packed Double Precision Floating-Point Values; L3464 VCVTUQQ2PH—Convert Packed Unsigned Quadword Integers to Packed FP16 Values;
    L3524 VCVTUSI2SH—Convert Unsigned Doubleword Integer to an FP16 Value; L3581 VCVTUQQ2PS—Convert Packed Unsigned Quadword Integers to Packed Single Precision Floating-Point Values;
    L3625 VCVTUSI2SD—Convert Unsigned Integer to Scalar Double Precision Floating-Point Value; L3698 VCVTUSI2SS—Convert Unsigned Integer to Scalar Single Precision Floating-Point Value;
    L3769 VCVTUW2PH—Convert Packed Unsigned Word Integers to FP16 Values; L3819 VCVTW2PH—Convert Packed Signed Word Integers to FP16 Values;
    L3867 VDBPSADBW—Double Block Packed Sum-Absolute-Differences (SAD) on Unsigned Bytes; L3943 VDIVPH—Divide Packed FP16 Values; L4005 VDIVSH—Divide Scalar FP16 Values;
    L4053 VDPBF16PS—Dot Product of BF16 Pairs Accumulated Into Packed Single Precision; L4126 VEXPANDPD—Load Sparse Packed Double Precision Floating-Point Values From Dense Memory;
    L4176 VEXPANDPS—Load Sparse Packed Single Precision Floating-Point Values From Dense Memory; L4229 VERR/VERW—Verify a Segment for Reading or Writing;
    L4314 VEXTRACTF128/VEXTRACTF32x4/VEXTRACTF64x2/VEXTRACTF32x8/VEXTRACTF64x4— Extract Packed Floating-Point Values;
    L4381 VEXTRACTI128/VEXTRACTI32x4/VEXTRACTI64x2/VEXTRACTI32x8/VEXTRACTI64x4—Extract Packed Integer Values; L4450 VFCMADDCPH/VFMADDCPH—Complex Multiply and Accumulate FP16 Values;
    L4520 VFCMADDCSH/VFMADDCSH—Complex Multiply and Accumulate Scalar FP16 Values; L4597 VFCMULCPH/VFMULCPH—Complex Multiply FP16 Values; L4677 VFCMULCSH/VFMULCSH—Complex Multiply Scalar FP16 Values;
    L4748 VFIXUPIMMPD—Fix Up Special Packed Float64 Values; L4835 VFIXUPIMMPS—Fix Up Special Packed Float32 Values; L4916 VFIXUPIMMSD—Fix Up Special Scalar Float64 Value;
    L5002 VFIXUPIMMSS—Fix Up Special Scalar Float32 Value; L5080 VFMADD132PD/VFMADD213PD/VFMADD231PD—Fused Multiply-Add of Packed Double Precision Floating-Point Values;
    L5170 VF[,N]MADD[132,213,231]PH—Fused Multiply-Add of Packed FP16 Values; L5324 VFMADD132PS/VFMADD213PS/VFMADD231PS—Fused Multiply-Add of Packed Single Precision Floating-Point Values;
    L5431 VFMADD132SD/VFMADD213SD/VFMADD231SD—Fused Multiply-Add of Scalar Double Precision Floating-Point Values; L5502 VF[,N]MADD[132,213,231]SH—Fused Multiply-Add of Scalar FP16 Values;
    L5594 VFMADD132SS/VFMADD213SS/VFMADD231SS—Fused Multiply-Add of Scalar Single Precision Floating-Point Values;
    L5661 VFMADDSUB132PD/VFMADDSUB213PD/VFMADDSUB231PD—Fused Multiply-Alternating Add/Subtract of Packed Double Precision Floating-Point Values;
    L5804 VFMADDSUB132PH/VFMADDSUB213PH/VFMADDSUB231PH—Fused Multiply-Alternating Add/Subtract of Packed FP16 Values;
    L5905 VFMADDSUB132PS/VFMADDSUB213PS/VFMADDSUB231PS—Fused Multiply-Alternating Add/Subtract of Packed Single Precision Floating-Point Values;
    L6015 VFMSUB132PD/VFMSUB213PD/VFMSUB231PD—Fused Multiply-Subtract of Packed Double Precision Floating-Point Values; L6116 VF[,N]MSUB[132,213,231]PH—Fused Multiply-Subtract of Packed FP16 Values;
    L6270 VFMSUB132PS/VFMSUB213PS/VFMSUB231PS—Fused Multiply-Subtract of Packed Single Precision Floating-Point Values;
    L6373 VFMSUB132SD/VFMSUB213SD/VFMSUB231SD—Fused Multiply-Subtract of Scalar Double Precision Floating-Point Values; L6440 VF[,N]MSUB[132,213,231]SH—Fused Multiply-Subtract of Scalar FP16 Values;
    L6532 VFMSUB132SS/VFMSUB213SS/VFMSUB231SS—Fused Multiply-Subtract of Scalar Single Precision Floating-Point Values;
    L6599 VFMSUBADD132PD/VFMSUBADD213PD/VFMSUBADD231PD—Fused Multiply-Alternating Subtract/Add of Packed Double Precision Floating-Point Values;
    L6740 VFMSUBADD132PH/VFMSUBADD213PH/VFMSUBADD231PH—Fused Multiply-Alternating Subtract/Add of Packed FP16 Values;
    L6841 VFMSUBADD132PS/VFMSUBADD213PS/VFMSUBADD231PS—Fused Multiply-Alternating Subtract/Add of Packed Single Precision Floating-Point Values;
    L6949 VFNMADD132PD/VFNMADD213PD/VFNMADD231PD—Fused Negative Multiply-Add of Packed Double Precision Floating-Point Values;
    L7038 VFNMADD132PS/VFNMADD213PS/VFNMADD231PS—Fused Negative Multiply-Add of Packed Single Precision Floating-Point Values;
    L7131 VFNMADD132SD/VFNMADD213SD/VFNMADD231SD—Fused Negative Multiply-Add of Scalar Double Precision Floating-Point Values;
    L7206 VFNMADD132SS/VFNMADD213SS/VFNMADD231SS—Fused Negative Multiply-Add of Scalar Single Precision Floating-Point Values;
    L7283 VFNMSUB132PD/VFNMSUB213PD/VFNMSUB231PD—Fused Negative Multiply-Subtract of Packed Double Precision Floating-Point Values;
    L7368 VFNMSUB132PS/VFNMSUB213PS/VFNMSUB231PS—Fused Negative Multiply-Subtract of Packed Single Precision Floating-Point Values;
    L7455 VFNMSUB132SD/VFNMSUB213SD/VFNMSUB231SD—Fused Negative Multiply-Subtract of Scalar Double Precision Floating-Point Values;
    L7526 VFNMSUB132SS/VFNMSUB213SS/VFNMSUB231SS—Fused Negative Multiply-Subtract of Scalar Single Precision Floating-Point Values; L7597 VFPCLASSPD—Tests Types of Packed Float64 Values;
    L7663 VFPCLASSPH—Test Types of Packed FP16 Values; L7721 VFPCLASSPS—Tests Types of Packed Float32 Values; L7775 VFPCLASSSD—Tests Type of a Scalar Float64 Value;
    L7823 VFPCLASSSH—Test Types of Scalar FP16 Values; L7870 VFPCLASSSS—Tests Type of a Scalar Float32 Value;
    L7927 VGATHERDPD/VGATHERQPD—Gather Packed Double Precision Floating-Point Values Using Signed Dword/Qword Indices;
    L8006 VGATHERDPS/VGATHERQPS—Gather Packed Single Precision Floating-Point Values Using Signed Dword/Qword Indices;
    L8089 VGATHERDPS/VGATHERDPD—Gather Packed Single, Packed Double with Signed Dword Indices; L8163 VGATHERQPS/VGATHERQPD—Gather Packed Single, Packed Double with Signed Qword Indices;
    L8237 VGETEXPPD—Convert Exponents of Packed Double Precision Floating-Point Values to Double Precision Floating-Point Values;
    L8293 VGETEXPPH—Convert Exponents of Packed FP16 Values to FP16 Values;
    L8363 VGETEXPPS—Convert Exponents of Packed Single Precision Floating-Point Values to Single Precision Floating-Point Values;
    L8436 VGETEXPSD—Convert Exponents of Scalar Double Precision Floating-Point Value to Double Precision Floating-Point Value; L8500 VGETEXPSH—Convert Exponents of Scalar FP16 Values to FP16 Values;
    L8554 VGETEXPSS—Convert Exponents of Scalar Single Precision Floating-Point Value to Single Precision Floating-Point Value;
    L8618 VGETMANTPD—Extract Float64 Vector of Normalized Mantissas From Float64 Vector; L8710 VGETMANTPH—Extract FP16 Vector of Normalized Mantissas from FP16 Vector;
    L8825 VGETMANTPS—Extract Float32 Vector of Normalized Mantissas From Float32 Vector; L8892 VGETMANTSD—Extract Float64 of Normalized Mantissas From Float64 Scalar;
    L8966 VGETMANTSH—Extract FP16 of Normalized Mantissa from FP16 Scalar; L9052 VGETMANTSS—Extract Float32 Vector of Normalized Mantissa From Float32 Vector;
    L9250 VMASKMOV—Conditional SIMD Packed Loads and Stores; L9351 VMAXPH—Return Maximum of Packed FP16 Values; L9409 VMAXSH—Return Maximum of Scalar FP16 Values;
    L9458 VMINPH—Return Minimum of Packed FP16 Values; L9516 VMINSH—Return Minimum Scalar FP16 Value; L9573 VMOVSH—Move Scalar FP16 Value; L9633 VMOVW—Move Word;
    L9678 VMULPH—Multiply Packed FP16 Values; L9746 VMULSH—Multiply Scalar FP16 Values; L9794 VP2INTERSECTD/VP2INTERSECTQ—Compute Intersection Between DWORDS/QUADWORDS to a Pair of Mask Registers;
    L9857 VPBLENDD—Blend Packed Dwords; L9904 VPBLENDMB/VPBLENDMW—Blend Byte/Word Vectors Using an Opmask Control; L9949 VPBLENDMD/VPBLENDMQ—Blend Int32/Int64 Vectors Using an OpMask Control;
    L10001 VPBROADCASTB/W/D/Q—Load With Broadcast Integer Data From General Purpose Register; L10057 VPBROADCAST—Load Integer and Broadcast; L10201 VPBROADCASTM—Broadcast Mask to Vector Register;
    L10256 VPCMPB/VPCMPUB—Compare Packed Byte Values Into Mask; L10323 VPCMPD/VPCMPUD—Compare Packed Integer Values Into Mask; L10369 VPCMPQ/VPCMPUQ—Compare Packed Integer Values Into Mask;
    L10419 VPCMPW/VPCMPUW—Compare Packed Word Values Into Mask; L10467 VPCOMPRESSB/VCOMPRESSW—Store Sparse Packed Byte/Word Integer Values Into Dense Memory/Register;
    L10534 VPCOMPRESSD—Store Sparse Packed Doubleword Integer Values Into Dense Memory/Register; L10597 VPCOMPRESSQ—Store Sparse Packed Quadword Integer Values Into Dense Memory/Register;
    L10718 VPDPBUSD—Multiply and Add Unsigned and Signed Bytes; L10777 VPDPBUSDS—Multiply and Add Unsigned and Signed Bytes With Saturation; L10830 VPDPWSSD—Multiply and Add Signed Word Integers;
    L10883 VPDPWSSDS—Multiply and Add Signed Word Integers With Saturation; L10926 VPERM2F128—Permute Floating-Point Values; L10975 VPERM2I128—Permute Integer Values;
    L11025 VPERMB—Permute Packed Bytes Elements; L11069 VPERMD/VPERMW—Permute Packed Doubleword/Word Elements; L11139 VPERMI2B—Full Permute of Bytes From Two Tables Overwriting the Index;
    L11193 VPERMI2W/D/Q/PS/PD—Full Permute From Two Tables Overwriting the Index; L11271 VPERMILPD—Permute In-Lane of Pairs of Double Precision Floating-Point Values;
    L11372 VPERMILPS—Permute In-Lane of Quadruples of Single Precision Floating-Point Values; L11487 VPERMPD—Permute Double Precision Floating-Point Elements;
    L11548 VPERMPS—Permute Single Precision Floating-Point Elements; L11618 VPERMQ—Qwords Element Permutation; L11675 VPERMT2B—Full Permute of Bytes From Two Tables Overwriting a Table;
    L11725 VPERMT2W/D/Q/PS/PD—Full Permute From Two Tables Overwriting One Table; L11805 VPEXPANDB/VPEXPANDW—Expand Byte/Word Values;
    L11854 VPEXPANDD—Load Sparse Packed Doubleword Integer Values From Dense Memory/Register; L11905 VPEXPANDQ—Load Sparse Packed Quadword Integer Values From Dense Memory/Register;
    L11959 VPGATHERDD/VPGATHERQD—Gather Packed Dword Values Using Signed Dword/Qword Indices; L12048 VPGATHERDD/VPGATHERDQ—Gather Packed Dword, Packed Qword With Signed Dword Indices;
    L12124 VPGATHERDQ/VPGATHERQQ—Gather Packed Qword Values Using Signed Dword/Qword Indices; L12219 VPGATHERQD/VPGATHERQQ—Gather Packed Dword, Packed Qword with Signed Qword Indices;
    L12291 VPLZCNTD/Q—Count the Number of Leading Zero Bits for Packed Dword, Packed Qword Values;
    L12339 VPMADD52HUQ—Packed Multiply of Unsigned 52-Bit Unsigned Integers and Add High 52-Bit Products to 64-Bit Accumulators;
    L12385 VPMADD52LUQ—Packed Multiply of Unsigned 52-Bit Integers and Add the Low 52-Bit Products to Qword Accumulators; L12447 VPMASKMOV—Conditional SIMD Integer Packed Loads and Stores;
    L12538 VPMOVB2M/VPMOVW2M/VPMOVD2M/VPMOVQ2M—Convert a Vector Register to a Mask; L12596 VPMOVDB/VPMOVSDB/VPMOVUSDB—Down Convert DWord to Byte;
    L12660 VPMOVDW/VPMOVSDW/VPMOVUSDW—Down Convert DWord to Word; L12724 VPMOVM2B/VPMOVM2W/VPMOVM2D/VPMOVM2Q—Convert a Mask Register to a Vector Register;
    L12774 VPMOVQB/VPMOVSQB/VPMOVUSQB—Down Convert QWord to Byte; L12838 VPMOVQD/VPMOVSQD/VPMOVUSQD—Down Convert QWord to DWord; L12910 VPMOVQW/VPMOVSQW/VPMOVUSQW—Down Convert QWord to Word;
    L12974 VPMOVWB/VPMOVSWB/VPMOVUSWB—Down Convert Word to Byte; L13036 VPMULTISHIFTQB—Select Packed Unaligned Bytes From Quadword Sources;
    L13080 VPOPCNT—Return the Count of Number of Bits Set to 1 in BYTE/WORD/DWORD/QWORD; L13139 VPROLD/VPROLVD/VPROLQ/VPROLVQ—Bit Rotate Left; L13217 VPRORD/VPRORVD/VPRORQ/VPRORVQ—Bit Rotate Right;
    L13383 VPSHLD—Concatenate and Shift Packed Data Left Logical; L13425 VPSHLDV—Concatenate and Variable Shift Packed Data Left Logical;
    L13475 VPSHRD—Concatenate and Shift Packed Data Right Logical; L13519 VPSHRDV—Concatenate and Variable Shift Packed Data Right Logical;
    L13563 VPSHUFBITQMB—Shuffle Bits From Quadword Elements Using Byte Indexes Into Mask; L13602 VPSLLVW/VPSLLVD/VPSLLVQ—Variable Bit Shift Left Logical;
    L13685 VPSRAVW/VPSRAVD/VPSRAVQ—Variable Bit Shift Right Arithmetic; L13758 VPSRLVW/VPSRLVD/VPSRLVQ—Variable Bit Shift Right Logical; L13847 VPTERNLOGD/VPTERNLOGQ—Bitwise Ternary Logic;
    L13930 VPTESTMB/VPTESTMW/VPTESTMD/VPTESTMQ—Logical AND and Set Mask; L13989 VPTESTNMB/W/D/Q—Logical NAND and Set; L14078 VRANGEPD—Range Restriction Calculation for Packed Pairs of Float64 Values;
    L14206 VRANGEPS—Range Restriction Calculation for Packed Pairs of Float32 Values; L14295 VRANGESD—Range Restriction Calculation From a Pair of Scalar Float64 Values;
    L14387 VRANGESS—Range Restriction Calculation From a Pair of Scalar Float32 Values; L14473 VRCP14PD—Compute Approximate Reciprocals of Packed Float64 Values;
    L14542 VRCP14SD—Compute Approximate Reciprocal of Scalar Float64 Value; L14597 VRCP14PS—Compute Approximate Reciprocals of Packed Float32 Values;
    L14666 VRCP14SS—Compute Approximate Reciprocal of Scalar Float32 Value; L14718 VRCPPH—Compute Reciprocals of Packed FP16 Values; L14777 VRCPSH—Compute Reciprocal of Scalar FP16 Value;
    L14823 VREDUCEPD—Perform Reduction Transformation on Packed Float64 Values; L14925 VREDUCEPH—Perform Reduction Transformation on Packed FP16 Values;
    L15002 VREDUCESD—Perform a Reduction Transformation on a Scalar Float64 Value; L15075 VREDUCESH—Perform Reduction Transformation on Scalar FP16 Value;
    L15135 VREDUCEPS—Perform Reduction Transformation on Packed Float32 Values; L15229 VREDUCESS—Perform a Reduction Transformation on a Scalar Float32 Value;
    L15303 VRNDSCALEPD—Round Packed Float64 Values to Include a Given Number of Fraction Bits; L15399 VRNDSCALEPH—Round Packed FP16 Values to Include a Given Number of Fraction Bits;
    L15499 VRNDSCALEPS—Round Packed Float32 Values to Include a Given Number of Fraction Bits; L15572 VRNDSCALESD—Round Scalar Float64 Value to Include a Given Number of Fraction Bits;
    L15644 VRNDSCALESH—Round Scalar FP16 Value to Include a Given Number of Fraction Bits; L15714 VRNDSCALESS—Round Scalar Float32 Value to Include a Given Number of Fraction Bits;
    L15785 VRSQRT14PD—Compute Approximate Reciprocals of Square Roots of Packed Float64 Values; L15862 VRSQRT14SD—Compute Approximate Reciprocal of Square Root of Scalar Float64 Value;
    L15933 VRSQRT14PS—Compute Approximate Reciprocals of Square Roots of Packed Float32 Values; L16010 VRSQRT14SS—Compute Approximate Reciprocal of Square Root of Scalar Float32 Value;
    L16081 VRSQRTPH—Compute Reciprocals of Square Roots of Packed FP16 Values; L16138 VRSQRTSH—Compute Approximate Reciprocal of Square Root of Scalar FP16 Value;
    L16187 VSCALEFPD—Scale Packed Float64 Values With Float64 Values; L16260 VSCALEFPH—Scale Packed FP16 Values with FP16 Values; L16344 VSCALEFPS—Scale Packed Float32 Values With Float32 Values;
    L16406 VSCALEFSD—Scale Scalar Float64 Values With Float64 Values; L16468 VSCALEFSH—Scale Scalar FP16 Values with FP16 Values; L16537 VSCALEFSS—Scale Scalar Float32 Value With Float32 Value;
    L16584 VSCATTERDPS/VSCATTERDPD/VSCATTERQPS/VSCATTERQPD—Scatter Packed Single, Packed Double with Signed Dword and Qword Indices; L16733 VSQRTPH—Compute Square Root of Packed FP16 Values;
    L16781 VSQRTSH—Compute Square Root of Scalar FP16 Value; L16822 VSUBPH—Subtract Packed FP16 Values; L16886 VSUBSH—Subtract Scalar FP16 Value; L16934 VTESTPD/VTESTPS—Packed Bit Test;
    L16994 VUCOMISH—Unordered Compare Scalar FP16 Values and Set EFLAGS; L17043 VZEROALL—Zero XMM, YMM, and ZMM Registers; L17086 VZEROUPPER—Zero Upper Bits of YMM and ZMM Registers

## docs-md-x86-06-chapter-6-instruction-set-reference-w-z (2238 lines)
- L9 6.1 Instructions (W-Z): L14 WAIT/FWAIT—Wait; L75 WBINVD—Write Back and Invalidate Cache; L141 WBNOINVD—Write Back and Do Not Invalidate Cache; L201 WRFSBASE/WRGSBASE—Write FS/GS Segment Base;
    L250 WRMSR—Write to Model Specific Register; L332 WRPKRU—Write Data to User Page Key Register; L399 WRSSD/WRSSQ—Write to Shadow Stack; L464 WRUSSD/WRUSSQ—Write to User Shadow Stack;
    L544 XABORT—Transactional Abort; L585 XACQUIRE/XRELEASE—Hardware Lock Elision Prefix Hints; L670 XADD—Exchange and Add; L747 XBEGIN—Transactional Begin;
    L793 XCHG—Exchange Register/Memory With Register; L879 XEND—Transactional End; L919 XGETBV—Get Value of Extended Control Register; L981 XLAT/XLATB—Table Look-up Translation;
    L1049 XOR—Logical Exclusive OR; L1139 XORPD—Bitwise Logical XOR of Packed Double Precision Floating-Point Values; L1199 XORPS—Bitwise Logical XOR of Packed Single Precision Floating-Point Values;
    L1267 XRESLDTRK—Resume Tracking Load Addresses; L1315 XRSTOR—Restore Processor Extended States; L1521 XRSTORS—Restore Processor Extended States Supervisor;
    L1632 XSAVE—Save Processor Extended States; L1744 XSAVEC—Save Processor Extended States With Compaction; L1862 XSAVEOPT—Save Processor Extended States Optimized;
    L1987 XSAVES—Save Processor Extended States Supervisor; L2080 XSETBV—Set Extended Control Register; L2142 XSUSLDTRK—Suspend Tracking Load Addresses; L2189 XTEST—Test if in Transactional Execution

## docs-md-x86-07-chapter-7-safer-mode-extensions-referenc (1083 lines)
- L9 7.1 Overview
- L27 7.2 SMX Functionality: L31 7.2.1 Detecting and Enabling SMX; L75 7.2.2 SMX Instruction Summary; L159 7.2.3 Measured Environment and SMX
- L173 7.3 GETSEC Leaf Functions: L193 GETSEC[CAPABILITIES] - Report the SMX Capabilities; L237 GETSEC[ENTERACCS] — Execute Authenticated Chipset Code;
    L443 GETSEC[EXITAC]—Exit Authenticated Code Execution Mode; L515 GETSEC[SENTER]—Enter a Measured Environment; L754 GETSEC[SEXIT]—Exit Measured Environment;
    L836 GETSEC[PARAMETERS]—Report the SMX Parameters; L980 GETSEC[SMCTRL]—SMX Mode Control; L1034 GETSEC[WAKEUP]—Wake up sleeping processors in measured environment

## docs-md-x86-08-chapter-8-instruction-set-reference-uniq (1377 lines)
- L12 PREFETCHWT1—Prefetch Vector Data Into Caches with Intent to Write and T1 Hint
- L102 V4FMADDPS/V4FNMADDPS — Packed Single Precision Floating-Point Fused Multiply-Add (4-iterations)
- L176 V4FMADDSS/V4FNMADDSS —Scalar Single Precision Floating-Point Fused Multiply-Add (4-iterations)
- L198 VEXP2PD—Approximation to the Exponential 2^x of Packed Double Precision Floating-Point Values with Less Than 2^-23 Relative Error
- L276 VEXP2PS—Approximation to the Exponential 2^x of Packed Single Precision Floating-Point Values with Less Than 2^-23 Relative Error
- L353 VGATHERPF0DPS/VGATHERPF0QPS/VGATHERPF0DPD/VGATHERPF0QPD—Sparse Prefetch Packed SP/DP Data Values with Signed Dword, Signed Qword Indices Using T0 Hint
- L430 VGATHERPF1DPS/VGATHERPF1QPS/VGATHERPF1DPD/VGATHERPF1QPD—Sparse Prefetch Packed SP/DP Data Values with Signed Dword, Signed Qword Indices Using T1 Hint
- L550 VP4DPWSSDS — Dot Product of Signed Words with Dword Accumulation and Saturation (4-iterations)
- L568 VP4DPWSSD — Dot Product of Signed Words with Dword Accumulation (4-iterations)
- L631 VRCP28PD—Approximation to the Reciprocal of Packed Double Precision Floating-Point Values with Less Than 2^-28 Relative Error
- L711 VRCP28SD—Approximation to the Reciprocal of Scalar Double Precision Floating-Point Value with Less Than 2^-28 Relative Error
- L789 VRCP28PS—Approximation to the Reciprocal of Packed Single Precision Floating-Point Values with Less Than 2^-28 Relative Error
- L863 VRCP28SS—Approximation to the Reciprocal of Scalar Single Precision Floating-Point Value with Less Than 2^-28 Relative Error
- L939 VRSQRT28PD—Approximation to the Reciprocal Square Root of Packed Double Precision Floating-Point Values with Less Than 2^-28 Relative Error
- L1011 VRSQRT28SD—Approximation to the Reciprocal Square Root of Scalar Double Precision Floating-Point Value with Less Than 2^-28 Relative Error
- L1082 VRSQRT28PS—Approximation to the Reciprocal Square Root of Packed Single Precision Floating-Point Values with Less Than 2^-28 Relative Error
- L1157 VRSQRT28SS—Approximation to the Reciprocal Square Root of Scalar Single Precision Floating- Point Value with Less Than 2^-28 Relative Error
- L1230 VSCATTERPF0DPS/VSCATTERPF0QPS/VSCATTERPF0DPD/VSCATTERPF0QPD—Sparse Prefetch Packed SP/DP Data Values with Signed Dword, Signed Qword Indices Using T0 Hint with Intent to Write
- L1305 VSCATTERPF1DPS/VSCATTERPF1QPS/VSCATTERPF1DPD/VSCATTERPF1QPD—Sparse Prefetch Packed SP/DP Data Values with Signed Dword, Signed Qword Indices Using T1 Hint with Intent to Write

## docs-md-x86-09-appendix-a-opcode-map (1042 lines)
- L19 A.1 Using Opcode Tables
- L29 A.2 Key to Abbreviations: L33 A.2.1 Codes for Addressing Method; L84 A.2.2 Codes for Operand Type; L107 A.2.3 Register Codes;
    L115 A.2.4 Opcode Look-up Examples for One, Two, and Three-Byte Opcodes; L224 A.2.5 Superscripts Utilized in Opcode Tables
- L244 A.3 One, Two, and THREE-Byte Opcode Maps
- L554 A.4 Opcode Extensions For One-Byte And Two-byte Opcodes: L566 A.4.1 Opcode Look-up Examples Using Opcode Extensions; L592 A.4.2 Opcode Extension Tables
- L652 A.5 Escape Opcode Instructions: L656 A.5.1 Opcode Look-up Examples for Escape Instruction Opcodes; L676 A.5.2 Escape Opcode Instruction Tables

## docs-md-x86-10-appendix-b-instruction-formats-and-encod (5085 lines)
- L11 B.1 Machine Instruction Format: L30 B.1.1 Legacy Prefixes; L37 B.1.2 REX Prefixes; L43 B.1.3 Opcode Fields; L53 B.1.4 Special Fields; L273 B.1.5 Other Notes
- L287 B.2 General-Purpose Instruction Formats and Encodings for Non- 64-Bit Modes: L799 B.2.1 General Purpose Instruction Formats and Encodings for 64-Bit Mode
- L1689 B.4 64-bit Mode Instruction Encodings for SIMD Instruction Extensions
- L1710 B.5 MMX Instruction Formats and Encodings: L1714 B.5.1 Granularity Field (gg); L1729 B.5.2 MMX Technology and General-Purpose Register Fields (mmxreg and reg);
    L1735 B.5.3 MMX Instruction Formats and Encodings Table
- L1862 B.6 Processor ExtendeD State INstruction Formats and EncodIngs
- L1881 B.7 P6 Family INstruction Formats and Encodings
- L1921 B.8 SSE Instruction Formats and Encodings
- L2161 B.9 SSE2 Instruction Formats and Encodings: L2167 B.9.1 Granularity Field (gg)
- L2581 B.10 SSE3 Formats and Encodings Table
- L2655 B.11 SSsE3 Formats and Encoding Table
- L2762 B.12 AESNI and PCLMULQDQ INstruction Formats and Encodings
- L2795 B.13 Special Encodings for 64-Bit Mode
- L2897 B.14 SSE4.1 Formats and Encoding Table
- L3096 B.15 SSE4.2 Formats and Encoding Table
- L3142 B.16 AVX Formats and Encoding Table
- L4815 B.17 Floating-Point Instruction Formats and Encodings
- L5021 B.18 VMX Instructions
- L5069 B.19 SMX Instructions

## docs-md-x86-11-appendix-c-intel-c-c-compiler-intrinsics (926 lines)
- L62 C.1 Simple Intrinsics
- L648 C.2 Composite Intrinsics
