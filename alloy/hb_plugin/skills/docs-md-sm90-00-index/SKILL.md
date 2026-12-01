---
name: docs-md-sm90-00-index
description: "The index of the NVIDIA sm90 (PTX and CUDA C++) vendor documentation: each page's sections and their line numbers."
when: "you look for a section of the NVIDIA sm90 (PTX and CUDA C++) documentation, before reading a page."
---

<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# NVIDIA sm90 (PTX and CUDA C++) documentation: index

The 54 pages below are the vendor documentation for NVIDIA sm90 (PTX and CUDA C++), one chapter each. A page is the skill
of its name: the benchmark stages it as `skills/<name>.md`, a docs tree holds it as `<name>/SKILL.md`; both
are the same text, so `L<n>` is line n of either (`docs read <name>/SKILL.md FROM TO`, or a read from that line).
Each line is a section and the sections under it.

## docs-md-sm90-01-introduction (174 lines)
- L11 Scalable Data-Parallel Computing using GPUs
- L20 Goals of PTX
- L40 PTX ISA Version 9.4
- L128 Document Structure

## docs-md-sm90-02-programming-model (81 lines)
- L9 A Highly Multithreaded Coprocessor
- L15 Thread Hierarchy: L19 Cooperative Thread Arrays; L32 Cluster of Cooperative Thread Arrays; L40 Grid of Clusters
- L57 Memory Hierarchy

## docs-md-sm90-03-ptx-machine-model (62 lines)
- L9 A Set of SIMT Multiprocessors
- L37 Independent Thread Scheduling
- L45 On-chip Shared Memory

## docs-md-sm90-04-syntax (269 lines)
- L11 Source Format
- L27 Comments
- L34 Statements: L42 Directive Statements; L61 Instruction Statements
- L107 Identifiers
- L136 Constants: L140 Integer Constants; L152 Floating-Point Constants; L167 Predicate Constants; L171 Constant Expressions; L203 Integer Constant Expression Evaluation;
    L242 Summary of Constant Expression Evaluation Rules

## docs-md-sm90-05-state-spaces-types-and-variables (1361 lines)
- L7 State Spaces: L61 Register State Space; L70 Special Register State Space; L74 Constant State Space; L99 Global State Space; L105 Local State Space; L111 Parameter State Space;
    L191 Shared State Space; L213 Texture State Space (deprecated)
- L239 Types: L241 Fundamental Types; L266 Restricted Use of Sub-Word Sizes; L272 Alternate Floating-Point Data Formats; L320 Fixed-point Data format; L330 Packed Data Types
- L373 Texture Sampler and Surface Types: L417 Texture and Surface Properties; L423 Sampler Properties; L477 Channel Data Type and Channel Order Fields
- L521 Variables: L525 Variable Declarations; L538 Vectors; L548 Array Declarations; L567 Initializers; L611 Alignment; L623 Parameterized Variable Names; L633 Variable Attributes;
    L640 Variable and Function Attribute Directive: .attribute
- L677 Tensors: L699 Tensor Dimension, size and format; L759 Tensor Access Modes; L763 Tiled Mode; L851 im2col mode; L972 im2col::w, im2col_no_offs::w and im2col::w::128 modes;
    L1097 Interleave layout; L1125 Swizzling Modes; L1357 Tensor-map

## docs-md-sm90-06-instruction-operands (233 lines)
- L9 Operand Type Information
- L15 Source Operands
- L25 Destination Operands
- L30 Using Addresses, Arrays, and Vectors: L34 Addresses as Operands; L83 Arrays as Operands; L91 Vectors as Operands; L114 Labels and Function Names as Operands
- L120 Type Conversion: L124 Scalar Conversions; L184 Rounding Modifiers
- L212 Operand Costs

## docs-md-sm90-07-abstracting-the-abi (118 lines)
- L13 Function Declarations and Definitions: L92 Changes from PTX ISA Version 1.x
- L102 Variadic Functions
- L110 Alloca

## docs-md-sm90-08-memory-consistency-model (553 lines)
- L13 Scope and applicability of the model: L19 Limitations on atomicity at system scope
- L23 Memory operations: L36 Overlap; L40 Aliases; L44 Multimem Addresses; L50 Memory Operations on Vector Data Types; L54 Memory Operations on Packed Data Types; L59 Initialization
- L63 State spaces
- L67 Operation types: L94 mmio Operation; L107 volatile Operation
- L121 Scope
- L141 Proxies: L161 Strong Proxy Accesses
- L184 Morally strong operations: L196 Conflict and Data-races; L202 Limitations on Mixed-size Data-races
- L215 Release and Acquire Patterns
- L268 Ordering of memory operations: L272 Program Order; L282 Observation Order; L295 Fence-SC Order; L299 Memory synchronization; L334 Causality Order; L381 Coherence Order; L387 Communication Order
- L399 Axioms: L401 Coherence; L405 Fence-SC; L410 Atomicity; L453 No Thin Air; L488 Sequential Consistency Per Location; L505 Causality
- L539 Special Cases: L541 Reductions do not form Acquire Patterns

## docs-md-sm90-09-instruction-set (21788 lines)
- L9 Format and Semantics of Instruction Descriptions
- L13 PTX Instructions
- L36 Predicated Execution: L58 Comparisons; L128 Manipulating Predicates
- L136 Type Information for Instructions and Operands: L178 Operand Size Exceeding Instruction-Type Size
- L260 Divergence of Threads in Control Constructs
- L266 Semantics: L270 Machine-Specific Semantics of 16-bit Code
- L279 Instructions: L283 Integer Arithmetic Instructions; L1364 Extended-Precision Integer Arithmetic Instructions; L1641 Floating-Point Instructions;
    L3195 Half Precision Floating-Point Instructions; L3847 Mixed Precision Floating-Point Instructions; L4082 Alternate Floating-Point Instructions; L4342 Comparison and Selection Instructions;
    L4581 Half Precision Comparison Instructions; L4720 Logic and Shift Instructions; L5105 Data Movement and Conversion Instructions; L9156 Fabric Instructions; L9898 Texture Instructions;
    L10352 Surface Instructions; L10632 Control Flow Instructions; L10878 Parallel Synchronization and Communication Instructions; L13061 Warp Level Matrix Multiply-Accumulate Instructions;
    L16403 Asynchronous Warpgroup Level Matrix Multiply-Accumulate Instructions; L17539 TensorCore 5th Generation Family Instructions; L20931 Stack Manipulation Instructions;
    L21063 Video Instructions; L21584 Miscellaneous Instructions

## docs-md-sm90-10-special-registers (1201 lines)
- L76 Special Registers: %tid
- L115 Special Registers: %ntid
- L157 Special Registers: %laneid
- L184 Special Registers: %warpid
- L215 Special Registers: %nwarpid
- L241 Special Registers: %ctaid
- L274 Special Registers: %nctaid
- L314 Special Registers: %smid
- L345 Special Registers: %nsmid
- L374 Special Registers: %gridid
- L411 Special Registers: %is_explicit_cluster
- L440 Special Registers: %clusterid
- L473 Special Registers: %nclusterid
- L504 Special Registers: %cluster_ctaid
- L537 Special Registers: %cluster_nctaid
- L570 Special Registers: %cluster_ctarank
- L601 Special Registers: %cluster_nctarank
- L630 Special Registers: %lanemask_eq
- L656 Special Registers: %lanemask_le
- L683 Special Registers: %lanemask_lt
- L712 Special Registers: %lanemask_ge
- L739 Special Registers: %lanemask_gt
- L765 Special Registers: %clock, %clock_hi
- L804 Special Registers: %clock64
- L837 Special Registers: %pm0 … %pm7
- L870 Special Registers: %pm0_64 … %pm7_64
- L901 Special Registers: %envreg<32>
- L932 Special Registers: %globaltimer, %globaltimer_lo, %globaltimer_hi
- L969 Special Registers: %reserved_smem_offset_begin, %reserved_smem_offset_end, %reserved_smem_offset_cap, %reserved_smem_offset_<2>
- L1014 Special Registers: %total_smem_size
- L1051 Special Registers: %aggr_smem_size
- L1080 Special Registers: %dynamic_smem_size
- L1109 Special Registers: %current_graph_exec
- L1140 Special Registers: %perctamemoryoffset
- L1169 Special Registers: %perctamemorysize

## docs-md-sm90-11-directives (1514 lines)
- L9 PTX Module Directives: L19 PTX Module Directives: .version; L56 PTX Module Directives: .target; L245 PTX Module Directives: .address_size
- L280 Specifying Kernel Entry Points and Functions: L286 Kernel and Function Directives: .entry; L345 Kernel and Function Directives: .func; L426 Kernel and Function Directives: .alias
- L469 Control Flow Directives: L479 Control Flow Directives: .branchtargets; L512 Control Flow Directives: .calltargets; L541 Control Flow Directives: .callprototype
- L591 Performance-Tuning Directives: L622 Performance-Tuning Directives: .maxnreg; L652 Performance-Tuning Directives: .maxntid; L685 Performance-Tuning Directives: .reqntid;
    L720 Performance-Tuning Directives: .minnctapersm; L755 Performance-Tuning Directives: .maxnctapersm (deprecated); L786 Performance-Tuning Directives: .noreturn;
    L821 Performance-Tuning Directives: .pragma; L854 Performance-Tuning Directives: .abi_preserve; L887 Performance-Tuning Directives: .abi_preserve_control;
    L921 Performance-Tuning Directives: .minperctamemory
- L952 Debugging Directives: L972 Debugging Directives: @@dwarf; L995 Debugging Directives: .section; L1037 Debugging Directives: .file; L1078 Debugging Directives: .loc;
    L1114 Debugging Directives: .loc_intermediate; L1151 Debugging Directives: .nv_intermediate_source_section
- L1182 Linking Directives: L1191 Linking Directives: .extern; L1217 Linking Directives: .visible; L1246 Linking Directives: .weak; L1273 Linking Directives: .common
- L1308 Cluster Dimension Directives: L1322 Cluster Dimension Directives: .reqnctapercluster; L1353 Cluster Dimension Directives: .explicitcluster; L1386 Cluster Dimension Directives: .maxclusterrank
- L1419 Miscellaneous Directives: L1427 Miscellaneous Directives: .blocksareclusters; L1462 Miscellaneous Directives: .language

## docs-md-sm90-12-descriptions-of-pragma-strings (190 lines)
- L11 Pragma Strings: "nounroll"
- L52 Pragma Strings: "used_bytes_mask"
- L89 Pragma Strings: "enable_smem_spilling"
- L131 Pragma Strings: "frequency"
- L164 Pragma Strings: "mma_throughput"

## docs-md-sm90-13-release-notes (1524 lines)
- L315 Changes in PTX ISA Version 9.4
- L399 Changes in PTX ISA Version 9.3
- L430 Changes in PTX ISA Version 9.2
- L450 Changes in PTX ISA Version 9.1
- L471 Changes in PTX ISA Version 9.0
- L504 Changes in PTX ISA Version 8.8
- L567 Changes in PTX ISA Version 8.7
- L595 Changes in PTX ISA Version 8.6
- L657 Changes in PTX ISA Version 8.5
- L669 Changes in PTX ISA Version 8.4
- L685 Changes in PTX ISA Version 8.3
- L704 Changes in PTX ISA Version 8.2
- L722 Changes in PTX ISA Version 8.1
- L753 Changes in PTX ISA Version 8.0
- L792 Changes in PTX ISA Version 7.8
- L849 Changes in PTX ISA Version 7.7
- L861 Changes in PTX ISA Version 7.6
- L878 Changes in PTX ISA Version 7.5
- L900 Changes in PTX ISA Version 7.4
- L923 Changes in PTX ISA Version 7.3
- L937 Changes in PTX ISA Version 7.2
- L953 Changes in PTX ISA Version 7.1
- L976 Changes in PTX ISA Version 7.0
- L1021 Changes in PTX ISA Version 6.5
- L1047 Changes in PTX ISA Version 6.4
- L1076 Changes in PTX ISA Version 6.3
- L1105 Changes in PTX ISA Version 6.2
- L1127 Changes in PTX ISA Version 6.1
- L1142 Changes in PTX ISA Version 6.0
- L1187 Changes in PTX ISA Version 5.0
- L1213 Changes in PTX ISA Version 4.3
- L1236 Changes in PTX ISA Version 4.2
- L1254 Changes in PTX ISA Version 4.1
- L1273 Changes in PTX ISA Version 4.0
- L1295 Changes in PTX ISA Version 3.2
- L1312 Changes in PTX ISA Version 3.1
- L1342 Changes in PTX ISA Version 3.0
- L1379 Changes in PTX ISA Version 2.3
- L1398 Changes in PTX ISA Version 2.2
- L1414 Changes in PTX ISA Version 2.1
- L1441 Changes in PTX ISA Version 2.0

## docs-md-sm90-14-overview (16 lines)

## docs-md-sm90-15-what-is-the-cuda-c-programming-guide (12 lines)

## docs-md-sm90-16-introduction (68 lines)
- L11 The Benefits of Using GPUs
- L30 CUDA®: A General-Purpose Parallel Computing Platform and Programming Model
- L36 A Scalable Programming Model

## docs-md-sm90-17-changelog (20 lines)

## docs-md-sm90-18-programming-model (227 lines)
- L17 Kernels
- L30 Thread Hierarchy: L70 Thread Block Clusters; L112 Blocks as Clusters
- L128 Memory Hierarchy
- L144 Heterogeneous Programming
- L152 Asynchronous SIMT Programming Model: L158 Asynchronous Operations
- L187 Compute Capability

## docs-md-sm90-19-programming-interface (2551 lines)
- L21 Compilation with NVCC: L30 Compilation Workflow; L59 Binary Compatibility; L65 PTX Compatibility; L75 Application Compatibility; L115 C++ Compatibility; L119 64-Bit Compatibility
- L123 CUDA Runtime: L148 Initialization; L162 Device Memory; L223 Device Memory L2 Access Management; L359 Shared Memory; L404 Distributed Shared Memory; L445 Page-Locked Host Memory;
    L499 Memory Synchronization Domains; L552 Asynchronous Concurrent Execution; L1475 Multi-Device System; L1558 Unified Virtual Address Space; L1570 Interprocess Communication;
    L1587 Error Checking; L1599 Call Stack; L1606 Texture and Surface Memory; L1793 Graphics Interoperability; L1925 External Resource Interoperability
- L2497 Versioning and Compatibility
- L2520 Compute Modes
- L2539 Mode Switches
- L2545 Tesla Compute Cluster Mode for Windows

## docs-md-sm90-20-hardware-implementation (70 lines)
- L19 SIMT Architecture
- L47 Hardware Multithreading

## docs-md-sm90-21-performance-guidelines (275 lines)
- L11 Overall Performance Optimization Strategies
- L25 Maximize Utilization: L30 Application Level; L36 Device Level; L42 Multiprocessor Level
- L114 Maximize Memory Throughput: L139 Data Transfer between Host and Device; L154 Device Memory Accesses
- L259 Maximize Instruction Throughput
- L263 Minimize Memory Thrashing

## docs-md-sm90-22-cuda-enabled-gpus (16 lines)

## docs-md-sm90-23-c-language-extensions (3324 lines)
- L11 Function Execution Space Specifiers: L15 __global__; L32 __device__; L42 __host__; L58 Undefined behavior; L69 __noinline__ and __forceinline__; L79 __inline_hint__
- L85 Variable Memory Space Specifiers: L91 __device__; L108 __constant__; L122 __shared__; L155 __grid_constant__; L184 __managed__; L194 __restrict__
- L219 Built-in Vector Types: L221 char, short, int, long, longlong, float, double; L300 dim3
- L304 Built-in Variables: L308 gridDim; L312 blockIdx; L316 blockDim; L325 threadIdx; L329 warpSize
- L333 Memory Fence Functions
- L400 Synchronization Functions
- L435 Mathematical Functions
- L441 Texture Functions: L447 Texture Object API
- L656 Surface Functions: L664 Surface Object API
- L758 Read-Only Data Cache Load Function
- L766 Load Functions Using Cache Hints
- L777 Store Functions Using Cache Hints
- L785 Time Function
- L791 Atomic Functions: L856 Arithmetic Functions; L1082 Bitwise Functions; L1152 Other atomic functions
- L1230 Address Space Predicate Functions: L1234 __isGlobal(); L1243 __isShared(); L1249 __isConstant(); L1255 __isGridConstant(); L1261 __isLocal()
- L1267 Address Space Conversion Functions: L1288 __cvta_generic_to_global(); L1294 __cvta_generic_to_shared(); L1303 __cvta_generic_to_constant(); L1309 __cvta_generic_to_local();
    L1315 __cvta_global_to_generic(); L1321 __cvta_shared_to_generic(); L1327 __cvta_constant_to_generic(); L1334 __cvta_local_to_generic()
- L1340 Alloca Function: L1342 Synopsis; L1346 Description; L1354 Example
- L1361 Compiler Optimization Hint Functions: L1365 __builtin_assume_aligned(); L1367 __builtin_assume(); L1373 __assume(); L1406 __builtin_expect(); L1416 __builtin_unreachable(); L1429 Restrictions
- L1437 Warp Vote Functions
- L1472 Warp Match Functions: L1478 Synopsis; L1484 Description
- L1503 Warp Reduce Functions: L1509 Synopsis; L1515 Description
- L1526 Warp Shuffle Functions: L1536 Synopsis; L1542 Description; L1587 Examples
- L1605 Nanosleep Function: L1607 Synopsis; L1611 Description; L1617 Example
- L1633 Warp Matrix Functions: L1638 Description; L1696 Alternate Floating Point; L1716 Double Precision; L1720 Sub-byte Operations; L1760 Restrictions; L1780 Element Types and Matrix Sizes;
    L1832 Example
- L1838 DPX: L1863 Examples
- L1882 Asynchronous Barrier: L1888 Simple Synchronization Pattern; L1908 Temporal Splitting and Five Stages of Synchronization;
    L1933 Bootstrap Initialization, Expected Arrival Count, and Participation; L1952 A Barrier’s Phase: Arrival, Countdown, Completion, and Reset;
    L1969 Spatial Partitioning (also known as Warp Specialization); L2012 Early Exit (Dropping out of Participation); L2020 Completion Function; L2028 Memory Barrier Primitives Interface
- L2081 Asynchronous Data Copies: L2085 memcpy_async API; L2099 Copy and Compute Pattern - Staging Data Through Shared Memory; L2122 Without memcpy_async; L2131 With memcpy_async;
    L2152 Asynchronous Data Copies using cuda::barrier; L2161 Performance Guidance for memcpy_async
- L2241 Asynchronous Data Copies using cuda::pipeline: L2256 Single-Stage Asynchronous Data Copies using cuda::pipeline; L2272 Multi-Stage Asynchronous Data Copies using cuda::pipeline;
    L2353 Pipeline Interface; L2367 Pipeline Primitives Interface
- L2423 Asynchronous Data Copies using the Tensor Memory Accelerator (TMA): L2452 Using TMA to transfer one-dimensional arrays; L2510 Using TMA to transfer multi-dimensional arrays; L2601 TMA Swizzle
- L2706 Encoding a Tensor Map on Device: L2739 Device-side Encoding and Modification of a Tensor Map; L2799 Usage of a Modified Tensor Map;
    L2814 Creating a Template Tensor Map Value Using the Driver API
- L2829 Profiler Counter Function
- L2839 Assertion
- L2866 Trap function
- L2875 Breakpoint Function
- L2881 Formatted Output: L2897 Format Specifiers; L2918 Limitations; L2947 Associated Host-Side API; L2955 Examples
- L2980 Dynamic Global Memory Allocation and Operations: L3005 Heap Memory Allocation; L3023 Interoperability with Host Memory API; L3031 Examples
- L3078 Execution Configuration
- L3120 Launch Bounds
- L3182 Maximum Number of Registers per Thread
- L3194 #pragma unroll
- L3213 SIMD Video Instructions
- L3250 Diagnostic Pragmas
- L3279 Custom ABI Pragmas
- L3318 CUDA C++ Memory Model
- L3322 CUDA C++ Execution Model

## docs-md-sm90-24-cooperative-groups (755 lines)
- L11 Introduction
- L17 What’s New in Cooperative Groups: L19 CUDA 13.0; L24 CUDA 12.2; L28 CUDA 12.1; L32 CUDA 12.0
- L42 Programming Model Concept: L77 Composition Example
- L96 Group Types: L98 Implicit Groups; L197 Explicit Groups
- L368 Group Partitioning: L370 tiled_partition; L396 labeled_partition; L413 binary_partition
- L431 Group Collectives: L436 Synchronization; L475 Data Transfer; L532 Data Manipulation; L685 Execution control
- L720 Grid Synchronization

## docs-md-sm90-25-cluster-launch-control (174 lines)
- L11 Introduction
- L62 Cluster Launch Control API Details: L69 Thread block cancellation steps; L98 Thread block cancellation constraints; L129 Kernel Example: Vector-Scalar Multiplication;
    L153 Cluster Launch Control for Thread Block Clusters

## docs-md-sm90-26-cuda-dynamic-parallelism (1156 lines)
- L11 Introduction: L13 Overview; L23 Glossary
- L60 Execution Environment and Memory Model: L62 Execution Environment; L117 Memory Model
- L171 Programming Interface: L173 CUDA C++ Reference; L369 Device-side Launch from PTX; L408 Toolkit Support for Dynamic Parallelism
- L431 Programming Guidelines: L433 Basics; L454 Performance; L460 Implementation Restrictions and Limitations
- L516 CDP2 vs CDP1: L520 Differences Between CDP1 and CDP2; L537 Compatibility and Interoperability
- L553 Legacy CUDA Dynamic Parallelism (CDP1): L557 Execution Environment and Memory Model (CDP1); L718 Programming Interface (CDP1); L1019 Programming Guidelines (CDP1)

## docs-md-sm90-27-virtual-memory-management (275 lines)
- L11 Introduction
- L40 Query for Support
- L46 Allocating Physical Memory: L67 Shareable Memory Allocations; L92 Memory Type
- L113 Reserving a Virtual Address Range
- L121 Virtual Aliasing Support
- L146 Mapping Memory
- L155 Controlling Access Rights
- L167 Fabric Memory: L171 Query for Support
- L188 Multicast Support: L211 Query for Support; L217 Allocating Multicast Objects; L233 Add Devices to Multicast Objects; L244 Bind Memory to Multicast Objects; L250 Use Multicast Mappings

## docs-md-sm90-28-stream-ordered-memory-allocator (299 lines)
- L11 Introduction
- L18 Query for Support
- L34 API Fundamentals (cudaMallocAsync and cudaFreeAsync)
- L62 Memory Pools and the cudaMemPool_t
- L72 Default/Implicit Pools
- L76 Explicit Pools
- L91 Physical Page Caching Behavior
- L112 Resource Usage Statistics
- L129 Memory Reuse Policies: L135 cudaMemPoolReuseFollowEventDependencies; L143 cudaMemPoolReuseAllowOpportunistic; L156 cudaMemPoolReuseAllowInternalDependencies; L164 Disabling Reuse Policies
- L168 Device Accessibility for Multi-GPU Support
- L183 IPC Memory Pools: L189 Creating and Sharing IPC Memory Pools; L206 Set Access in the Importing Process; L212 Creating and Sharing Allocations from an Exported Pool;
    L260 IPC Export Pool Limitations; L264 IPC Import Pool Limitations
- L272 Synchronization API Actions
- L277 Addendums: L279 cudaMemcpyAsync Current Context/Device Sensitivity; L283 cuPointerGetAttribute Query; L287 cuGraphAddMemsetNode; L291 Pointer Attributes; L295 CPU Virtual Memory

## docs-md-sm90-29-graph-memory-nodes (301 lines)
- L11 Introduction
- L19 Support and Compatibility
- L36 API Fundamentals: L59 Graph Node APIs; L76 Stream Capture; L95 Accessing and Freeing Graph Memory Outside of the Allocating Graph; L145 cudaGraphInstantiateFlagAutoFreeOnLaunch
- L170 Optimized Memory Reuse: L179 Address Reuse within a Graph; L191 Physical Memory Management and Sharing
- L216 Performance Considerations: L230 First Launch / cudaGraphUpload
- L236 Physical Memory Footprint
- L245 Peer Access: L249 Peer Access with Graph Node APIs; L264 Peer Access with Stream Capture
- L282 Memory Nodes in Child Graphs

## docs-md-sm90-30-mathematical-functions (429 lines)
- L17 Standard Functions
- L338 Intrinsic Functions

## docs-md-sm90-31-c-language-support (1333 lines)
- L15 C++11 Language Features
- L114 C++14 Language Features
- L137 C++17 Language Features
- L142 C++20 Language Features
- L146 Restrictions: L148 Host Compiler Extensions; L158 Preprocessor Symbols; L204 Qualifiers; L320 Pointers; L327 Operators; L341 Run Time Type Information (RTTI); L351 Exception Handling;
    L357 Standard Library; L361 Namespace Reservations; L376 Functions; L519 Classes; L578 Templates; L597 Trigraphs and Digraphs; L601 Const-qualified variables; L622 Long Double;
    L626 Deprecation Annotation; L633 Noreturn Annotation; L639 [[likely]] / [[unlikely]] Standard Attributes; L649 const and pure GNU Attributes; L668 __nv_pure__ Attribute;
    L674 Intel Host Compiler Specific; L678 C++11 Features; L839 C++14 Features; L865 C++17 Features; L894 C++20 Features
- L925 Polymorphic Function Wrappers
- L964 Extended Lambdas: L987 Extended Lambda Type Traits; L1016 Extended Lambda Restrictions; L1198 Notes on __host__ __device__ lambdas; L1204 *this Capture By Value; L1237 Additional Notes
- L1286 Relaxed Constexpr (-expt-relaxed-constexpr)
- L1306 Code Samples: L1308 Data Aggregation Class; L1315 Derived Class; L1319 Class Template; L1324 Function Template; L1326 Functor Class

## docs-md-sm90-32-texture-fetching (94 lines)
- L23 Nearest-Point Sampling
- L44 Linear Filtering
- L81 Table Lookup

## docs-md-sm90-33-compute-capabilities (679 lines)
- L19 Feature Availability: L23 Architecture-Specific Features; L28 Family-Specific Features; L32 Feature Set Compiler Targets
- L65 Features and Technical Specifications
- L218 Floating-Point Standard
- L246 Compute Capability 5.x: L248 Architecture; L275 Global Memory; L292 Shared Memory
- L302 Compute Capability 6.x: L304 Architecture; L355 Global Memory; L359 Shared Memory
- L363 Compute Capability 7.x: L365 Architecture; L394 Independent Thread Scheduling; L434 Global Memory; L438 Shared Memory
- L463 Compute Capability 8.x: L465 Architecture; L494 Global Memory; L498 Shared Memory
- L513 Compute Capability 9.0: L515 Architecture; L541 Global Memory; L546 Shared Memory; L554 Features Accelerating Specialized Computations
- L574 Compute Capability 10.0: L576 Architecture; L603 Global Memory; L607 Shared Memory; L616 Features Accelerating Specialized Computations
- L628 Compute Capability 12.0: L630 Architecture; L657 Global Memory; L661 Shared Memory; L669 Features Accelerating Specialized Computations

## docs-md-sm90-34-driver-api (301 lines)
- L45 Context
- L77 Module
- L102 Kernel Execution
- L134 Interoperability between Runtime and Driver APIs
- L152 Driver Entry Point Access: L154 Introduction; L171 Driver Function Typedefs; L203 Driver Function Retrieval; L278 Guidelines for cuGetProcAddress;
    L290 Determining cuGetProcAddress Failure Reasons

## docs-md-sm90-35-cuda-environment-variables (129 lines)

## docs-md-sm90-36-error-log-management (94 lines)
- L13 Background
- L17 Activation
- L21 Output
- L34 API Description
- L79 Limitations and Known Issues

## docs-md-sm90-37-unified-memory-programming (726 lines)
- L21 Unified Memory Introduction: L50 System Requirements for Unified Memory; L79 Programming Model
- L349 Unified memory on devices with full CUDA Unified Memory support: L351 System-Allocated Memory: in-depth examples; L432 Performance Tuning
- L564 Unified memory on devices without full CUDA Unified Memory support: L566 Unified memory on devices with only CUDA Managed Memory support;
    L575 Unified memory on Windows or devices with compute capability 5.x

## docs-md-sm90-38-lazy-loading (123 lines)
- L11 What is Lazy Loading?
- L26 Lazy Loading version support: L30 Driver; L36 Toolkit; L48 Compiler
- L52 Triggering loading of kernels in lazy mode: L59 CUDA Driver API; L65 CUDA Runtime API
- L71 Querying whether Lazy Loading is Turned On
- L82 Possible Issues when Adopting Lazy Loading: L86 Concurrent Execution; L98 Allocators; L113 Autotuning

## docs-md-sm90-39-extended-gpu-memory (133 lines)
- L17 Preliminaries: L22 EGM Platforms: System topology; L28 Socket Identifiers: What are they? How to access them?; L38 Allocators and EGM support; L42 Memory management extensions to current APIs
- L62 Using the EGM Interface: L64 Single-Node, Single-GPU; L70 Single-Node, Multi-GPU; L108 Multi-Node, Single-GPU

## docs-md-sm90-40-fp4-intrinsics (352 lines)
- L21 C++ struct for handling fp4 data type of e2m1 kind.
- L29 C++ struct for handling vector type of four fp4 values of e2m1 kind.
- L38 C++ struct for handling vector type of two fp4 values of e2m1 kind.
- L46 FP4 Conversion and Data Movement: L50 Enumerations; L56 Functions; L137 Typedefs

## docs-md-sm90-41-fp6-intrinsics (458 lines)
- L21 C++ struct for handling fp6 data type of e2m3 kind.
- L29 C++ struct for handling fp6 data type of e3m2 kind.
- L38 C++ struct for handling vector type of four fp6 values of e2m3 kind.
- L46 C++ struct for handling vector type of four fp6 values of e3m2 kind.
- L54 C++ struct for handling vector type of two fp6 values of e2m3 kind.
- L62 C++ struct for handling vector type of two fp6 values of e3m2 kind.
- L71 FP6 Conversion and Data Movement: L75 Enumerations; L81 Functions; L233 Typedefs

## docs-md-sm90-42-fp8-intrinsics (1104 lines)
- L17 C++ struct for handling fp8 data type of e4m3 kind.
- L25 C++ struct for handling fp8 data type of e5m2 kind.
- L32 C++ struct for handling fp8 data type of ue5m3 kind.
- L40 C++ struct for handling scale factor data type of e8m0 kind.
- L48 C++ struct for handling vector type of four fp8 values of e4m3 kind.
- L56 C++ struct for handling vector type of four fp8 values of e5m2 kind.
- L63 C++ struct for handling vector type of four fp8 values of ue5m3 kind.
- L71 C++ struct for handling vector type of four scale factors of e8m0 kind.
- L79 C++ struct for handling vector type of two fp8 values of e4m3 kind.
- L87 C++ struct for handling vector type of two fp8 values of e5m2 kind.
- L98 C++ struct for handling vector type of two fp8 values of ue5m3 kind.
- L106 C++ struct for handling vector type of two scale factors of e8m0 kind.
- L114 FP8 Conversion and Data Movement: L118 Enumerations; L128 Functions; L599 Typedefs

## docs-md-sm90-43-half-precision-intrinsics (5812 lines)
- L23 Half Arithmetic Constants: L27 Macros
- L86 Half Arithmetic Functions: L91 Functions
- L542 Half Comparison Functions: L546 Functions
- L995 Half Math Functions: L999 Functions
- L1433 Half Precision Conversion and Data Movement: L1437 Functions
- L3825 Half2 Arithmetic Functions: L3829 Functions
- L4329 Half2 Comparison Functions: L4334 Functions
- L5309 Half2 Math Functions: L5313 Functions
- L5745 Typedefs

## docs-md-sm90-44-bfloat16-precision-intrinsics (5361 lines)
- L32 Bfloat16 Arithmetic Constants: L36 Macros
- L91 Bfloat16 Arithmetic Functions: L95 Functions
- L574 Bfloat16 Comparison Functions: L579 Functions
- L997 Bfloat16 Math Functions: L1002 Functions
- L1332 Bfloat16 Precision Conversion and Data Movement: L1337 Functions
- L3570 Bfloat162 Arithmetic Functions: L3574 Functions
- L4014 Bfloat162 Comparison Functions: L4018 Functions
- L4951 Bfloat162 Math Functions: L4955 Functions
- L5337 Typedefs

## docs-md-sm90-45-single-precision-mathematical-functions (1930 lines)
- L7 Functions

## docs-md-sm90-46-single-precision-intrinsics (1263 lines)
- L11 Functions

## docs-md-sm90-47-double-precision-mathematical-functions (1921 lines)
- L7 Functions

## docs-md-sm90-48-double-precision-intrinsics (741 lines)
- L11 Functions

## docs-md-sm90-49-fp128-quad-precision-mathematical-functi (1036 lines)
- L7 Functions

## docs-md-sm90-50-type-casting-intrinsics (950 lines)
- L11 Functions

## docs-md-sm90-51-integer-mathematical-functions (302 lines)
- L7 Functions

## docs-md-sm90-52-integer-intrinsics (516 lines)
- L13 Functions

## docs-md-sm90-53-simd-intrinsics (1601 lines)
- L11 Functions

## docs-md-sm90-54-structs (1918 lines)
- L9 __half
- L205 __half2
- L238 __half2_raw
- L261 __half_raw
- L279 __nv_bfloat16
- L442 __nv_bfloat162
- L491 __nv_bfloat162_raw
- L516 __nv_bfloat16_raw
- L534 __nv_fp4_e2m1
- L582 __nv_fp4x2_e2m1
- L613 __nv_fp4x4_e2m1
- L648 __nv_fp6_e2m3
- L703 __nv_fp6_e3m2
- L752 __nv_fp6x2_e2m3
- L783 __nv_fp6x2_e3m2
- L812 __nv_fp6x4_e2m3
- L849 __nv_fp6x4_e3m2
- L886 __nv_fp8_e4m3
- L994 __nv_fp8_e5m2
- L1101 __nv_fp8_e8m0
- L1232 __nv_fp8_ue5m3
- L1363 __nv_fp8x2_e4m3
- L1402 __nv_fp8x2_e5m2
- L1431 __nv_fp8x2_e8m0
- L1462 __nv_fp8x2_ue5m3
- L1521 __nv_fp8x4_e4m3
- L1558 __nv_fp8x4_e5m2
- L1597 __nv_fp8x4_e8m0
- L1636 __nv_fp8x4_ue5m3
- L1707 __nv_tf32
