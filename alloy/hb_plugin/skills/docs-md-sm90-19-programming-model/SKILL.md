---
name: docs-md-sm90-19-programming-model
description: "CUDA C++ Programming Guide: Programming Model (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA C++ Programming Guide: Programming Model while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 5. Programming Model

**Warning:** This document has been replaced by a new CUDA Programming Guide. The information in this document should be considered legacy, and this document is no longer being updated as of CUDA 13.0. Please refer to the CUDA Programming Guide for up-to-date information on CUDA.

This chapter introduces the main concepts behind the CUDA programming model by outlining how they are exposed in C++.

An extensive description of CUDA C++ is given in _Programming Interface_ .

Full code for the vector addition example used in this chapter and the next can be found in the vectorAdd CUDA sample.

## 5.1. Kernels

CUDA C++ extends C++ by allowing the programmer to define C++ functions, called _kernels_ , that, when called, are executed N times in parallel by N different _CUDA threads_ , as opposed to only once like regular C++ functions.

A kernel is defined using the __global__ declaration specifier and the number of CUDA threads that execute that kernel for a given kernel call is specified using a new <<<...>>> _execution configuration_ syntax (see Execution Configuration). Each thread that executes the kernel is given a unique _thread ID_ that is accessible within the kernel through built-in variables.

As an illustration, the following sample code, using the built-in variable threadIdx , adds two vectors _A_ and _B_ of size _N_ and stores the result into vector _C_ .

_∕∕Kernel definition_ __global__ **void** VecAdd( **float** * A, **float** * B, **float** * C) { **int** i = threadIdx.x; C[i] = A[i] + B[i]; } **int** main() { ... _∕∕Kernel invocation with N threads_ VecAdd<<<1, N>>>(A, B, C); ... }

**11**

**CUDA C++ Programming Guide, Release 13.4**

Here, each of the _N_ threads that execute VecAdd() performs one pair-wise addition.

## 5.2. Thread Hierarchy

For convenience, threadIdx is a 3-component vector, so that threads can be identified using a onedimensional, two-dimensional, or three-dimensional _thread index_ , forming a one-dimensional, twodimensional, or three-dimensional block of threads, called a _thread block_ . This provides a natural way to invoke computation across the elements in a domain such as a vector, matrix, or volume.

The index of a thread and its thread ID relate to each other in a straightforward way: For a onedimensional block, they are the same; for a two-dimensional block of size _(Dx, Dy)_ , the thread ID of a thread of index _(x, y)_ is _(x + y Dx)_ ; for a three-dimensional block of size _(Dx, Dy, Dz)_ , the thread ID of a thread of index _(x, y, z)_ is _(x + y Dx + z Dx Dy)_ .

As an example, the following code adds two matrices _A_ and _B_ of size _NxN_ and stores the result into matrix _C_ .

_∕∕Kernel definition_ __global__ **void** MatAdd( **float** A[N][N], **float** B[N][N], **float** C[N][N]) { **int** i = threadIdx.x; **int** j = threadIdx.y; C[i][j] = A[i][j] + B[i][j]; } **int** main() { ... _∕∕Kernel invocation with one block of N * N * 1 threads_ **int** numBlocks = 1; dim3 threadsPerBlock(N, N); MatAdd<<<numBlocks, threadsPerBlock>>>(A, B, C); ... }

There is a limit to the number of threads per block, since all threads of a block are expected to reside on the same streaming multiprocessor core and must share the limited memory resources of that core. On current GPUs, a thread block may contain up to 1024 threads.

However, a kernel can be executed by multiple equally-shaped thread blocks, so that the total number of threads is equal to the number of threads per block times the number of blocks.

Blocks are organized into a one-dimensional, two-dimensional, or three-dimensional _grid_ of thread blocks as illustrated by Figure 4. The number of thread blocks in a grid is usually dictated by the size of the data being processed, which typically exceeds the number of processors in the system.

The number of threads per block and the number of blocks per grid specified in the <<<...>>> syntax can be of type int or dim3 . Two-dimensional blocks or grids can be specified as in the example above.

Each block within the grid can be identified by a one-dimensional, two-dimensional, or threedimensional unique index accessible within the kernel through the built-in blockIdx variable. The dimension of the thread block is accessible within the kernel through the built-in blockDim variable.

Extending the previous MatAdd() example to handle multiple blocks, the code becomes as follows.

**5. Programming Model**

**12**

**CUDA C++ Programming Guide, Release 13.4**



Figure 4: Grid of Thread Blocks

_∕∕Kernel definition_ __global__ **void** MatAdd( **float** A[N][N], **float** B[N][N], **float** C[N][N]) { **int** i = blockIdx.x * blockDim.x + threadIdx.x; **int** j = blockIdx.y * blockDim.y + threadIdx.y; **if** (i < N && j < N) C[i][j] = A[i][j] + B[i][j]; } **int** main() { ... _∕∕Kernel invocation_ dim3 threadsPerBlock(16, 16); dim3 numBlocks(N ∕ threadsPerBlock.x, N ∕ threadsPerBlock.y); MatAdd<<<numBlocks, threadsPerBlock>>>(A, B, C); ... }

A thread block size of 16x16 (256 threads), although arbitrary in this case, is a common choice. The grid is created with enough blocks to have one thread per matrix element as before. For simplicity, this example assumes that the number of threads per grid in each dimension is evenly divisible by the number of threads per block in that dimension, although that need not be the case.

Thread blocks are required to execute independently. It must be possible to execute blocks in any order, in parallel or in series. This independence requirement allows thread blocks to be scheduled in any order and across any number of cores as illustrated by Figure 3, enabling programmers to write code that scales with the number of cores.

Threads within a block can cooperate by sharing data through some _shared memory_ and by synchronizing their execution to coordinate memory accesses. More precisely, one can specify synchronization points in the kernel by calling the __syncthreads() intrinsic function; __syncthreads() acts as a barrier at which all threads in the block must wait before any is allowed to proceed. _Shared Memory_ gives an example of using shared memory. In addition to __syncthreads() , the _Cooperative Groups API_ provides a rich set of thread-synchronization primitives.

For efficient cooperation, shared memory is expected to be a low-latency memory near each processor core (much like an L1 cache) and __syncthreads() is expected to be lightweight.

**5.2. Thread Hierarchy**

**13**

**CUDA C++ Programming Guide, Release 13.4**

### 5.2.1. Thread Block Clusters

With the introduction of NVIDIA _Compute Capability 9.0_ , the CUDA programming model introduces an optional level of hierarchy called Thread Block Clusters that are made up of thread blocks. Similar to how threads in a thread block are guaranteed to be co-scheduled on a streaming multiprocessor, thread blocks in a cluster are also guaranteed to be co-scheduled on a GPU Processing Cluster (GPC) in the GPU.

Similar to thread blocks, clusters are also organized into a one-dimension, two-dimension, or threedimension grid of thread block clusters as illustrated by Figure 5. The number of thread blocks in a cluster can be user-defined, and a maximum of 8 thread blocks in a cluster is supported as a portable cluster size in CUDA. Note that on GPU hardware or MIG configurations which are too small to support 8 multiprocessors the maximum cluster size will be reduced accordingly. Identification of these smaller configurations, as well as of larger configurations supporting a thread block cluster size beyond 8, is architecture-specific and can be queried using the cudaOccupancyMaxPotentialClusterSize API.



Figure 5: Grid of Thread Block Clusters

**Note:** In a kernel launched using cluster support, the gridDim variable still denotes the size in terms of number of thread blocks, for compatibility purposes. The rank of a block in a cluster can be found using the _Cluster Group_ API.

A thread block cluster can be enabled in a kernel either using a compile-time kernel attribute using __cluster_dims__(X,Y,Z) or using the CUDA kernel launch API cudaLaunchKernelEx . The example below shows how to launch a cluster using a compile-time kernel attribute. The cluster size using kernel attribute is fixed at compile time and then the kernel can be launched using the classical <<< , >>> . If a kernel uses compile-time cluster size, the cluster size cannot be modified when launching the kernel.

_∕∕Kernel definition ∕∕Compile time cluster size 2 in X-dimension and 1 in Y and Z dimension_ __global__ **void** __cluster_dims__(2, 1, 1) cluster_kernel( **float** *input, **float** * output) { } **int** main() {

(continues on next page)

**5. Programming Model**

**14**

**CUDA C++ Programming Guide, Release 13.4**

(continued from previous page)

**float** *input, *output; _∕∕Kernel invocation with compile time cluster size_ dim3 threadsPerBlock(16, 16); dim3 numBlocks(N ∕ threadsPerBlock.x, N ∕ threadsPerBlock.y); _∕∕The grid dimension is not affected by cluster launch, and is still enumerated ∕∕using number of blocks. ∕∕The grid dimension must be a multiple of cluster size._ cluster_kernel<<<numBlocks, threadsPerBlock>>>(input, output); }

A thread block cluster size can also be set at runtime and the kernel can be launched using the CUDA kernel launch API cudaLaunchKernelEx . The code example below shows how to launch a cluster kernel using the extensible API.

_∕∕Kernel definition_

_∕∕No compile time attribute attached to the kernel_ __global__ **void** cluster_kernel( **float** *input, **float** * output) { } **int** main() { **float** *input, *output; dim3 threadsPerBlock(16, 16); dim3 numBlocks(N ∕ threadsPerBlock.x, N ∕ threadsPerBlock.y); _∕∕Kernel invocation with runtime cluster size_ { cudaLaunchConfig_t config = {0}; _∕∕The grid dimension is not affected by cluster launch, and is still enumerated ∕∕using number of blocks. ∕∕The grid dimension should be a multiple of cluster size._ config.gridDim = numBlocks; config.blockDim = threadsPerBlock; cudaLaunchAttribute attribute[1]; attribute[0].id = cudaLaunchAttributeClusterDimension; attribute[0].val.clusterDim.x = 2; _∕∕Cluster size in X-dimension_ attribute[0].val.clusterDim.y = 1; attribute[0].val.clusterDim.z = 1; config.attrs = attribute; config.numAttrs = 1; cudaLaunchKernelEx(&config, cluster_kernel, input, output);

}

}

In GPUs with compute capability 9.0, all the thread blocks in the cluster are guaranteed to be coscheduled on a single GPU Processing Cluster (GPC) and allow thread blocks in the cluster to perform hardware-supported synchronization using the _Cluster Group_ API cluster.sync() . Cluster group also provides member functions to query cluster group size in terms of number of threads or number of blocks using num_threads() and num_blocks() API respectively. The rank of a thread or block in the cluster group can be queried using dim_threads() and dim_blocks() API respectively.

Thread blocks that belong to a cluster have access to the Distributed Shared Memory. Thread blocks

**5.2. Thread Hierarchy**

**15**

**CUDA C++ Programming Guide, Release 13.4**

in a cluster have the ability to read, write, and perform atomics to any address in the distributed shared memory. _Distributed Shared Memory_ gives an example of performing histograms in distributed shared memory.

### 5.2.2. Blocks as Clusters

With __cluster_dims__ , the number of launched clusters is kept implicit and can only be calculated manually.

__cluster_dims__((2, 2, 2)) __global__ **void** foo();

_∕∕8x8x8 clusters each with 2x2x2 thread blocks._ foo<<<dim3(16, 16, 16), dim3(1024, 1, 1)>>>();

In the above example, the kernel is launched as a grid of 16x16x16 thread blocks, or in fact a grid of 8x8x8 clusters. Alternatively, with another compile-time kernel attribute __block_size__ , one is allowed to launch a grid explicitly configured with the number of thread block clusters.

_∕∕Implementation detail of how many threads per block and blocks per cluster ∕∕is handled as an attribute of the kernel._ __block_size__((1024, 1, 1), (2, 2, 2)) __global__ **void** foo(); _∕∕8x8x8 clusters._ foo<<<dim3(8, 8, 8)>>>();

__block_size__ requires two fields each being a tuple of 3 elements. The first tuple denotes block dimension and second cluster size. The second tuple is assumed to be (1,1,1) if it’s not passed. To specify the stream, one must pass 1 and 0 as the second and third arguments within <<<>>> and lastly the stream. Passing other values would lead to undefined behavior.

Note that it is illegal for the second tuple of __block_size__ and __cluster_dims__ to be specified at the same time. It’s also illegal to use __block_size__ with an empty __cluster_dims__ . When the second tuple of __block_size__ is specified, it implies the “Blocks as Clusters” being enabled and the compiler would recognize the first argument inside <<<>>> as the number of clusters instead of thread blocks.

## 5.3. Memory Hierarchy

CUDA threads may access data from multiple memory spaces during their execution as illustrated by Figure 6. Each thread has private local memory. Each thread block has shared memory visible to all threads of the block and with the same lifetime as the block. Thread blocks in a thread block cluster can perform read, write, and atomics operations on each other’s shared memory. All threads have access to the same global memory.

There are also two additional read-only memory spaces accessible by all threads: the constant and texture memory spaces. The global, constant, and texture memory spaces are optimized for different memory usages (see _Device Memory Accesses_ ). Texture memory also offers different addressing modes, as well as data filtering, for some specific data formats (see _Texture and Surface Memory_ ).

The global, constant, and texture memory spaces are persistent across kernel launches by the same application.

**5. Programming Model**

**16**

**CUDA C++ Programming Guide, Release 13.4**



Figure 6: Memory Hierarchy

**5.3. Memory Hierarchy**

**17**

**CUDA C++ Programming Guide, Release 13.4**

## 5.4. Heterogeneous Programming

As illustrated by Figure 7, the CUDA programming model assumes that the CUDA threads execute on a physically separate _device_ that operates as a coprocessor to the _host_ running the C++ program. This is the case, for example, when the kernels execute on a GPU and the rest of the C++ program executes on a CPU.

The CUDA programming model also assumes that both the host and the device maintain their own separate memory spaces in DRAM, referred to as _host memory_ and _device memory_ , respectively. Therefore, a program manages the global, constant, and texture memory spaces visible to kernels through calls to the CUDA runtime (described in _Programming Interface_ ). This includes device memory allocation and deallocation as well as data transfer between host and device memory.

Unified Memory provides _managed memory_ to bridge the host and device memory spaces. Managed memory is accessible from all CPUs and GPUs in the system as a single, coherent memory image with a common address space. This capability enables oversubscription of device memory and can greatly simplify the task of porting applications by eliminating the need to explicitly mirror data on host and device. See _Unified Memory Programming_ for an introduction to Unified Memory.

## 5.5. Asynchronous SIMT Programming Model

In the CUDA programming model a thread is the lowest level of abstraction for doing a computation or a memory operation. Starting with devices based on the **NVIDIA Ampere GPU Architecture** , the CUDA programming model provides acceleration to memory operations via the asynchronous programming model. The asynchronous programming model defines the behavior of asynchronous operations with respect to CUDA threads.

The asynchronous programming model defines the behavior of _Asynchronous Barrier_ for synchronization between CUDA threads. The model also explains and defines how _cuda::memcpy_async_ can be used to move data asynchronously from global memory while computing in the GPU.

### 5.5.1. Asynchronous Operations

An asynchronous operation is defined as an operation that is initiated by a CUDA thread and is executed asynchronously as-if by another thread. In a well formed program one or more CUDA threads synchronize with the asynchronous operation. The CUDA thread that initiated the asynchronous operation is not required to be among the synchronizing threads.

Such an asynchronous thread (an as-if thread) is always associated with the CUDA thread that initiated the asynchronous operation. An asynchronous operation uses a synchronization object to synchronize the completion of the operation. Such a synchronization object can be explicitly managed by a user (e.g., cuda::memcpy_async ) or implicitly managed within a library (e.g., cooperative_groups::memcpy_async ).

A synchronization object could be a cuda::barrier or a cuda::pipeline . These objects are explained in detail in _Asynchronous Barrier_ and _Asynchronous Data Copies using cuda::pipeline_ . These synchronization objects can be used at different thread scopes. A scope defines the set of threads that may use the synchronization object to synchronize with the asynchronous operation. The following table defines the thread scopes available in CUDA C++ and the threads that can be synchronized with each.

**5. Programming Model**

**18**

**CUDA C++ Programming Guide, Release 13.4**



Figure 7: Heterogeneous Programming

**Note:** Serial code executes on the host while parallel code executes on the device.

**5.5. Asynchronous SIMT Programming Model**

**19**

**CUDA C++ Programming Guide, Release 13.4**

|**Thread Scope**|**Description**|
|---|---|
|cuda::thread_scope::thread_scope_thread|Only the CUDA thread which<br>initiated asynchronous op-<br>erations synchronizes.|
|cuda::thread_scope::thread_scope_block|All or any CUDA threads<br>within<br>the<br>same<br>thread<br>block<br>as<br>the<br>initiating<br>thread synchronizes.|
|cuda::thread_scope::thread_scope_device|All or any CUDA threads in<br>the same GPU device as<br>the initiating thread syn-<br>chronizes.|
|cuda::thread_scope::thread_scope_system|All or any CUDA or CPU<br>threads in the same system<br>as the initiating thread syn-<br>chronizes.|



These thread scopes are implemented as extensions to standard C++ in the CUDA Standard C++ library.

## 5.6. Compute Capability

The _compute capability_ of a device is represented by a version number, also sometimes called its “SM version”. This version number identifies the features supported by the GPU hardware and is used by applications at runtime to determine which hardware features and/or instructions are available on the present GPU.

The compute capability comprises a major revision number _X_ and a minor revision number _Y_ and is denoted by _X.Y_ .

The major revision number indicates the core GPU architecture of a device. Devices with the same major revision number share the same fundamental architecture. The table below lists the major revision numbers corresponding to each NVIDIA GPU architecture.

Table 2: GPU Architecture and Major Revision Numbers

|**Major Revision Number**|**NVIDIA GPU Architecture**|
|---|---|
|9|NVIDIA Hopper GPU Architecture|
|8|NVIDIA Ampere GPU Architecture|
|7|NVIDIA Volta GPU Architecture|
|6|NVIDIA Pascal GPU Architecture|
|5|NVIDIA Maxwell GPU Architecture|
|3|NVIDIA Kepler GPU Architecture|



The minor revision number corresponds to an incremental improvement to the core architecture, pos-

**5. Programming Model**

**20**

**CUDA C++ Programming Guide, Release 13.4**

sibly including new features.

Table 3: Incremental Updates in GPU Architectures

|**Compute Capability**|**NVIDIA GPU Architecture**|**Based On**|
|---|---|---|
|7.5|NVIDIA Turing GPU Architecture|NVIDIA Volta GPU Architecture|



_CUDA-Enabled GPUs_ lists of all CUDA-enabled devices along with their compute capability. _Compute Capabilities_ gives the technical specifications of each compute capability.

**Note:** The compute capability version of a particular GPU should not be confused with the CUDA version (for example, CUDA 7.5, CUDA 8, CUDA 9), which is the version of the CUDA _software platform_ . The CUDA platform is used by application developers to create applications that run on many generations of GPU architectures, including future GPU architectures yet to be invented. While new versions of the CUDA platform often add native support for a new GPU architecture by supporting the compute capability version of that architecture, new versions of the CUDA platform typically also include software features that are independent of hardware generation.

The _Tesla_ and _Fermi_ architectures are no longer supported starting with CUDA 7.0 and CUDA 9.0, respectively.

**5.6. Compute Capability**

**21**

**CUDA C++ Programming Guide, Release 13.4**

**5. Programming Model**

**22**
