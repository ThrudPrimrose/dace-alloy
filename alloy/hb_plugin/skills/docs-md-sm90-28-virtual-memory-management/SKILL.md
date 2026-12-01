---
name: docs-md-sm90-28-virtual-memory-management
description: "CUDA C++ Programming Guide: Virtual Memory Management (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA C++ Programming Guide: Virtual Memory Management while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 14. Virtual Memory Management

**Warning:** This document has been replaced by a new CUDA Programming Guide. The information in this document should be considered legacy, and this document is no longer being updated as of CUDA 13.0. Please refer to the CUDA Programming Guide for up-to-date information on CUDA.

## 14.1. Introduction

The Virtual Memory Management APIs provide a way for the application to directly manage the unified virtual address space that CUDA provides to map physical memory to virtual addresses accessible by the GPU. Introduced in CUDA 10.2, these APIs additionally provide a new way to interop with other processes and graphics APIs like OpenGL and Vulkan, as well as provide newer memory attributes that a user can tune to fit their applications.

Historically, memory allocation calls (such as cudaMalloc() ) in the CUDA programming model have returned a memory address that points to the GPU memory. The address thus obtained could be used with any CUDA API or inside a device kernel. However, the memory allocated could not be resized depending on the user’s memory needs. In order to increase an allocation’s size, the user had to explicitly allocate a larger buffer, copy data from the initial allocation, free it and then continue to keep track of the newer allocation’s address. This often leads to lower performance and higher peak memory utilization for applications. Essentially, users had a malloc-like interface for allocating GPU memory, but did not have a corresponding realloc to complement it. The Virtual Memory Management APIs decouple the idea of an address and memory and allow the application to handle them separately. The APIs allow applications to map and unmap memory from a virtual address range as they see fit.

In the case of enabling peer device access to memory allocations by using cudaEnablePeerAccess , all past and future user allocations are mapped to the target peer device. This lead to users unwittingly paying runtime cost of mapping all cudaMalloc allocations to peer devices. However, in most situations applications communicate by sharing only a few allocations with another device and not all allocations are required to be mapped to all the devices. With Virtual Memory Management, applications can specifically choose certain allocations to be accessible from target devices.

The CUDA Virtual Memory Management APIs expose fine grained control to the user for managing the GPU memory in applications. It provides APIs that let users:

- Place memory allocated on different devices into a contiguous VA range.

- Perform interprocess communication for memory sharing using platform-specific mechanisms.

- Opt into newer memory types on the devices that support them.

**363**

**CUDA C++ Programming Guide, Release 13.4**

In order to allocate memory, the Virtual Memory Management programming model exposes the following functionality:

- Allocating physical memory.

- Reserving a VA range.

- Mapping allocated memory to the VA range.

- Controlling access rights on the mapped range.

Note that the suite of APIs described in this section require a system that supports UVA.

## 14.2. Query for Support

Before attempting to use Virtual Memory Management APIs, applications must ensure that the devices they want to use support CUDA Virtual Memory Management. The following code sample shows querying for Virtual Memory Management support:

**int** deviceSupportsVmm; CUresult result = cuDeviceGetAttribute(&deviceSupportsVmm, CU_DEVICE_ATTRIBUTE �→_ VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device); **if** (deviceSupportsVmm != 0) { _∕∕`device` supports Virtual Memory Management_ }

## 14.3. Allocating Physical Memory

The first step in memory allocation using Virtual Memory Management APIs is to create a physical memory chunk that will provide a backing for the allocation. In order to allocate physical memory, applications must use the cuMemCreate API. The allocation created by this function does not have any device or host mappings. The function argument CUmemGenericAllocationHandle describes the properties of the memory to allocate such as the location of the allocation, if the allocation is going to be shared to another process (or other Graphics APIs), or the physical attributes of the memory to be allocated. Users must ensure the requested allocation’s size must be aligned to appropriate granularity. Information regarding an allocation’s granularity requirements can be queried using cuMemGetAllocationGranularity . The following code snippet shows allocating physical memory with cuMemCreate :

CUmemGenericAllocationHandle allocatePhysicalMemory( **int** device, **size_t** size) { CUmemAllocationProp prop = {}; prop.type = CU_MEM_ALLOCATION_TYPE_PINNED; prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE; prop.location.id = device;

**size_t** granularity = 0;

cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY �→_ MINIMUM);

_∕∕Ensure size matches granularity requirements for the allocation_ **size_t** padded_size = ROUND_UP(size, granularity);

(continues on next page)

**14. Virtual Memory Management**

**364**

**CUDA C++ Programming Guide, Release 13.4**

(continued from previous page)

_∕∕Allocate physical memory_ CUmemGenericAllocationHandle allocHandle; cuMemCreate(&allocHandle, padded_size, &prop, 0); **return** allocHandle; }

The memory allocated by cuMemCreate is referenced by the CUmemGenericAllocationHandle it returns. This is a departure from the cudaMalloc-style of allocation, which returns a pointer to the GPU memory, which was directly accessible by CUDA kernel executing on the device. The memory allocated cannot be used for any operations other than querying properties using cuMemGetAllocationPropertiesFromHandle . In order to make this memory accessible, applications must map this memory into a VA range reserved by cuMemAddressReserve and provide suitable access rights to it. Applications must free the allocated memory using the cuMemRelease API.

### 14.3.1. Shareable Memory Allocations

With cuMemCreate users now have the facility to indicate to CUDA, at allocation time, that they have earmarked a particular allocation for Inter process communication and graphics interop purposes. Applications can do this by setting CUmemAllocationProp::requestedHandleTypes to a platform-specific field. On Windows, when CUmemAllocationProp::requestedHandleTypes is set to CU_MEM_HANDLE_TYPE_WIN32 applications must also specify an LPSECURITYATTRIBUTES attribute in CUmemAllocationProp::win32HandleMetaData . This security attribute defines the scope of which exported allocations may be transferred to other processes.

The CUDA Virtual Memory Management API functions do not support the legacy interprocess communication functions with their memory. Instead, they expose a new mechanism for interprocess communication that uses OS-specific handles. Applications can obtain these OS-specific handles corresponding to the allocations by using cuMemExportToShareableHandle . The handles thus obtained can be transferred by using the usual OS native mechanisms for inter process communication. The recipient process should import the allocation by using cuMemImportFromShareableHandle .

Users must ensure they query for support of the requested handle type before attempting to export memory allocated with cuMemCreate . The following code snippet illustrates query for handle type support in a platform-specific way.

**int** deviceSupportsIpcHandle; _#if defined(__linux__)_ cuDeviceGetAttribute(&deviceSupportsIpcHandle, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE �→_ POSIX_FILE_DESCRIPTOR_SUPPORTED, device)); _#else_ cuDeviceGetAttribute(&deviceSupportsIpcHandle, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE �→_ WIN32_HANDLE_SUPPORTED, device)); _#endif_

Users should set the CUmemAllocationProp::requestedHandleTypes appropriately as shown below:

_#if defined(__linux__)_ prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR; _#else_ prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_WIN32;

(continues on next page)

**14.3. Allocating Physical Memory**

**365**

**CUDA C++ Programming Guide, Release 13.4**

(continued from previous page)

prop.win32HandleMetaData = _∕∕Windows specific LPSECURITYATTRIBUTES attribute. #endif_

The memMapIpcDrv sample can be used as an example for using IPC with Virtual Memory Management allocations.

### 14.3.2. Memory Type

Before CUDA 10.2, applications had no user-controlled way of allocating any special type of memory that certain devices may support. With cuMemCreate , applications can additionally specify memory type requirements using the CUmemAllocationProp::allocFlags to opt into any specific memory features. Applications must also ensure that the requested memory type is supported on the device of allocation.

#### **14.3.2.1 Compressible Memory**

Compressible memory can be used to accelerate accesses to data with unstructured sparsity and other compressible data patterns. Compression can save DRAM bandwidth, L2 read bandwidth and L2 capacity depending on the data being operated on. Applications that want to allocate compressible memory on devices that support Compute Data Compression can do so by setting CUmemAllocationProp::allocFlags::compressionType to CU_MEM_ALLOCATION_COMP_GENERIC . Users must query if device supports Compute Data Compression by using CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED . The following code snippet illustrates querying compressible memory support cuDeviceGetAttribute .

**int** compressionSupported = 0; cuDeviceGetAttribute(&compressionSupported, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION �→_ SUPPORTED, device);

On devices that support Compute Data Compression, users must opt in at allocation time as shown below:

prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;

Due to various reasons such as limited HW resources, the allocation may not have compression attributes, the user is expected to query back the properties of the allocated memory using cuMemGetAllocationPropertiesFromHandle and check for compression attribute.

CUmemAllocationProp allocationProp = {}; cuMemGetAllocationPropertiesFromHandle(&allocationProp, allocationHandle);

**if** (allocationProp.allocFlags.compressionType == CU_MEM_ALLOCATION_COMP_GENERIC) { _∕∕Obtained compressible memory allocation_ }

**14. Virtual Memory Management**

**366**

**CUDA C++ Programming Guide, Release 13.4**

## 14.4. Reserving a Virtual Address Range

Since with Virtual Memory Management the notions of address and memory are distinct, applications must carve out an address range that can hold the memory allocations made by cuMemCreate . The address range reserved must be at least as large as the sum of the sizes of all the physical memory allocations the user plans to place in them.

Applications can reserve a virtual address range by passing appropriate parameters to cuMemAddressReserve . The address range obtained will not have any device or host physical memory associated with it. The reserved virtual address range can be mapped to memory chunks belonging to any device in the system, thus providing the application a continuous VA range backed and mapped by memory belonging to different devices. Applications are expected to return the virtual address range back to CUDA using cuMemAddressFree . Users must ensure that the entire VA range is unmapped before calling cuMemAddressFree . These functions are conceptually similar to mmap/munmap (on Linux) or VirtualAlloc/VirtualFree (on Windows) functions. The following code snippet illustrates the usage for the function:

CUdeviceptr ptr; _∕∕`ptr` holds the returned start of virtual address range reserved._ CUresult result = cuMemAddressReserve(&ptr, size, 0, 0, 0); _∕∕alignment = 0 for �→default alignment_

## 14.5. Virtual Aliasing Support

The Virtual Memory Management APIs provide a way to create multiple virtual memory mappings or “proxies” to the same allocation using multiple calls to cuMemMap with different virtual addresses, socalled virtual aliasing. Unless otherwise noted in the PTX ISA, writes to one proxy of the allocation are considered inconsistent and incoherent with any other proxy of the same memory until the writing device operation (grid launch, memcpy, memset, and so on) completes. Grids present on the GPU prior to a writing device operation but reading after the writing device operation completes are also considered to have inconsistent and incoherent proxies.

For example, the following snippet is considered undefined, assuming device pointers A and B are virtual aliases of the same memory allocation:

__global__ **void** foo( **char** *A, **char** *B) { *A = 0x1; printf("%d **\n** ", *B); _∕∕Undefined behavior! *B can take on either ∕∕the previous value or some value in-between._ }

The following is defined behavior, assuming these two kernels are ordered monotonically (by streams or events).

__global__ **void** foo1( **char** *A) { *A = 0x1; } __global__ **void** foo2( **char** *B) { printf("%d **\n** ", *B); _∕∕*B == *A == 0x1 assuming foo2 waits for foo1 ∕∕to complete before launching_

(continues on next page)

**14.4. Reserving a Virtual Address Range**

**367**

**CUDA C++ Programming Guide, Release 13.4**

(continued from previous page)

} cudaMemcpyAsync(B, input, size, stream1); _∕∕Aliases are allowed at ∕∕operation boundaries_ foo1<<<1,1,0,stream1>>>(A); _∕∕allowing foo1 to access A._ cudaEventRecord(event, stream1); cudaStreamWaitEvent(stream2, event); foo2<<<1,1,0,stream2>>>(B); cudaStreamWaitEvent(stream3, event); cudaMemcpyAsync(output, B, size, stream3); _∕∕Both launches of foo2 and ∕∕cudaMemcpy (which both ∕∕read) wait for foo1 (which writes) ∕∕to complete before proceeding_

If accessing same allocation through different “proxies” is required in the same kernel a fence.proxy. alias can be used between the two accesses. The above example can thus be made legal with inline PTX assembly:

__global__ **void** foo( **char** *A, **char** *B) { *A = 0x1; **asm volatile** ("fence.proxy.alias;" ::: "memory"); printf("%d **\n** ", *B); _∕∕*B == *A == 0x1_ }

## 14.6. Mapping Memory

The allocated physical memory and the carved out virtual address space from the previous two sections represent the memory and address distinction introduced by the Virtual Memory Management APIs. For the allocated memory to be useable, the user must first place the memory in the address space. The address range obtained from cuMemAddressReserve and the physical allocation obtained from cuMemCreate or cuMemImportFromShareableHandle must be associated with each other by using cuMemMap .

Users can associate allocations from multiple devices to reside in contiguous virtual address ranges as long as they have carved out enough address space. In order to decouple the physical allocation and the address range, users must unmap the address of the mapping by using cuMemUnmap . Users can map and unmap memory to the same address range as many times as they want, as long as they ensure that they don’t attempt to create mappings on VA range reservations that are already mapped. The following code snippet illustrates the usage for the function:

CUdeviceptr ptr; _∕∕`ptr`: address in the address range previously reserved by cuMemAddressReserve. ∕∕`allocHandle`: CUmemGenericAllocationHandle obtained by a previous call to �→cuMemCreate._ CUresult result = cuMemMap(ptr, size, 0, allocHandle, 0);

**14. Virtual Memory Management**

**368**

**CUDA C++ Programming Guide, Release 13.4**

## 14.7. Controlling Access Rights

The Virtual Memory Management APIs enable applications to explicitly protect their VA ranges with access control mechanisms. Mapping the allocation to a region of the address range using cuMemMap does not make the address accessible, and would result in a program crash if accessed by a CUDA kernel. Users must specifically select access control using the cuMemSetAccess function, which allows or restricts access for specific devices to a mapped address range. The following code snippet illustrates the usage for the function:

**void** setAccessOnDevice( **int** device, CUdeviceptr ptr, **size_t** size) { CUmemAccessDesc accessDesc = {}; accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE; accessDesc.location.id = device; accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

_∕∕Make the address accessible_ cuMemSetAccess(ptr, size, &accessDesc, 1); }

The access control mechanism exposed with Virtual Memory Management allows users to be explicit about which allocations they want to share with other peer devices on the system. As specified earlier, cudaEnablePeerAccess forces all prior and future cudaMalloc’d allocations to be mapped to the target peer device. This can be convenient in many cases as user doesn’t have to worry about tracking the mapping state of every allocation to every device in the system. But for users concerned with performance of their applications this approach has performance implications. With access control at allocation granularity Virtual Memory Management exposes a mechanism to have peer mappings with minimal overhead.

The vectorAddMMAP sample can be used as an example for using the Virtual Memory Management APIs.

## 14.8. Fabric Memory

CUDA 12.4 introduced a new VMM allocation handle type CU_MEM_HANDLE_TYPE_FABRIC . On supported platforms and provided the NVIDIA IMEX daemon is running this allocation handle type enables sharing allocations not only intra node with any communication mechanism, e.g. MPI, but also inter node. This allows GPUs in a Multi Node NVLINK System to map the memory of all other GPUs part of the same NVLINK fabric even if they are in different nodes greatly increasing the scale of multi-GPU Programming with NVLINK.

### 14.8.1. Query for Support

Before attempting to use Fabric Memory, applications must ensure that the devices they want to use support Fabric Memory. The following code sample shows querying for Fabric Memory support:

**int** deviceSupportsFabricMem; CUresult result = cuDeviceGetAttribute(&deviceSupportsFabricMem, CU_DEVICE_ATTRIBUTE �→_ HANDLE_TYPE_FABRIC_SUPPORTED, device); **if** (deviceSupportsFabricMem != 0) {

(continues on next page)

**14.7. Controlling Access Rights**

**369**

**CUDA C++ Programming Guide, Release 13.4**

(continued from previous page)

_∕∕`device` supports Fabric Memory_ }

Aside from using CU_MEM_HANDLE_TYPE_FABRIC as handle type and not requiring OS native mechanisms for inter process communication to exchange sharable handles there is no difference in using Fabric Memory compared to other allocation handle types.

## 14.9. Multicast Support

The Multicast Object Management APIs provide a way for the application to create Multicast Objects and in combination with the Virtual Memory Management APIs described above allow applications to leverage NVLINK SHARP on supported NVLINK connected GPUs if they are connected with NVSWITCH. NVLINK SHARP allows CUDA applications to leverage in fabric computing to accelerate operations like broadcast and reductions between GPUs connected with NVSWITCH. For this to work multiple NVLINK connected GPUs form a Multicast Team and each GPU from the team backs up a Multicast Object with physical memory. So a Multicast Team of N GPUs has N physical replicas, each local to one participating GPU, of a Multicast Object. The multimem PTX instructions using mappings of Multicast Objects work with all replicas of the Multicast Object.

To work with Multicast Objects an application needs to

- Query Multicast Support

- Create a Multicast Handle with cuMulticastCreate .

- Share the Multicast Handle with all processes that control a GPU which should participate in a Multicast Team. This works with cuMemExportToShareableHandle as described above.

- Add all GPUs that should participate in the Multicast Team with cuMulticastAddDevice .

- For each participating GPU bind physical memory allocated with cuMemCreate as described above to the Multicast Handle. All devices need to be added to the Multicast Team before binding memory on any device.

- Reserve an address range, map the Multicast Handle and set Access Rights as described above for regular Unicast mappings. Unicast and Multicast mappings to the same physical memory are possible. See the _Virtual Aliasing Support_ section above how to ensure consistency between multiple mappings to the same physical memory.

- Use the multimem PTX instructions with the multicast mappings.

The multi_node_p2p example in the Multi GPU Programming Models GitHub repository contains a complete example using Fabric Memory including Multicast Objects to leverage NVLINK SHARP. Please note that this example is for developers of libraries like NCCL or NVSHMEM. It shows how higher-level programming models like NVSHMEM work internally within a (multinode) NVLINK domain. Application developers generally should use the higher-level MPI, NCCL, or NVSHMEM interfaces instead of this API.

**14. Virtual Memory Management**

**370**

**CUDA C++ Programming Guide, Release 13.4**

### 14.9.1. Query for Support

Before attempting to use Multicast Objects, applications must ensure that the devices they want to use support them. The following code sample shows querying for Fabric Memory support:

**int** deviceSupportsMultiCast; CUresult result = cuDeviceGetAttribute(&deviceSupportsMultiCast, CU_DEVICE_ATTRIBUTE �→_ MULTICAST_SUPPORTED, device); **if** (deviceSupportsMultiCast != 0) { _∕∕`device` supports Multicast Objects_ }

### 14.9.2. Allocating Multicast Objects

Multicast Objects can be created with cuMulticastCreate :

CUmemGenericAllocationHandle createMCHandle( **int** numDevices, **size_t** size) { CUmemAllocationProp mcProp = {}; mcProp.numDevices = numDevices; mcProp.handleTypes = CU_MEM_HANDLE_TYPE_FABRIC; _∕∕or on single node CU_MEM_HANDLE_ �→TYPE_POSIX_FILE_DESCRIPTOR_

**size_t** granularity = 0; cuMulticastGetGranularity(&granularity, &mcProp, CU_MEM_ALLOC_GRANULARITY �→_ MINIMUM);

_∕∕Ensure size matches granularity requirements for the allocation_ **size_t** padded_size = ROUND_UP(size, granularity);

mcProp.size = padded_size;

_∕∕Create Multicast Object this has no devices and no physical memory associated yet_ CUmemGenericAllocationHandle mcHandle; cuMulticastCreate(&mcHandle, &mcProp);

**return** mcHandle; }

### 14.9.3. Add Devices to Multicast Objects

Devices can be added to a Multicast Team with cuMulticastAddDevice :

cuMulticastAddDevice(&mcHandle, device);

This step needs to be completed on all processes controlling devices that should participate in a Multicast Team before memory on any device is bound to the Multicast Object.

**14.9. Multicast Support**

**371**

**CUDA C++ Programming Guide, Release 13.4**

### 14.9.4. Bind Memory to Multicast Objects

After a Multicast Object has been created and all participating devices have been added to the Multicast Object it needs to be backed with physical memory allocated with cuMemCreate for each device:

cuMulticastBindMem(mcHandle, mcOffset, memHandle, memOffset, size, 0 _∕*flags*∕_ );

### 14.9.5. Use Multicast Mappings

To use Multicast Mappings in CUDA C++ it is required to use the multimem PTX instructions with Inline PTX Assembly:

__global__ **void** all_reduce_norm_barrier_kernel( **float** * l2_norm, **float** * partial_l2_norm_mc, **unsigned int** * arrival_counter_uc, _�→_ **unsigned int** * arrival_counter_mc, **const unsigned int** expected_count) { assert( 1 == blockDim.x * blockDim.y * blockDim.z * gridDim.x * gridDim.y * _�→_ gridDim.z ); **float** l2_norm_sum = 0.0; _#if __CUDA_ARCH__ >= 900_

_∕∕atomic reduction to all replicas ∕∕this can be conceptually thought of as __threadfence_system(); atomicAdd_ �→system(arrival_counter_mc, 1);_ **asm volatile** ("multimem.red.release.sys.global.add.u32 [%0], %1;" :: "l"(arrival �→_ counter_mc), "n"(1) : "memory");

_∕∕Need a fence between Multicast (mc) and Unicast (uc) access to the same memory �→`arrival_counter_uc` and `arrival_counter_mc`: ∕∕- fence.proxy instructions establish an ordering between memory accesses that �→may happen through different proxies ∕∕- Value .alias of the .proxykind qualifier refers to memory accesses performed �→using virtually aliased addresses to the same memory location. ∕∕from https:∕∕docs.nvidia.com∕cuda∕parallel-thread-execution∕#parallelfi→synchronization-and-communication-instructions-membar_ **asm volatile** ("fence.proxy.alias;" ::: "memory");

_∕∕spin wait with acquire ordering on UC mapping till all peers have arrived in �→this iteration ∕∕Note: all ranks need to reach another barrier after this kernel, such that it is �→not possible for the barrier to be unblocked by an ∕∕arrival of a rank for the next iteration if some other rank is slow._ cuda::atomic_ref< **unsigned int** ,cuda::thread_scope_system> ac(arrival_counter_uc); **while** (expected_count > ac.load(cuda::memory_order_acquire));

_∕∕Atomic load reduction from all replicas. It does not provide ordering so it can �→be relaxed._ **asm volatile** ("multimem.ld_reduce.relaxed.sys.global.add.f32 %0, [%1];" : "=f"(l2 �→_ norm_sum) : "l"(partial_l2_norm_mc) : "memory"); _#else_

_#error "ERROR: multimem instructions require compute capability 9.0 or larger." #endif_

(continues on next page)

**14. Virtual Memory Management**

**372**

**CUDA C++ Programming Guide, Release 13.4**

(continued from previous page)

*l2_norm = std::sqrt(l2_norm_sum);

}

**14.9. Multicast Support**

**373**

**CUDA C++ Programming Guide, Release 13.4**

**14. Virtual Memory Management**

**374**
