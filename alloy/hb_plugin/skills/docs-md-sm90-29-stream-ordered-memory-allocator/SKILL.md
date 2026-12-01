---
name: docs-md-sm90-29-stream-ordered-memory-allocator
description: "CUDA C++ Programming Guide: Stream Ordered Memory Allocator (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA C++ Programming Guide: Stream Ordered Memory Allocator while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 15. Stream Ordered Memory Allocator

**Warning:** This document has been replaced by a new CUDA Programming Guide. The information in this document should be considered legacy, and this document is no longer being updated as of CUDA 13.0. Please refer to the CUDA Programming Guide for up-to-date information on CUDA.

## 15.1. Introduction

Managing memory allocations using cudaMalloc and cudaFree causes GPU to synchronize across all executing CUDA streams. The Stream Order Memory Allocator enables applications to order memory allocation and deallocation with other work launched into a CUDA stream such as kernel launches and asynchronous copies. This improves application memory use by taking advantage of stream-ordering semantics to reuse memory allocations. The allocator also allows applications to control the allocator’s memory caching behavior. When set up with an appropriate release threshold, the caching behavior allows the allocator to avoid expensive calls into the OS when the application indicates it is willing to accept a bigger memory footprint. The allocator also supports the easy and secure sharing of allocations between processes.

For many applications, the Stream Ordered Memory Allocator reduces the need for custom memory management abstractions, and makes it easier to create high-performance custom memory management for applications that need it. For applications and libraries that already have custom memory allocators, adopting the Stream Ordered Memory Allocator enables multiple libraries to share a common pool of memory managed by the driver, thus reducing excess memory consumption. Additionally, the driver can perform optimizations based on its awareness of the allocator and other stream management APIs. Finally, Nsight Compute and the Next-Gen CUDA debugger is aware of the allocator as part of their CUDA 11.3 toolkit support.

**375**

**CUDA C++ Programming Guide, Release 13.4**

## 15.2. Query for Support

The user can determine whether or not a device supports the stream ordered memory allocator by calling cudaDeviceGetAttribute() with the device attribute cudaDevAttrMemoryPoolsSupported .

Starting with CUDA 11.3, IPC memory pool support can be queried with the cudaDevAttrMemoryPoolSupportedHandleTypes device attribute. Previous drivers will return cudaErrorInvalidValue as those drivers are unaware of the attribute enum.

**int** driverVersion = 0; **int** deviceSupportsMemoryPools = 0; **int** poolSupportedHandleTypes = 0; cudaDriverGetVersion(&driverVersion); **if** (driverVersion >= 11020) { cudaDeviceGetAttribute(&deviceSupportsMemoryPools, cudaDevAttrMemoryPoolsSupported, device);

} **if** (deviceSupportsMemoryPools != 0) { _∕∕`device` supports the Stream Ordered Memory Allocator_ }

**if** (driverVersion >= 11030) { cudaDeviceGetAttribute(&poolSupportedHandleTypes, cudaDevAttrMemoryPoolSupportedHandleTypes, device);

} **if** (poolSupportedHandleTypes & cudaMemHandleTypePosixFileDescriptor) { _∕∕Pools on the specified device can be created with posix file descriptor-based IPC_ }

Performing the driver version check before the query avoids hitting a cudaErrorInvalidValue error on drivers where the attribute was not yet defined. One can use cudaGetLastError to clear the error instead of avoiding it.

## 15.3. API Fundamentals (cudaMallocAsync and cudaFreeAsync)

The APIs cudaMallocAsync and cudaFreeAsync form the core of the allocator. cudaMallocAsync returns an allocation and cudaFreeAsync frees an allocation. Both APIs accept stream arguments to define when the allocation will become and stop being available for use. The pointer value returned by cudaMallocAsync is determined synchronously and is available for constructing future work. It is important to note that cudaMallocAsync ignores the current device/context when determining where the allocation will reside. Instead, cudaMallocAsync determines the resident device based on the specified memory pool or the supplied stream. The simplest use pattern is when the memory is allocated, used, and freed back into the same stream.

**void** *ptr; **size_t** size = 512; cudaMallocAsync(&ptr, size, cudaStreamPerThread); _∕∕do work using the allocation_ kernel<<<..., cudaStreamPerThread>>>(ptr, ...);

(continues on next page)

**15. Stream Ordered Memory Allocator**

**376**

**CUDA C++ Programming Guide, Release 13.4**

(continued from previous page) _∕∕An asynchronous free can be specified without synchronizing the cpu and GPU_ cudaFreeAsync(ptr, cudaStreamPerThread);

When using an allocation in a stream other than the allocating stream, the user must guarantee that the access will happen after the allocation operation, otherwise the behavior is undefined. The user may make this guarantee either by synchronizing the allocating stream, or by using CUDA events to synchronize the producing and consuming streams.

cudaFreeAsync() inserts a free operation into the stream. The user must guarantee that the free operation happens after the allocation operation and any use of the allocation. Also, any use of the allocation after the free operation starts results in undefined behavior. Events and/or stream synchronizing operations should be used to guarantee any access to the allocation on other streams is complete before the freeing stream begins the free operation.

cudaMallocAsync(&ptr, size, stream1); cudaEventRecord(event1, stream1); _∕∕stream2 must wait for the allocation to be ready before accessing_ cudaStreamWaitEvent(stream2, event1); kernel<<<..., stream2>>>(ptr, ...); cudaEventRecord(event2, stream2); _∕∕stream3 must wait for stream2 to finish accessing the allocation before ∕∕freeing the allocation_ cudaStreamWaitEvent(stream3, event2); cudaFreeAsync(ptr, stream3);

The user can free allocations allocated with cudaMalloc() with cudaFreeAsync() . The user must make the same guarantees about accesses being complete before the free operation begins.

cudaMalloc(&ptr, size); kernel<<<..., stream>>>(ptr, ...); cudaFreeAsync(ptr, stream);

The user can free memory allocated with cudaMallocAsync with cudaFree() . When freeing such allocations through the cudaFree() API, the driver assumes that all accesses to the allocation are complete and performs no further synchronization. The user can use cudaStreamQuery / cudaStreamSynchronize / cudaEventQuery / cudaEventSynchronize / cudaDeviceSynchronize to guarantee that the appropriate asynchronous work is complete and that the GPU will not try to access the allocation.

cudaMallocAsync(&ptr, size,stream); kernel<<<..., stream>>>(ptr, ...); _∕∕synchronize is needed to avoid prematurely freeing the memory_ cudaStreamSynchronize(stream); cudaFree(ptr);

**15.3. API Fundamentals (cudaMallocAsync and cudaFreeAsync)**

**377**

**CUDA C++ Programming Guide, Release 13.4**

## 15.4. Memory Pools and the cudaMemPool_t

Memory pools encapsulate virtual address and physical memory resources that are allocated and managed according to the pools attributes and properties. The primary aspect of a memory pool is the kind and location of memory it manages.

All calls to cudaMallocAsync use the resources of a memory pool. In the absence of a specified memory pool, cudaMallocAsync uses the current memory pool of the supplied stream’s device. The current memory pool for a device may be set with cudaDeviceSetMempool and queried with cudaDeviceGetMempool . By default (in the absence of a cudaDeviceSetMempool call), the current memory pool is the default memory pool of a device. The API cudaMallocFromPoolAsync and c++ overloads of cudaMallocAsync allow a user to specify the pool to be used for an allocation without setting it as the current pool. The APIs cudaDeviceGetDefaultMempool and cudaMemPoolCreate give users handles to memory pools.

**Note:** The mempool current to a device will be local to that device. So allocating without specifying a memory pool will always yield an allocation local to the stream’s device.

**Note:** cudaMemPoolSetAttribute and cudaMemPoolGetAttribute control the attributes of the memory pools.

## 15.5. Default/Implicit Pools

The default memory pool of a device may be retrieved with the cudaDeviceGetDefaultMempool API. Allocations from the default memory pool of a device are non-migratable device allocation located on that device. These allocations will always be accessible from that device. The accessibility of the default memory pool may be modified with cudaMemPoolSetAccess and queried by cudaMemPoolGetAccess . Since the default pools do not need to be explicitly created, they are sometimes referred to as implicit pools. The default memory pool of a device does not support IPC.

## 15.6. Explicit Pools

The API cudaMemPoolCreate creates an explicit pool. This allows applications to request properties for their allocation beyond what is provided by the default/implict pools. These include properties such as IPC capability, maximum pool size, allocations resident on a specific CPU NUMA node on supported platforms etc.

_∕∕create a pool similar to the implicit pool on device 0_ **int** device = 0; cudaMemPoolProps poolProps = { }; poolProps.allocType = cudaMemAllocationTypePinned; poolProps.location.id = device; poolProps.location.type = cudaMemLocationTypeDevice;

cudaMemPoolCreate(&memPool, &poolProps));

**15. Stream Ordered Memory Allocator**

**378**

**CUDA C++ Programming Guide, Release 13.4**

The following code snippet illustrates an example of creating an IPC capable memory pool on a valid CPU NUMA node.

_∕∕create a pool resident on a CPU NUMA node that is capable of IPC sharing (via a file �→descriptor)._ **int** cpu_numa_id = 0; cudaMemPoolProps poolProps = { }; poolProps.allocType = cudaMemAllocationTypePinned; poolProps.location.id = cpu_numa_id; poolProps.location.type = cudaMemLocationTypeHostNuma; poolProps.handleType = cudaMemHandleTypePosixFileDescriptor;

cudaMemPoolCreate(&ipcMemPool, &poolProps));

## 15.7. Physical Page Caching Behavior

By default, the allocator tries to minimize the physical memory owned by a pool. To minimize the OS calls to allocate and free physical memory, applications must configure a memory footprint for each pool. Applications can do this with the release threshold attribute ( cudaMemPoolAttrReleaseThreshold ).

The release threshold is the amount of memory in bytes a pool should hold onto before trying to release memory back to the OS. When more than the release threshold bytes of memory are held by the memory pool, the allocator will try to release memory back to the OS on the next call to stream, event or device synchronize. Setting the release threshold to UINT64_MAX will prevent the driver from attempting to shrink the pool after every synchronization.

Cuuint64_t setVal = UINT64_MAX; cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReleaseThreshold, &setVal);

Applications that set cudaMemPoolAttrReleaseThreshold high enough to effectively disable memory pool shrinking may wish to explicitly shrink a memory pool’s memory footprint. cudaMemPoolTrimTo allows such applications to do so. When trimming a memory pool’s footprint, the minBytesToKeep parameter allows an application to hold onto an amount of memory it expects to need in a subsequent phase of execution.

Cuuint64_t setVal = UINT64_MAX; cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReleaseThreshold, &setVal); _∕∕application phase needing a lot of memory from the stream ordered allocator_ **for** (i=0; i<10; i++) { **for** (j=0; j<10; j++) { cudaMallocAsync(&ptrs[j],size[j], stream); } kernel<<<...,stream>>>(ptrs,...); **for** (j=0; j<10; j++) { cudaFreeAsync(ptrs[j], stream); } } _∕∕Process does not need as much memory for the next phase. ∕∕Synchronize so that the trim operation will know that the allocations are no ∕∕longer in use._ cudaStreamSynchronize(stream);

(continues on next page)

**15.7. Physical Page Caching Behavior**

**379**

**CUDA C++ Programming Guide, Release 13.4**

(continued from previous page)

cudaMemPoolTrimTo(mempool, 0); _∕∕Some other process∕allocation mechanism can now use the physical memory ∕∕released by the trimming operation._

## 15.8. Resource Usage Statistics

In CUDA 11.3, the pool attributes cudaMemPoolAttrReservedMemCurrent , cudaMemPoolAttrReservedMemHigh , cudaMemPoolAttrUsedMemCurrent , and cudaMemPoolAttrUsedMemHigh were added to query the memory usage of a pool.

Querying the cudaMemPoolAttrReservedMemCurrent attribute of a pool reports the current total physical GPU memory consumed by the pool. Querying the cudaMemPoolAttrUsedMemCurrent of a pool returns the total size of all of the memory allocated from the pool and not available for reuse.

The cudaMemPoolAttr*MemHigh attributes are watermarks recording the max value achieved by the respective cudaMemPoolAttr*MemCurrent attribute since last reset. They can be reset to the current value by using the cudaMemPoolSetAttribute API.

_∕∕sample helper functions for getting the usage statistics in bulk_ **struct usageStatistics** { cuuint64_t reserved; cuuint64_t reservedHigh; cuuint64_t used; cuuint64_t usedHigh;

};

**void** getUsageStatistics(cudaMemoryPool_t memPool, **struct usageStatistics** *statistics) { cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrReservedMemCurrent, statistics-> _�→_ reserved); cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrReservedMemHigh, statistics-> _�→_ reservedHigh); cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrUsedMemCurrent, statistics->used); cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrUsedMemHigh, statistics-> _�→_ usedHigh); }

_∕∕resetting the watermarks will make them take on the current value._ **void** resetStatistics(cudaMemoryPool_t memPool) { cuuint64_t value = 0; cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReservedMemHigh, &value); cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrUsedMemHigh, &value); }

**15. Stream Ordered Memory Allocator**

**380**

**CUDA C++ Programming Guide, Release 13.4**

## 15.9. Memory Reuse Policies

In order to service an allocation request, the driver attempts to reuse memory that was previously freed via cudaFreeAsync() before attempting to allocate more memory from the OS. For example, memory freed in a stream can immediately be reused for a subsequent allocation request in the same stream. Similarly, when a stream is synchronized with the CPU, the memory that was previously freed in that stream becomes available for reuse for an allocation in any stream.

The stream ordered allocator has a few controllable allocation policies. The pool attributes cudaMemPoolReuseFollowEventDependencies , cudaMemPoolReuseAllowOpportunistic , and cudaMemPoolReuseAllowInternalDependencies control these policies. Upgrading to a newer CUDA driver may change, enhance, augment and/or reorder the reuse policies.

### 15.9.1. cudaMemPoolReuseFollowEventDependencies

Before allocating more physical GPU memory, the allocator examines dependency information established by CUDA events and tries to allocate from memory freed in another stream.

cudaMallocAsync(&ptr, size, originalStream); kernel<<<..., originalStream>>>(ptr, ...); cudaFreeAsync(ptr, originalStream); cudaEventRecord(event,originalStream);

_∕∕waiting on the event that captures the free in another stream ∕∕allows the allocator to reuse the memory to satisfy ∕∕a new allocation request in the other stream when ∕∕cudaMemPoolReuseFollowEventDependencies is enabled._ cudaStreamWaitEvent(otherStream, event); cudaMallocAsync(&ptr2, size, otherStream);

### 15.9.2. cudaMemPoolReuseAllowOpportunistic

According to the cudaMemPoolReuseAllowOpportunistic policy, the allocator examines freed allocations to see if the free’s stream order semantic has been met (such as the stream has passed the point of execution indicated by the free). When this is disabled, the allocator will still reuse memory made available when a stream is synchronized with the CPU. Disabling this policy does not stop the cudaMemPoolReuseFollowEventDependencies from applying.

cudaMallocAsync(&ptr, size, originalStream); kernel<<<..., originalStream>>>(ptr, ...); cudaFreeAsync(ptr, originalStream);

_∕∕after some time, the kernel finishes running_ wait(10);

_∕∕When cudaMemPoolReuseAllowOpportunistic is enabled this allocation request ∕∕can be fulfilled with the prior allocation based on the progress of originalStream._ cudaMallocAsync(&ptr2, size, otherStream);

**15.9. Memory Reuse Policies**

**381**

**CUDA C++ Programming Guide, Release 13.4**

### 15.9.3. cudaMemPoolReuseAllowInternalDependencies

Failing to allocate and map more physical memory from the OS, the driver will look for memory whose availability depends on another stream’s pending progress. If such memory is found, the driver will insert the required dependency into the allocating stream and reuse the memory.

cudaMallocAsync(&ptr, size, originalStream); kernel<<<..., originalStream>>>(ptr, ...); cudaFreeAsync(ptr, originalStream);

_∕∕When cudaMemPoolReuseAllowInternalDependencies is enabled ∕∕and the driver fails to allocate more physical memory, the driver may ∕∕effectively perform a cudaStreamWaitEvent in the allocating stream ∕∕to make sure that future work in ‘otherStream’ happens after the work ∕∕in the original stream that would be allowed to access the original allocation._ cudaMallocAsync(&ptr2, size, otherStream);

### 15.9.4. Disabling Reuse Policies

While the controllable reuse policies improve memory reuse, users may want to disable them. Allowing opportunistic reuse (such as cudaMemPoolReuseAllowOpportunistic ) introduces run to run variance in allocation patterns based on the interleaving of CPU and GPU execution. Internal dependency insertion (such as cudaMemPoolReuseAllowInternalDependencies ) can serialize work in unexpected and potentially non-deterministic ways when the user would rather explicitly synchronize an event or stream on allocation failure.

## 15.10. Device Accessibility for Multi-GPU Support

Just like allocation accessibility controlled through the virtual memory management APIs, memory pool allocation accessibility does not follow cudaDeviceEnablePeerAccess or cuCtxEnablePeerAccess . Instead, the API cudaMemPoolSetAccess modifies what devices can access allocations from a pool. By default, allocations are accessible from the device where the allocations are located. This access cannot be revoked. To enable access from other devices, the accessing device must be peer capable with the memory pool’s device; check with cudaDeviceCanAccessPeer . If the peer capability is not checked, the set access may fail with cudaErrorInvalidDevice . If no allocations had been made from the pool, the cudaMemPoolSetAccess call may succeed even when the devices are not peer capable; in this case, the next allocation from the pool will fail.

It is worth noting that cudaMemPoolSetAccess affects all allocations from the memory pool, not just future ones. Also the accessibility reported by cudaMemPoolGetAccess applies to all allocations from the pool, not just future ones. It is recommended that the accessibility settings of a pool for a given GPU not be changed frequently; once a pool is made accessible from a given GPU, it should remain accessible from that GPU for the lifetime of the pool.

> _∕∕snippet showing usage of cudaMemPoolSetAccess:_ cudaError_t setAccessOnDevice(cudaMemPool_t memPool, **int** residentDevice, **int** accessingDevice) {

(continues on next page)

**15. Stream Ordered Memory Allocator**

**382**

**CUDA C++ Programming Guide, Release 13.4**

(continued from previous page)

cudaMemAccessDesc accessDesc = {}; accessDesc.location.type = cudaMemLocationTypeDevice; accessDesc.location.id = accessingDevice; accessDesc.flags = cudaMemAccessFlagsProtReadWrite; **int** canAccess = 0; cudaError_t error = cudaDeviceCanAccessPeer(&canAccess, accessingDevice, residentDevice); **if** (error != cudaSuccess) { **return** error; } **else if** (canAccess == 0) { **return** cudaErrorPeerAccessUnsupported; } _∕∕Make the address accessible_ **return** cudaMemPoolSetAccess(memPool, &accessDesc, 1); }

## 15.11. IPC Memory Pools

IPC capable memory pools allow easy, efficient and secure sharing of GPU memory between processes. CUDA’s IPC memory pools provide the same security benefits as CUDA’s virtual memory management APIs.

There are two phases to sharing memory between processes with memory pools. The processes first need to share access to the pool, then share specific allocations from that pool. The first phase establishes and enforces security. The second phase coordinates what virtual addresses are used in each process and when mappings need to be valid in the importing process.

### 15.11.1. Creating and Sharing IPC Memory Pools

Sharing access to a pool involves retrieving an OS native handle to the pool (with the cudaMemPoolExportToShareableHandle() API), transferring the handle to the importing process using the usual OS native IPC mechanisms, and creating an imported memory pool (with the cudaMemPoolImportFromShareableHandle() API). For cudaMemPoolExportToShareableHandle to succeed, the memory pool had to be created with the requested handle type specified in the pool properties structure. Please reference samples for the appropriate IPC mechanisms to transfer the OS native handle between processes. The rest of the procedure can be found in the following code snippets.

_∕∕in exporting process ∕∕create an exportable IPC capable pool on device 0_ cudaMemPoolProps poolProps = { }; poolProps.allocType = cudaMemAllocationTypePinned; poolProps.location.id = 0; poolProps.location.type = cudaMemLocationTypeDevice;

_∕∕Setting handleTypes to a non zero value will make the pool exportable (IPC capable)_ poolProps.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

(continues on next page)

**15.11. IPC Memory Pools**

**383**

**CUDA C++ Programming Guide, Release 13.4**

(continued from previous page)

cudaMemPoolCreate(&memPool, &poolProps)); _∕∕FD based handles are integer types_ **int** fdHandle = 0; _∕∕Retrieve an OS native handle to the pool. ∕∕Note that a pointer to the handle memory is passed in here._ cudaMemPoolExportToShareableHandle(&fdHandle, memPool, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0); _∕∕The handle must be sent to the importing process with the appropriate ∕∕OS specific APIs. ∕∕in importing process_ **int** fdHandle; _∕∕The handle needs to be retrieved from the exporting process with the ∕∕appropriate OS specific APIs. ∕∕Create an imported pool from the shareable handle. ∕∕Note that the handle is passed by value here._ cudaMemPoolImportFromShareableHandle(&importedMemPool, ( **void** *)fdHandle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);

### 15.11.2. Set Access in the Importing Process

Imported memory pools are initially only accessible from their resident device. The imported memory pool does not inherit any accessibility set by the exporting process. The importing process needs to enable access (with cudaMemPoolSetAccess ) from any GPU it plans to access the memory from.

If the imported memory pool belongs to a non-visible device in the importing process, the user must use the cudaMemPoolSetAccess API to enable access from the GPUs the allocations will be used on.

### 15.11.3. Creating and Sharing Allocations from an Exported Pool

Once the pool has been shared, allocations made with cudaMallocAsync() from the pool in the exporting process can be shared with other processes that have imported the pool. Since the pool’s security policy is established and verified at the pool level, the OS does not need extra bookkeeping to provide security for specific pool allocations; In other words, the opaque cudaMemPoolPtrExportData required to import a pool allocation may be sent to the importing process using any mechanism.

While allocations may be exported and even imported without synchronizing with the allocating stream in any way, the importing process must follow the same rules as the exporting process when accessing the allocation. Namely, access to the allocation must happen after the stream ordering of the allocation operation in the allocating stream. The two following code snippets show cudaMemPoolEx-

**15. Stream Ordered Memory Allocator**

**384**

**CUDA C++ Programming Guide, Release 13.4**

portPointer() and cudaMemPoolImportPointer() sharing the allocation with an IPC event used to guarantee that the allocation isn’t accessed in the importing process before the allocation is ready.

_∕∕preparing an allocation in the exporting process_ cudaMemPoolPtrExportData exportData; cudaEvent_t readyIpcEvent; cudaIpcEventHandle_t readyIpcEventHandle;

_∕∕ipc event for coordinating between processes ∕∕cudaEventInterprocess flag makes the event an ipc event ∕∕cudaEventDisableTiming is set for performance reasons_

cudaEventCreate(

&readyIpcEvent, cudaEventDisableTiming | cudaEventInterprocess)

_∕∕allocate from the exporting mem pool_ cudaMallocAsync(&ptr, size,exportMemPool, stream);

_∕∕event for sharing when the allocation is ready._ cudaEventRecord(readyIpcEvent, stream); cudaMemPoolExportPointer(&exportData, ptr); cudaIpcGetEventHandle(&readyIpcEventHandle, readyIpcEvent);

_∕∕Share IPC event and pointer export data with the importing process using ∕∕ any mechanism. Here we copy the data into shared memory_ shmem->ptrData = exportData; shmem->readyIpcEventHandle = readyIpcEventHandle; _∕∕signal consumers data is ready_

_∕∕Importing an allocation_ cudaMemPoolPtrExportData *importData = &shmem->prtData; cudaEvent_t readyIpcEvent; cudaIpcEventHandle_t *readyIpcEventHandle = &shmem->readyIpcEventHandle;

_∕∕Need to retrieve the ipc event handle and the export data from the ∕∕exporting process using any mechanism. Here we are using shmem and just ∕∕need synchronization to make sure the shared memory is filled in._

cudaIpcOpenEventHandle(&readyIpcEvent, readyIpcEventHandle);

_∕∕import the allocation. The operation does not block on the allocation being ready._ cudaMemPoolImportPointer(&ptr, importedMemPool, importData);

_∕∕Wait for the prior stream operations in the allocating stream to complete before ∕∕using the allocation in the importing process._ cudaStreamWaitEvent(stream, readyIpcEvent); kernel<<<..., stream>>>(ptr, ...);

When freeing the allocation, the allocation needs to be freed in the importing process before it is freed in the exporting process. The following code snippet demonstrates the use of CUDA IPC events to provide the required synchronization between the cudaFreeAsync operations in both processes. Access to the allocation from the importing process is obviously restricted by the free operation in the importing process side. It is worth noting that cudaFree can be used to free the allocation in both processes and that other stream synchronization APIs may be used instead of CUDA IPC events.

_∕∕The free must happen in importing process before the exporting process_ kernel<<<..., stream>>>(ptr, ...);

(continues on next page)

**15.11. IPC Memory Pools**

**385**

**CUDA C++ Programming Guide, Release 13.4**

(continued from previous page)

_∕∕Last access in importing process_ cudaFreeAsync(ptr, stream); _∕∕Access not allowed in the importing process after the free_ cudaIpcEventRecord(finishedIpcEvent, stream);

_∕∕Exporting process ∕∕The exporting process needs to coordinate its free with the stream order ∕∕of the importing process’s free._ cudaStreamWaitEvent(stream, finishedIpcEvent); kernel<<<..., stream>>>(ptrInExportingProcess, ...); _∕∕The free in the importing process doesn’t stop the exporting process ∕∕from using the allocation._ cudFreeAsync(ptrInExportingProcess,stream);

### 15.11.4. IPC Export Pool Limitations

IPC pools currently do not support releasing physical blocks back to the OS. As a result the cudaMemPoolTrimTo API acts as a no-op and the cudaMemPoolAttrReleaseThreshold effectively gets ignored. This behavior is controlled by the driver, not the runtime and may change in a future driver update.

### 15.11.5. IPC Import Pool Limitations

Allocating from an import pool is not allowed; specifically, import pools cannot be set current and cannot be used in the cudaMallocFromPoolAsync API. As such, the allocation reuse policy attributes are meaningless for these pools.

IPC pools currently do not support releasing physical blocks back to the OS. As a result the cudaMemPoolTrimTo API acts as a no-op and the cudaMemPoolAttrReleaseThreshold effectively gets ignored.

The resource usage stat attribute queries only reflect the allocations imported into the process and the associated physical memory.

## 15.12. Synchronization API Actions

One of the optimizations that comes with the allocator being part of the CUDA driver is integration with the synchronize APIs. When the user requests that the CUDA driver synchronize, the driver waits for asynchronous work to complete. Before returning, the driver will determine what frees the synchronization guaranteed to be completed. These allocations are made available for allocation regardless of specified stream or disabled allocation policies. The driver also checks cudaMemPoolAttrReleaseThreshold here and releases any excess physical memory that it can.

**15. Stream Ordered Memory Allocator**

**386**

**CUDA C++ Programming Guide, Release 13.4**

## 15.13. Addendums

### 15.13.1. cudaMemcpyAsync Current Context/Device Sensitivity

In the current CUDA driver, any async memcpy involving memory from cudaMallocAsync should be done using the specified stream’s context as the calling thread’s current context. This is not necessary for cudaMemcpyPeerAsync , as the device primary contexts specified in the API are referenced instead of the current context.

### 15.13.2. cuPointerGetAttribute Query

Invoking cuPointerGetAttribute on an allocation after invoking cudaFreeAsync on it results in undefined behavior. Specifically, it does not matter if an allocation is still accessible from a given stream: the behavior is still undefined.

### 15.13.3. cuGraphAddMemsetNode

cuGraphAddMemsetNode does not work with memory allocated via the stream ordered allocator. However, memsets of the allocations can be stream captured.

### 15.13.4. Pointer Attributes

The cuPointerGetAttributes query works on stream ordered allocations. Since stream ordered allocations are not context associated, querying CU_POINTER_ATTRIBUTE_CONTEXT will succeed but return NULL in *data . The attribute CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL can be used to determine the location of the allocation: this can be useful when selecting a context for making p2h2p copies using cudaMemcpyPeerAsync . The attribute CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE was added in CUDA 11.3 and can be useful for debugging and for confirming which pool an allocation comes from before doing IPC.

### 15.13.5. CPU Virtual Memory

When using CUDA stream-ordered memory allocator APIs, avoid setting VRAM limitations with “ulimit -v” as this is not supported.

**15.13. Addendums**

**387**

**CUDA C++ Programming Guide, Release 13.4**

**15. Stream Ordered Memory Allocator**

**388**
