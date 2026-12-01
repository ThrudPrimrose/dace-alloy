---
name: docs-md-sm90-26-cluster-launch-control
description: "CUDA C++ Programming Guide: Cluster Launch Control (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA C++ Programming Guide: Cluster Launch Control while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 12. Cluster Launch Control

**Warning:** This document has been replaced by a new CUDA Programming Guide. The information in this document should be considered legacy, and this document is no longer being updated as of CUDA 13.0. Please refer to the CUDA Programming Guide for up-to-date information on CUDA.

## 12.1. Introduction

Compute Capability 10.0 introduces Cluster Launch Control, a new feature that provides developer with more control over thread block scheduling by cancelling thread blocks or thread block clusters.

When dealing with problems of variable size, there are two main approaches to determining the number of kernel thread blocks.

#### **Approach 1: Fixed Work per Thread Block:**

In this approach, the number of thread blocks is determined by the problem size, while the amount of work done by each thread block remains constant or is limited.

Key advantages of this approach:

- Load balancing between SMs.

In particular, when thread block run-times exhibit variability and/or when the number of thread blocks is much larger than what the GPU can execute simultaneously (resulting in a low-tail effect), this approach allows the GPU scheduler to run more thread blocks on some SMs than others.

- Preemption.

The GPU scheduler can start executing a _higher-priority kernel_ , even if it is launched after the execution of a lower-priority kernel has already begun, by scheduling the higher-priority kernel’s thread blocks as the currently running lower-priority kernel’s thread blocks finish. It can then return to the lower-priority kernel once the higher-priority kernel has finished.

#### **Approach 2: Fixed Number of Thread Blocks:**

In this approach, often implemented as a block-stride or grid-stride loop, the number of thread blocks does not directly depend on the problem size. Instead, the amount of work done by each thread block is a function of the problem size. Typically, the number of thread blocks is based on the number of SMs on the GPU where the kernel is executed and the desired occupancy.

Key advantage of this approach:

- Reduced thread block overheads.

**309**

**CUDA C++ Programming Guide, Release 13.4**

This approach not only reduces amortized thread block launch latency but also minimizes the computational overhead associated with shared operations across all thread blocks. These overheads can be significantly higher than launch latency overheads.

For example, in convolution kernels, a prologue for calculating convolution coefficients – independent of the thread block index – can be computed fewer times due to the fixed number of thread blocks, thus reducing redundant computations.

#### **Cluster Launch Control Approach:**

Cluster Launch Control allows a kernel to request ( **cancel** ) the thread block index of a block that has not yet started execution.

This mechanism enables work-stealing among thread blocks: a thread block attempts to cancel the launch of another thread block that has not started running yet. If cancellation succeeds, it “steals” the other thread block’s work by using cancelled block index to perform the task.

The cancellation will fail if there are no more thread block indices available and may fail for other reasons, such as a higher-priority kernel being scheduled. In the latter case, if a thread block exits after a cancellation failure, the scheduler can start executing the higher-priority kernel, after which it will continue scheduling the remaining thread blocks of the current kernel for execution.

The table below summarizes advantages and disadvantages of the three approaches:

||**Fixed Work per**<br>**Thread Block**|**Fixed Number of**<br>**Thread Blocks**|**Cluster Launch**<br>**Control**|
|---|---|---|---|
|Reduced overheads|**X**|**V**|**V**|
|Preemption|**V**|**X**|**V**|
|Load balancing|**V**|**X**|**V**|



## 12.2. Cluster Launch Control API Details

Cancelling a thread block via the Cluster Launch Control API is done asynchronously and synchronized using a memory barrier, following a programming pattern similar to _asynchronous data copies_ .

The API, currently available through libcu++, provides a request instruction that writes the encoded cancellation result into a __shared__ variable, along with instructions to decode the result into a _Success_ / _Fail_ flag and the index of the cancelled thread block in case of _Success_ .

**12. Cluster Launch Control**

**310**

**CUDA C++ Programming Guide, Release 13.4**

### 12.2.1. Thread block cancellation steps

The preferred way to use Cluster Launch Control is from a single thread, i.e., one request at a time.

The following are the five steps of the thread block cancellation process. The first two steps are declarations and initialization of cancellation result and synchronization variables, which are done before the work-stealing. The last three steps are typically executed inside a work-stealing loop over thread block indices.

1. Declare variables for thread block cancellation:

__shared__ uint4 result; _∕∕Request result._ __shared__ **uint64_t** bar; _∕∕Synchronization barrier._ **int** phase = 0; _∕∕Synchronization barrier phase._

2. Initialize shared memory barrier with a single arrival count:

**if** (cg::thread_block::thread_rank() == 0) ptx::mbarrier_init(&bar, 1); __syncthreads();

3. Submit asynchronous cancellation request by a single thread and set transaction count:

**if** (cg::thread_block::thread_rank() == 0) { cg::invoke_one(cg::coalesced_threads(), ptx::clusterlaunchcontrol_try_cancel, _�→_ &result, &bar); ptx::mbarrier_arrive_expect_tx(ptx::sem_relaxed, ptx::scope_cta, ptx::space �→_ shared, &bar, **sizeof** (uint4)); }

**Note:** Since thread block cancellation is a uniform instruction, it is recommended to submit it inside _invoke_one_ thread selector. This allows the compliler to optimize out the peeling loop.

4. Synchronize (complete) asynchronous cancellation request:

**while** (!ptx::mbarrier_try_wait_parity(&bar, phase)) {} phase ^= 1; Retrieve cancellation status and cancelled thread block index: **bool** success = ptx::clusterlaunchcontrol_query_cancel_is_canceled(result); **if** (success) { _∕∕Don't need all three for 1D∕2D thread blocks:_ **int** bx = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_x(result); **int** by = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_y(result); **int** bz = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_z(result); }

5. Retrieve cancellation status and cancelled thread block index:

6. Ensure visibility of shared memory operations between async and generic proxies, and protect against data races between iterations of the work-stealing loop.

**12.2. Cluster Launch Control API Details**

**311**

**CUDA C++ Programming Guide, Release 13.4**

### 12.2.2. Thread block cancellation constraints

The constraints are related to failed cancellation requests:

- Submitting another cancellation request after **observing** a previously failed request is Undefined Behavior.

In the two code examples below, assuming the first cancellation request fails, only the first example exhibits undefined behavior. The second example is correct because there is no observation between the cancellation requests:

#### **Invalid code:**

_∕∕First request:_ ptx::clusterlaunchcontrol_try_cancel(&result0, &bar0); _∕∕First request query:_ [Synchronize bar0 code here.] **bool** success0 = ptx::clusterlaunchcontrol_query_cancel_is_canceled(result0); assert(!success0); _∕∕Observed failure; second cacellation will be invalid._

_∕∕Second request - next line is Undefined Behavior:_ ptx::clusterlaunchcontrol_try_cancel(&result1, &bar1);

#### **Valid code:**

_∕∕First request:_ ptx::clusterlaunchcontrol_try_cancel(&result0, &bar0);

_∕∕Second request:_ ptx::clusterlaunchcontrol_try_cancel(&result1, &bar1);

_∕∕First request query:_ [Synchronize bar0 code here.] **bool** success0 = ptx::clusterlaunchcontrol_query_cancel_is_canceled(result0); assert(!success0); _∕∕Observed failure; second cacellation was valid._

- Retrieving the thread block index of a failed cancellation request is Undefined Behavior.

- Submitting a cancellation request from multiple threads is not recommended. It results in the cancellation of multiple thread blocks and requires careful handling, such as:

   - Each submitting thread must proivde a unique __shared__ result pointer to avoid data races.

   - If the same barrier is used for synchronization, the arrival and transaction counts must be adjusted accordingly.

**12. Cluster Launch Control**

**312**

**CUDA C++ Programming Guide, Release 13.4**

### 12.2.3. Kernel Example: Vector-Scalar Multiplication

The three kernels below demonstrate the Fixed Work per Thread Block, Fixed Number of Thread Blocks, and Cluster Launch Control approaches for vector-scalar multiplication _<u>v</u>_ := _<u>αv</u>_ <u>.</u>

▶ Fixed Work per Thread Block:

__global__ **void** kernel_fixed_work ( **float** * data, **int** n) { _∕∕Prologue:_ **float** alpha = compute_scalar(); _∕∕Computation:_ **int** i = blockIdx.x * blockDim.x + threadIdx.x; **if** (i < n) data[i] *= alpha; } _∕∕Launch: kernel_fixed_work<<<1024, (n + 1023) ∕1024>>>(data, n);_

▶ Fixed Number of Thread Blocks:

__global__ **void** kernel_fixed_blocks ( **float** * data, **int** n) { _∕∕Prologue:_ **float** alpha = compute_scalar(); _∕∕Computation:_ **int** i = blockIdx.x * blockDim.x + threadIdx.x; **while** (i < n) { data[i] *= alpha; i += gridDim.x * blockDim.x; } } _∕∕Launch: kernel_fixed_blocks<<<1024, SM_COUNT>>>(data, n);_

▶ Cluster Launch Control:

_#include <cooperative_groups.h> #include <cuda∕ptx>_ **namespace cg** = **cooperative_groups** ; **namespace ptx** = **cuda** :: **ptx** ; __global__ **void** kernel_cluster_launch_control ( **float** * data, **int** n) { _∕∕Cluster launch control initialization:_ __shared__ uint4 result; __shared__ **uint64_t** bar; **int** phase = 0; **if** (cg::thread_block::thread_rank() == 0) ptx::mbarrier_init(&bar, 1);

(continues on next page)

**12.2. Cluster Launch Control API Details**

**313**

**CUDA C++ Programming Guide, Release 13.4**

(continued from previous page)

_∕∕Prologue:_ **float** alpha = compute_scalar(); _∕∕Device function not shown in this code �→snippet. ∕∕Work-stealing loop:_ **int** bx = blockIdx.x; _∕∕Assuming 1D x-axis thread blocks._ **while** (true) { _∕∕Protect result from overwrite in the next iteration, ∕∕(also ensure barrier initialization at 1st iteration):_ __syncthreads(); _∕∕Cancellation request:_ **if** (cg::thread_block::thread_rank() == 0) { _∕∕Acquire write of result in the async proxy:_ ptx::fence_proxy_async_generic_sync_restrict(ptx::sem_acquire, _�→_ ptx::space_cluster, ptx::scope_cluster); cg::invoke_one(cg::coalesced_threads(), [&]() _�→_ {ptx::clusterlaunchcontrol_try_cancel(&result, &bar);}); ptx::mbarrier_arrive_expect_tx(ptx::sem_relaxed, ptx::scope_cta, _�→_ ptx::space_shared, &bar, **sizeof** (uint4)); } _∕∕Computation:_ **int** i = bx * blockDim.x + threadIdx.x; **if** (i < n) data[i] *= alpha; _∕∕Cancellation request synchronization:_ **while** (!ptx::mbarrier_try_wait_parity(ptx::sem_acquire, ptx::scope_cta, & _�→_ bar, phase)) {} phase ^= 1; _∕∕Cancellation request decoding:_ **bool** success = ptx::clusterlaunchcontrol_query_cancel_is_canceled(result); **if** (!success) **break** ; bx = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_x< **int** > _�→_ (result); _∕∕Release read of result to the async proxy:_ ptx::fence_proxy_async_generic_sync_restrict(ptx::sem_release, ptx::space �→_ shared, ptx::scope_cluster); } } _∕∕Launch: kernel_cluster_launch_control<<<1024, (n + 1023) ∕1024>>>(data, n);_

**12. Cluster Launch Control**

**314**

**CUDA C++ Programming Guide, Release 13.4**

### 12.2.4. Cluster Launch Control for Thread Block Clusters

In the case of a _thread block clusters_ , the thread block cancellation steps are the same as in a noncluster setting, with minor adjustments. As in the non-cluster case, submitting a cancellation request from multiple threads **within a cluster** is not recommended, as this will attempt to cancel multiple clusters.

- The cancellation is submitted by a single cluster thread.

- The shared memory result of each cluster’s thread block will receive the same (encoded) value of the cancelled thread block index (i.e., the result value is multicasted). The result received by all thread blocks corresponds to the local block index {0, 0, 0} within a cluster. Therefore, thread blocks within the cluster need to add the local block index.

- Synchronization is performed by each cluster’s thread block using a local __shared__ memory barrier. Barrier operations must be performed with the ptx::scope_cluster scope.

- Cancelling in the cluster case requires all the thread blocks to exist. A user can guarantee that all thread blocks are running by using cg::cluster_group::sync() from _Cluster Group_ API.

The kernel below demonstrates Cluster Launch Control approach in a thread block cluster case:

_#include <cooperative_groups.h> #include <cuda∕ptx>_ **namespace cg** = **cooperative_groups** ; **namespace ptx** = **cuda** :: **ptx** ; __global__ __cluster_dims__(2, 1, 1) **void** kernel_cluster_launch_control ( **float** * data, **int** n) { _∕∕Cluster launch control initialization:_ __shared__ uint4 result; __shared__ **uint64_t** bar; **int** phase = 0; **if** (cg::thread_block::thread_rank() == 0) { ptx::mbarrier_init(&bar, 1); ptx::fence_mbarrier_init(ptx::sem_release, ptx::scope_cluster); _∕∕CGA-level �→fence._ } _∕∕Prologue:_ **float** alpha = compute_scalar(); _∕∕Device function not shown in this code snippet. ∕∕Work-stealing loop:_ **int** bx = blockIdx.x; _∕∕Assuming 1D x-axis thread blocks._ **while** (true) { _∕∕Protect result from overwrite in the next iteration, ∕∕(also ensure all thread blocks have started at 1st iteration):_ cg::cluster_group::sync(); _∕∕Cancellation request by a single cluster thread:_ **if** (cg::cluster_group::thread_rank() == 0) { _∕∕Acquire write of result in the async proxy:_ ptx::fence_proxy_async_generic_sync_restrict(ptx::sem_acquire, ptx::space �→_ cluster, ptx::scope_cluster);

(continues on next page)

**12.2. Cluster Launch Control API Details**

**315**

**CUDA C++ Programming Guide, Release 13.4**

(continued from previous page)

cg::invoke_one(cg::coalesced_threads(), [&](){ptx::clusterlaunchcontrol �→_ try_cancel_multicast(&result, &bar);}); } _∕∕Cancellation completion tracked by each thread block:_ **if** (cg::thread_block::thread_rank() == 0) ptx::mbarrier_arrive_expect_tx(ptx::sem_relaxed, ptx::scope_cluster, _�→_ ptx::space_shared, &bar, **sizeof** (uint4)); _∕∕Computation:_ **int** i = bx * blockDim.x + threadIdx.x; **if** (i < n) data[i] *= alpha; _∕∕Cancellation request synchronization:_ **while** (!ptx::mbarrier_try_wait_parity(ptx::sem_acquire, ptx::scope_cluster, & _�→_ bar, phase)) {} phase ^= 1; _∕∕Cancellation request decoding:_ **bool** success = ptx::clusterlaunchcontrol_query_cancel_is_canceled(result); **if** (!success) **break** ; bx = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_x< **int** >(result); bx += cg::cluster_group::block_index().x; _∕∕Add local offset. ∕∕Release read of result to the async proxy:_ ptx::fence_proxy_async_generic_sync_restrict(ptx::sem_release, ptx::space �→_ shared, ptx::scope_cluster); } } _∕∕Launch: kernel_cluster_launch_control<<<1024, (n + 1023) ∕1024>>>(data, n);_

**12. Cluster Launch Control**

**316**
