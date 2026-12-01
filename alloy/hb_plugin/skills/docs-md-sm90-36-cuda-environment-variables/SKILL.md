---
name: docs-md-sm90-36-cuda-environment-variables
description: "CUDA C++ Programming Guide: CUDA Environment Variables (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA C++ Programming Guide: CUDA Environment Variables while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 22. CUDA Environment Variables

**Warning:** This document has been replaced by a new CUDA Programming Guide. The information in this document should be considered legacy, and this document is no longer being updated as of CUDA 13.0. Please refer to the CUDA Programming Guide for up-to-date information on CUDA.

The following table lists the CUDA environment variables. Environment variables related to the MultiProcess Service are documented in the Multi-Process Service section of the GPU Deployment and Management guide.

Table 30: CUDA Environment Variables

|**Variable**|**Values**|**Description**|
|---|---|---|
|**Device Enumeration and Prop-**<br>**erties**|||



continues on next page

**521**

**CUDA C++ Programming Guide, Release 13.4**

Table 30 – continued from previous page

|**Variable**|**Values**|**Description**|
|---|---|---|
|CUDA_VISIBLE_DEVICES|A comma-separated sequence<br>of GPU identifiers MIG support:<br>MIG-<GPU-UUID>∕<GPU<br>in-<br>stance<br>ID>∕<compute<br>in-<br>stance ID>|GPU identifiers are given as<br>integer<br>indices<br>or<br>as<br>UUID<br>strings.<br>GPU UUID strings<br>should follow the same for-<br>mat<br>as<br>given<br>by<br>_nvidia-smi_,<br>such as GPU-8932f937-d72c-<br>4106-c12f-20bd9faed9f6.<br>However,<br>for<br>convenience,<br>abbreviated<br>forms<br>are<br>al-<br>lowed; simply specify enough<br>digits from the beginning of<br>the<br>GPU<br>UUID<br>to<br>uniquely<br>identify that GPU in the tar-<br>get<br>system.<br>For<br>example,<br>CUDA_VISIBLE_DEVICES=GPU-<br>8932f937 may be a valid way to<br>refer to the above GPU UUID,<br>assuming no other GPU in the<br>system shares this prefix. Only<br>the<br>devices<br>whose<br>index<br>is<br>present in the sequence are<br>visible to CUDA applications<br>and they are enumerated in<br>the order of the sequence.<br>If<br>one of the indices is invalid,<br>only the devices whose index<br>precedes<br>the<br>invalid<br>index<br>are visible to CUDA applica-<br>tions.<br>For example, setting<br>CUDA_VISIBLE_DEVICES to 2,1<br>causes device 0 to be invisible<br>and device 2 to be enumer-<br>ated before device 1.<br>Setting<br>CUDA_VISIBLE_DEVICES<br>to<br>0,2,-1,1 causes devices 0 and<br>2<br>to<br>be<br>visible<br>and<br>device<br>1 to be invisible.<br>MIG for-<br>mat starts with MIG keyword<br>and GPU UUID should follow<br>the<br>same<br>format<br>as<br>given<br>by _nvidia-smi_.<br>For example,<br>MIG-GPU-8932f937-d72c-<br>4106-c12f-20bd9faed9f6/1/2.<br>Only<br>single<br>MIG<br>instance<br>enumeration is supported.|
|CUDA_MANAGED_FORCE_DE|VICE_ALLOC<br>0 or 1 (default is 0)|Forces the driver to place all<br>managed allocations in device<br>memory.|



continues on next page

**22. CUDA Environment Variables**

**522**

**CUDA C++ Programming Guide, Release 13.4**

Table 30 – continued from previous page

|**Variable**|**Values**|**Description**|
|---|---|---|
|CUDA_DEVICE_ORDER|FASTEST_FIRST,<br>PCI_BUS_ID,<br>(default is FASTEST_FIRST)|FASTEST_FIRST causes CUDA<br>to enumerate the available de-<br>vices in fastest to slowest or-<br>der using a simple heuristic.<br>PCI_BUS_ID orders devices by<br>PCI bus ID in ascending order.|
|**Compilation**|||
|CUDA_CACHE_DISABLE|0 or 1 (default is 0)|Disables caching (when set to<br>1) or enables caching (when<br>set<br>to<br>0)<br>for<br>just-in-time-<br>compilation.<br>When disabled,<br>no binary code is added to or<br>retrieved from the cache.|
|CUDA_CACHE_PATH|filepath|Specifies the folder where the<br>just-in-time compiler caches bi-<br>nary codes; the default values<br>are:<br>▶on Windows,%APPDATA%\<br>NVIDIA\ComputeCache<br>▶on<br>Linux,<br>~∕.nv∕<br>ComputeCache|
|CUDA_CACHE_MAXSIZE|integer (default is 1073741824<br>(1<br>GiB)<br>for<br>desktop/server<br>platforms<br>and<br>268435456<br>(256 MiB) for embedded plat-<br>forms and the maximum is<br>4294967296 (4 GiB))|Specifies the size in bytes of<br>the cache used by the just-in-<br>time compiler.<br>Binary codes<br>whose size exceeds the cache<br>size are not cached. Older bi-<br>nary codes are evicted from the<br>cache to make room for newer<br>binary codes if needed.|



continues on next page

**523**

**CUDA C++ Programming Guide, Release 13.4**

Table 30 – continued from previous page

|**Variable**|**Values**|**Description**|
|---|---|---|
|CUDA_FORCE_PTX_JIT|0 or 1 (default is 0)|When set to 1, forces the de-<br>vice driver to ignore any binary<br>code embedded in an applica-<br>tion (see _Application Compati-_<br>_bility_) and to just-in-time com-<br>pile embedded PTX code in-<br>stead. If a kernel does not have<br>embedded PTX code, it will fail<br>to load. This environment vari-<br>able can be used to validate<br>that PTX code is embedded in<br>an application and that its just-<br>in-time compilation works as<br>expected to guarantee applica-<br>tion forward compatibility with<br>future architectures (see _Just-_<br>_in-Time Compilation_).|
|CUDA_DISABLE_PTX_JIT|0 or 1 (default is 0)|When set to 1, disables the just-<br>in-time compilation of embed-<br>ded PTX code and use the com-<br>patible binary code embedded<br>in an application (see _Applica-_<br>_tion Compatibility_).<br>If a ker-<br>nel does not have embedded bi-<br>nary code or the embedded bi-<br>nary was compiled for an in-<br>compatible architecture, then it<br>will fail to load.<br>This environ-<br>ment variable can be used to<br>validate that an application has<br>the compatible_SASS_code gen-<br>erated for each kernel.(see _Bi-_<br>_nary Compatibility_).|



continues on next page

**22. CUDA Environment Variables**

**524**

**CUDA C++ Programming Guide, Release 13.4**

Table 30 – continued from previous page

|**Variable**|**Values**|**Description**|
|---|---|---|
|CUDA_FORCE_JIT|0 or 1 (default is 0)|When set to 1,<br>forces the<br>device<br>driver<br>to<br>ignore<br>any<br>binary code embedded in an<br>application<br>(see<br>_Application_<br>_Compatibility_)<br>and<br>to<br>just-<br>in-time<br>compile<br>embedded<br>PTX code instead.<br>If a ker-<br>nel does not have embedded<br>PTX code, it will fail to load.<br>This<br>environment<br>variable<br>can be used to validate that<br>PTX code is embedded in an<br>application and that its just-<br>in-time compilation works as<br>expected to guarantee appli-<br>cation<br>forward<br>compatibility<br>with future architectures (see<br>_Just-in-Time Compilation_). The<br>behavior<br>can<br>be<br>overridden<br>for embedded PTX by setting<br>CUDA_FORCE_PTX_JIT=0.|
|CUDA_DISABLE_JIT|0 or 1 (default is 0)|When set to 1, disables the<br>just-in-time<br>compilation<br>of<br>embedded PTX code and use<br>the compatible binary code em-<br>bedded in an application (see<br>_Application Compatibility_).<br>If a<br>kernel does not have embedded<br>binary code or the embedded<br>binary was compiled for an in-<br>compatible architecture, then<br>it will fail to load.<br>This envi-<br>ronment variable can be used<br>to validate that an application<br>has the compatible SASS code<br>generated for each kernel.(see<br>_Binary_<br>_Compatibility_).<br>The<br>behavior<br>can<br>be<br>overridden<br>for embedded PTX by setting<br>CUDA_DISABLE_PTX_JIT=0.|
|**Execution**|||
|CUDA_LAUNCH_BLOCKING|0 or 1 (default is 0)|Disables (when set to 1) or en-<br>ables (when set to 0) asyn-<br>chronous kernel launches.|



continues on next page

**525**

**CUDA C++ Programming Guide, Release 13.4**

Table 30 – continued from previous page

|**Variable**|**Values**|**Description**|
|---|---|---|
|CUDA_DEVICE_MAX_CONNECTI|ONS<br>1 to 32 (default is 8)|Sets the number of compute<br>and copy engine concurrent<br>connections<br>(work<br>queues)<br>from the host to each device<br>of compute capability 3.5 and<br>above.|
|CUDA_DEVICE_MAX_COPY_CON|NECTIONS<br>1 to 32 (default is 8)|Sets the number of copy en-<br>gine<br>concurrent<br>connections<br>(work queues) per async copy<br>engine from the host to each<br>device<br>of<br>compute<br>capabil-<br>ity 8.0 and above. When both<br>CUDA_DEVICE_MAX_CONNECTIONS<br>and<br>CUDA_DEVICE_MAX_COPY_CONNECTIONS<br>are<br>set,<br>only<br>the<br>number<br>of copy connections set by<br>CUDA_DEVICE_MAX_CONNECTIONS<br>will be overwritten.|
|CUDA_AUTO_BOOST|0 or 1|Overrides the autoboost be-<br>havior set by the –auto-boost-<br>default option of nvidia-smi. If<br>an application requests via this<br>environment variable a behav-<br>ior that is different from nvidia-<br>smi’s, its request is honored<br>if there is no other applica-<br>tion currently running on the<br>same GPU that successfully re-<br>quested a different behavior,<br>otherwise it is ignored.|
|CUDA_SCALE_LAUNCH_QUEUES|“0.25x”, “0.5x”, “2x” or “4x”|Scales the size of the queues<br>available for launching work by<br>a fixed multiplier.|
|**cuda-gdb (on Linux platform)**|||
|CUDA_DEVICE_WAITS_ON_EXCE|PTION<br>0 or 1 (default is 0)|When set to 1, a CUDA applica-<br>tion will halt when a device ex-<br>ception occurs, allowing a de-<br>bugger to be attached for fur-<br>ther debugging.|
|**MPS service (on Linux plat-**<br>**form)**|||



continues on next page

**22. CUDA Environment Variables**

**526**

**CUDA C++ Programming Guide, Release 13.4**

Table 30 – continued from previous page

|**Variable**|**Values**|**Description**|
|---|---|---|
|CUDA_DEVICE_DEFAULT_PERS|ISTING_L2_CACHE_PERCENTAGE_L<br>Percentage value (between 0 -<br>|IMIT<br>Devices of compute capability|
||100, default is 0)|8.x allow, a portion of L2 cache<br>to be set-aside for persisting<br>data accesses to global mem-<br>ory.<br>When using CUDA MPS<br>service, the set-aside size can<br>only be controlled using this<br>environment<br>variable,<br>before<br>starting<br>CUDA<br>MPS<br>control<br>daemon.<br>I.e.,<br>the<br>environ-<br>ment variable should be set<br>before running the command<br>nvidia-cuda-mps-control<br>-d.|
|**Module loading**|||
|CUDA_MODULE_LOADING|DEFAULT, LAZY, EAGER (default<br>is LAZY)|Specifies<br>the<br>module<br>load-<br>ing mode for the application.<br>When set to EAGER, all ker-<br>nels and data from a cubin,<br>fatbin or a PTX file are fully<br>loaded<br>upon<br>corresponding<br>cuModuleLoad*<br>and<br>cuLi-<br>braryLoad* API call.<br>When<br>set to LAZY, loading of specific<br>kernels is delayed to the point<br>a CUfunc handle is extracted<br>with<br>cuModuleGetFunction<br>or cuKernelGetFunction API<br>calls and data from the cubin is<br>loaded at load of first kernel in<br>the cubin or at first access of<br>variables in the cubin. Default<br>behavior may change in future<br>CUDA releases.|



continues on next page

**527**

**CUDA C++ Programming Guide, Release 13.4**

Table 30 – continued from previous page

|**Variable**|**Values**|**Description**|
|---|---|---|
|CUDA_MODULE_DATA_LOADING|DEFAULT, LAZY, EAGER (default<br>is LAZY)|Specifies<br>the<br>data<br>loading<br>mode<br>for<br>the<br>application.<br>When set to EAGER, all data<br>from a cubin, fatbin or a PTX<br>file are fully loaded to memory<br>upon<br>corresponding<br>cuLi-<br>braryLoad*.<br>This<br>doesn’t<br>affect<br>the<br>LAZY<br>or<br>EAGER<br>loading of kernels.<br>When set<br>to LAZY, loading of data is<br>delayed to the point at which<br>a handle is required.<br>Default<br>behavior may change in future<br>CUDA releases.<br>Data loading<br>behavior<br>is<br>inherited<br>from<br>CUDA_MODULE_LOADING if this<br>environment variable is not set.|
|CUDA_BINARY_LOADER_THREAD|_COUNT<br>integer (default is 0)|Sets<br>the<br>number<br>of<br>CPU<br>threads<br>to<br>use<br>when<br>load-<br>ing device binaries.<br>When<br>set to 0, the number of CPU<br>threads used is set to a default<br>value of 1.<br>When this is set,<br>CU_JIT_BINARY_LOADER_THREAD_COUNT<br>is ignored.|
|**Pre-loading**<br>**dependent**<br>**li-**<br>**braries**|||
|CUDA_FORCE_PRELOAD_LIBRAR|IES<br>0 or 1 (default is 0)|When set to 1, forces the driver<br>to preload the libraries required<br>for NVVM and PTX just-in-time<br>compilation during driver initial-<br>ization.<br>This will increase the<br>memory footprint and the time<br>taken for CUDA driver initializa-<br>tion. This environment variable<br>needs to be set to avoid cer-<br>tain deadlock situations involv-<br>ing multiple CUDA threads.|
|**CUDA Graphs**|||
|CUDA_GRAPHS_USE_NODE_PRI|ORITY<br>0 or 1|Overrides<br>the<br>cudaGraphIn-<br>stantiateFlagUseNodePriority<br>flag<br>on<br>graph<br>instantiation.<br>When set to 1, the flag will be<br>set for all graphs and when set<br>to 0, the flag will be cleared for<br>all graphs.|



continues on next page

**22. CUDA Environment Variables**

**528**

**CUDA C++ Programming Guide, Release 13.4**

Table 30 – continued from previous page

|**Variable**|**Values**|**Description**|
|---|---|---|
|**CUDA Error Log Management**|||
|CUDA_LOG_FILE|stdout, stderr, or valid file path|Provides a location for printing<br>error logs as they occur.<br>See<br>the Error<br>Log<br>Management<br>section for more details.|



**529**

**CUDA C++ Programming Guide, Release 13.4**

**22. CUDA Environment Variables**

**530**
