#pragma once
// Shadows <cuda_runtime.h> with HIP equivalents, so the compiler sources stay
// written against the CUDA API and upstream changes merge without conflicts.
#include <hip/hip_runtime.h>
#include <stdint.h>

// ---- Types ----
#define cudaError_t      hipError_t
#define cudaEvent_t      hipEvent_t
#define cudaStream_t     hipStream_t
#define cudaDeviceProp   hipDeviceProp_t

// ---- Constants ----
#define cudaSuccess               hipSuccess
#define cudaMemcpyHostToDevice    hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost    hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice  hipMemcpyDeviceToDevice
#define cudaHostRegisterDefault   hipHostRegisterDefault
#define cudaStreamNonBlocking     hipStreamNonBlocking
#define cudaEventDisableTiming    hipEventDisableTiming
#define cudaLimitStackSize        hipLimitStackSize

// ---- Runtime ----
#define cudaGetErrorString        hipGetErrorString
#define cudaGetDevice             hipGetDevice
#define cudaGetDeviceProperties   hipGetDeviceProperties
#define cudaDeviceSynchronize     hipDeviceSynchronize
#define cudaDeviceSetLimit        hipDeviceSetLimit
#define cudaMalloc                hipMalloc
#define cudaFree                  hipFree
#define cudaMallocHost(p, n)      hipHostMalloc((void**)(p), (n), hipHostMallocDefault)
#define cudaFreeHost              hipHostFree
#define cudaHostRegister          hipHostRegister
#define cudaHostUnregister        hipHostUnregister
#define cudaMemGetInfo            hipMemGetInfo
#define cudaMemcpy                hipMemcpy
#define cudaMemcpyAsync           hipMemcpyAsync
#define cudaMemset                hipMemset
#define cudaMemsetAsync           hipMemsetAsync
#define cudaEventCreate           hipEventCreate
#define cudaEventCreateWithFlags  hipEventCreateWithFlags
#define cudaEventRecord           hipEventRecord
#define cudaEventSynchronize      hipEventSynchronize
#define cudaEventElapsedTime      hipEventElapsedTime
#define cudaEventDestroy          hipEventDestroy
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamSynchronize     hipStreamSynchronize
#define cudaStreamWaitEvent(s, e, f) hipStreamWaitEvent((s), (e), (f))
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor

// AMD's LDS and L0 cache are separate memories, so there is no split to tune.
#define cudaFuncAttributePreferredSharedMemoryCarveout 0
#define cudaSharedmemCarveoutMaxL1 0
template <typename K> inline hipError_t cudaFuncSetAttribute(K, int, int) { return hipSuccess; }

// ---- Warp operations ----
// The sources pass CUDA's 32-bit masks and assume 32-lane warps; HIP only takes
// 64-bit masks. These overloads are more specialised than HIP's templates.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE__) && __AMDGCN_WAVEFRONT_SIZE__ != 32
#error "gpucc needs 32-lane wavefronts (RDNA); wave64-only GPUs are not supported"
#endif
template <typename T> __device__ __forceinline__ T __shfl_sync(uint32_t m, T v, int lane)          { return __shfl_sync((uint64_t)m, v, lane); }
template <typename T> __device__ __forceinline__ T __shfl_up_sync(uint32_t m, T v, unsigned int d)   { return __shfl_up_sync((uint64_t)m, v, d); }
template <typename T> __device__ __forceinline__ T __shfl_down_sync(uint32_t m, T v, unsigned int d) { return __shfl_down_sync((uint64_t)m, v, d); }
template <typename T> __device__ __forceinline__ T __shfl_xor_sync(uint32_t m, T v, int x)           { return __shfl_xor_sync((uint64_t)m, v, x); }
template <typename T> __device__ __forceinline__ uint32_t __match_any_sync(uint32_t m, T v)          { return (uint32_t)__match_any_sync((uint64_t)m, v); }
__device__ __forceinline__ uint32_t __ballot_sync(uint32_t m, int p)                                 { return (uint32_t)__ballot_sync((uint64_t)m, p); }
__device__ __forceinline__ int __any_sync(uint32_t m, int p)                                         { return __any_sync((uint64_t)m, p); }
__device__ __forceinline__ int __all_sync(uint32_t m, int p)                                         { return __all_sync((uint64_t)m, p); }

// Backoff in spin loops. s_sleep waits 64 shader clocks per unit (~1/40 us), so
// this only approximates the requested nanoseconds.
__device__ __forceinline__ void __nanosleep(uint32_t ns) {
    for (uint32_t t = 0; t < ns; t += 1024u) __builtin_amdgcn_s_sleep(40);
}
