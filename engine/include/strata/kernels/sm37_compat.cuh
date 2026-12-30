#pragma once
// Experimental Kepler (sm_37) compatibility shims for CUDA 11.4.
// Hardware FP16x2 arithmetic (__hadd2/__hsub2/__hmul2/__hfma2) requires sm_53+,
// and hardware double atomicAdd requires sm_60+.
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 530)
static __device__ __forceinline__ __half2 __hadd2(const __half2 a, const __half2 b) {
    float2 fa = __half22float2(a);
    float2 fb = __half22float2(b);
    return __floats2half2_rn(fa.x + fb.x, fa.y + fb.y);
}
static __device__ __forceinline__ __half2 __hsub2(const __half2 a, const __half2 b) {
    float2 fa = __half22float2(a);
    float2 fb = __half22float2(b);
    return __floats2half2_rn(fa.x - fb.x, fa.y - fb.y);
}
static __device__ __forceinline__ __half2 __hmul2(const __half2 a, const __half2 b) {
    float2 fa = __half22float2(a);
    float2 fb = __half22float2(b);
    return __floats2half2_rn(fa.x * fb.x, fa.y * fb.y);
}
static __device__ __forceinline__ __half2 __hfma2(const __half2 a, const __half2 b, const __half2 c) {
    float2 fa = __half22float2(a);
    float2 fb = __half22float2(b);
    float2 fc = __half22float2(c);
    return __floats2half2_rn(fmaf(fa.x, fb.x, fc.x), fmaf(fa.y, fb.y, fc.y));
}
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 600)
static __device__ __forceinline__ double atomicAdd(double * address, double val) {
    unsigned long long int * address_as_ull = (unsigned long long int *) address;
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
                        __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
}
#endif
#endif
