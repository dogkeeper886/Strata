#pragma once
#include <cuda_runtime.h>
#if !defined(__HIPCC__) && (!defined(CUDART_VERSION) || CUDART_VERSION < 11080)
enum cudaLaunchAttributeID {
    cudaLaunchAttributeClusterDimension = 1,
    cudaLaunchAttributeProgrammaticStreamSerialization = 2,
};
struct cudaLaunchAttributeClusterDim { unsigned int x, y, z; };
union cudaLaunchAttributeValue {
    cudaLaunchAttributeClusterDim clusterDim;
    int programmaticStreamSerializationAllowed;
};
struct cudaLaunchAttribute {
    cudaLaunchAttributeID id;
    cudaLaunchAttributeValue val;
};
struct cudaLaunchConfig_t {
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes;
    cudaStream_t stream;
    cudaLaunchAttribute* attrs;
    unsigned int numAttrs;
};
template <typename T>
inline cudaError_t cudaOccupancyMaxActiveClusters(int* numClusters, T, const cudaLaunchConfig_t*) {
    if (numClusters) *numClusters = 0;
    return cudaErrorNotSupported;
}
template <typename... ExpTypes, typename... ActTypes>
inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t*, void (*)(ExpTypes...), ActTypes&&...) {
    return cudaErrorNotSupported;
}
#endif
