// include/xolotl/core/memcpy_batch.hpp - a list of copies queued on a stream with one runtime call.
//
// Header-only, so the model libraries and the test programs that do not link `core` use it too.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <vector>

namespace xolotl::core {

/// cudaMemcpyBatchAsync with one attribute for all `n` copies. CUDA 12.8 and 12.9 have the call with a failure index and
/// without the const qualifiers of CUDA 13; an older runtime has none. Where the batch is missing or refused, the copies go
/// one by one when `each` is set, so the result is an error only when a copy itself cannot be queued.
inline cudaError_t memcpy_batch_call(void* const* dsts, const void* const* srcs, const size_t* lens, size_t n, bool each,
                                     cudaStream_t stream) {
    if (n == 0) return cudaSuccess;
    cudaError_t e = cudaErrorNotSupported;
#if CUDART_VERSION >= 12080
    cudaMemcpyAttributes attrs{};
    attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t attrs_from = 0;
#if CUDART_VERSION >= 13000
    e = cudaMemcpyBatchAsync(dsts, srcs, lens, n, &attrs, &attrs_from, 1, stream);
#else
    size_t failed = 0;
    e = cudaMemcpyBatchAsync(const_cast<void**>(dsts), (void**) srcs, const_cast<size_t*>(lens), n, &attrs, &attrs_from, 1, &failed, stream);
#endif
    if (e == cudaSuccess) return e;
    (void) cudaGetLastError();
#endif
    if (!each) return e;
    for (size_t i = 0; i < n; ++i)
        if ((e = cudaMemcpyAsync(dsts[i], srcs[i], lens[i], cudaMemcpyDefault, stream)) != cudaSuccess) return e;
    return cudaSuccess;
}

/// Queues dsts[i] <- srcs[i], lens[i] bytes each, on `stream` as one batched copy. A call for each copy costs the host
/// about as long as the link takes to move a layer's worth of them, which leaves the launches of the kernels behind it
/// waiting; one call for the list does not. The sources are a card's memory or page-locked host memory, the destinations a
/// card's memory or page-locked host memory (a copy out of a card on that card's own stream included). Returns false,
/// with nothing queued, when the runtime has no batched copy or refuses this one: the caller copies one by one.
inline bool memcpy_batch_async(const std::vector<void*>& dsts, const std::vector<const void*>& srcs,
                               const std::vector<size_t>& lens, cudaStream_t stream) {
    return memcpy_batch_call(dsts.data(), srcs.data(), lens.data(), dsts.size(), false, stream) == cudaSuccess;
}

/// Check the actual peer-to-main transfer before trusting the driver's peer access report.
/// Some links accept the copy but return zeros. Check both the batch and its single-copy fallback.
inline bool peer_copy_verified(int peer, cudaStream_t stream) {
    int main = 0;
    if (cudaGetDevice(&main) != cudaSuccess || cudaSetDevice(peer) != cudaSuccess) return false;
    constexpr size_t bytes = 4096;
    void *src = nullptr, *dst = nullptr;
    bool ok = cudaMalloc(&src, bytes) == cudaSuccess && cudaMemset(src, 0xa5, bytes) == cudaSuccess &&
              cudaStreamSynchronize(nullptr) == cudaSuccess;
    ok = cudaSetDevice(main) == cudaSuccess && ok && cudaMalloc(&dst, bytes) == cudaSuccess;
    unsigned char data[bytes]{};
    const auto check = [&](bool batch) {
        if (cudaMemsetAsync(dst, 0, bytes, stream) != cudaSuccess) return false;
        if (batch) {
            if (!memcpy_batch_async({dst}, {src}, {bytes}, stream)) return false;
        } else if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return false;
        }
        if (cudaMemcpyAsync(data, dst, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) return false;
        for (unsigned char b : data)
            if (b != 0xa5) return false;
        return true;
    };
    ok = ok && check(false) && check(true);
    if (dst) cudaFree(dst);
    if (src && cudaSetDevice(peer) == cudaSuccess) cudaFree(src);
    if (cudaSetDevice(main) != cudaSuccess) ok = false;
    if (!ok) (void) cudaGetLastError();
    return ok;
}

}  // namespace xolotl::core
