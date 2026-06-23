// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/gpu/sycl/memory.h>
#include <pbrt/gpu/sycl/device.h>
#include <pbrt/options.h>
#include <pbrt/util/log.h>

#include <cstdlib>
#if defined(PBRT_IS_WINDOWS)
#include <malloc.h>
#endif

namespace pbrt {

void *SYCLTrackedMemoryResource::do_allocate(size_t size, size_t alignment) {
    if (size == 0)
        return nullptr;
    if (alignment < sizeof(void *))
        alignment = sizeof(void *);

    void *ptr = nullptr;
    bool usedSYCLUSM = false;
#if PBRT_HAVE_SYCL_HEADERS
    if (SYCLIsInitialized()) {
        ptr = pbrt_sycl::aligned_alloc_shared(alignment, size, GetSYCLQueue());
        usedSYCLUSM = (ptr != nullptr);
    }
#endif

    if (!ptr && Options && Options->useGPU && Options->gpuBackend == GPUBackend::SYCL) {
        LOG_FATAL("SYCL USM allocation failed (%zu bytes, alignment %zu). Refusing host-memory "
                  "fallback in GPU mode because it causes invalid kernel memory access.",
                  size, alignment);
    }

    if (!ptr) {
#if defined(PBRT_IS_WINDOWS)
        ptr = _aligned_malloc(size, alignment);
        if (!ptr)
            throw std::bad_alloc();
#else
        if (posix_memalign(&ptr, alignment, size) != 0 || !ptr)
            throw std::bad_alloc();
#endif
    }

    std::lock_guard<std::mutex> lock(mutex);
    allocations[ptr] = AllocationInfo{size, usedSYCLUSM};
    bytesAllocated += size;
    return ptr;
}

void SYCLTrackedMemoryResource::do_deallocate(void *p, size_t size, size_t alignment) {
    if (!p)
        return;
    (void)alignment;

    bool usedSYCLUSM = false;
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto iter = allocations.find(p);
        if (iter != allocations.end()) {
            usedSYCLUSM = iter->second.syclUSM;
            bytesAllocated -= iter->second.size;
            allocations.erase(iter);
        } else if (size > 0)
            bytesAllocated -= size;
    }

#if PBRT_HAVE_SYCL_HEADERS
    if (usedSYCLUSM) {
        pbrt_sycl::free(p, GetSYCLQueue());
        return;
    }
#endif

#if defined(PBRT_IS_WINDOWS)
    _aligned_free(p);
#else
    free(p);
#endif
}

SYCLTrackedMemoryResource SYCLTrackedMemoryResource::singleton;

}  // namespace pbrt
