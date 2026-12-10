// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/gpu/sycl/memory.h>
#include <pbrt/gpu/sycl/device.h>
#include <pbrt/options.h>
#include <pbrt/util/error.h>
#include <pbrt/util/log.h>

#include <cstdlib>
#include <string>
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
    bool usedSYCLUSM = false, isShared = false;
#if PBRT_HAVE_SYCL_HEADERS
    if (SYCLIsInitialized()) {
        // Host-pinned USM is read by the GPU over PCIe (~10 GB/s on Arc B580 vs.
        // ~450 GB/s for device-resident memory), so shared USM is the default.
        static const bool forceHost = [] {
            const char *kind = getenv("PBRT_SYCL_USM_KIND");
            return kind && std::string(kind) == "host";
        }();
        isShared = !hostPinned && !forceHost;
        if (deviceReadOnly) {
#if defined(SYCL_EXT_ONEAPI_USM_DEVICE_READ_ONLY)
            pbrt_sycl::property_list properties{
                pbrt_sycl::ext::oneapi::property::usm::device_read_only{}};
            ptr = isShared ? pbrt_sycl::aligned_alloc_shared(alignment, size,
                                                             GetSYCLQueue(), properties)
                           : pbrt_sycl::aligned_alloc_host(alignment, size,
                                                           GetSYCLQueue(), properties);
#else
            static const bool warned = [] {
                Warning("SYCL device-read-only USM is unavailable; using ordinary USM.");
                return true;
            }();
            (void)warned;
            ptr = isShared ? pbrt_sycl::aligned_alloc_shared(alignment, size, GetSYCLQueue())
                           : pbrt_sycl::aligned_alloc_host(alignment, size, GetSYCLQueue());
#endif
        } else {
            ptr = isShared
                      ? pbrt_sycl::aligned_alloc_shared(alignment, size, GetSYCLQueue())
                      : pbrt_sycl::aligned_alloc_host(alignment, size, GetSYCLQueue());
        }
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
    allocations[ptr] = AllocationInfo{size, usedSYCLUSM, usedSYCLUSM && isShared};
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

void SYCLTrackedMemoryResource::PrefetchToGPU() const {
#if PBRT_HAVE_SYCL_HEADERS
    if (!SYCLIsInitialized())
        return;
    pbrt_sycl::queue &queue = GetSYCLQueue();
    std::lock_guard<std::mutex> lock(mutex);
    size_t bytes = 0;
    for (const auto &iter : allocations)
        if (iter.second.shared) {
            queue.prefetch(iter.first, iter.second.size);
            bytes += iter.second.size;
        }
    queue.wait_and_throw();
    LOG_VERBOSE("Prefetched %d bytes of SYCL shared allocations to GPU", bytes);
#endif
}

SYCLTrackedMemoryResource SYCLTrackedMemoryResource::singleton;
SYCLTrackedMemoryResource SYCLTrackedMemoryResource::hostPinnedSingleton(true);
SYCLTrackedMemoryResource SYCLTrackedMemoryResource::deviceReadOnlySingleton(false, true);

}  // namespace pbrt
