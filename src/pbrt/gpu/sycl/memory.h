// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_GPU_SYCL_MEMORY_H
#define PBRT_GPU_SYCL_MEMORY_H

#include <pbrt/pbrt.h>
#include <pbrt/util/pstd.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

namespace pbrt {

class SYCLTrackedMemoryResource : public pstd::pmr::memory_resource {
  public:
    // Shared USM is used by default so that GPU kernels access device-resident
    // memory; PBRT_SYCL_USM_KIND=host selects host-pinned USM instead (accessed
    // over PCIe, much slower). hostPinned forces host USM for data that the CPU
    // reads frequently while rendering.
    explicit SYCLTrackedMemoryResource(bool hostPinned = false,
                                       bool deviceReadOnly = false)
        : hostPinned(hostPinned), deviceReadOnly(deviceReadOnly) {}

    void *do_allocate(size_t size, size_t alignment);
    void do_deallocate(void *p, size_t bytes, size_t alignment);

    bool do_is_equal(const pstd::pmr::memory_resource &other) const noexcept {
        return this == &other;
    }

    size_t BytesAllocated() const { return bytesAllocated; }

    // Migrates all shared allocations to GPU memory before rendering.
    void PrefetchToGPU() const;

    static SYCLTrackedMemoryResource singleton;
    static SYCLTrackedMemoryResource hostPinnedSingleton;
    static SYCLTrackedMemoryResource deviceReadOnlySingleton;

  private:
    struct AllocationInfo {
        size_t size = 0;
        bool syclUSM = false;
        bool shared = false;
    };

    bool hostPinned = false;
    bool deviceReadOnly = false;

    mutable std::mutex mutex;
    std::atomic<size_t> bytesAllocated{};
    std::unordered_map<void *, AllocationInfo> allocations;
};

}  // namespace pbrt

#endif  // PBRT_GPU_SYCL_MEMORY_H
