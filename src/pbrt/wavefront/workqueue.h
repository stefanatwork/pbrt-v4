// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_WAVEFRONT_WORKQUEUE_H
#define PBRT_WAVEFRONT_WORKQUEUE_H

#include <pbrt/pbrt.h>

#include <pbrt/options.h>
#ifdef PBRT_BUILD_GPU_RENDERER
#include <pbrt/gpu/util.h>
#elif defined(PBRT_BUILD_SYCL_BACKEND)
#include <pbrt/gpu/sycl/device.h>
#endif  // PBRT_BUILD_GPU_RENDERER
#include <pbrt/util/parallel.h>
#include <pbrt/util/pstd.h>

#include <atomic>
#include <utility>

#ifdef __CUDACC__

#ifdef PBRT_IS_WINDOWS
#if (__CUDA_ARCH__ < 700)
#define PBRT_USE_LEGACY_CUDA_ATOMICS
#endif
#else
#if (__CUDA_ARCH__ < 600)
#define PBRT_USE_LEGACY_CUDA_ATOMICS
#endif
#endif  // PBRT_IS_WINDOWS

#ifndef PBRT_USE_LEGACY_CUDA_ATOMICS
#include <cuda/atomic>
#endif

#endif  // __CUDACC__

namespace pbrt {

// WorkQueue Definition
template <typename WorkItem>
class WorkQueue : public SOA<WorkItem> {
  public:
    // WorkQueue Public Methods
    WorkQueue() = default;
    WorkQueue(int n, Allocator alloc) : SOA<WorkItem>(n, alloc) {}
    WorkQueue &operator=(const WorkQueue &w) {
        SOA<WorkItem>::operator=(w);
#if defined(PBRT_IS_GPU_CODE) && defined(PBRT_USE_LEGACY_CUDA_ATOMICS)
        size = w.size;
#elif defined(PBRT_IS_GPU_CODE)
        size.store(w.size.load(cuda::std::memory_order_relaxed),
                   cuda::std::memory_order_relaxed);
#else
        size = w.size;
#endif
        return *this;
    }

    PBRT_CPU_GPU
    int Size() const {
#if defined(__SYCL_DEVICE_ONLY__) && PBRT_HAVE_SYCL_HEADERS
        int &sizeRef = const_cast<int &>(size);
        pbrt_sycl::atomic_ref<int, pbrt_sycl::memory_order::relaxed,
                              pbrt_sycl::memory_scope::device,
                              pbrt_sycl::access::address_space::generic_space>
            atomicSize(sizeRef);
        return atomicSize.load();
#elif defined(PBRT_IS_GPU_CODE)
#ifdef PBRT_USE_LEGACY_CUDA_ATOMICS
        return size;
#else
        return size.load(cuda::std::memory_order_relaxed);
#endif
#else
        return __atomic_load_n(&size, __ATOMIC_RELAXED);
#endif
    }
    PBRT_CPU_GPU
    void Reset() {
#if defined(__SYCL_DEVICE_ONLY__) && PBRT_HAVE_SYCL_HEADERS
        pbrt_sycl::atomic_ref<int, pbrt_sycl::memory_order::relaxed,
                              pbrt_sycl::memory_scope::device,
                              pbrt_sycl::access::address_space::generic_space>
            atomicSize(size);
        atomicSize.store(0);
#elif defined(PBRT_IS_GPU_CODE)
#ifdef PBRT_USE_LEGACY_CUDA_ATOMICS
        size = 0;
#else
        size.store(0, cuda::std::memory_order_relaxed);
#endif
#else
        __atomic_store_n(&size, 0, __ATOMIC_RELAXED);
#endif
    }

    PBRT_CPU_GPU
    int Push(WorkItem w) {
        int index = AllocateEntry();
        (*this)[index] = w;
        return index;
    }

    // Like Push(), but all converged lanes calling it must push to the same queue:
    // on SYCL devices they share a single atomic increment.
    PBRT_CPU_GPU
    int PushAggregated(WorkItem w) {
#if defined(__SYCL_DEVICE_ONLY__) && PBRT_HAVE_SYCL_HEADERS
        pbrt_sycl::atomic_ref<int, pbrt_sycl::memory_order::relaxed,
                              pbrt_sycl::memory_scope::device,
                              pbrt_sycl::access::address_space::generic_space>
            atomicSize(size);
        auto g = pbrt_sycl::ext::oneapi::experimental::this_work_item::
            get_opportunistic_group();
        int base = 0;
        if (g.leader())
            base = atomicSize.fetch_add(int(g.get_local_linear_range()));
        base = pbrt_sycl::group_broadcast(g, base, 0);
        int index = base + int(g.get_local_linear_id());
        (*this)[index] = w;
        return index;
#else
        return Push(w);
#endif
    }

  protected:
    // WorkQueue Protected Methods
    PBRT_CPU_GPU
    int AllocateEntry() {
#if defined(__SYCL_DEVICE_ONLY__) && PBRT_HAVE_SYCL_HEADERS
        pbrt_sycl::atomic_ref<int, pbrt_sycl::memory_order::relaxed,
                              pbrt_sycl::memory_scope::device,
                              pbrt_sycl::access::address_space::generic_space>
            atomicSize(size);
        return atomicSize.fetch_add(1);
#elif defined(PBRT_IS_GPU_CODE)
#ifdef PBRT_USE_LEGACY_CUDA_ATOMICS
        return atomicAdd(&size, 1);
#else
        return size.fetch_add(1, cuda::std::memory_order_relaxed);
#endif
#else
        return __atomic_fetch_add(&size, 1, __ATOMIC_RELAXED);
#endif
    }

    // AllocateBatch for reducing atomic contention: allocate multiple slots at once
    PBRT_CPU_GPU
    int AllocateBatch(int count) {
#if defined(__SYCL_DEVICE_ONLY__) && PBRT_HAVE_SYCL_HEADERS
        pbrt_sycl::atomic_ref<int, pbrt_sycl::memory_order::relaxed,
                              pbrt_sycl::memory_scope::device,
                              pbrt_sycl::access::address_space::generic_space>
            atomicSize(size);
        return atomicSize.fetch_add(count);
#elif defined(PBRT_IS_GPU_CODE)
#ifdef PBRT_USE_LEGACY_CUDA_ATOMICS
        return atomicAdd(&size, count);
#else
        return size.fetch_add(count, cuda::std::memory_order_relaxed);
#endif
#else
        return __atomic_fetch_add(&size, count, __ATOMIC_RELAXED);
#endif
    }

  private:
    // WorkQueue Private Members
#if defined(PBRT_IS_GPU_CODE)
#ifdef PBRT_USE_LEGACY_CUDA_ATOMICS
    int size = 0;
#else
    cuda::atomic<int, cuda::thread_scope_device> size{0};
#endif
#else
    int size = 0;
#endif  // PBRT_IS_GPU_CODE
};

// WorkQueue Inline Functions
template <typename F, typename WorkItem>
void ForAllQueued(const char *desc, const WorkQueue<WorkItem> *q, int maxQueued,
                  F &&func) {
    if (Options->useGPU) {
        // Launch backend-selected parallel workers to process _q_ using _func_.
#ifdef PBRT_BUILD_GPU_RENDERER
        BackendGPUParallelFor(desc, maxQueued, [=] PBRT_GPU(int index) mutable {
            if (index >= q->Size())
                return;
            func((*q)[index]);
        });
#elif defined(PBRT_BUILD_SYCL_BACKEND)
        int nQueued = q->Size();
        if (nQueued < 0 || nQueued > maxQueued) {
            LOG_ERROR("SYCL queue size out of range for \"%s\": %d (max %d); clamping.",
                      desc ? desc : "unnamed queue", nQueued, maxQueued);
            nQueued = Clamp(nQueued, 0, maxQueued);
        }
        SYCLParallelFor(desc, nQueued, [=](int index) mutable {
            func((*q)[index]);
        });
#else
        LOG_FATAL("Options->useGPU was set without PBRT_BUILD_GPU_RENDERER enabled");
#endif

    } else {
        // Process _q_ using _func_ with CPU threads
        ParallelFor(0, q->Size(), [&](int index) { func((*q)[index]); });
    }
}

// MultiWorkQueue Definition
template <typename T>
class MultiWorkQueue;

template <typename... Ts>
class MultiWorkQueue<TypePack<Ts...>> {
  public:
    // MultiWorkQueue Public Methods
    template <typename T>
    PBRT_CPU_GPU WorkQueue<T> *Get() {
        return &pstd::get<WorkQueue<T>>(queues);
    }

    MultiWorkQueue(int n, Allocator alloc, pstd::span<const bool> haveType) {
        int index = 0;
        ((*Get<Ts>() = WorkQueue<Ts>(haveType[index++] ? n : 1, alloc)), ...);
    }

    template <typename T>
    PBRT_CPU_GPU int Size() const {
        return Get<T>()->Size();
    }
    template <typename T>
    PBRT_CPU_GPU int Push(const T &value) {
        return Get<T>()->Push(value);
    }
    template <typename T>
    PBRT_CPU_GPU int PushAggregated(const T &value) {
        return Get<T>()->PushAggregated(value);
    }

    PBRT_CPU_GPU
    void Reset() { (Get<Ts>()->Reset(), ...); }

  private:
    // MultiWorkQueue Private Members
    pstd::tuple<WorkQueue<Ts>...> queues;
};

}  // namespace pbrt

#endif  // PBRT_WAVEFRONT_WORKQUEUE_H
