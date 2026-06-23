// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_GPU_SYCL_DEVICE_H
#define PBRT_GPU_SYCL_DEVICE_H

#include <pbrt/pbrt.h>

#include <pbrt/util/log.h>
#include <pbrt/util/parallel.h>
#include <pbrt/util/pstd.h>

#include <atomic>
#include <exception>

#if defined(PBRT_BUILD_SYCL_BACKEND) && defined(__has_include)
#if __has_include(<sycl/sycl.hpp>)
#define PBRT_HAVE_SYCL_HEADERS 1
#define PBRT_SYCL_NS sycl
#include <sycl/sycl.hpp>
#elif __has_include(<CL/sycl.hpp>)
#define PBRT_HAVE_SYCL_HEADERS 1
#define PBRT_SYCL_NS cl::sycl
#include <CL/sycl.hpp>
#else
#define PBRT_HAVE_SYCL_HEADERS 0
#endif
#else
#define PBRT_HAVE_SYCL_HEADERS 0
#endif

namespace pbrt {

#if PBRT_HAVE_SYCL_HEADERS
namespace pbrt_sycl = PBRT_SYCL_NS;
#endif

bool SYCLRuntimeAvailable();
bool SYCLIsInitialized();
void SYCLInit();
void SYCLWait();
std::string SYCLDeviceDescription();
#if PBRT_HAVE_SYCL_HEADERS
pbrt_sycl::queue &GetSYCLQueue();
#endif

template <typename F>
inline void SYCLParallelFor(const char *description, int nItems, F &&func) {
    (void)description;
#if PBRT_HAVE_SYCL_HEADERS && defined(PBRT_SYCL_KERNELS_ENABLED)
    if (nItems <= 0)
        return;
    if (!SYCLIsInitialized())
        SYCLInit();

    static std::atomic<bool> disableSYCLDispatch{false};
    if (disableSYCLDispatch.load(std::memory_order_relaxed)) {
        ParallelFor(0, nItems, std::forward<F>(func));
        return;
    }

    auto &queue = GetSYCLQueue();
    auto kernelFunc = std::forward<F>(func);
    try {
        queue.parallel_for(pbrt_sycl::range<1>(nItems), [=](pbrt_sycl::id<1> index) {
            auto f = kernelFunc;
            f(int(index[0]));
        });
        queue.wait_and_throw();
    } catch (const std::exception &e) {
        disableSYCLDispatch.store(true, std::memory_order_relaxed);
        std::string errorMessage = StringPrintf(
            "SYCL kernel dispatch failed for \"%s\" (%s). Falling back to CPU execution.",
            description ? description : "unnamed kernel", e.what());
        LOG_ERROR(errorMessage.c_str());
        ParallelFor(0, nItems, std::forward<F>(func));
    }
#else
    ParallelFor(0, nItems, std::forward<F>(func));
#endif
}

}  // namespace pbrt

#endif  // PBRT_GPU_SYCL_DEVICE_H
