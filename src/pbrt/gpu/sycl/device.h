// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_GPU_SYCL_DEVICE_H
#define PBRT_GPU_SYCL_DEVICE_H

#include <type_traits>
#include <pbrt/pbrt.h>

#include <pbrt/util/log.h>
#include <pbrt/util/parallel.h>
#include <pbrt/util/pstd.h>

#include <exception>

#if defined(PBRT_BUILD_SYCL_BACKEND) && defined(__has_include)
#if __has_include(<sycl/sycl.hpp>)
#define PBRT_HAVE_SYCL_HEADERS 1
#define PBRT_SYCL_NS sycl
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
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

#include <chrono>

namespace pbrt {

#if PBRT_HAVE_SYCL_HEADERS
namespace pbrt_sycl = PBRT_SYCL_NS;
#endif

bool SYCLRuntimeAvailable();
bool SYCLIsInitialized();
void SYCLInit();
void SYCLWait();
std::string SYCLDeviceDescription();

// Per-kernel wall-clock statistics, enabled with PBRT_SYCL_KERNEL_STATS=1 and
// printed at exit.
bool SYCLKernelStatsEnabled();
void SYCLRecordKernelTime(const char *description, double seconds);
#if PBRT_HAVE_SYCL_HEADERS
pbrt_sycl::queue &GetSYCLQueue();
#endif

#if PBRT_HAVE_SYCL_HEADERS && defined(PBRT_SYCL_KERNELS_ENABLED)
// Kernel launch properties selecting the register file size. Large GRF (256
// registers/thread) avoids spills in the big traversal and material kernels at
// the cost of occupancy; small kernels are faster with the default.
template <bool LargeGRF>
inline auto SYCLKernelProperties() {
    namespace syclexp = pbrt_sycl::ext::oneapi::experimental;
    if constexpr (LargeGRF)
        return syclexp::properties{pbrt_sycl::ext::intel::experimental::grf_size<256>};
    else
        return syclexp::empty_properties_t{};
}
#endif

// Kernels are unnamed lambdas by default. Passing an incomplete global-namespace type
// as _Name_ gives the kernel a short mangled name (_ZTS<len><Name>), which profilers
// and ocloc dumps show as-is.
template <bool LargeGRF = false, typename Name = void, typename F>
inline void SYCLParallelFor(const char *description, int nItems, F &&func,
                            bool waitForCompletion = true) {
    (void)description;
    (void)waitForCompletion;
#if PBRT_HAVE_SYCL_HEADERS && defined(PBRT_SYCL_KERNELS_ENABLED)
    if (nItems <= 0)
        return;
    if (!SYCLIsInitialized())
        SYCLInit();

    auto &queue = GetSYCLQueue();
    auto kernelFunc = std::forward<F>(func);
    const bool statsEnabled = SYCLKernelStatsEnabled();
    const auto start = std::chrono::steady_clock::now();
    try {
        auto body = [=](pbrt_sycl::id<1> index) {
            auto f = kernelFunc;
            f(int(index[0]));
        };
        if constexpr (std::is_void_v<Name>)
            queue.parallel_for(pbrt_sycl::range<1>(nItems),
                               SYCLKernelProperties<LargeGRF>(), body);
        else
            queue.parallel_for<Name>(pbrt_sycl::range<1>(nItems),
                                     SYCLKernelProperties<LargeGRF>(), body);
        if (waitForCompletion || statsEnabled)
            queue.wait_and_throw();
        if (statsEnabled)
            SYCLRecordKernelTime(
                description,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                    .count());
    } catch (const std::exception &e) {
        fprintf(stderr, "SYCL kernel dispatch failed for '%s': %s\n",
                description ? description : "unnamed kernel", e.what());
        fflush(stderr);
        abort();
    } catch (...) {
        fprintf(stderr, "SYCL kernel dispatch failed for '%s': unknown exception\n",
                description ? description : "unnamed kernel");
        fflush(stderr);
        abort();
    }
#else
    ParallelFor(0, nItems, std::forward<F>(func));
#endif
}

// Specialization constant for the Embree feature mask.  Passing the mask as a
// specialization constant (rather than a captured runtime value) lets the JIT
// compiler statically know which BVH features are present and specialize the
// hardware RT traversal code accordingly.
#if PBRT_HAVE_SYCL_HEADERS && defined(PBRT_SYCL_KERNELS_ENABLED)
static const pbrt_sycl::specialization_id<uint32_t> syclEmbreeFeatureMask;
#endif

// Traversal kernels always use large GRF.
// Like SYCLParallelFor but sets args.feature_mask via a SYCL specialization
// constant so the JIT can generate optimised hardware RT traversal paths.
// The callable receives (int index, uint32_t featureMask).
template <typename Name = void, typename F>
inline void SYCLParallelForTraversal(const char *description, int nItems,
                                      uint32_t featureMask, F &&func) {
    (void)description;
#if PBRT_HAVE_SYCL_HEADERS && defined(PBRT_SYCL_KERNELS_ENABLED)
    if (nItems <= 0)
        return;
    if (!SYCLIsInitialized())
        SYCLInit();

    auto &queue = GetSYCLQueue();
    auto kernelFunc = std::forward<F>(func);
    const bool statsEnabled = SYCLKernelStatsEnabled();
    const auto start = std::chrono::steady_clock::now();
    constexpr int wgSize = 64;
    const int nGlobal = ((nItems + wgSize - 1) / wgSize) * wgSize;
    try {
        queue.submit([&](pbrt_sycl::handler &cgh) {
            cgh.set_specialization_constant<syclEmbreeFeatureMask>(featureMask);
            auto body = [=](pbrt_sycl::nd_item<1> item, pbrt_sycl::kernel_handler kh) {
                int index = int(item.get_global_id(0));
                if (index >= nItems) return;
                const uint32_t feats =
                    kh.get_specialization_constant<syclEmbreeFeatureMask>();
                auto f = kernelFunc;
                f(index, feats);
            };
            const auto range = pbrt_sycl::nd_range<1>(pbrt_sycl::range<1>(nGlobal),
                                                      pbrt_sycl::range<1>(wgSize));
            if constexpr (std::is_void_v<Name>)
                cgh.parallel_for(range, SYCLKernelProperties<true>(), body);
            else
                cgh.parallel_for<Name>(range, SYCLKernelProperties<true>(), body);
        });
        queue.wait_and_throw();
        if (statsEnabled)
            SYCLRecordKernelTime(
                description,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                    .count());
    } catch (const std::exception &e) {
        fprintf(stderr, "SYCL traversal kernel dispatch failed for \"%s\": %s\n",
                description ? description : "unnamed kernel", e.what());
        fflush(stderr);
        abort();
    }
#else
    ParallelFor(0, nItems, [&](int i) { func(i, uint32_t(0)); });
#endif
}

}  // namespace pbrt

#endif  // PBRT_GPU_SYCL_DEVICE_H
