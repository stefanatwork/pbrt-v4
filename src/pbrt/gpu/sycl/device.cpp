// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/gpu/sycl/device.h>

#include <pbrt/options.h>
#include <pbrt/util/check.h>
#include <pbrt/util/log.h>
#include <pbrt/util/print.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace pbrt {

namespace {
struct KernelStat {
    double seconds = 0;
    int64_t launches = 0;
};
std::mutex kernelStatsMutex;
std::map<std::string, KernelStat> *kernelStats;

void PrintSYCLKernelStats() {
    std::lock_guard<std::mutex> lock(kernelStatsMutex);
    if (!kernelStats)
        return;
    std::vector<std::pair<std::string, KernelStat>> v(kernelStats->begin(),
                                                      kernelStats->end());
    std::sort(v.begin(), v.end(),
              [](auto &a, auto &b) { return a.second.seconds > b.second.seconds; });
    double total = 0;
    for (auto &e : v)
        total += e.second.seconds;
    fprintf(stderr, "\nSYCL kernel statistics (total %.3f s):\n", total);
    for (auto &e : v)
        fprintf(stderr, "  %-60s %10.3f s %6.2f%% %9lld launches\n", e.first.c_str(),
                e.second.seconds, 100 * e.second.seconds / total,
                (long long)e.second.launches);
}
}  // namespace

bool SYCLKernelStatsEnabled() {
    static const bool enabled = [] {
        const char *e = getenv("PBRT_SYCL_KERNEL_STATS");
        return e && atoi(e) != 0;
    }();
    return enabled;
}

void SYCLRecordKernelTime(const char *description, double seconds) {
    std::lock_guard<std::mutex> lock(kernelStatsMutex);
    if (!kernelStats) {
        kernelStats = new std::map<std::string, KernelStat>;
        atexit(PrintSYCLKernelStats);
    }
    KernelStat &s = (*kernelStats)[description ? description : "unnamed kernel"];
    s.seconds += seconds;
    ++s.launches;
}

#if PBRT_HAVE_SYCL_HEADERS

static bool gSYCLInitialized = false;
static std::string gSYCLDeviceDescription = "uninitialized";
static pstd::optional<pbrt_sycl::queue> gSYCLQueue;
#else
static bool gSYCLInitialized = false;
static std::string gSYCLDeviceDescription = "SYCL headers unavailable at build time";
#endif

bool SYCLRuntimeAvailable() {
#if PBRT_HAVE_SYCL_HEADERS
    return true;
#else
    return false;
#endif
}

bool SYCLIsInitialized() {
    return gSYCLInitialized;
}

void SYCLInit() {
    if (gSYCLInitialized)
        return;

#if PBRT_HAVE_SYCL_HEADERS
    try {
        std::vector<pbrt_sycl::device> devices = pbrt_sycl::device::get_devices();
        if (devices.empty())
            LOG_FATAL("SYCL backend selected but no SYCL devices were found.");

        int selected = Options && Options->gpuDevice ? *Options->gpuDevice : 0;
        if (selected < 0 || selected >= int(devices.size()))
            LOG_FATAL("SYCL device index %d is out of range [0, %d).", selected,
                      int(devices.size()));

        const pbrt_sycl::device &d = devices[selected];
        pbrt_sycl::context context(d);
        gSYCLQueue = pbrt_sycl::queue(context, d, [](pbrt_sycl::exception_list exceptions) {
            for (const auto &e : exceptions) {
                try {
                    std::rethrow_exception(e);
                } catch (const std::exception &ex) {
                    LOG_ERROR("SYCL async exception: %s", ex.what());
                }
            }
        });

        // Smoke test that queue submission works.
        int canary = 0;
        {
            pbrt_sycl::buffer<int, 1> canaryBuffer(&canary, pbrt_sycl::range<1>(1));
            gSYCLQueue->submit([&](pbrt_sycl::handler &h) {
                auto canaryAccess =
                    canaryBuffer.template get_access<pbrt_sycl::access::mode::write>(h);
                h.parallel_for(pbrt_sycl::range<1>(1),
                               [=](pbrt_sycl::id<1>) { canaryAccess[0] = 1; });
            });
            gSYCLQueue->wait_and_throw();
        }
        if (canary != 1)
            LOG_FATAL("SYCL queue smoke test failed.");

        gSYCLDeviceDescription = StringPrintf(
            "%s (%s)", d.get_info<pbrt_sycl::info::device::name>().c_str(),
            d.get_info<pbrt_sycl::info::device::vendor>().c_str());
        LOG_VERBOSE("Selected SYCL device %d: %s", selected, gSYCLDeviceDescription);
        gSYCLInitialized = true;
    } catch (const std::exception &e) {
        LOG_FATAL("SYCL initialization failed: %s", e.what());
    }
#else
    LOG_FATAL("SYCL backend selected but SYCL headers/runtime are unavailable in this build.");
#endif
}

void SYCLWait() {
    CHECK(gSYCLInitialized);
#if PBRT_HAVE_SYCL_HEADERS
    CHECK(gSYCLQueue.has_value());
    gSYCLQueue->wait_and_throw();
#endif
}

std::string SYCLDeviceDescription() {
    return gSYCLDeviceDescription;
}

#if PBRT_HAVE_SYCL_HEADERS
pbrt_sycl::queue &GetSYCLQueue() {
    CHECK(gSYCLInitialized);
    CHECK(gSYCLQueue.has_value());
    return *gSYCLQueue;
}
#endif

}  // namespace pbrt
