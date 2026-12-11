// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/pbrt.h>

#if defined(PBRT_BUILD_GPU_RENDERER) || defined(PBRT_BUILD_SYCL_BACKEND)
#include <pbrt/gpu/sycl/device.h>
#endif
#ifdef PBRT_BUILD_GPU_RENDERER
#include <pbrt/gpu/memory.h>
#include <pbrt/gpu/util.h>
#endif  // PBRT_BUILD_GPU_RENDERER
#ifdef PBRT_BUILD_SYCL_BACKEND
#include <pbrt/gpu/sycl/image.h>
#include <pbrt/gpu/sycl/memory.h>
#endif
#include <pbrt/options.h>
#include <pbrt/shapes.h>
#include <pbrt/util/check.h>
#include <pbrt/util/color.h>
#include <pbrt/util/colorspace.h>
#include <pbrt/util/display.h>
#include <pbrt/util/error.h>
#include <pbrt/util/gui.h>
#include <pbrt/util/memory.h>
#include <pbrt/util/parallel.h>
#include <pbrt/util/print.h>
#include <pbrt/util/spectrum.h>
#include <pbrt/util/stats.h>

#include <ImfThreading.h>

#include <stdlib.h>

#ifdef PBRT_EMBREE_TBB
#include <tbb/global_control.h>
#endif

#ifdef PBRT_IS_WINDOWS
#include <Windows.h>
#endif  // PBRT_IS_WINDOWS

namespace pbrt {

#ifdef PBRT_EMBREE_TBB
namespace {
class EmbreeSchedulerLifetime {
  public:
    ~EmbreeSchedulerLifetime() {
        if (!tbb::finalize(scheduler, std::nothrow))
            LOG_FATAL("Unable to shut down the Embree TBB scheduler.");
    }

  private:
    tbb::task_scheduler_handle scheduler{tbb::attach{}};
};
}  // namespace
#endif

#ifdef PBRT_IS_WINDOWS
static LONG WINAPI handleExceptions(PEXCEPTION_POINTERS info) {
    switch (info->ExceptionRecord->ExceptionCode) {
    case EXCEPTION_ACCESS_VIOLATION:
        LOG_ERROR("Access violation--terminating execution");
        break;
    case EXCEPTION_ARRAY_BOUNDS_EXCEEDED:
        LOG_ERROR("Array bounds violation--terminating execution");
        break;
    case EXCEPTION_DATATYPE_MISALIGNMENT:
        LOG_ERROR("Accessed misaligned data--terminating execution");
        break;
    case EXCEPTION_STACK_OVERFLOW:
        LOG_ERROR("Stack overflow--terminating execution");
        break;
    default:
        LOG_ERROR("Program generated exception %d--terminating execution",
                  int(info->ExceptionRecord->ExceptionCode));
    }
    return EXCEPTION_EXECUTE_HANDLER;
}
#endif  // PBRT_IS_WINDOWS

// API Function Definitions
void InitPBRT(const PBRTOptions &opt) {
#ifdef PBRT_EMBREE_TBB
    // Outlive runtime arenas and join workers before TCM can be unloaded.
    if (!opt.useGPU || opt.gpuBackend == GPUBackend::SYCL) {
        static EmbreeSchedulerLifetime schedulerLifetime;
    }
#endif
    Options = new PBRTOptions(opt);
    // API Initialization

    Imf::setGlobalThreadCount(opt.nThreads ? opt.nThreads : AvailableCores());

#if defined(PBRT_IS_WINDOWS)
    SetUnhandledExceptionFilter(handleExceptions);
#if defined(PBRT_BUILD_GPU_RENDERER)
    if (UsingOptiXGPUBackend() && Options->gpuDevice && !getenv("CUDA_VISIBLE_DEVICES")) {
        // Limit CUDA to considering only a single GPU on Windows.  pbrt
        // only uses a single GPU anyway, and if there are multiple GPUs
        // plugged in with different architectures, pbrt's use of unified
        // memory causes a performance hit.  We set this early, before CUDA
        // gets going...
        std::string env = StringPrintf("CUDA_VISIBLE_DEVICES=%d", *Options->gpuDevice);
        _putenv(env.c_str());
        // Now CUDA should only see a single device, so tell it that zero
        // is the one to use.
        *Options->gpuDevice = 0;
    }
#endif  // PBRT_BUILD_GPU_RENDERER
#endif  // PBRT_IS_WINDOWS

    if (Options->quiet)
        SuppressErrorMessages();

    InitLogging(opt.logLevel, opt.logFile, opt.logUtilization, UsingOptiXGPUBackend());

    // General \pbrt Initialization
    int nThreads = Options->nThreads != 0 ? Options->nThreads : AvailableCores();
    ParallelInit(nThreads);  // Threads must be launched before the
                             // profiler is initialized.

    if (Options->useGPU) {
#if defined(PBRT_BUILD_GPU_RENDERER) || defined(PBRT_BUILD_SYCL_BACKEND)
        if (Options->gpuBackend == GPUBackend::SYCL) {
#ifdef PBRT_BUILD_SYCL_BACKEND
            SYCLInit();
#else
            LOG_FATAL("SYCL backend requested but this build does not include SYCL support.");
#endif
        } else {
        #ifdef PBRT_BUILD_GPU_RENDERER
            CHECK_EQ(Options->gpuBackend, GPUBackend::OptiX);
            GPUInit();

            CopyOptionsToGPU();
        #else
            LOG_FATAL("OptiX backend requested but this build does not include CUDA/OptiX.");
        #endif
        }
        // Leak this so memory it allocates isn't freed
        pstd::pmr::memory_resource *gpuResource = nullptr;
        if (Options->gpuBackend == GPUBackend::SYCL) {
        #ifdef PBRT_BUILD_SYCL_BACKEND
            gpuResource = &SYCLTrackedMemoryResource::singleton;
        #else
            LOG_FATAL("SYCL backend requested but this build does not include SYCL support.");
        #endif
        } else {
        #ifdef PBRT_BUILD_GPU_RENDERER
            gpuResource = GPUTrackedMemoryResource();
        #endif
        }
        pstd::pmr::monotonic_buffer_resource *bufferResource =
            new pstd::pmr::monotonic_buffer_resource(1024 * 1024, gpuResource);
        Allocator alloc(bufferResource);
        ColorEncoding::Init(alloc);
        Spectra::Init(alloc);
        pstd::pmr::memory_resource *tableResource = bufferResource;
#ifdef PBRT_BUILD_SYCL_BACKEND
        if (Options->gpuBackend == GPUBackend::SYCL)
            tableResource = new pstd::pmr::monotonic_buffer_resource(
                1024 * 1024, &SYCLTrackedMemoryResource::deviceReadOnlySingleton);
#endif
        RGBToSpectrumTable::Init(Allocator(tableResource));

        RGBColorSpace::Init(alloc);
        Triangle::Init(alloc);
        BilinearPatch::Init(alloc);
#else
        LOG_FATAL("Options::useGPU set, but this build has neither CUDA/OptiX nor SYCL.");
#endif
    } else {
        ColorEncoding::Init(Allocator{});
        // Before RGBColorSpace::Init!
        Spectra::Init(Allocator{});
        RGBToSpectrumTable::Init(Allocator{});

        RGBColorSpace::Init(Allocator{});
        Triangle::Init({});
        BilinearPatch::Init({});
    }

    InitBufferCaches();

    if (Options->interactive) {
        GUI::Initialize();
    }

    if (!Options->displayServer.empty())
        ConnectToDisplayServer(Options->displayServer);
}

void CleanupPBRT() {
    ForEachThread(ReportThreadStats);

    if (Options->recordPixelStatistics)
        StatsWritePixelImages();

    if (Options->printStatistics) {
        PrintStats(stdout);
        ClearStats();
    }
    if (PrintCheckRare(stdout))
        ErrorExit("CHECK_RARE failures");

    if (!Options->displayServer.empty())
        DisconnectFromDisplayServer();

    // API Cleanup
    ParallelCleanup();

#ifdef PBRT_BUILD_SYCL_BACKEND
    FreeSYCLImageResources();
#endif

    ShutdownLogging();

    Options = nullptr;
}

}  // namespace pbrt
