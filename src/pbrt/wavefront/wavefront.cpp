// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/wavefront/wavefront.h>

#if defined(PBRT_BUILD_GPU_RENDERER) || defined(PBRT_BUILD_SYCL_BACKEND)
#ifdef PBRT_BUILD_GPU_RENDERER
#include <pbrt/gpu/memory.h>
#endif
#ifdef PBRT_BUILD_SYCL_BACKEND
#include <pbrt/gpu/sycl/memory.h>
#include <pbrt/gpu/sycl/device.h>
#endif
#endif  // PBRT_BUILD_GPU_RENDERER
#include <pbrt/wavefront/integrator.h>

namespace pbrt {

void RenderWavefront(BasicScene &scene) {
    WavefrontPathIntegrator *integrator = nullptr;

#if defined(PBRT_BUILD_GPU_RENDERER) || defined(PBRT_BUILD_SYCL_BACKEND)
    if (Options->useGPU) {
        if (Options->gpuBackend == GPUBackend::SYCL) {
#ifdef PBRT_BUILD_SYCL_BACKEND
            pstd::pmr::memory_resource *memoryResource = nullptr;
#ifdef PBRT_BUILD_GPU_RENDERER
            memoryResource = GPUTrackedMemoryResource();
#else
            memoryResource = &SYCLTrackedMemoryResource::singleton;
#endif
            // Initialize SYCL before any USM allocations so that the SYCL device
            // and queue are ready for both Embree SYCL device creation and USM allocs.
            if (!SYCLIsInitialized())
                SYCLInit();
            // Allocate the WavefrontPathIntegrator itself in host-pinned USM so
            // GPU kernels can dereference it while the CPU reads its members
            // between launches without migrating the page back and forth. The
            // bulk data it points to lives in shared USM.
            Allocator syclAlloc(&SYCLTrackedMemoryResource::hostPinnedSingleton);
            integrator = syclAlloc.new_object<WavefrontPathIntegrator>(memoryResource, scene);
#else
            LOG_FATAL("SYCL backend requested but this build does not include SYCL.");
#endif
        } else {
#ifdef PBRT_BUILD_GPU_RENDERER
            CHECK_EQ(Options->gpuBackend, GPUBackend::OptiX);
#ifdef PBRT_IS_WINDOWS
            // NOTE: on Windows, where only basic unified memory is supported, the
            // WavefrontPathIntegrator itself is *not* allocated using the unified
            // memory allocator so that the CPU can access the values of its
            // members (e.g. maxDepth) concurrently while the GPU is rendering.  In
            // turn, the lambda capture for GPU kernels has to capture *this by
            // value (see the definition of PBRT_CPU_GPU_LAMBDA in pbrt/pbrt.h.).
            integrator =
                new WavefrontPathIntegrator(&CUDATrackedMemoryResource::singleton, scene);
#else
            // With more capable unified memory, the WavefrontPathIntegrator can live in
            // unified memory.  Some cudaMemAdvise calls, to come shortly, let us
            // have fast read-only access to it on the CPU.
            Allocator alloc(&CUDATrackedMemoryResource::singleton);
            integrator = alloc.new_object<WavefrontPathIntegrator>(
                &CUDATrackedMemoryResource::singleton, scene);
#endif
#else
            LOG_FATAL("OptiX backend requested but this build does not include CUDA/OptiX.");
#endif
        }
    } else
#endif  // PBRT_BUILD_GPU_RENDERER || PBRT_BUILD_SYCL_BACKEND
        integrator =
            new WavefrontPathIntegrator(pstd::pmr::get_default_resource(), scene);

    ///////////////////////////////////////////////////////////////////////////
    // Render!
    Float seconds = integrator->Render();

    LOG_VERBOSE("Total rendering time: %.3f s", seconds);

    if (Options->printStatistics) {
#ifdef PBRT_BUILD_GPU_RENDERER
        if (UsingOptiXGPUBackend())
            ReportKernelStats();
#endif  // PBRT_BUILD_GPU_RENDERER

        Printf("Wavefront integrator statistics:\n");
        Printf("%s\n", integrator->stats->Print());
    }

#ifdef PBRT_BUILD_GPU_RENDERER
    if (UsingOptiXGPUBackend()) {
        std::vector<GPULogItem> logs = ReadGPULogs();
        for (const auto &item : logs)
            Log(item.level, item.file, item.line, item.message);
    }
#endif  // PBRT_BUILD_GPU_RENDERER

    ImageMetadata metadata;
    integrator->camera.InitMetadata(&metadata);
    metadata.renderTimeSeconds = seconds;
    metadata.samplesPerPixel = integrator->sampler.SamplesPerPixel();
    integrator->film.WriteImage(metadata);
    if (Options->useGPU && Options->gpuBackend == GPUBackend::SYCL) {
        delete integrator->aggregate;
        integrator->aggregate = nullptr;
    }
}

}  // namespace pbrt
