// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/pbrt.h>

#include <pbrt/samplers.h>
#include <pbrt/wavefront/integrator.h>

#include <type_traits>

#ifdef interface
#undef interface
#endif  // interface

namespace pbrt {

// WavefrontPathIntegrator Sampler Methods
void WavefrontPathIntegrator::GenerateRaySamples(int wavefrontDepth, int sampleIndex) {
#if defined(PBRT_SYCL_KERNELS_ENABLED)
    if (sampler.Is<IndependentSampler>()) {
        GenerateRaySamples<IndependentSampler>(wavefrontDepth, sampleIndex);
        return;
    } else if (sampler.Is<StratifiedSampler>()) {
        GenerateRaySamples<StratifiedSampler>(wavefrontDepth, sampleIndex);
        return;
    } else if (sampler.Is<HaltonSampler>()) {
        GenerateRaySamples<HaltonSampler>(wavefrontDepth, sampleIndex);
        return;
    } else if (sampler.Is<SobolSampler>()) {
        GenerateRaySamples<SobolSampler>(wavefrontDepth, sampleIndex);
        return;
    } else if (sampler.Is<ZSobolSampler>()) {
        GenerateRaySamples<ZSobolSampler>(wavefrontDepth, sampleIndex);
        return;
    } else if (sampler.Is<PaddedSobolSampler>()) {
        GenerateRaySamples<PaddedSobolSampler>(wavefrontDepth, sampleIndex);
        return;
    } else if (sampler.Is<PMJ02BNSampler>()) {
        GenerateRaySamples<PMJ02BNSampler>(wavefrontDepth, sampleIndex);
        return;
    }
    LOG_FATAL("SYCL sample-generation kernel path currently supports only the "
              "\"independent\", \"stratified\", \"halton\", \"sobol\", \"zsobol\", "
              "\"paddedsobol\" and \"pmj02bn\" samplers.");
#else
    auto generateSamples = [=](auto sampler) {
        using ConcreteSampler = std::remove_reference_t<decltype(*sampler)>;
        if constexpr (!std::is_same_v<ConcreteSampler, MLTSampler> &&
                      !std::is_same_v<ConcreteSampler, DebugMLTSampler>)
            GenerateRaySamples<ConcreteSampler>(wavefrontDepth, sampleIndex);
    };
    sampler.DispatchCPU(generateSamples);
#endif
}

template <typename ConcreteSampler>
void WavefrontPathIntegrator::GenerateRaySamples(int wavefrontDepth, int sampleIndex) {
    // Generate description string _desc_ for ray sample generation
    std::string desc = std::string("Generate ray samples - ") + ConcreteSampler::Name();
    bool useSubsurface = haveSubsurface;
    auto *integratorSampler = sampler.Cast<ConcreteSampler>();
    auto *psState = &pixelSampleState;

    RayQueue *rayQueue = CurrentRayQueue(wavefrontDepth);
#if defined(PBRT_SYCL_KERNELS_ENABLED)
    if (Options && Options->useGPU && Options->gpuBackend == GPUBackend::SYCL) {
        int nQueued = rayQueue->Size();
        if (nQueued < 0 || nQueued > maxQueueSize) {
            LOG_ERROR("SYCL sample queue size out of range: %d (max %d); clamping.", nQueued,
                      maxQueueSize);
            nQueued = Clamp(nQueued, 0, maxQueueSize);
        }

        ConcreteSampler baseSampler = *integratorSampler;
        SYCLParallelFor(desc.c_str(), nQueued, [=](int index) {
            int depth = rayQueue->depth[index];
            int pixelIndex = rayQueue->pixelIndex[index];

            int dimension = 6 + 7 * depth;
            if (useSubsurface)
                dimension += 3 * depth;

            ConcreteSampler pixelSampler = baseSampler;
            Point2i pPixel = psState->pPixel[pixelIndex];
            pixelSampler.StartPixelSample(pPixel, sampleIndex, dimension);

            RaySamples rs;
            rs.direct.uc = pixelSampler.Get1D();
            rs.direct.u = pixelSampler.Get2D();
            rs.indirect.uc = pixelSampler.Get1D();
            rs.indirect.u = pixelSampler.Get2D();
            rs.indirect.rr = pixelSampler.Get1D();
            rs.haveSubsurface = useSubsurface;
            if (useSubsurface) {
                rs.subsurface.uc = pixelSampler.Get1D();
                rs.subsurface.u = pixelSampler.Get2D();
            }
            psState->samples[pixelIndex] = rs;
        });
        return;
    }
#endif
    ForAllQueued(
        desc.c_str(), rayQueue, maxQueueSize, PBRT_CPU_GPU_LAMBDA(const RayWorkItem w) {
            // Generate samples for ray segment at current sample index
            // Find first sample dimension
            int dimension = 6 + 7 * w.depth;
            if (useSubsurface)
                dimension += 3 * w.depth;

            // Initialize _Sampler_ for pixel, sample index, and dimension
            ConcreteSampler pixelSampler = *integratorSampler;
            Point2i pPixel = psState->pPixel[w.pixelIndex];
            pixelSampler.StartPixelSample(pPixel, sampleIndex, dimension);

            // Initialize _RaySamples_ structure with sample values
            RaySamples rs;
            rs.direct.uc = pixelSampler.Get1D();
            rs.direct.u = pixelSampler.Get2D();
            // Initialize remaining samples in _rs_
            rs.indirect.uc = pixelSampler.Get1D();
            rs.indirect.u = pixelSampler.Get2D();
            rs.indirect.rr = pixelSampler.Get1D();
            // Possibly initialize subsurface subsurface samples in _rs_
            rs.haveSubsurface = useSubsurface;
            if (useSubsurface) {
                rs.subsurface.uc = pixelSampler.Get1D();
                rs.subsurface.u = pixelSampler.Get2D();
            }

            // Store _RaySamples_ in pixel sample state
            psState->samples[w.pixelIndex] = rs;
        });
}

}  // namespace pbrt
