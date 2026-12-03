// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/pbrt.h>

#include <pbrt/cameras.h>
#include <pbrt/filters.h>
#include <pbrt/options.h>
#include <pbrt/samplers.h>
#include <pbrt/util/bluenoise.h>
#include <pbrt/util/parallel.h>
#include <pbrt/util/spectrum.h>
#include <pbrt/util/vecmath.h>
#include <pbrt/wavefront/integrator.h>

namespace pbrt {

// WavefrontPathIntegrator Camera Ray Methods
void WavefrontPathIntegrator::GenerateCameraRays(int y0, const Transform *movingFromCamera,
                                                 int sampleIndex) {
#if defined(PBRT_SYCL_KERNELS_ENABLED)
    if (sampler.Is<IndependentSampler>()) {
        if (!camera.Is<PerspectiveCamera>())
            LOG_FATAL("SYCL camera-ray kernel path currently supports only the "
                      "\"perspective\" camera.");
        if (camera.GetCameraTransform().RenderFromCamera().IsAnimated())
            LOG_FATAL("SYCL camera-ray kernel path currently supports only static cameras.");
        GenerateCameraRays<IndependentSampler>(y0, movingFromCamera, sampleIndex);
        return;
    } else if (sampler.Is<StratifiedSampler>()) {
        if (!camera.Is<PerspectiveCamera>())
            LOG_FATAL("SYCL camera-ray kernel path currently supports only the "
                      "\"perspective\" camera.");
        if (camera.GetCameraTransform().RenderFromCamera().IsAnimated())
            LOG_FATAL("SYCL camera-ray kernel path currently supports only static cameras.");
        GenerateCameraRays<StratifiedSampler>(y0, movingFromCamera, sampleIndex);
        return;
    } else if (sampler.Is<HaltonSampler>()) {
        if (!camera.Is<PerspectiveCamera>())
            LOG_FATAL("SYCL camera-ray kernel path currently supports only the "
                      "\"perspective\" camera.");
        if (camera.GetCameraTransform().RenderFromCamera().IsAnimated())
            LOG_FATAL("SYCL camera-ray kernel path currently supports only static cameras.");
        GenerateCameraRays<HaltonSampler>(y0, movingFromCamera, sampleIndex);
        return;
    }
    LOG_FATAL("SYCL camera-ray kernel path currently supports only the "
              "\"independent\", \"stratified\" and \"halton\" samplers.");
#else
    auto generateRays = [=](auto sampler) {
        using ConcreteSampler = std::remove_reference_t<decltype(*sampler)>;
        if constexpr (!std::is_same_v<ConcreteSampler, MLTSampler> &&
                      !std::is_same_v<ConcreteSampler, DebugMLTSampler>)
            GenerateCameraRays<ConcreteSampler>(y0, movingFromCamera, sampleIndex);
    };

    sampler.DispatchCPU(generateRays);
#endif
}

template <typename ConcreteSampler>
void WavefrontPathIntegrator::GenerateCameraRays(int y0, const Transform *movingFromCamera,
                                                 int sampleIndex) {
    auto *integratorSampler = sampler.Cast<ConcreteSampler>();
    auto *psState = &pixelSampleState;
    Filter filterLocal = filter;
    Camera cameraLocal = camera;
    Film filmLocal = film;
    bool initVisibleSurface = initializeVisibleSurface;
    bool disablePixelJitter = Options && Options->disablePixelJitter;
    bool disableWavelengthJitter = Options && Options->disableWavelengthJitter;
    int maxQueueSizeLocal = maxQueueSize;
    Bounds2i pixelBoundsLocal = film.PixelBounds();
    int xResolution = pixelBoundsLocal.pMax.x - pixelBoundsLocal.pMin.x;
    RayQueue *rayQueue = CurrentRayQueue(0);
#if defined(PBRT_SYCL_KERNELS_ENABLED)
    if (Options && Options->useGPU && Options->gpuBackend == GPUBackend::SYCL) {
        ConcreteSampler baseSampler = *integratorSampler;
        Transform movingFromCameraLocal = *movingFromCamera;
        SYCLParallelFor(
            "Generate camera rays", maxQueueSizeLocal,
            [rayQueue, psState, pixelBoundsLocal, xResolution, y0, sampleIndex, filmLocal,
             filterLocal, cameraLocal, movingFromCameraLocal, baseSampler,
             disablePixelJitter, disableWavelengthJitter,
             initVisibleSurface](int pixelIndex) {
            Point2i pPixel(pixelBoundsLocal.pMin.x + pixelIndex % xResolution,
                           y0 + pixelIndex / xResolution);
            psState->pPixel[pixelIndex] = pPixel;
            if (!InsideExclusive(pPixel, pixelBoundsLocal)) {
                psState->cameraRayWeight[pixelIndex] = SampledSpectrum(0);
                return;
            }

            ConcreteSampler pixelSampler = baseSampler;
            pixelSampler.StartPixelSample(pPixel, sampleIndex, 0);

            Float lu = pixelSampler.Get1D();
            if (disableWavelengthJitter)
                lu = 0.5f;
            SampledWavelengths lambda = filmLocal.SampleWavelengths(lu);

            CameraSample cameraSample;
            if (disablePixelJitter) {
                cameraSample.pFilm = Point2f(pPixel) + Vector2f(0.5f, 0.5f);
                cameraSample.time = 0.5f;
                cameraSample.pLens = Point2f(0.5f, 0.5f);
                cameraSample.filterWeight = 1;
            } else {
                FilterSample fs = filterLocal.Sample(pixelSampler.GetPixel2D());
                cameraSample.pFilm = Point2f(pPixel) + fs.p + Vector2f(0.5f, 0.5f);
                cameraSample.time = pixelSampler.Get1D();
                cameraSample.pLens = pixelSampler.Get2D();
                cameraSample.filterWeight = fs.weight;
            }

            pstd::optional<CameraRay> cameraRay = cameraLocal.GenerateRay(cameraSample, lambda);
            if (cameraRay)
                cameraRay->ray = movingFromCameraLocal(cameraRay->ray);

            psState->L[pixelIndex] = SampledSpectrum(0.f);
            psState->lambda[pixelIndex] = lambda;
            psState->filterWeight[pixelIndex] = cameraSample.filterWeight;
            if (initVisibleSurface)
                psState->visibleSurface[pixelIndex] = VisibleSurface();

            if (cameraRay) {
                rayQueue->PushCameraRay(cameraRay->ray, lambda, pixelIndex);
                psState->cameraRayWeight[pixelIndex] = cameraRay->weight;
            } else
                psState->cameraRayWeight[pixelIndex] = SampledSpectrum(0);
            });
        return;
    }
#endif
    Transform movingFromCameraLocal = *movingFromCamera;
    ParallelFor(
        "Generate camera rays", maxQueueSizeLocal,
        [rayQueue, psState, integratorSampler, filmLocal, y0, sampleIndex, filterLocal,
         cameraLocal, movingFromCameraLocal, disablePixelJitter, disableWavelengthJitter,
         initVisibleSurface] PBRT_CPU_GPU(int64_t pixelIndex64) {
            int pixelIndex = int(pixelIndex64);
            // Enqueue camera ray and set pixel state for sample
            // Compute pixel coordinates for _pixelIndex_
            Bounds2i pixelBounds = filmLocal.PixelBounds();
            int xResolution = pixelBounds.pMax.x - pixelBounds.pMin.x;
            Point2i pPixel(pixelBounds.pMin.x + pixelIndex % xResolution,
                           y0 + pixelIndex / xResolution);
            psState->pPixel[pixelIndex] = pPixel;

            // Test pixel coordinates against pixel bounds
            if (!InsideExclusive(pPixel, pixelBounds))
                return;

            // Initialize _Sampler_ for current pixel and sample
            ConcreteSampler pixelSampler = *integratorSampler;
            pixelSampler.StartPixelSample(pPixel, sampleIndex, 0);

            // Sample wavelengths for ray path
            Float lu = pixelSampler.Get1D();
            if (disableWavelengthJitter)
                lu = 0.5f;
            SampledWavelengths lambda = filmLocal.SampleWavelengths(lu);

            // Generate _CameraSample_ and corresponding ray
            CameraSample cameraSample;
            if (disablePixelJitter) {
                cameraSample.pFilm = Point2f(pPixel) + Vector2f(0.5f, 0.5f);
                cameraSample.time = 0.5f;
                cameraSample.pLens = Point2f(0.5f, 0.5f);
                cameraSample.filterWeight = 1;
            } else {
                FilterSample fs = filterLocal.Sample(pixelSampler.GetPixel2D());
                cameraSample.pFilm = Point2f(pPixel) + fs.p + Vector2f(0.5f, 0.5f);
                cameraSample.time = pixelSampler.Get1D();
                cameraSample.pLens = pixelSampler.Get2D();
                cameraSample.filterWeight = fs.weight;
            }
            pstd::optional<CameraRay> cameraRay =
                cameraLocal.GenerateRay(cameraSample, lambda);
            if (cameraRay)
                cameraRay->ray = movingFromCameraLocal(cameraRay->ray);

            // Initialize remainder of _PixelSampleState_ for ray
            psState->L[pixelIndex] = SampledSpectrum(0.f);
            psState->lambda[pixelIndex] = lambda;
            psState->filterWeight[pixelIndex] = cameraSample.filterWeight;
            if (initVisibleSurface)
                psState->visibleSurface[pixelIndex] = VisibleSurface();

            // Enqueue camera ray for intersection tests
            if (cameraRay) {
                rayQueue->PushCameraRay(cameraRay->ray, lambda, pixelIndex);
                psState->cameraRayWeight[pixelIndex] = cameraRay->weight;
            } else
                psState->cameraRayWeight[pixelIndex] = SampledSpectrum(0);
        });
}

}  // namespace pbrt
