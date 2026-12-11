// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/pbrt.h>

#include <pbrt/film.h>
#include <pbrt/wavefront/integrator.h>

namespace pbrt {

// WavefrontPathIntegrator Film Methods
void WavefrontPathIntegrator::UpdateFilm() {
    auto *psState = &pixelSampleState;
    Film *filmPtr = &film;
    bool initVisibleSurface = initializeVisibleSurface;
    int maxQueueSizeLocal = maxQueueSize;
    Bounds2i pixelBounds = filmPtr->PixelBounds();
#if defined(PBRT_SYCL_KERNELS_ENABLED)
    if (Options && Options->useGPU && Options->gpuBackend == GPUBackend::SYCL) {
        Film filmLocal = film;
        // The next queue reset or the final SYCLWait completes this update.
        bool deferWait =
            Options->quiet && !Options->interactive && Options->displayServer.empty();

        SYCLParallelFor(
            "Update film", maxQueueSizeLocal,
            [=](int pixelIndex) {
                Point2i pPixel = psState->pPixel[pixelIndex];
                if (!InsideExclusive(pPixel, pixelBounds))
                    return;

                SampledSpectrum Lw = SampledSpectrum(psState->L[pixelIndex]) *
                                     psState->cameraRayWeight[pixelIndex];
                for (int i = 0; i < NSpectrumSamples; ++i) {
                    if (!IsFinite(Lw[i])) {
                        Lw = SampledSpectrum(0.f);
                        break;
                    }
                }

                SampledWavelengths lambda = psState->lambda[pixelIndex];
                Float filterWeight = psState->filterWeight[pixelIndex];
                if (!IsFinite(filterWeight))
                    filterWeight = 0;
                VisibleSurface visibleSurface;
                if (initVisibleSurface)
                    visibleSurface = psState->visibleSurface[pixelIndex];
                Film pixelFilm = filmLocal;
                pixelFilm.AddSample(pPixel, Lw, lambda,
                                    initVisibleSurface ? &visibleSurface : nullptr,
                                    filterWeight);
            },
            !deferWait);
        return;
    }
#endif
    ParallelFor("Update film", maxQueueSizeLocal, [=] PBRT_CPU_GPU(int64_t pixelIndex64) {
            int pixelIndex = int(pixelIndex64);
            // Check pixel against film bounds
            Point2i pPixel = psState->pPixel[pixelIndex];
            if (!InsideExclusive(pPixel, pixelBounds))
                return;

            // Compute final weighted radiance value
            SampledSpectrum Lw = SampledSpectrum(psState->L[pixelIndex]) *
                                 psState->cameraRayWeight[pixelIndex];
            for (int i = 0; i < NSpectrumSamples; ++i) {
                if (!IsFinite(Lw[i])) {
                    Lw = SampledSpectrum(0.f);
                    break;
                }
            }

            PBRT_DBG("Adding Lw %f %f %f %f at pixel (%d, %d)\n", Lw[0], Lw[1], Lw[2],
                     Lw[3], pPixel.x, pPixel.y);
            // Provide sample radiance value to film
            SampledWavelengths lambda = psState->lambda[pixelIndex];
            Float filterWeight = psState->filterWeight[pixelIndex];
            if (!IsFinite(filterWeight))
                filterWeight = 0;
            if (initVisibleSurface) {
                // Call _Film::AddSample()_ with _VisibleSurface_ for pixel sample
                VisibleSurface visibleSurface =
                    psState->visibleSurface[pixelIndex];
                filmPtr->AddSample(pPixel, Lw, lambda, &visibleSurface, filterWeight);

            } else
                filmPtr->AddSample(pPixel, Lw, lambda, nullptr, filterWeight);
        });
}

}  // namespace pbrt
