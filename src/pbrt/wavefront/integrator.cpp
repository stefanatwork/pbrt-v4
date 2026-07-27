// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/wavefront/integrator.h>

#include <pbrt/base/medium.h>
#include <pbrt/cameras.h>
#include <pbrt/film.h>
#include <pbrt/filters.h>
#ifdef PBRT_BUILD_GPU_RENDERER
#include <pbrt/gpu/optix/aggregate.h>
#include <pbrt/gpu/memory.h>
#endif  // PBRT_BUILD_GPU_RENDERER
#ifdef PBRT_BUILD_SYCL_BACKEND
#include <pbrt/gpu/sycl/aggregate.h>
#endif
#include <pbrt/lights.h>
#include <pbrt/lightsamplers.h>
#include <pbrt/util/color.h>
#include <pbrt/util/colorspace.h>
#include <pbrt/util/display.h>
#include <pbrt/util/file.h>
#include <pbrt/util/gui.h>
#include <pbrt/util/image.h>
#include <pbrt/util/log.h>
#include <pbrt/util/print.h>
#include <pbrt/util/progressreporter.h>
#include <pbrt/util/pstd.h>
#include <pbrt/util/spectrum.h>
#include <pbrt/util/stats.h>
#include <pbrt/util/string.h>
#include <pbrt/util/taggedptr.h>
#include <pbrt/wavefront/aggregate.h>

#include <atomic>
#include <cstring>
#include <iostream>
#include <map>

#ifdef PBRT_BUILD_GPU_RENDERER
#include <cuda.h>
#include <cuda_runtime.h>
#endif  // PBRT_BUILD_GPU_RENDERER

namespace pbrt {

STAT_MEMORY_COUNTER("Memory/Wavefront integrator pixel state", pathIntegratorBytes);

static void updateMaterialNeeds(
    Material m, pstd::array<bool, Material::NumTags()> *haveBasicEvalMaterial,
    pstd::array<bool, Material::NumTags()> *haveUniversalEvalMaterial,
    bool *haveSubsurface, bool *haveMedia) {
    *haveMedia |= (m == nullptr);  // interface material
    if (!m)
        return;

    if (MixMaterial *mix = m.CastOrNullptr<MixMaterial>(); mix) {
        // This is a somewhat odd place for this check, but it's convenient...
        if (!m.CanEvaluateTextures(BasicTextureEvaluator()))
            ErrorExit("\"mix\" material has a texture that can't be evaluated with the "
                      "BasicTextureEvaluator, which is all that is currently supported "
                      "int the wavefront renderer--sorry! %s",
                      *mix);

        updateMaterialNeeds(mix->GetMaterial(0), haveBasicEvalMaterial,
                            haveUniversalEvalMaterial, haveSubsurface, haveMedia);
        updateMaterialNeeds(mix->GetMaterial(1), haveBasicEvalMaterial,
                            haveUniversalEvalMaterial, haveSubsurface, haveMedia);
        return;
    }

    *haveSubsurface |= m.HasSubsurfaceScattering();

    FloatTexture displace = m.GetDisplacement();
    if (m.CanEvaluateTextures(BasicTextureEvaluator()) &&
        (!displace || BasicTextureEvaluator().CanEvaluate({displace}, {})))
        (*haveBasicEvalMaterial)[m.Tag()] = true;
    else
        (*haveUniversalEvalMaterial)[m.Tag()] = true;
}

WavefrontPathIntegrator::WavefrontPathIntegrator(
    pstd::pmr::memory_resource *memoryResource, BasicScene &scene)
    : memoryResource(memoryResource), exitCopyThread(new std::atomic<bool>(false)) {
    ThreadLocal<Allocator> threadAllocators(
        [memoryResource]() { return Allocator(memoryResource); });

    Allocator alloc = threadAllocators.Get();

    // Allocate all of the data structures that represent the scene...
    std::map<std::string, Medium> media = scene.CreateMedia();

    // "haveMedia" is a bit of a misnomer in that determines both whether
    // queues are allocated for the medium sampling kernels and they are
    // launched as well as whether the ray marching shadow ray kernel is
    // launched... Thus, it will be true if there actually are no media,
    // but some "interface" materials are present in the scene.
    haveMedia = false;
    // Check the shapes and instance definitions...
    for (const auto &shape : scene.shapes)
        if (!shape.insideMedium.empty() || !shape.outsideMedium.empty())
            haveMedia = true;
    for (const auto &shape : scene.animatedShapes)
        if (!shape.insideMedium.empty() || !shape.outsideMedium.empty())
            haveMedia = true;
    for (const auto &instanceDefinition : scene.instanceDefinitions) {
        for (const auto &shape : instanceDefinition.second->shapes)
            if (!shape.insideMedium.empty() || !shape.outsideMedium.empty())
                haveMedia = true;
        for (const auto &shape : instanceDefinition.second->animatedShapes)
            if (!shape.insideMedium.empty() || !shape.outsideMedium.empty())
                haveMedia = true;
    }

    // Textures
    LOG_VERBOSE("Starting to create textures");
    NamedTextures textures = scene.CreateTextures();
    LOG_VERBOSE("Done creating textures");

    LOG_VERBOSE("Starting to create lights");
    pstd::vector<Light> allLights;
    std::map<int, pstd::vector<Light> *> shapeIndexToAreaLights;

    infiniteLights = alloc.new_object<pstd::vector<Light>>(alloc);

    for (Light l : scene.CreateLights(textures, &shapeIndexToAreaLights)) {
        if (l.Is<UniformInfiniteLight>() || l.Is<ImageInfiniteLight>() ||
            l.Is<PortalImageInfiniteLight>())
            infiniteLights->push_back(l);

        allLights.push_back(l);
    }
    allSceneLightsInfinite =
        !allLights.empty() && allLights.size() == infiniteLights->size();
    allUniformInfiniteLights =
        !infiniteLights->empty() &&
        std::all_of(infiniteLights->begin(), infiniteLights->end(),
                    [](Light l) { return l.Is<UniformInfiniteLight>(); });
    oneImageInfiniteLight =
        allLights.size() == 1 && infiniteLights->size() == 1 &&
        (*infiniteLights)[0].Is<ImageInfiniteLight>();
    onePortalImageInfiniteLight =
        allLights.size() == 1 && infiniteLights->size() == 1 &&
        (*infiniteLights)[0].Is<PortalImageInfiniteLight>();
    LOG_VERBOSE("Done creating lights");

    LOG_VERBOSE("Starting to create materials");
    std::map<std::string, pbrt::Material> namedMaterials;
    std::vector<pbrt::Material> materials;
    scene.CreateMaterials(textures, &namedMaterials, &materials);

    haveBasicEvalMaterial.fill(false);
    haveUniversalEvalMaterial.fill(false);
    haveSubsurface = false;
    for (Material m : materials)
        updateMaterialNeeds(m, &haveBasicEvalMaterial, &haveUniversalEvalMaterial,
                            &haveSubsurface, &haveMedia);
    for (const auto &m : namedMaterials)
        updateMaterialNeeds(m.second, &haveBasicEvalMaterial, &haveUniversalEvalMaterial,
                            &haveSubsurface, &haveMedia);
    LOG_VERBOSE("Finished creating materials");

    // Retrieve these here so that the CPU isn't writing to managed memory
    // concurrently with the OptiX acceleration-structure construction work
    // that follows. (Verbotten on Windows.)
    camera = scene.GetCamera();
    film = camera.GetFilm();
    filter = film.GetFilter();
    sampler = scene.GetSampler();

    if (Options->useGPU) {
        if (Options->gpuBackend == GPUBackend::OptiX) {
#ifdef PBRT_BUILD_GPU_RENDERER
            CUDATrackedMemoryResource *mr =
                dynamic_cast<CUDATrackedMemoryResource *>(memoryResource);
            CHECK(mr);
            aggregate = new OptiXAggregate(scene, mr, textures, shapeIndexToAreaLights, media,
                                           namedMaterials, materials);
#else
            LOG_FATAL("OptiX backend requested but this build does not include CUDA/OptiX.");
#endif
        } else if (Options->gpuBackend == GPUBackend::SYCL) {
#ifdef PBRT_BUILD_SYCL_BACKEND
            aggregate = new SyclAggregate(scene, textures, shapeIndexToAreaLights, media,
                                          namedMaterials, materials);
#else
            LOG_FATAL("SYCL backend requested but this build does not include SYCL support.");
#endif
        } else {
            LOG_FATAL("Unknown GPU backend");
        }
    } else
        aggregate = new CPUAggregate(scene, textures, shapeIndexToAreaLights, media,
                                     namedMaterials, materials);

    // Preprocess the light sources
    for (Light light : allLights)
        light.Preprocess(aggregate->Bounds());

    bool haveLights = !allLights.empty();
    for (const auto &m : media)
        haveLights |= m.second.IsEmissive();
    if (!haveLights)
        ErrorExit("No light sources specified");

    LOG_VERBOSE("Starting to create light sampler");
    std::string lightSamplerName =
        scene.integrator.parameters.GetOneString("lightsampler", "bvh");
    if (allLights.size() == 1)
        lightSamplerName = "uniform";
    lightSampler = LightSampler::Create(lightSamplerName, allLights, alloc);
    uniformLightSampler = lightSampler.Is<UniformLightSampler>() && !allLights.empty();
    powerLightSampler = lightSampler.Is<PowerLightSampler>() && !allLights.empty();
    bvhOrExhaustiveLightSampler =
        (lightSampler.Is<BVHLightSampler>() || lightSampler.Is<ExhaustiveLightSampler>()) &&
        !infiniteLights->empty();
    if (uniformLightSampler)
        uniformLightChoicePDF = 1.f / allLights.size();
    if (bvhOrExhaustiveLightSampler) {
        Float nInfinite = Float(infiniteLights->size());
        Float hasBoundedGroup = allLights.size() > infiniteLights->size() ? 1.f : 0.f;
        bvhOrExhaustiveInfiniteChoicePDF = 1.f / (nInfinite + hasBoundedGroup);
    }
    if (allSceneLightsInfinite || powerLightSampler) {
        infiniteLightChoicePMF = alloc.new_object<pstd::vector<Float>>(alloc);
        infiniteLightChoicePMF->reserve(infiniteLights->size());
        for (const Light &light : *infiniteLights)
            infiniteLightChoicePMF->push_back(lightSampler.PMF(light));
    }
    LOG_VERBOSE("Finished creating light sampler");

    if (scene.integrator.name != "path" && scene.integrator.name != "volpath")
        Warning(&scene.integrator.loc,
                "Ignoring specified integrator \"%s\": the wavefront integrator "
                "always uses a \"volpath\" integrator.",
                scene.integrator.name);

    // Integrator parameters
    regularize = scene.integrator.parameters.GetOneBool("regularize", false);
    maxDepth = scene.integrator.parameters.GetOneInt("maxdepth", 5);

    initializeVisibleSurface = film.UsesVisibleSurface();
    samplesPerPixel = sampler.SamplesPerPixel();

    // Warn about unsupported stuff...
    if (Options->forceDiffuse)
        ErrorExit("The wavefront integrator does not support --force-diffuse.");
    if (Options->writePartialImages)
        Warning("The wavefront integrator does not support --write-partial-images.");
    if (Options->recordPixelStatistics)
        ErrorExit("The wavefront integrator does not support --pixelstats.");
    if (!Options->mseReferenceImage.empty())
        ErrorExit("The wavefront integrator does not support --mse-reference-image.");
    if (!Options->mseReferenceOutput.empty())
        ErrorExit("The wavefront integrator does not support --mse-reference-out.");

        ///////////////////////////////////////////////////////////////////////////
        // Allocate storage for all of the queues/buffers...

#ifdef PBRT_BUILD_GPU_RENDERER
    size_t startSize = 0;
    if (UsingOptiXGPUBackend()) {
        CUDATrackedMemoryResource *mr =
            dynamic_cast<CUDATrackedMemoryResource *>(memoryResource);
        CHECK(mr);
        startSize = mr->BytesAllocated();
    }
#endif  // PBRT_BUILD_GPU_RENDERER

    // Compute number of scanlines to render per pass
    Vector2i resolution = film.PixelBounds().Diagonal();
    // TODO: make this configurable. Base it on the amount of GPU memory?
    int maxSamples = 1024 * 1024;
    scanlinesPerPass = std::max(1, maxSamples / resolution.x);
    int nPasses = (resolution.y + scanlinesPerPass - 1) / scanlinesPerPass;
    scanlinesPerPass = (resolution.y + nPasses - 1) / nPasses;
    maxQueueSize = resolution.x * scanlinesPerPass;
    LOG_VERBOSE("Will render in %d passes %d scanlines per pass\n", nPasses,
                scanlinesPerPass);

    pixelSampleState = SOA<PixelSampleState>(maxQueueSize, alloc);

    rayQueues[0] = alloc.new_object<RayQueue>(maxQueueSize, alloc);
    rayQueues[1] = alloc.new_object<RayQueue>(maxQueueSize, alloc);

    shadowRayQueue = alloc.new_object<ShadowRayQueue>(maxQueueSize, alloc);

    if (haveSubsurface) {
        bssrdfEvalQueue =
            alloc.new_object<GetBSSRDFAndProbeRayQueue>(maxQueueSize, alloc);
        subsurfaceScatterQueue =
            alloc.new_object<SubsurfaceScatterQueue>(maxQueueSize, alloc);
    }

    if (infiniteLights->size())
        escapedRayQueue = alloc.new_object<EscapedRayQueue>(maxQueueSize, alloc);
    hitAreaLightQueue = alloc.new_object<HitAreaLightQueue>(maxQueueSize, alloc);

    basicEvalMaterialQueue = alloc.new_object<MaterialEvalQueue>(
        maxQueueSize, alloc,
        pstd::MakeConstSpan(&haveBasicEvalMaterial[1], haveBasicEvalMaterial.size() - 1));
    universalEvalMaterialQueue = alloc.new_object<MaterialEvalQueue>(
        maxQueueSize, alloc,
        pstd::MakeConstSpan(&haveUniversalEvalMaterial[1],
                            haveUniversalEvalMaterial.size() - 1));

    if (haveMedia) {
        mediumSampleQueue = alloc.new_object<MediumSampleQueue>(maxQueueSize, alloc);

        // TODO: in the presence of multiple PhaseFunction implementations,
        // it could be worthwhile to see which are present in the scene and
        // then initialize havePhase accordingly...
        pstd::array<bool, PhaseFunction::NumTags()> havePhase;
        havePhase.fill(true);
        mediumScatterQueue =
            alloc.new_object<MediumScatterQueue>(maxQueueSize, alloc, havePhase);
    }

    stats = alloc.new_object<Stats>(maxDepth, alloc);

#ifdef PBRT_BUILD_GPU_RENDERER
    if (UsingOptiXGPUBackend()) {
        CUDATrackedMemoryResource *mr =
            dynamic_cast<CUDATrackedMemoryResource *>(memoryResource);
        CHECK(mr);
        size_t endSize = mr->BytesAllocated();
        pathIntegratorBytes += endSize - startSize;
    }
#endif  // PBRT_BUILD_GPU_RENDERER
}

// WavefrontPathIntegrator Method Definitions
Float WavefrontPathIntegrator::Render() {
    auto *mediumSampleQueuePtr = mediumSampleQueue;
    auto *mediumScatterQueuePtr = mediumScatterQueue;
    auto *escapedRayQueuePtr = escapedRayQueue;
    auto *hitAreaLightQueuePtr = hitAreaLightQueue;
    auto *basicEvalMaterialQueuePtr = basicEvalMaterialQueue;
    auto *universalEvalMaterialQueuePtr = universalEvalMaterialQueue;
    auto *bssrdfEvalQueuePtr = bssrdfEvalQueue;
    auto *subsurfaceScatterQueuePtr = subsurfaceScatterQueue;
    int samplesPerPixelLocal = samplesPerPixel;

    Bounds2i pixelBounds = film.PixelBounds();
    Vector2i resolution = pixelBounds.Diagonal();

    GUI *gui = nullptr;
    // FIXME: camera animation; whatever...
    Transform renderFromCamera =
        camera.GetCameraTransform().RenderFromCamera().startTransform;
    Transform cameraFromRender = Inverse(renderFromCamera);
    Transform cameraFromWorld =
        camera.GetCameraTransform().CameraFromWorld(camera.SampleTime(0.f));
    if (Options->interactive) {
        if (!Options->displayServer.empty())
            ErrorExit(
                "--interactive and --display-server cannot be used at the same time.");
        gui = new GUI(film.GetFilename(), resolution, aggregate->Bounds());
    }

    Timer timer;
    // Prefetch allocations to GPU memory
#ifdef PBRT_BUILD_GPU_RENDERER
    if (UsingOptiXGPUBackend())
        PrefetchGPUAllocations();
#endif  // PBRT_BUILD_GPU_RENDERER

    // Launch thread to copy image for display server, if enabled
    if (!Options->displayServer.empty())
        StartDisplayThread();

    // Loop over sample indices and evaluate pixel samples
    int firstSampleIndex = 0, lastSampleIndex = samplesPerPixel;
    // Update sample index range based on debug start, if provided
    if (!Options->debugStart.empty()) {
        std::vector<int> values = SplitStringToInts(Options->debugStart, ',');
        if (values.size() != 1 && values.size() != 2)
            ErrorExit("Expected either one or two integer values for --debugstart.");

        firstSampleIndex = values[0];
        if (values.size() == 2)
            lastSampleIndex = firstSampleIndex + values[1];
        else
            lastSampleIndex = firstSampleIndex + 1;
    }

    ProgressReporter progress(lastSampleIndex - firstSampleIndex, "Rendering",
                              Options->quiet || Options->interactive, UsingOptiXGPUBackend());
    for (int sampleIndex = firstSampleIndex; sampleIndex < lastSampleIndex || gui;
         ++sampleIndex) {
        // Attempt to work around issue #145.
#if !(defined(PBRT_IS_WINDOWS) && defined(PBRT_BUILD_GPU_RENDERER) && \
      __CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ == 1)
        CheckCallbackScope _([&]() {
            return StringPrintf("Wavefront rendering failed at sample %d. Debug with "
                                "\"--debugstart %d\"\n",
                                sampleIndex, sampleIndex);
        });
#endif

        // Keep running the outer for loop but don't take more samples if
        // the GUI is being used so that the user can move the camera, etc.
        if (sampleIndex < lastSampleIndex) {
            // Render image for sample _sampleIndex_
            LOG_VERBOSE("Starting to submit work for sample %d", sampleIndex);
            for (int y0 = pixelBounds.pMin.y; y0 < pixelBounds.pMax.y;
                 y0 += scanlinesPerPass) {
                // Generate camera rays for current scanline range
                RayQueue *cameraRayQueue = CurrentRayQueue(0);
                Do(
                   "Reset ray queue", PBRT_CPU_GPU_LAMBDA() {
                       PBRT_DBG("Starting scanlines at y0 = %d, sample %d / %d\n", y0,
                                sampleIndex, samplesPerPixelLocal);
                       cameraRayQueue->Reset();
                   });

                Transform cameraMotion;
                if (gui)
                    cameraMotion =
                        renderFromCamera * gui->GetCameraTransform() * cameraFromRender;
                GenerateCameraRays(y0, cameraMotion, sampleIndex);
                // Stats update is host-only (std::atomic not usable in SYCL device code).
                stats->cameraRays += cameraRayQueue->Size();

                // Trace rays and estimate radiance up to maximum ray depth
                for (int wavefrontDepth = 0; true; ++wavefrontDepth) {
                    // Reset queues before tracing rays
                    RayQueue *nextQueue = NextRayQueue(wavefrontDepth);
                    Do(
                       "Reset queues before tracing rays", PBRT_CPU_GPU_LAMBDA() {
                           nextQueue->Reset();
                           // Reset queues before tracing next batch of rays
                           if (mediumSampleQueuePtr)
                               mediumSampleQueuePtr->Reset();
                           if (mediumScatterQueuePtr)
                               mediumScatterQueuePtr->Reset();

                           if (escapedRayQueuePtr)
                               escapedRayQueuePtr->Reset();
                           hitAreaLightQueuePtr->Reset();

                           basicEvalMaterialQueuePtr->Reset();
                           universalEvalMaterialQueuePtr->Reset();

                           if (bssrdfEvalQueuePtr)
                               bssrdfEvalQueuePtr->Reset();
                           if (subsurfaceScatterQueuePtr)
                               subsurfaceScatterQueuePtr->Reset();
                       });

                    // Follow active ray paths and accumulate radiance estimates
                    GenerateRaySamples(wavefrontDepth, sampleIndex);

                    // Find closest intersections along active rays
                    aggregate->IntersectClosest(
                                                maxQueueSize, CurrentRayQueue(wavefrontDepth), escapedRayQueue,
                                                hitAreaLightQueue, basicEvalMaterialQueue, universalEvalMaterialQueue,
                                                mediumSampleQueue, NextRayQueue(wavefrontDepth));

                    if (wavefrontDepth > 0) {
                        // Stats update is host-only (std::atomic not usable in device code).
                        stats->indirectRays[wavefrontDepth] +=
                            CurrentRayQueue(wavefrontDepth)->Size();
                    }

                    SampleMediumInteraction(wavefrontDepth);

                    HandleEscapedRays();

                    HandleEmissiveIntersection();

                    if (wavefrontDepth == maxDepth)
                        break;

                    EvaluateMaterialsAndBSDFs(wavefrontDepth, cameraMotion);

                    // Do immediately so that we have space for shadow rays for subsurface..
                    TraceShadowRays(wavefrontDepth);

                    SampleSubsurface(wavefrontDepth);
                }

                UpdateFilm();
            }

            // Copy updated film pixels to buffer for the display server.
            if (UsingOptiXGPUBackend() && !Options->displayServer.empty())
                UpdateDisplayRGBFromFilm(pixelBounds);

            progress.Update();
        }

        if (gui) {
            RGB *rgb = gui->MapFramebuffer();
            UpdateFramebufferFromFilm(pixelBounds, gui->exposure, rgb);
            gui->UnmapFramebuffer();

            if (gui->printCameraTransform) {
                SquareMatrix<4> cfw =
                    (Inverse(gui->GetCameraTransform()) * cameraFromWorld).GetMatrix();
                Printf("Current camera transform:\nTransform [ ");
                for (int i = 0; i < 16; ++i)
                    Printf("%f ", cfw[i % 4][i / 4]);
                Printf("]\n");
                std::fflush(stdout);
                gui->printCameraTransform = false;
            }

            DisplayState state = gui->RefreshDisplay();
            if (state == DisplayState::EXIT)
                break;
            else if (state == DisplayState::RESET) {
                sampleIndex = firstSampleIndex - 1;
                Film *filmPtr = &film;
#if PBRT_HAVE_SYCL_HEADERS
                if (Options && Options->useGPU && Options->gpuBackend == GPUBackend::SYCL) {
                    if (!SYCLIsInitialized())
                        SYCLInit();
                    auto &queue = GetSYCLQueue();
                    try {
                        queue.parallel_for(
                            pbrt_sycl::range<1>(resolution.x * resolution.y),
                            [=](pbrt_sycl::id<1> id) {
                                int i = int(id[0]);
                                int x = i % resolution.x, y = i / resolution.x;
                                filmPtr->ResetPixel(pixelBounds.pMin + Vector2i(x, y));
                            });
                        queue.wait_and_throw();
                    } catch (const std::exception &e) {
                        std::string errorMessage = StringPrintf(
                            "SYCL reset-pixels kernel dispatch failed (%s). Falling back to "
                            "CPU execution.",
                            e.what());
                        LOG_ERROR(errorMessage.c_str());
                        ParallelFor(
                            "Reset pixels", resolution.x * resolution.y,
                            PBRT_CPU_GPU_LAMBDA(int i) {
                                int x = i % resolution.x, y = i / resolution.x;
                                filmPtr->ResetPixel(pixelBounds.pMin + Vector2i(x, y));
                            });
                    }
                } else
#endif
                    ParallelFor(
                        "Reset pixels", resolution.x * resolution.y,
                        PBRT_CPU_GPU_LAMBDA(int i) {
                            int x = i % resolution.x, y = i / resolution.x;
                            filmPtr->ResetPixel(pixelBounds.pMin + Vector2i(x, y));
                        });
            }
        }

    }

    if (gui) {
        delete gui;
        gui = nullptr;
    }

    progress.Done();

#ifdef PBRT_BUILD_GPU_RENDERER
    if (Options->useGPU) {
        if (UsingOptiXGPUBackend())
            GPUWait();
        else if (Options->gpuBackend == GPUBackend::SYCL)
            SYCLWait();
    }
#endif  // PBRT_BUILD_GPU_RENDERER
    Float seconds = timer.ElapsedSeconds();

    // Shut down display server thread, if active
    StopDisplayThread();

    return seconds;
}

void WavefrontPathIntegrator::HandleEscapedRays() {
    if (!escapedRayQueue)
        return;
    auto *escapedRayQueuePtr = escapedRayQueue;
    auto *infiniteLightsPtr = infiniteLights;
    auto *infiniteLightChoicePMFPtr = infiniteLightChoicePMF;
    auto *psState = &pixelSampleState;
    bool allUniformInfiniteLightsLocal = allUniformInfiniteLights;
    bool allSceneLightsInfiniteLocal = allSceneLightsInfinite;
    bool uniformLightSamplerLocal = uniformLightSampler;
    bool powerLightSamplerLocal = powerLightSampler;
    bool bvhOrExhaustiveLightSamplerLocal = bvhOrExhaustiveLightSampler;
    Float uniformLightChoicePDFLocal = uniformLightChoicePDF;
    Float bvhOrExhaustiveInfiniteChoicePDFLocal = bvhOrExhaustiveInfiniteChoicePDF;
    bool oneImageInfiniteLightLocal = oneImageInfiniteLight;
    bool onePortalImageInfiniteLightLocal = onePortalImageInfiniteLight;
    auto syclUniformKernel = [=](int index) {
        const EscapedRayWorkItem w = (*escapedRayQueuePtr)[index];
        SampledSpectrum L(0.f);
        bool handleImageNonSpec =
            oneImageInfiniteLightLocal || allSceneLightsInfiniteLocal ||
            uniformLightSamplerLocal || powerLightSamplerLocal ||
            bvhOrExhaustiveLightSamplerLocal;
        bool handlePortalNonSpec =
            onePortalImageInfiniteLightLocal || allSceneLightsInfiniteLocal ||
            uniformLightSamplerLocal || powerLightSamplerLocal ||
            bvhOrExhaustiveLightSamplerLocal;
        // Compute contributions from UniformInfiniteLight on SYCL for all rays.
        for (const auto &light : *infiniteLightsPtr) {
            if (!light.Is<UniformInfiniteLight>())
                continue;
            SampledSpectrum Le = light.Cast<UniformInfiniteLight>()->Le(
                Ray(w.rayo, w.rayd), w.lambda);
            if (!Le)
                continue;

            // UniformInfiniteLight::PDF_Li(..., allowIncompletePDF=true) is zero, so
            // escaped-ray MIS denominator contribution is r_u for all path states.
            Float denom = w.r_u.Average();
            if ((denom > 0) && IsFinite(denom))
                L += w.beta * Le / denom;
        }
        // Compute ImageInfiniteLight contribution on SYCL for depth-0/specular rays
        // and for safe non-specular subsets.
        if (w.depth == 0 || w.specularBounce || handleImageNonSpec) {
            for (int i = 0; i < infiniteLightsPtr->size(); ++i) {
                const auto &light = (*infiniteLightsPtr)[i];
                if (!light.Is<ImageInfiniteLight>())
                    continue;
                SampledSpectrum Le = light.Cast<ImageInfiniteLight>()->Le(
                    Ray(w.rayo, w.rayd), w.lambda);
                if (!Le)
                    continue;

                Float denom = 0;
                if (w.depth == 0 || w.specularBounce) {
                    denom = w.r_u.Average();
                } else if (handleImageNonSpec) {
                    Float lightChoicePDF = 1.f;
                    if (allSceneLightsInfiniteLocal)
                        lightChoicePDF = (*infiniteLightChoicePMFPtr)[i];
                    else if (powerLightSamplerLocal)
                        lightChoicePDF = (*infiniteLightChoicePMFPtr)[i];
                    else if (uniformLightSamplerLocal)
                        lightChoicePDF = uniformLightChoicePDFLocal;
                    else if (bvhOrExhaustiveLightSamplerLocal)
                        lightChoicePDF = bvhOrExhaustiveInfiniteChoicePDFLocal;
                    const ImageInfiniteLight *imageLight = light.Cast<ImageInfiniteLight>();
                    SampledSpectrum r_l =
                        w.r_l * lightChoicePDF * imageLight->PDF_Li(w.prevIntrCtx, w.rayd, true);
                    denom = (w.r_u + r_l).Average();
                }
                if ((denom > 0) && IsFinite(denom))
                    L += w.beta * Le / denom;
            }
        }
        // Compute PortalImageInfiniteLight contribution on SYCL for depth-0/specular rays
        // and for safe non-specular subsets.
        if (w.depth == 0 || w.specularBounce || handlePortalNonSpec) {
            for (int i = 0; i < infiniteLightsPtr->size(); ++i) {
                const auto &light = (*infiniteLightsPtr)[i];
                if (!light.Is<PortalImageInfiniteLight>())
                    continue;
                const PortalImageInfiniteLight *portal =
                    light.Cast<PortalImageInfiniteLight>();
                SampledSpectrum Le = portal->Le(Ray(w.rayo, w.rayd), w.lambda);
                if (!Le)
                    continue;

                Float denom = 0;
                if (w.depth == 0 || w.specularBounce) {
                    denom = w.r_u.Average();
                } else if (handlePortalNonSpec) {
                    Float lightChoicePDF = 1.f;
                    if (allSceneLightsInfiniteLocal)
                        lightChoicePDF = (*infiniteLightChoicePMFPtr)[i];
                    else if (powerLightSamplerLocal)
                        lightChoicePDF = (*infiniteLightChoicePMFPtr)[i];
                    else if (uniformLightSamplerLocal)
                        lightChoicePDF = uniformLightChoicePDFLocal;
                    else if (bvhOrExhaustiveLightSamplerLocal)
                        lightChoicePDF = bvhOrExhaustiveInfiniteChoicePDFLocal;
                    SampledSpectrum r_l =
                        w.r_l * lightChoicePDF * portal->PDF_Li(w.prevIntrCtx, w.rayd, true);
                    denom = (w.r_u + r_l).Average();
                }
                if ((denom > 0) && IsFinite(denom))
                    L += w.beta * Le / denom;
            }
        }
        if (L) {
            L += psState->L[w.pixelIndex];
            psState->L[w.pixelIndex] = L;
        }
    };

    if (Options && Options->useGPU && Options->gpuBackend == GPUBackend::SYCL)
        SYCLParallelFor("Handle escaped rays (uniform lights)", escapedRayQueuePtr->Size(),
                        syclUniformKernel);
    if (Options && Options->useGPU && Options->gpuBackend == GPUBackend::SYCL)
        return;

    const LightSampler *lightSamplerPtr = &lightSampler;
    auto cpuKernel = [=](int index) {
        const EscapedRayWorkItem w = (*escapedRayQueuePtr)[index];
        // The SYCL kernel above already handles all-uniform scenes.
        if (allUniformInfiniteLightsLocal)
            return;

        SampledSpectrum L(0.f);
        for (const auto &light : *infiniteLightsPtr) {
            // UniformInfiniteLight contributions are handled by the SYCL kernel.
            if (light.Is<UniformInfiniteLight>())
                continue;
            // ImageInfiniteLight contributions for depth-0/specular rays and for
            // safe non-specular subsets are handled on SYCL.
            if (light.Is<ImageInfiniteLight>() &&
                ((w.depth == 0 || w.specularBounce) ||
                 oneImageInfiniteLightLocal || allSceneLightsInfiniteLocal ||
                 uniformLightSamplerLocal || powerLightSamplerLocal ||
                 bvhOrExhaustiveLightSamplerLocal))
                continue;
            // PortalImageInfiniteLight contributions for depth-0/specular rays and for
            // safe non-specular subsets are handled on SYCL.
            if (light.Is<PortalImageInfiniteLight>() &&
                ((w.depth == 0 || w.specularBounce) ||
                 onePortalImageInfiniteLightLocal || allSceneLightsInfiniteLocal ||
                 uniformLightSamplerLocal || powerLightSamplerLocal ||
                 bvhOrExhaustiveLightSamplerLocal))
                continue;
            if (SampledSpectrum Le = light.Le(Ray(w.rayo, w.rayd), w.lambda); Le) {
                if (w.depth == 0 || w.specularBounce) {
                    Float denom = w.r_u.Average();
                    if ((denom > 0) && IsFinite(denom))
                        L += w.beta * Le / denom;
                } else {
                    LightSampleContext ctx = w.prevIntrCtx;
                    Float lightChoicePDF = lightSamplerPtr->PMF(ctx, light);
                    SampledSpectrum r_l =
                        w.r_l * lightChoicePDF * light.PDF_Li(ctx, w.rayd, true);
                    Float denom = (w.r_u + r_l).Average();
                    if ((denom > 0) && IsFinite(denom))
                        L += w.beta * Le / denom;
                }
            }
        }
        if (L) {
            L += psState->L[w.pixelIndex];
            psState->L[w.pixelIndex] = L;
        }
    };

    pbrt::ParallelFor(0, escapedRayQueuePtr->Size(), cpuKernel);
}

void WavefrontPathIntegrator::HandleEmissiveIntersection() {
    auto *hitAreaLightQueuePtr = hitAreaLightQueue;
    auto *psState = &pixelSampleState;
    const LightSampler *lightSamplerPtr = &lightSampler;
    bool uniformLightSamplerLocal = uniformLightSampler;
    bool powerLightSamplerLocal = powerLightSampler;
    bool bvhOrExhaustiveLightSamplerLocal = bvhOrExhaustiveLightSampler;
    Float uniformLightChoicePDFLocal = uniformLightChoicePDF;
    auto syclKernel = [=](int index) {
        const HitAreaLightWorkItem w = (*hitAreaLightQueuePtr)[index];
        if (!w.areaLight.Is<DiffuseAreaLight>())
            return;

        const DiffuseAreaLight *diffuse = w.areaLight.Cast<DiffuseAreaLight>();
        SampledSpectrum Le = diffuse->L(w.p, w.n, w.uv, w.wo, w.lambda);
        if (!Le)
            return;

        Float denom = 0;
        if (w.depth == 0 || w.specularBounce)
            denom = w.r_u.Average();
        else {
            Float lightChoicePDF = 0;
            if (uniformLightSamplerLocal)
                lightChoicePDF = uniformLightChoicePDFLocal;
            else if (powerLightSamplerLocal)
                lightChoicePDF = lightSamplerPtr->PMF(w.areaLight);
            else if (bvhOrExhaustiveLightSamplerLocal)
                lightChoicePDF = lightSamplerPtr->PMF(w.prevIntrCtx, w.areaLight);
            else
                return;

            Vector3f wi = -w.wo;
            Float area = diffuse->SurfaceArea();
            Float absCos = AbsDot(w.n, -wi);
            Float dist2 = DistanceSquared(w.prevIntrCtx.p(), w.p);
            if (!(area > 0) || !(absCos > 0) || !(dist2 > 0) || !IsFinite(dist2))
                return;
            Float lightPDF = lightChoicePDF * dist2 / (absCos * area);
            SampledSpectrum r_l = w.r_l * lightPDF;
            denom = (w.r_u + r_l).Average();
        }
        if (!(denom > 0) || !IsFinite(denom))
            return;

        SampledSpectrum L = w.beta * Le / denom;
        L += psState->L[w.pixelIndex];
        psState->L[w.pixelIndex] = L;
    };

    if (Options && Options->useGPU && Options->gpuBackend == GPUBackend::SYCL)
        SYCLParallelFor("Handle emissive intersections (diffuse subset)",
                        hitAreaLightQueuePtr->Size(), syclKernel);

    auto cpuKernel = [=](int index) {
        const HitAreaLightWorkItem w = (*hitAreaLightQueuePtr)[index];
        if (w.areaLight.Is<DiffuseAreaLight>() &&
            (w.depth == 0 || w.specularBounce ||
             uniformLightSamplerLocal || powerLightSamplerLocal ||
             bvhOrExhaustiveLightSamplerLocal))
            return;

        SampledSpectrum Le = w.areaLight.L(w.p, w.n, w.uv, w.wo, w.lambda);
        if (!Le)
            return;

        Vector3f wi = -w.wo;
        LightSampleContext ctx = w.prevIntrCtx;
        Float lightChoicePDF = lightSampler.PMF(ctx, w.areaLight);
        Float lightPDF = lightChoicePDF * w.areaLight.PDF_Li(ctx, wi, true);

        SampledSpectrum r_u = w.r_u;
        SampledSpectrum r_l = w.r_l * lightPDF;
        Float denom = (r_u + r_l).Average();
        if (!(denom > 0) || !IsFinite(denom))
            return;

        SampledSpectrum L = w.beta * Le / denom;
        L += psState->L[w.pixelIndex];
        psState->L[w.pixelIndex] = L;
    };

    pbrt::ParallelFor(0, hitAreaLightQueuePtr->Size(), cpuKernel);
}

void WavefrontPathIntegrator::TraceShadowRays(int wavefrontDepth) {
    if (haveMedia)
        aggregate->IntersectShadowTr(maxQueueSize, shadowRayQueue, &pixelSampleState);
    else
        aggregate->IntersectShadow(maxQueueSize, shadowRayQueue, &pixelSampleState);
    // Stats update is host-only (std::atomic not usable in SYCL device code).
    stats->shadowRays[wavefrontDepth] += shadowRayQueue->Size();
    auto *shadowRayQueuePtr = shadowRayQueue;
    Do(
        "Reset shadowRayQueue", PBRT_CPU_GPU_LAMBDA() {
            shadowRayQueuePtr->Reset();
        });
}

WavefrontPathIntegrator::Stats::Stats(int maxDepth, Allocator alloc)
    : indirectRays(maxDepth + 1, alloc), shadowRays(maxDepth, alloc) {}

std::string WavefrontPathIntegrator::Stats::Print() const {
    std::string s;
    s += StringPrintf("    %-42s               %12" PRIu64 "\n", "Camera rays",
                      cameraRays);
    for (int i = 1; i < indirectRays.size(); ++i)
        s += StringPrintf("    %-42s               %12" PRIu64 "\n",
                          StringPrintf("Indirect rays, depth %-3d", i), indirectRays[i]);
    for (int i = 0; i < shadowRays.size(); ++i)
        s += StringPrintf("    %-42s               %12" PRIu64 "\n",
                          StringPrintf("Shadow rays, depth %-3d", i), shadowRays[i]);
    return s;
}

#ifdef PBRT_BUILD_GPU_RENDERER
void WavefrontPathIntegrator::PrefetchGPUAllocations() {
    int deviceIndex;
    CUDA_CHECK(cudaGetDevice(&deviceIndex));
    int hasConcurrentManagedAccess;
    CUDA_CHECK(cudaDeviceGetAttribute(&hasConcurrentManagedAccess,
                                      cudaDevAttrConcurrentManagedAccess, deviceIndex));

    // Copy all of the scene data structures over to GPU memory.  This
    // ensures that there isn't a big performance hitch for the first batch
    // of rays as that stuff is copied over on demand.
    if (hasConcurrentManagedAccess) {
        // Set things up so that we can still have read from the
        // WavefrontPathIntegrator struct on the CPU without hurting
        // performance. (This makes it possible to use the values of things
        // like WavefrontPathIntegrator::haveSubsurface to conditionally launch
        // kernels according to what's in the scene...)
    #if CUDART_VERSION >= 13000
        cudaMemLocation location = {};
        location.type = cudaMemLocationTypeDevice;
        location.id = 0; // For ReadMostly: device ID is ignored

        CUDA_CHECK(cudaMemAdvise(this, sizeof(*this), cudaMemAdviseSetReadMostly,
                                 location));
        location.id = deviceIndex;
        CUDA_CHECK(cudaMemAdvise(this, sizeof(*this), cudaMemAdviseSetPreferredLocation,
                                 location));
    #else
        CUDA_CHECK(cudaMemAdvise(this, sizeof(*this), cudaMemAdviseSetReadMostly,
                                 /* ignored argument */ 0));
        CUDA_CHECK(cudaMemAdvise(this, sizeof(*this), cudaMemAdviseSetPreferredLocation,
                                 deviceIndex));
    #endif

        // Copy all of the scene data structures over to GPU memory.  This
        // ensures that there isn't a big performance hitch for the first batch
        // of rays as that stuff is copied over on demand.
        CUDATrackedMemoryResource *mr =
            dynamic_cast<CUDATrackedMemoryResource *>(memoryResource);
        CHECK(mr);
        mr->PrefetchToGPU();
    } else {
        // TODO: on systems with basic unified memory, just launching a
        // kernel should cause everything to be copied over. Is an empty
        // kernel sufficient?
    }
}
#endif  // PBRT_BUILD_GPU_RENDERER

void WavefrontPathIntegrator::StartDisplayThread() {
    Bounds2i pixelBounds = film.PixelBounds();
    Vector2i resolution = pixelBounds.Diagonal();

#ifdef PBRT_BUILD_GPU_RENDERER
    if (UsingOptiXGPUBackend()) {
        // Allocate staging memory on the GPU to store the current WIP
        // image.
        CUDA_CHECK(cudaMalloc(&displayRGB, resolution.x * resolution.y * sizeof(RGB)));
        CUDA_CHECK(cudaMemset(displayRGB, 0, resolution.x * resolution.y * sizeof(RGB)));

        // Host-side memory for the WIP Image.  We'll just let this leak so
        // that the lambda passed to DisplayDynamic below doesn't access
        // freed memory after Render() returns...
        displayRGBHost = new RGB[resolution.x * resolution.y];

        // Note that we can't just capture |this| for the member variables
        // below because with managed memory on Windows, the CPU and GPU
        // can't be accessing the same memory concurrently...
        copyThread = new std::thread([exitCopyThread = this->exitCopyThread,
                                      displayRGBHost = this->displayRGBHost,
                                      displayRGB = this->displayRGB, resolution]() {
            GPURegisterThread("DISPLAY_SERVER_COPY_THREAD");

            // Copy back to the CPU using a separate stream so that we can
            // periodically but asynchronously pick up the latest results
            // from the GPU.
            cudaStream_t memcpyStream;
            CUDA_CHECK(cudaStreamCreate(&memcpyStream));
            GPUNameStream(memcpyStream, "DISPLAY_SERVER_COPY_STREAM");

            // Copy back to the host from the GPU buffer, without any
            // synthronization.
            while (!*exitCopyThread) {
                CUDA_CHECK(cudaMemcpyAsync(displayRGBHost, displayRGB,
                                           resolution.x * resolution.y * sizeof(RGB),
                                           cudaMemcpyDeviceToHost, memcpyStream));
                std::this_thread::sleep_for(std::chrono::milliseconds(50));

                CUDA_CHECK(cudaStreamSynchronize(memcpyStream));
            }

            // Copy one more time to get the final image before exiting.
            CUDA_CHECK(cudaMemcpy(displayRGBHost, displayRGB,
                                  resolution.x * resolution.y * sizeof(RGB),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());
        });

        // Now on the CPU side, give the display system a lambda that
        // copies values from |displayRGBHost| into its buffers used for
        // sending messages to the display program (i.e., tev).
        DisplayDynamic(
            film.GetFilename(), {resolution.x, resolution.y}, {"R", "G", "B"},
            [resolution, this](Bounds2i b, pstd::span<pstd::span<float>> displayValue) {
                int index = 0;
                for (Point2i p : b) {
                    RGB rgb = displayRGBHost[p.x + p.y * resolution.x];
                    displayValue[0][index] = rgb.r;
                    displayValue[1][index] = rgb.g;
                    displayValue[2][index] = rgb.b;
                    ++index;
                }
            });
    } else
#endif  // PBRT_BUILD_GPU_RENDERER
        DisplayDynamic(
            film.GetFilename(), Point2i(pixelBounds.Diagonal()), {"R", "G", "B"},
            [pixelBounds, this](Bounds2i b, pstd::span<pstd::span<float>> displayValue) {
                int index = 0;
                for (Point2i p : b) {
                    RGB rgb =
                        film.GetPixelRGB(pixelBounds.pMin + p, 1.f /* splat scale */);
                    for (int c = 0; c < 3; ++c)
                        displayValue[c][index] = rgb[c];
                    ++index;
                }
            });
}

void WavefrontPathIntegrator::UpdateDisplayRGBFromFilm(Bounds2i pixelBounds) {
#ifdef PBRT_BUILD_GPU_RENDERER
    Vector2i resolution = pixelBounds.Diagonal();
    BackendGPUParallelFor(
        "Update Display RGB Buffer", resolution.x * resolution.y,
        PBRT_CPU_GPU_LAMBDA(int index) {
            Point2i p(index % resolution.x, index / resolution.x);
            displayRGB[index] = film.GetPixelRGB(p + pixelBounds.pMin);
        });
#endif  //  PBRT_BUILD_GPU_RENDERER
}

void WavefrontPathIntegrator::StopDisplayThread() {
#ifdef PBRT_BUILD_GPU_RENDERER
    if (UsingOptiXGPUBackend()) {
        // Wait until rendering is all done before we start to shut down the
        // display stuff..
        if (!Options->displayServer.empty()) {
            *exitCopyThread = true;
            copyThread->join();
            delete copyThread;
            copyThread = nullptr;
        }

        // Another synchronization to make sure no kernels are running on the
        // GPU so that we can safely access unified memory from the CPU.
        GPUWait();
    } else if (Options->useGPU && Options->gpuBackend == GPUBackend::SYCL)
        SYCLWait();
#endif  // PBRT_BUILD_GPU_RENDERER
}

void WavefrontPathIntegrator::UpdateFramebufferFromFilm(Bounds2i pixelBounds,
                                                        Float exposure, RGB *rgb) {
    Vector2i resolution = pixelBounds.Diagonal();
#if PBRT_HAVE_SYCL_HEADERS
    if (Options && Options->useGPU && Options->gpuBackend == GPUBackend::SYCL) {
        if (!film.Is<RGBFilm>())
            LOG_FATAL("SYCL framebuffer-update kernel path currently supports only rgb film.");
        RGBFilm *rgbFilm = film.Cast<RGBFilm>();
        Point2i pixelBoundsMin = film.PixelBounds().pMin;
        if (!SYCLIsInitialized())
            SYCLInit();
        auto &queue = GetSYCLQueue();
        try {
            queue.parallel_for(pbrt_sycl::range<1>(resolution.x * resolution.y),
                               [=](pbrt_sycl::id<1> id) {
                                   int index = int(id[0]);
                                   Point2i p(index % resolution.x, index / resolution.x);
                                   rgb[index] =
                                       exposure * rgbFilm->GetPixelRGB(p + pixelBoundsMin);
                               });
            queue.wait_and_throw();
        } catch (const std::exception &e) {
            std::string errorMessage = StringPrintf(
                "SYCL framebuffer-update kernel dispatch failed (%s). Falling back to CPU "
                "execution.",
                e.what());
            LOG_ERROR(errorMessage.c_str());
            pbrt::ParallelFor(0, resolution.x * resolution.y, [=](int index) {
                Point2i p(index % resolution.x, index / resolution.x);
                rgb[index] =
                    exposure * rgbFilm->GetPixelRGB(p + pixelBoundsMin);
            });
        }
        return;
    }
#endif
    Film filmLocal = film;
    Point2i pixelBoundsMin = film.PixelBounds().pMin;
#if defined(PBRT_SYCL_KERNELS_ENABLED)
    pbrt::ParallelFor(0, resolution.x * resolution.y, [=](int index) {
        Point2i p(index % resolution.x, index / resolution.x);
        rgb[index] = exposure * filmLocal.GetPixelRGB(p + pixelBoundsMin);
    });
#else
    ParallelFor(
        "Update framebuffer", resolution.x * resolution.y,
        PBRT_CPU_GPU_LAMBDA(int index) {
            Point2i p(index % resolution.x, index / resolution.x);
            rgb[index] = exposure * filmLocal.GetPixelRGB(p + pixelBoundsMin);
        });
#endif
}

}  // namespace pbrt
