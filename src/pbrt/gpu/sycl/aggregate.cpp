// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/gpu/sycl/aggregate.h>

#include <pbrt/util/log.h>
#include <pbrt/wavefront/aggregate.h>

namespace pbrt {

SyclAggregate::SyclAggregate(
    BasicScene &scene, NamedTextures &textures,
    const std::map<int, pstd::vector<Light> *> &shapeIndexToAreaLights,
    const std::map<std::string, Medium> &media,
    const std::map<std::string, pbrt::Material> &namedMaterials,
    const std::vector<pbrt::Material> &materials) {
    // Keep bounds functional for UI/camera framing while SYCL kernels are ported.
    cpuBoundsAggregate = std::make_unique<CPUAggregate>(
        scene, textures, shapeIndexToAreaLights, media, namedMaterials, materials);
    bounds = cpuBoundsAggregate->Bounds();

    LOG_VERBOSE("SYCL wavefront backend selected (phase 1 scaffold)");
}

SyclAggregate::~SyclAggregate() = default;

[[noreturn]] void SyclAggregate::KernelNotYetPorted(const char *kernelName) {
    LOG_FATAL(
        "SYCL backend selected, but \"%s\" is not implemented yet. "
        "This is phase 1 scaffolding; wavefront intersection kernels still need a SYCL "
        "port.",
        kernelName);
}

void SyclAggregate::IntersectClosest(int, const RayQueue *, EscapedRayQueue *,
                                     HitAreaLightQueue *, MaterialEvalQueue *,
                                     MaterialEvalQueue *, MediumSampleQueue *,
                                     RayQueue *) const {
    KernelNotYetPorted("IntersectClosest");
}

void SyclAggregate::IntersectShadow(int, ShadowRayQueue *,
                                    SOA<PixelSampleState> *) const {
    KernelNotYetPorted("IntersectShadow");
}

void SyclAggregate::IntersectShadowTr(int, ShadowRayQueue *,
                                      SOA<PixelSampleState> *) const {
    KernelNotYetPorted("IntersectShadowTr");
}

void SyclAggregate::IntersectOneRandom(int, SubsurfaceScatterQueue *) const {
    KernelNotYetPorted("IntersectOneRandom");
}

}  // namespace pbrt
