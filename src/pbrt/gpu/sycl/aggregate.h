// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_GPU_SYCL_AGGREGATE_H
#define PBRT_GPU_SYCL_AGGREGATE_H

#include <pbrt/pbrt.h>

#include <pbrt/scene.h>
#include <pbrt/wavefront/integrator.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace pbrt {

class CPUAggregate;

class SyclAggregate : public WavefrontAggregate {
  public:
    SyclAggregate(BasicScene &scene, NamedTextures &textures,
                  const std::map<int, pstd::vector<Light> *> &shapeIndexToAreaLights,
                  const std::map<std::string, Medium> &media,
                  const std::map<std::string, pbrt::Material> &namedMaterials,
                  const std::vector<pbrt::Material> &materials);
    ~SyclAggregate();

    Bounds3f Bounds() const { return bounds; }

    void IntersectClosest(int maxRays, const RayQueue *rayQueue,
                          EscapedRayQueue *escapedRayQueue,
                          HitAreaLightQueue *hitAreaLightQueue,
                          MaterialEvalQueue *basicEvalMaterialQueue,
                          MaterialEvalQueue *universalEvalMaterialQueue,
                          MediumSampleQueue *mediumSampleQueue,
                          RayQueue *nextRayQueue) const;

    void IntersectShadow(int maxRays, ShadowRayQueue *shadowRayQueue,
                         SOA<PixelSampleState> *pixelSampleState) const;

    void IntersectShadowTr(int maxRays, ShadowRayQueue *shadowRayQueue,
                           SOA<PixelSampleState> *pixelSampleState) const;

    void IntersectOneRandom(int maxRays,
                            SubsurfaceScatterQueue *subsurfaceScatterQueue) const;

  private:
    [[noreturn]] static void KernelNotYetPorted(const char *kernelName);

    std::unique_ptr<CPUAggregate> cpuBoundsAggregate;
    Bounds3f bounds;
};

}  // namespace pbrt

#endif  // PBRT_GPU_SYCL_AGGREGATE_H
