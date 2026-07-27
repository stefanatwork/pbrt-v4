// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/gpu/sycl/aggregate.h>

#include <pbrt/cpu/aggregates.h>
#include <pbrt/cpu/embree.h>
#include <pbrt/gpu/sycl/device.h>
#include <pbrt/lights.h>
#include <pbrt/materials.h>
#include <pbrt/scene.h>
#include <pbrt/textures.h>
#include <pbrt/util/error.h>
#include <pbrt/util/file.h>
#include <pbrt/util/log.h>
#include <pbrt/util/mesh.h>
#include <pbrt/util/parallel.h>
#include <pbrt/util/pstd.h>
#include <pbrt/util/stats.h>
#include <pbrt/wavefront/aggregate.h>
#include <pbrt/wavefront/intersect.h>

#include <embree4/rtcore.h>

namespace pbrt {

SyclAggregate::SyclAggregate(
    BasicScene &scene, NamedTextures &textures,
    const std::map<int, pstd::vector<Light> *> &shapeIndexToAreaLights,
    const std::map<std::string, Medium> &media,
    const std::map<std::string, pbrt::Material> &namedMaterials,
    const std::vector<pbrt::Material> &materials) {
    aggregate = scene.CreateAggregate(textures, shapeIndexToAreaLights, media, namedMaterials,
                                      materials);
    bounds = aggregate ? aggregate.Bounds() : Bounds3f();

    if (aggregate && !aggregate.Is<EmbreeAggregate>())
        LOG_FATAL("SYCL backend expected an Embree top-level accelerator but got \"%s\".",
                  aggregate.ToString());

    LOG_VERBOSE("SYCL wavefront backend selected (aggregate kernels mirrored from CPU path)");
}

SyclAggregate::~SyclAggregate() = default;

void SyclAggregate::IntersectClosest(int maxRays, const RayQueue *rayQueue,
                                     EscapedRayQueue *escapedRayQueue,
                                     HitAreaLightQueue *hitAreaLightQueue,
                                     MaterialEvalQueue *basicEvalMaterialQueue,
                                     MaterialEvalQueue *universalEvalMaterialQueue,
                                     MediumSampleQueue *mediumSampleQueue,
                                     RayQueue *nextRayQueue) const {
    Primitive aggregate = this->aggregate;
#if defined(PBRT_SYCL_KERNELS_ENABLED) && PBRT_HAVE_SYCL_HEADERS
    if (aggregate && aggregate.Is<EmbreeAggregate>()) {
        const EmbreeAggregate *embree = aggregate.Cast<EmbreeAggregate>();
        if (embree->HasSYCLGPUTraversal()) {
            int nRays = rayQueue->Size();
            auto &queue = GetSYCLQueue();
            RTCTraversable traversable = embree->GetSYCLTraversable();
            RTCFeatureFlags featureMask = embree->GetSYCLFeatureMask();
            const SyclGPUHitInfo *gpuHitInfo = embree->GetGPUHitInfoTable();
            int gpuHitInfoSize = embree->GetGPUHitInfoTableSize();

            // Allocate per-ray Embree hit results in USM so the hit-processing
            // kernel can run on the GPU without re-traversing the CPU BVH.
            RTCRayHit *rayHits = pbrt_sycl::malloc_shared<RTCRayHit>(nRays, queue);
            // needsCPUHit flags rays whose hit requires CPU-side processing
            // (non-triangle primitives: spheres, bilinear patches, etc.)
            int *needsCPUHit = pbrt_sycl::malloc_shared<int>(nRays, queue);
            Float *candidateTMax = pbrt_sycl::malloc_shared<Float>(nRays, queue);
            unsigned int *fallbackGeomID =
                pbrt_sycl::malloc_shared<unsigned int>(nRays, queue);
            ShapeIntersection *userHits =
                pbrt_sycl::malloc_shared<ShapeIntersection>(nRays, queue);
            int *userHitValid = pbrt_sycl::malloc_shared<int>(nRays, queue);
            if (!rayHits || !needsCPUHit || !candidateTMax || !fallbackGeomID ||
                !userHits || !userHitValid)
                LOG_FATAL("Unable to allocate SYCL shared buffers for closest-hit traversal.");
            embree->SetSYCLUserHitBuffers(userHits, userHitValid, nRays);

            // Phase 1 (GPU): Embree SYCL traversal.
            SYCLParallelFor("SYCL IntersectClosest Traversal", nRays, [=](int index) {
                const RayWorkItem r = (*rayQueue)[index];
                userHitValid[index] = 0;

                RTCRayHit &rayhit = rayHits[index];
                rayhit.ray.org_x = r.ray.o.x;
                rayhit.ray.org_y = r.ray.o.y;
                rayhit.ray.org_z = r.ray.o.z;
                rayhit.ray.dir_x = r.ray.d.x;
                rayhit.ray.dir_y = r.ray.d.y;
                rayhit.ray.dir_z = r.ray.d.z;
                rayhit.ray.tnear = 0.f;
                rayhit.ray.tfar = Infinity;
                rayhit.ray.mask = 0xFFFFFFFF;
                rayhit.ray.flags = 0;
                rayhit.ray.time = r.ray.time;
                rayhit.ray.id = index;
                rayhit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
                rayhit.hit.primID = RTC_INVALID_GEOMETRY_ID;
                rayhit.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;

                RTCIntersectArguments args;
                rtcInitIntersectArguments(&args);
                args.feature_mask = featureMask;
                rtcTraversableIntersect1(traversable, &rayhit, &args);

                if (rayhit.hit.geomID == RTC_INVALID_GEOMETRY_ID) {
                    EnqueueWorkAfterMiss(r, mediumSampleQueue, escapedRayQueue);
                    needsCPUHit[index] = 0;
                    candidateTMax[index] = Infinity;
                    fallbackGeomID[index] = RTC_INVALID_GEOMETRY_ID;
                    return;
                }

                // Phase 2 (GPU): reconstruct SurfaceInteraction for native
                // triangle hits directly from Embree hit data.
                bool handled = false;
                if (gpuHitInfo &&
                    (int)rayhit.hit.geomID < gpuHitInfoSize &&
                    gpuHitInfo[rayhit.hit.geomID].type ==
                        SyclGPUHitInfo::Type::NativeTriangle) {
                    const SyclGPUHitInfo &hi = gpuHitInfo[rayhit.hit.geomID];
                    if (hi.triMesh) {
                        float b1 = rayhit.hit.u, b2 = rayhit.hit.v;
                        float b0 = 1.f - b1 - b2;
                        TriangleIntersection ti{b0, b1, b2, rayhit.ray.tfar};
                        SurfaceInteraction intr =
                            Triangle::InteractionFromIntersection(
                                hi.triMesh, hi.triIndex, ti, r.ray.time,
                                -r.ray.d);
                        intr.material = hi.material;
                        intr.areaLight = hi.areaLight;
                        if (hi.hasMediumTransition)
                            intr.mediumInterface = &hi.mediumInterface;
                        EnqueueWorkAfterIntersection(
                            r, r.ray.medium, rayhit.ray.tfar, intr,
                            mediumSampleQueue, nextRayQueue, hitAreaLightQueue,
                            basicEvalMaterialQueue, universalEvalMaterialQueue);
                        handled = true;
                    }
                }

                if (!handled) {
                    if (userHitValid[index]) {
                        const ShapeIntersection &si = userHits[index];
                        EnqueueWorkAfterIntersection(
                            r, r.ray.medium, si.tHit, si.intr, mediumSampleQueue,
                            nextRayQueue, hitAreaLightQueue, basicEvalMaterialQueue,
                            universalEvalMaterialQueue);
                        handled = true;
                    }
                }

                if (!handled) {
                    // Non-triangle primitive: finish on CPU using the exact
                    // Embree-hit primitive, avoiding full BVH re-traversal.
                    needsCPUHit[index] = 1;
                    fallbackGeomID[index] = rayhit.hit.geomID;
                    candidateTMax[index] =
                        Float(rayhit.ray.tfar) * (1 + 1e-4f) + 1e-6f;
                } else {
                    needsCPUHit[index] = 0;
                    candidateTMax[index] = Infinity;
                    fallbackGeomID[index] = RTC_INVALID_GEOMETRY_ID;
                }
            });

            // Phase 3 (GPU): handle user-geometry results produced by
            // RTCIntersectFunction callbacks during traversal.
            SYCLParallelFor("SYCL IntersectClosest UserGeometry", nRays, [=](int index) {
                if (!needsCPUHit[index])
                    return;

                const RayWorkItem r = (*rayQueue)[index];
                if (userHitValid[index]) {
                    const ShapeIntersection &si = userHits[index];
                    EnqueueWorkAfterIntersection(
                        r, r.ray.medium, si.tHit, si.intr, mediumSampleQueue,
                        nextRayQueue, hitAreaLightQueue, basicEvalMaterialQueue,
                        universalEvalMaterialQueue);
                    needsCPUHit[index] = 0;
                    return;
                }

                if (fallbackGeomID[index] == RTC_INVALID_GEOMETRY_ID) {
                    EnqueueWorkAfterMiss(r, mediumSampleQueue, escapedRayQueue);
                    needsCPUHit[index] = 0;
                }
            });

            // Safety net: keep a minimal CPU fallback for any unresolved hits.
            ParallelFor(0, nRays, [=](int index) {
                if (!needsCPUHit[index])
                    return;

                const RayWorkItem r = (*rayQueue)[index];
                pstd::optional<ShapeIntersection> si;
                if (fallbackGeomID[index] != RTC_INVALID_GEOMETRY_ID) {
                    if (const Primitive *prim =
                            embree->GetPrimitiveForGeomID(fallbackGeomID[index]))
                        si = prim->Intersect(r.ray, candidateTMax[index]);
                }
                if (!si)
                    si = aggregate.Intersect(r.ray, candidateTMax[index]);
                if (!si)
                    EnqueueWorkAfterMiss(r, mediumSampleQueue, escapedRayQueue);
                else
                    EnqueueWorkAfterIntersection(
                        r, r.ray.medium, si->tHit, si->intr, mediumSampleQueue,
                        nextRayQueue, hitAreaLightQueue, basicEvalMaterialQueue,
                        universalEvalMaterialQueue);
            });

            pbrt_sycl::free(rayHits, queue);
            pbrt_sycl::free(needsCPUHit, queue);
            pbrt_sycl::free(candidateTMax, queue);
            pbrt_sycl::free(fallbackGeomID, queue);
            embree->ClearSYCLUserHitBuffers();
            pbrt_sycl::free(userHits, queue);
            pbrt_sycl::free(userHitValid, queue);
            return;
        }
    }
#endif
    ParallelFor(0, rayQueue->Size(), [=](int index) {
        const RayWorkItem r = (*rayQueue)[index];
        if (!aggregate) {
            EnqueueWorkAfterMiss(r, mediumSampleQueue, escapedRayQueue);
            return;
        }
        pstd::optional<ShapeIntersection> si = aggregate.Intersect(r.ray);
        if (!si)
            EnqueueWorkAfterMiss(r, mediumSampleQueue, escapedRayQueue);
        else
            EnqueueWorkAfterIntersection(
                r, r.ray.medium, si->tHit, si->intr, mediumSampleQueue, nextRayQueue,
                hitAreaLightQueue, basicEvalMaterialQueue, universalEvalMaterialQueue);
    });
}

void SyclAggregate::IntersectShadow(int maxRays, ShadowRayQueue *shadowRayQueue,
                                    SOA<PixelSampleState> *pixelSampleState) const {
    Primitive aggregate = this->aggregate;
#if defined(PBRT_SYCL_KERNELS_ENABLED)
    if (aggregate && aggregate.Is<EmbreeAggregate>()) {
        const EmbreeAggregate *embree = aggregate.Cast<EmbreeAggregate>();
        if (embree->HasSYCLGPUTraversal()) {
            RTCTraversable traversable = embree->GetSYCLTraversable();
            RTCFeatureFlags featureMask = embree->GetSYCLFeatureMask();
            SYCLParallelFor("SYCL IntersectShadow", shadowRayQueue->Size(),
                            [=](int index) {
                                const ShadowRayWorkItem w = (*shadowRayQueue)[index];
                                RTCRay rtcRay;
                                rtcRay.org_x = w.ray.o.x;
                                rtcRay.org_y = w.ray.o.y;
                                rtcRay.org_z = w.ray.o.z;
                                rtcRay.dir_x = w.ray.d.x;
                                rtcRay.dir_y = w.ray.d.y;
                                rtcRay.dir_z = w.ray.d.z;
                                rtcRay.tnear = ShadowEpsilon;
                                rtcRay.tfar = w.tMax;
                                rtcRay.mask = 0xFFFFFFFF;
                                rtcRay.flags = 0;
                                rtcRay.time = w.ray.time;
                                rtcRay.id = 0;

                                RTCOccludedArguments args;
                                rtcInitOccludedArguments(&args);
                                args.feature_mask = featureMask;
                                rtcTraversableOccluded1(traversable, &rtcRay, &args);

                                bool hit = rtcRay.tfar < 0;
                                RecordShadowRayResult(w, pixelSampleState, hit);
                            });
            return;
        }
    }
#endif
    ParallelFor(0, shadowRayQueue->Size(), [=](int index) {
        const ShadowRayWorkItem w = (*shadowRayQueue)[index];
        bool hit = aggregate.IntersectP(w.ray, w.tMax);
        RecordShadowRayResult(w, pixelSampleState, hit);
    });
}

void SyclAggregate::IntersectShadowTr(int maxRays, ShadowRayQueue *shadowRayQueue,
                                      SOA<PixelSampleState> *pixelSampleState) const {
    Primitive aggregate = this->aggregate;
#if defined(PBRT_SYCL_KERNELS_ENABLED) && PBRT_HAVE_SYCL_HEADERS
    if (aggregate && aggregate.Is<EmbreeAggregate>()) {
        const EmbreeAggregate *embree = aggregate.Cast<EmbreeAggregate>();
        if (embree->HasSYCLGPUTraversal()) {
            int nRays = shadowRayQueue->Size();
            auto &queue = GetSYCLQueue();
            RTCTraversable traversable = embree->GetSYCLTraversable();
            RTCFeatureFlags featureMask = embree->GetSYCLFeatureMask();
            const SyclGPUHitInfo *gpuHitInfo = embree->GetGPUHitInfoTable();
            int gpuHitInfoSize = embree->GetGPUHitInfoTableSize();

            int *needsCPUTrace = pbrt_sycl::malloc_shared<int>(nRays, queue);
            ShapeIntersection *userHits =
                pbrt_sycl::malloc_shared<ShapeIntersection>(nRays, queue);
            int *userHitValid = pbrt_sycl::malloc_shared<int>(nRays, queue);
            if (!needsCPUTrace || !userHits || !userHitValid)
                LOG_FATAL("Unable to allocate SYCL shared buffer for shadow-tr traversal.");
            embree->SetSYCLUserHitBuffers(userHits, userHitValid, nRays);

            SYCLParallelFor("SYCL IntersectShadowTr", nRays, [=](int index) {
                const ShadowRayWorkItem w = (*shadowRayQueue)[index];
                if (!w.ray.medium) {
                    RTCRay rtcRay;
                    rtcRay.org_x = w.ray.o.x;
                    rtcRay.org_y = w.ray.o.y;
                    rtcRay.org_z = w.ray.o.z;
                    rtcRay.dir_x = w.ray.d.x;
                    rtcRay.dir_y = w.ray.d.y;
                    rtcRay.dir_z = w.ray.d.z;
                    rtcRay.tnear = ShadowEpsilon;
                    rtcRay.tfar = w.tMax;
                    rtcRay.mask = 0xFFFFFFFF;
                    rtcRay.flags = 0;
                    rtcRay.time = w.ray.time;
                    rtcRay.id = 0;

                    RTCOccludedArguments args;
                    rtcInitOccludedArguments(&args);
                    args.feature_mask = featureMask;
                    rtcTraversableOccluded1(traversable, &rtcRay, &args);

                    bool hit = rtcRay.tfar < 0;
                    RecordShadowRayResult(w, pixelSampleState, hit);
                    needsCPUTrace[index] = 0;
                    return;
                }

                bool cpuFallback = false;
                SampledWavelengths lambda = w.lambda;
                SampledSpectrum Ld = w.Ld;
                Ray ray = w.ray;
                Float tMax = w.tMax;
                Point3f pLight = ray(tMax);
                RNG rng(Hash(ray.o), Hash(ray.d));
                SampledSpectrum T_ray(1.f), r_u(1.f), r_l(1.f);
                Ray nextRay;

                while (ray.d != Vector3f(0, 0, 0)) {
                    userHitValid[index] = 0;
                    RTCRayHit rayhit;
                    rayhit.ray.org_x = ray.o.x;
                    rayhit.ray.org_y = ray.o.y;
                    rayhit.ray.org_z = ray.o.z;
                    rayhit.ray.dir_x = ray.d.x;
                    rayhit.ray.dir_y = ray.d.y;
                    rayhit.ray.dir_z = ray.d.z;
                    rayhit.ray.tnear = ShadowEpsilon;
                    rayhit.ray.tfar = tMax;
                    rayhit.ray.mask = 0xFFFFFFFF;
                    rayhit.ray.flags = 0;
                    rayhit.ray.time = ray.time;
                    rayhit.ray.id = index;
                    rayhit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
                    rayhit.hit.primID = RTC_INVALID_GEOMETRY_ID;
                    rayhit.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;

                    RTCIntersectArguments iargs;
                    rtcInitIntersectArguments(&iargs);
                    iargs.feature_mask = featureMask;
                    rtcTraversableIntersect1(traversable, &rayhit, &iargs);

                    bool hit = (rayhit.hit.geomID != RTC_INVALID_GEOMETRY_ID);
                    Material hitMaterial;
                    Point3f pHit;

                    if (hit) {
                        if (!gpuHitInfo || (int)rayhit.hit.geomID >= gpuHitInfoSize ||
                            gpuHitInfo[rayhit.hit.geomID].type !=
                                SyclGPUHitInfo::Type::NativeTriangle) {
                            if (userHitValid[index]) {
                                const ShapeIntersection &si = userHits[index];
                                hitMaterial = si.intr.material;
                                pHit = si.intr.p();
                                nextRay = si.intr.SpawnRayTo(pLight);
                            } else {
                                cpuFallback = true;
                                break;
                            }
                        } else {
                            const SyclGPUHitInfo &hi = gpuHitInfo[rayhit.hit.geomID];
                            if (!hi.triMesh) {
                                cpuFallback = true;
                                break;
                            }

                            float b1 = rayhit.hit.u, b2 = rayhit.hit.v;
                            float b0 = 1.f - b1 - b2;
                            TriangleIntersection ti{b0, b1, b2, rayhit.ray.tfar};
                            SurfaceInteraction intr = Triangle::InteractionFromIntersection(
                                hi.triMesh, hi.triIndex, ti, ray.time, -ray.d);
                            intr.material = hi.material;
                            if (hi.hasMediumTransition)
                                intr.mediumInterface = &hi.mediumInterface;
                            hitMaterial = intr.material;
                            pHit = intr.p();
                            nextRay = intr.SpawnRayTo(pLight);
                        }
                    }

                    if (hit && hitMaterial) {
                        T_ray = SampledSpectrum(0.f);
                        break;
                    }

                    Float tEnd =
                        !hit ? tMax : (Distance(ray.o, Point3f(pHit)) / Length(ray.d));
                    SampledSpectrum T_maj = SampleT_maj(
                        ray, tEnd, rng.Uniform<Float>(), rng, lambda,
                        [&](Point3f p, MediumProperties mp, SampledSpectrum sigma_maj,
                            SampledSpectrum T_maj) {
                            SampledSpectrum sigma_n =
                                ClampZero(sigma_maj - mp.sigma_a - mp.sigma_s);
                            Float pr = T_maj[0] * sigma_maj[0];
                            T_ray *= T_maj * sigma_n / pr;
                            r_l *= T_maj * sigma_maj / pr;
                            r_u *= T_maj * sigma_n / pr;

                            Float rrDenom = (r_l + r_u).Average();
                            if (!(rrDenom > 0) || !IsFinite(rrDenom)) {
                                T_ray = SampledSpectrum(0.f);
                                return false;
                            }
                            SampledSpectrum Tr = T_ray / rrDenom;
                            if (Tr.MaxComponentValue() < 0.05f) {
                                Float q = 0.75f;
                                if (rng.Uniform<Float>() < q)
                                    T_ray = SampledSpectrum(0.f);
                                else
                                    T_ray /= 1 - q;
                            }
                            return bool(T_ray);
                        });
                    if (!(T_maj[0] > 0) || !IsFinite(T_maj[0])) {
                        T_ray = SampledSpectrum(0.f);
                        break;
                    }
                    T_ray *= T_maj / T_maj[0];
                    r_l *= T_maj / T_maj[0];
                    r_u *= T_maj / T_maj[0];

                    if (!hit || !T_ray)
                        break;
                    ray = nextRay;
                }

                if (cpuFallback) {
                    needsCPUTrace[index] = 1;
                    return;
                }

                if (T_ray) {
                    Float trDenom = (w.r_u * r_u + w.r_l * r_l).Average();
                    if (trDenom > 0 && IsFinite(trDenom)) {
                        Ld *= T_ray / trDenom;
                        SampledSpectrum Lpixel = pixelSampleState->L[w.pixelIndex];
                        pixelSampleState->L[w.pixelIndex] = Lpixel + Ld;
                    }
                }
                needsCPUTrace[index] = 0;
            });

            ParallelFor(0, nRays, [=](int index) {
                if (!needsCPUTrace[index])
                    return;

                const ShadowRayWorkItem w = (*shadowRayQueue)[index];
                pstd::optional<ShapeIntersection> si;
                TraceTransmittance(
                    w, pixelSampleState,
                    [&](Ray ray, Float tMax) -> TransmittanceTraceResult {
                        si = aggregate.Intersect(ray, tMax);

                        if (!si)
                            return TransmittanceTraceResult{false, Point3f(), Material()};
                        else
                            return TransmittanceTraceResult{true, si->intr.p(),
                                                            si->intr.material};
                    },
                    [&](Point3f p) -> Ray { return si->intr.SpawnRayTo(p); });
            });

            pbrt_sycl::free(needsCPUTrace, queue);
            embree->ClearSYCLUserHitBuffers();
            pbrt_sycl::free(userHits, queue);
            pbrt_sycl::free(userHitValid, queue);
            return;
        }
    }
#endif
    ParallelFor(0, shadowRayQueue->Size(), [=](int index) {
        const ShadowRayWorkItem w = (*shadowRayQueue)[index];
        pstd::optional<ShapeIntersection> si;
        TraceTransmittance(
            w, pixelSampleState,
            [&](Ray ray, Float tMax) -> TransmittanceTraceResult {
                si = aggregate.Intersect(ray, tMax);

                if (!si)
                    return TransmittanceTraceResult{false, Point3f(), Material()};
                else
                    return TransmittanceTraceResult{true, si->intr.p(),
                                                    si->intr.material};
            },
            [&](Point3f p) -> Ray { return si->intr.SpawnRayTo(p); });
    });
}

void SyclAggregate::IntersectOneRandom(
    int maxRays, SubsurfaceScatterQueue *subsurfaceScatterQueue) const {
    Primitive aggregate = this->aggregate;
#if defined(PBRT_SYCL_KERNELS_ENABLED) && PBRT_HAVE_SYCL_HEADERS
    if (aggregate && aggregate.Is<EmbreeAggregate>()) {
        const EmbreeAggregate *embree = aggregate.Cast<EmbreeAggregate>();
        if (embree->HasSYCLGPUTraversal()) {
            int nRays = subsurfaceScatterQueue->Size();
            auto &queue = GetSYCLQueue();
            RTCTraversable traversable = embree->GetSYCLTraversable();
            RTCFeatureFlags featureMask = embree->GetSYCLFeatureMask();
            const SyclGPUHitInfo *gpuHitInfo = embree->GetGPUHitInfoTable();
            int gpuHitInfoSize = embree->GetGPUHitInfoTableSize();

            int *needsCPUTrace = pbrt_sycl::malloc_shared<int>(nRays, queue);
            Point3f *fallbackBaseP = pbrt_sycl::malloc_shared<Point3f>(nRays, queue);
            Normal3f *fallbackBaseN = pbrt_sycl::malloc_shared<Normal3f>(nRays, queue);
            WeightedReservoirSampler<SubsurfaceInteraction> *fallbackWRS =
                pbrt_sycl::malloc_shared<WeightedReservoirSampler<SubsurfaceInteraction>>(
                    nRays, queue);
            unsigned int *fallbackGeomID =
                pbrt_sycl::malloc_shared<unsigned int>(nRays, queue);
            Ray *fallbackRay = pbrt_sycl::malloc_shared<Ray>(nRays, queue);
            Float *fallbackCandidateTMax = pbrt_sycl::malloc_shared<Float>(nRays, queue);
            ShapeIntersection *userHits =
                pbrt_sycl::malloc_shared<ShapeIntersection>(nRays, queue);
            int *userHitValid = pbrt_sycl::malloc_shared<int>(nRays, queue);
            if (!needsCPUTrace || !fallbackBaseP || !fallbackBaseN || !fallbackWRS ||
                !fallbackGeomID || !fallbackRay || !fallbackCandidateTMax || !userHits ||
                !userHitValid)
                LOG_FATAL("Unable to allocate SYCL shared buffer for subsurface traversal.");
            embree->SetSYCLUserHitBuffers(userHits, userHitValid, nRays);

            SYCLParallelFor("SYCL IntersectOneRandom", nRays, [=](int index) {
                const SubsurfaceScatterWorkItem &w = (*subsurfaceScatterQueue)[index];
                uint64_t seed = Hash(w.p0, w.p1);
                WeightedReservoirSampler<SubsurfaceInteraction> wrs(seed);
                Interaction base(w.p0, 0.f /* FIXME time */, Medium());

                bool cpuFallback = false;
                while (true) {
                    Ray r = base.SpawnRayTo(w.p1);
                    if (r.d == Vector3f(0, 0, 0))
                        break;
                    userHitValid[index] = 0;

                    RTCRayHit rayhit;
                    rayhit.ray.org_x = r.o.x;
                    rayhit.ray.org_y = r.o.y;
                    rayhit.ray.org_z = r.o.z;
                    rayhit.ray.dir_x = r.d.x;
                    rayhit.ray.dir_y = r.d.y;
                    rayhit.ray.dir_z = r.d.z;
                    rayhit.ray.tnear = ShadowEpsilon;
                    rayhit.ray.tfar = 1.f;
                    rayhit.ray.mask = 0xFFFFFFFF;
                    rayhit.ray.flags = 0;
                    rayhit.ray.time = r.time;
                    rayhit.ray.id = index;
                    rayhit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
                    rayhit.hit.primID = RTC_INVALID_GEOMETRY_ID;
                    rayhit.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;

                    RTCIntersectArguments args;
                    rtcInitIntersectArguments(&args);
                    args.feature_mask = featureMask;
                    rtcTraversableIntersect1(traversable, &rayhit, &args);

                    if (rayhit.hit.geomID == RTC_INVALID_GEOMETRY_ID)
                        break;

                    if (!gpuHitInfo || (int)rayhit.hit.geomID >= gpuHitInfoSize ||
                        gpuHitInfo[rayhit.hit.geomID].type !=
                            SyclGPUHitInfo::Type::NativeTriangle) {
                        if (userHitValid[index]) {
                            const ShapeIntersection &si = userHits[index];
                            base = si.intr;
                            if (si.intr.material == w.material)
                                wrs.Add(SubsurfaceInteraction(si.intr), 1.f);
                            continue;
                        }
                        cpuFallback = true;
                        fallbackGeomID[index] = rayhit.hit.geomID;
                        fallbackRay[index] = r;
                        fallbackCandidateTMax[index] =
                            Float(rayhit.ray.tfar) * (1 + 1e-4f) + 1e-6f;
                        break;
                    }

                    const SyclGPUHitInfo &hi = gpuHitInfo[rayhit.hit.geomID];
                    if (!hi.triMesh) {
                        cpuFallback = true;
                        fallbackGeomID[index] = rayhit.hit.geomID;
                        fallbackRay[index] = r;
                        fallbackCandidateTMax[index] =
                            Float(rayhit.ray.tfar) * (1 + 1e-4f) + 1e-6f;
                        break;
                    }

                    float b1 = rayhit.hit.u, b2 = rayhit.hit.v;
                    float b0 = 1.f - b1 - b2;
                    TriangleIntersection ti{b0, b1, b2, rayhit.ray.tfar};
                    SurfaceInteraction intr = Triangle::InteractionFromIntersection(
                        hi.triMesh, hi.triIndex, ti, r.time, -r.d);
                    intr.material = hi.material;
                    intr.areaLight = hi.areaLight;
                    if (hi.hasMediumTransition)
                        intr.mediumInterface = &hi.mediumInterface;

                    base = intr;
                    if (intr.material == w.material)
                        wrs.Add(SubsurfaceInteraction(intr), 1.f);
                }

                if (cpuFallback) {
                    needsCPUTrace[index] = 1;
                    fallbackBaseP[index] = base.p();
                    fallbackBaseN[index] = base.n;
                    fallbackWRS[index].Copy(wrs);
                    return;
                }

                needsCPUTrace[index] = 0;
                fallbackGeomID[index] = RTC_INVALID_GEOMETRY_ID;
                if (wrs.HasSample()) {
                    subsurfaceScatterQueue->reservoirPDF[index] = wrs.SampleProbability();
                    subsurfaceScatterQueue->ssi[index] = wrs.GetSample();
                } else
                    subsurfaceScatterQueue->reservoirPDF[index] = 0;
            });

            ParallelFor(0, nRays, [=](int index) {
                if (!needsCPUTrace[index])
                    return;

                const SubsurfaceScatterWorkItem &w = (*subsurfaceScatterQueue)[index];
                WeightedReservoirSampler<SubsurfaceInteraction> wrs;
                wrs.Copy(fallbackWRS[index]);
                Interaction base(fallbackBaseP[index], fallbackBaseN[index]);
                if (fallbackGeomID[index] != RTC_INVALID_GEOMETRY_ID) {
                    pstd::optional<ShapeIntersection> si;
                    if (const Primitive *prim =
                            embree->GetPrimitiveForGeomID(fallbackGeomID[index]))
                        si = prim->Intersect(fallbackRay[index], fallbackCandidateTMax[index]);
                    if (!si)
                        si = aggregate.Intersect(fallbackRay[index], fallbackCandidateTMax[index]);
                    if (si) {
                        base = si->intr;
                        if (si->intr.material == w.material)
                            wrs.Add(SubsurfaceInteraction(si->intr), 1.f);
                    }
                }
                while (true) {
                    Ray r = base.SpawnRayTo(w.p1);
                    if (r.d == Vector3f(0, 0, 0))
                        break;
                    pstd::optional<ShapeIntersection> si = aggregate.Intersect(r, 1);
                    if (!si)
                        break;
                    base = si->intr;
                    if (si->intr.material == w.material)
                        wrs.Add(SubsurfaceInteraction(si->intr), 1.f);
                }

                if (wrs.HasSample()) {
                    subsurfaceScatterQueue->reservoirPDF[index] = wrs.SampleProbability();
                    subsurfaceScatterQueue->ssi[index] = wrs.GetSample();
                } else
                    subsurfaceScatterQueue->reservoirPDF[index] = 0;
            });

            pbrt_sycl::free(needsCPUTrace, queue);
            pbrt_sycl::free(fallbackBaseP, queue);
            pbrt_sycl::free(fallbackBaseN, queue);
            pbrt_sycl::free(fallbackWRS, queue);
            pbrt_sycl::free(fallbackGeomID, queue);
            pbrt_sycl::free(fallbackRay, queue);
            pbrt_sycl::free(fallbackCandidateTMax, queue);
            embree->ClearSYCLUserHitBuffers();
            pbrt_sycl::free(userHits, queue);
            pbrt_sycl::free(userHitValid, queue);
            return;
        }
    }
#endif
    ParallelFor(0, subsurfaceScatterQueue->Size(), [=](int index) {
        const SubsurfaceScatterWorkItem &w = (*subsurfaceScatterQueue)[index];
        uint64_t seed = Hash(w.p0, w.p1);

        WeightedReservoirSampler<SubsurfaceInteraction> wrs(seed);
        Interaction base(w.p0, 0.f /* FIXME time */, Medium());
        while (true) {
            Ray r = base.SpawnRayTo(w.p1);
            if (r.d == Vector3f(0, 0, 0))
                break;
            pstd::optional<ShapeIntersection> si = aggregate.Intersect(r, 1);
            if (!si)
                break;
            base = si->intr;
            if (si->intr.material == w.material)
                wrs.Add(SubsurfaceInteraction(si->intr), 1.f);
        }

        if (wrs.HasSample()) {
            subsurfaceScatterQueue->reservoirPDF[index] = wrs.SampleProbability();
            subsurfaceScatterQueue->ssi[index] = wrs.GetSample();
        } else
            subsurfaceScatterQueue->reservoirPDF[index] = 0;
    });
}

}  // namespace pbrt
