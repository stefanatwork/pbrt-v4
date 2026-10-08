// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/gpu/sycl/aggregate.h>

#include <pbrt/cpu/aggregates.h>
#include <pbrt/cpu/embree.h>
#include <pbrt/cpu/primitive.h>
#include <pbrt/gpu/sycl/device.h>
#include <pbrt/lights.h>
#include <pbrt/materials.h>
#include <pbrt/scene.h>
#include <pbrt/shapes.h>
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

#include <algorithm>
#include <mutex>

namespace pbrt {

namespace {

// Thread-safe bump allocator over an upstream (USM) resource. Scene shapes are
// created in parallel and are numerous and small, so allocating each one
// directly from the SYCL USM resource would be prohibitively slow.
class LockedArenaResource : public pstd::pmr::memory_resource {
  public:
    explicit LockedArenaResource(pstd::pmr::memory_resource *upstream)
        : upstream(upstream) {}

  private:
    void *do_allocate(size_t bytes, size_t alignment) override {
        std::lock_guard<std::mutex> lock(mutex);
        uintptr_t p = (cur + alignment - 1) & ~(uintptr_t(alignment) - 1);
        if (!cur || p + bytes > end) {
            size_t size = std::max(blockSize, bytes + alignment);
            cur = uintptr_t(upstream->allocate(size, 64));
            end = cur + size;
            p = (cur + alignment - 1) & ~(uintptr_t(alignment) - 1);
        }
        cur = p + bytes;
        return (void *)p;
    }
    void do_deallocate(void *, size_t, size_t) override {}
    bool do_is_equal(const memory_resource &other) const noexcept override {
        return this == &other;
    }

    static constexpr size_t blockSize = 4 * 1024 * 1024;
    pstd::pmr::memory_resource *upstream;
    std::mutex mutex;
    uintptr_t cur = 0, end = 0;
};

}  // namespace

// Extended RTCRayQueryContext carrying USM hit-buffer pointers for the
// user-geometry SYCL context callback.
struct SYCLUserGeomContext {
    RTCRayQueryContext base;  // must be first — Embree reads this directly
    ShapeIntersection *userHits;
    int               *userHitValid;
};

// SYCL device-callable user-geometry intersect context callback.
// Called by Embree SYCL traversal when a ray hits a RTC_GEOMETRY_TYPE_USER
// primitive.  Performs the shape intersection directly (bypassing the CPU-only
// GeometricPrimitive::Intersect that includes the alpha-test recursion) and
// stores the result in the per-ray USM hit buffers.
PBRT_SYCL_EXTERNAL void SYCLUserGeomIntersectCallback(
        const RTCIntersectFunctionNArguments *args) {
    if (!args->valid[0]) return;

    const auto *geom =
        static_cast<const EmbreeAccelerationStructure::GeometryData *>(
            args->geometryUserPtr);
    const auto *ctx =
        reinterpret_cast<const SYCLUserGeomContext *>(args->context);
    auto *rayhit = reinterpret_cast<RTCRayHit *>(args->rayhit);

    Ray r;
    r.o    = Point3f(rayhit->ray.org_x, rayhit->ray.org_y, rayhit->ray.org_z);
    r.d    = Vector3f(rayhit->ray.dir_x, rayhit->ray.dir_y, rayhit->ray.dir_z);
    r.time = rayhit->ray.time;
    r.medium = nullptr;

    Primitive prim = geom->primitive;
    pstd::optional<ShapeIntersection> si;

    if (prim.Is<GeometricPrimitive>()) {
        const GeometricPrimitive *gp = prim.Cast<GeometricPrimitive>();
        si = gp->GetShape().Intersect(r, rayhit->ray.tfar);
        if (si)
            si->intr.SetIntersectionProperties(gp->GetMaterial(), gp->GetAreaLight(),
                                               &gp->GetMediumInterface(), r.medium);
    } else if (prim.Is<SimplePrimitive>()) {
        const SimplePrimitive *sp = prim.Cast<SimplePrimitive>();
        si = sp->GetShape().Intersect(r, rayhit->ray.tfar);
        if (si)
            si->intr.SetIntersectionProperties(sp->GetMaterial(), {}, nullptr, r.medium);
    }

    if (!si) return;

    unsigned int rayID = rayhit->ray.id;
    ctx->userHits[rayID]      = *si;
    ctx->userHitValid[rayID]  = 1;

    args->valid[0]       = -1;
    rayhit->ray.tfar     = si->tHit;
    rayhit->hit.geomID   = args->geomID;
    rayhit->hit.primID   = args->primID;
    rayhit->hit.Ng_x     = si->intr.n.x;
    rayhit->hit.Ng_y     = si->intr.n.y;
    rayhit->hit.Ng_z     = si->intr.n.z;
}

// SYCL device-callable user-geometry occluded context callback (shadow rays).
PBRT_SYCL_EXTERNAL void SYCLUserGeomOccludedCallback(
        const RTCOccludedFunctionNArguments *args) {
    if (!args->valid[0]) return;

    const auto *geom =
        static_cast<const EmbreeAccelerationStructure::GeometryData *>(
            args->geometryUserPtr);
    auto *rtcRay = reinterpret_cast<RTCRay *>(args->ray);

    Ray r;
    r.o    = Point3f(rtcRay->org_x, rtcRay->org_y, rtcRay->org_z);
    r.d    = Vector3f(rtcRay->dir_x, rtcRay->dir_y, rtcRay->dir_z);
    r.time = rtcRay->time;
    r.medium = nullptr;

    Primitive prim = geom->primitive;
    bool hit = false;

    if (prim.Is<GeometricPrimitive>())
        hit = prim.Cast<GeometricPrimitive>()->GetShape().IntersectP(r, rtcRay->tfar);
    else if (prim.Is<SimplePrimitive>())
        hit = prim.Cast<SimplePrimitive>()->GetShape().IntersectP(r, rtcRay->tfar);

    if (hit) {
        args->valid[0] = -1;
        rtcRay->tfar   = -Infinity;
    }
}

SyclAggregate::SyclAggregate(
    BasicScene &scene, NamedTextures &textures,
    const std::map<int, pstd::vector<Light> *> &shapeIndexToAreaLights,
    const std::map<std::string, Medium> &media,
    const std::map<std::string, pbrt::Material> &namedMaterials,
    const std::vector<pbrt::Material> &materials, Allocator alloc) {
    // Shapes (and e.g. TriangleMesh vertex/index buffers) are dereferenced by
    // SYCL hit-reconstruction kernels, so they must live in USM memory.
    // Intentionally leaked: shapes must outlive rendering.
    Allocator shapeAlloc(new LockedArenaResource(alloc.resource()));
    aggregate = scene.CreateAggregate(textures, shapeIndexToAreaLights, media, namedMaterials,
                                      materials, shapeAlloc);
    bounds = aggregate ? aggregate.Bounds() : Bounds3f();

    if (aggregate && !aggregate.Is<EmbreeAggregate>())
        LOG_FATAL("SYCL backend expected an Embree top-level accelerator but got \"%s\".",
                  aggregate.ToString());
#if defined(PBRT_SYCL_KERNELS_ENABLED) && PBRT_HAVE_SYCL_HEADERS
    if (aggregate && aggregate.Is<EmbreeAggregate>()) {
        const EmbreeAggregate *embree = aggregate.Cast<EmbreeAggregate>();
        if (!embree->HasSYCLGPUTraversal())
            LOG_FATAL("SYCL backend requires Embree SYCL traversal support for all-GPU mode.");
    }
#endif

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
            if (nRays == 0)
                return;  // Nothing to trace — camera/prior kernels generated 0 rays
            auto &queue = GetSYCLQueue();
            RTCTraversable traversable = embree->GetSYCLTraversable();
            RTCFeatureFlags featureMask = embree->GetSYCLFeatureMask();
            bool hasUserGeom = embree->HasSYCLUserGeometry();
            const SyclGPUHitInfo *gpuHitInfo = embree->GetGPUHitInfoTable();
            int gpuHitInfoSize = embree->GetGPUHitInfoTableSize();

            ShapeIntersection *userHits = nullptr;
            int *userHitValid = nullptr;
            if (hasUserGeom) {
                userHits = pbrt_sycl::malloc_shared<ShapeIntersection>(nRays, queue);
                userHitValid = pbrt_sycl::malloc_shared<int>(nRays, queue);
            }
            if (hasUserGeom && (!userHits || !userHitValid))
                LOG_FATAL("Unable to allocate SYCL shared buffers for closest-hit traversal.");

            LOG_VERBOSE("SYCL IntersectClosest: traversable=%p nRays=%d featureMask=0x%x hasUserGeom=%d",
                        (void*)traversable, nRays, (unsigned)featureMask, (int)hasUserGeom);

            SYCLParallelForTraversal("SYCL IntersectClosest Traversal+Classify", nRays, featureMask, [=](int index, uint32_t feats) {
                const RayWorkItem r = (*rayQueue)[index];
                if (hasUserGeom)
                    userHitValid[index] = 0;

                RTCRayHit rayhit;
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

                if (hasUserGeom) {
                    SYCLUserGeomContext ctx;
                    rtcInitRayQueryContext(&ctx.base);
                    ctx.userHits = userHits;
                    ctx.userHitValid = userHitValid;

                    RTCIntersectArguments args;
                    rtcInitIntersectArguments(&args);
                    args.feature_mask = (RTCFeatureFlags)feats;
                    args.context = &ctx.base;
                    args.intersect = SYCLUserGeomIntersectCallback;
                    rtcTraversableIntersect1(traversable, &rayhit, &args);
                } else {
                    RTCIntersectArguments args;
                    rtcInitIntersectArguments(&args);
                    args.feature_mask = (RTCFeatureFlags)feats;
                    rtcTraversableIntersect1(traversable, &rayhit, &args);
                }

                if (rayhit.hit.geomID == RTC_INVALID_GEOMETRY_ID) {
                    EnqueueWorkAfterMiss(r, mediumSampleQueue, escapedRayQueue);
                    return;
                }

                if (gpuHitInfo && (int)rayhit.hit.geomID < gpuHitInfoSize) {
                    const SyclGPUHitInfo &hi = gpuHitInfo[rayhit.hit.geomID];
                    if (hi.type == SyclGPUHitInfo::Type::NativeTriangle && hi.triMesh) {
                        float b1 = rayhit.hit.u, b2 = rayhit.hit.v;
                        float b0 = 1.f - b1 - b2;
                        TriangleIntersection ti{b0, b1, b2, rayhit.ray.tfar};
                        SurfaceInteraction intr =
                            Triangle::InteractionFromIntersection(hi.triMesh, hi.triIndex, ti,
                                                                  r.ray.time, -r.ray.d);
                        intr.material = hi.material;
                        intr.areaLight = hi.areaLight;
                        if (hi.hasMediumTransition)
                            intr.mediumInterface = &hi.mediumInterface;
                        EnqueueWorkAfterIntersection(
                            r, r.ray.medium, rayhit.ray.tfar, intr, mediumSampleQueue,
                            nextRayQueue, hitAreaLightQueue, basicEvalMaterialQueue,
                            universalEvalMaterialQueue);
                        return;
                    } else if (hi.type == SyclGPUHitInfo::Type::NativeTriangleMesh &&
                               hi.triMesh) {
                        int primID = (int)rayhit.hit.primID;
                        float b1 = rayhit.hit.u, b2 = rayhit.hit.v;
                        float b0 = 1.f - b1 - b2;
                        TriangleIntersection ti{b0, b1, b2, rayhit.ray.tfar};
                        SurfaceInteraction intr =
                            Triangle::InteractionFromIntersection(hi.triMesh, primID, ti,
                                                                  r.ray.time, -r.ray.d);
                        if (hi.materials) intr.material = hi.materials[primID];
                        if (hi.areaLights) intr.areaLight = hi.areaLights[primID];
                        if (hi.hasMediumTransitions && hi.hasMediumTransitions[primID] &&
                            hi.mediumInterfaces)
                            intr.mediumInterface = &hi.mediumInterfaces[primID];
                        EnqueueWorkAfterIntersection(
                            r, r.ray.medium, rayhit.ray.tfar, intr, mediumSampleQueue,
                            nextRayQueue, hitAreaLightQueue, basicEvalMaterialQueue,
                            universalEvalMaterialQueue);
                        return;
                    }
                }

                if (hasUserGeom && userHitValid[index]) {
                    const ShapeIntersection &si = userHits[index];
                    EnqueueWorkAfterIntersection(
                        r, r.ray.medium, si.tHit, si.intr, mediumSampleQueue, nextRayQueue,
                        hitAreaLightQueue, basicEvalMaterialQueue, universalEvalMaterialQueue);
                } else {
                    EnqueueWorkAfterMiss(r, mediumSampleQueue, escapedRayQueue);
                }
            });

            if (userHits)
                pbrt_sycl::free(userHits, queue);
            if (userHitValid)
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
            bool hasUserGeom = embree->HasSYCLUserGeometry();
            SYCLParallelForTraversal("SYCL IntersectShadow", shadowRayQueue->Size(), featureMask, [=](int index, uint32_t feats) {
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
                                args.feature_mask = (RTCFeatureFlags)feats;
                                if (hasUserGeom)
                                    args.occluded = SYCLUserGeomOccludedCallback;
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
            bool hasUserGeom = embree->HasSYCLUserGeometry();
            const SyclGPUHitInfo *gpuHitInfo = embree->GetGPUHitInfoTable();
            int gpuHitInfoSize = embree->GetGPUHitInfoTableSize();

            ShapeIntersection *userHits = nullptr;
            int *userHitValid = nullptr;
            if (hasUserGeom) {
                userHits = pbrt_sycl::malloc_shared<ShapeIntersection>(nRays, queue);
                userHitValid = pbrt_sycl::malloc_shared<int>(nRays, queue);
            }
            if (hasUserGeom && (!userHits || !userHitValid))
                LOG_FATAL("Unable to allocate SYCL shared buffer for shadow-tr traversal.");

            SYCLParallelForTraversal("SYCL IntersectShadowTr", nRays, featureMask, [=](int index, uint32_t feats) {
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
                    args.feature_mask = (RTCFeatureFlags)feats;
                    if (hasUserGeom)
                        args.occluded = SYCLUserGeomOccludedCallback;
                    rtcTraversableOccluded1(traversable, &rtcRay, &args);

                    bool hit = rtcRay.tfar < 0;
                    RecordShadowRayResult(w, pixelSampleState, hit);
                    return;
                }

                SampledWavelengths lambda = w.lambda;
                SampledSpectrum Ld = w.Ld;
                Ray ray = w.ray;
                Float tMax = w.tMax;
                Point3f pLight = ray(tMax);
                RNG rng(Hash(ray.o), Hash(ray.d));
                SampledSpectrum T_ray(1.f), r_u(1.f), r_l(1.f);
                Ray nextRay;

                while (ray.d != Vector3f(0, 0, 0)) {
                    if (hasUserGeom)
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

                    if (hasUserGeom) {
                        SYCLUserGeomContext ctx;
                        rtcInitRayQueryContext(&ctx.base);
                        ctx.userHits = userHits;
                        ctx.userHitValid = userHitValid;

                        RTCIntersectArguments iargs;
                        rtcInitIntersectArguments(&iargs);
                        iargs.feature_mask = (RTCFeatureFlags)feats;
                        iargs.context = &ctx.base;
                        iargs.intersect = SYCLUserGeomIntersectCallback;
                        rtcTraversableIntersect1(traversable, &rayhit, &iargs);
                    } else {
                        RTCIntersectArguments iargs;
                        rtcInitIntersectArguments(&iargs);
                        iargs.feature_mask = (RTCFeatureFlags)feats;
                        rtcTraversableIntersect1(traversable, &rayhit, &iargs);
                    }

                    bool hit = (rayhit.hit.geomID != RTC_INVALID_GEOMETRY_ID);
                    Material hitMaterial;
                    Point3f pHit;

                    if (hit) {
                        if (!gpuHitInfo || (int)rayhit.hit.geomID >= gpuHitInfoSize ||
                            gpuHitInfo[rayhit.hit.geomID].type !=
                                SyclGPUHitInfo::Type::NativeTriangle) {
                            if (hasUserGeom && userHitValid[index]) {
                                const ShapeIntersection &si = userHits[index];
                                hitMaterial = si.intr.material;
                                pHit = si.intr.p();
                                nextRay = si.intr.SpawnRayTo(pLight);
                            } else {
                                // Unknown geometry type — treat as opaque blocker.
                                T_ray = SampledSpectrum(0.f);
                                break;
                            }
                        } else {
                            const SyclGPUHitInfo &hi = gpuHitInfo[rayhit.hit.geomID];
                            if (!hi.triMesh) {
                                T_ray = SampledSpectrum(0.f);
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

                if (T_ray) {
                    Float trDenom = (w.r_u * r_u + w.r_l * r_l).Average();
                    if (trDenom > 0 && IsFinite(trDenom)) {
                        Ld *= T_ray / trDenom;
                        SampledSpectrum Lpixel = pixelSampleState->L[w.pixelIndex];
                        pixelSampleState->L[w.pixelIndex] = Lpixel + Ld;
                    }
                }
            });

            if (userHits)
                pbrt_sycl::free(userHits, queue);
            if (userHitValid)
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
            bool hasUserGeom = embree->HasSYCLUserGeometry();
            const SyclGPUHitInfo *gpuHitInfo = embree->GetGPUHitInfoTable();
            int gpuHitInfoSize = embree->GetGPUHitInfoTableSize();

            ShapeIntersection *userHits = nullptr;
            int *userHitValid = nullptr;
            if (hasUserGeom) {
                userHits = pbrt_sycl::malloc_shared<ShapeIntersection>(nRays, queue);
                userHitValid = pbrt_sycl::malloc_shared<int>(nRays, queue);
            }
            if (hasUserGeom && (!userHits || !userHitValid))
                LOG_FATAL("Unable to allocate SYCL shared buffer for subsurface traversal.");

            SYCLParallelForTraversal("SYCL IntersectOneRandom", nRays, featureMask, [=](int index, uint32_t feats) {
                const SubsurfaceScatterWorkItem &w = (*subsurfaceScatterQueue)[index];
                uint64_t seed = Hash(w.p0, w.p1);
                WeightedReservoirSampler<SubsurfaceInteraction> wrs(seed);
                Interaction base(w.p0, 0.f /* FIXME time */, Medium());

                while (true) {
                    Ray r = base.SpawnRayTo(w.p1);
                    if (r.d == Vector3f(0, 0, 0))
                        break;
                    if (hasUserGeom)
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

                    if (hasUserGeom) {
                        SYCLUserGeomContext ctx;
                        rtcInitRayQueryContext(&ctx.base);
                        ctx.userHits = userHits;
                        ctx.userHitValid = userHitValid;

                        RTCIntersectArguments args;
                        rtcInitIntersectArguments(&args);
                        args.feature_mask = (RTCFeatureFlags)feats;
                        args.context = &ctx.base;
                        args.intersect = SYCLUserGeomIntersectCallback;
                        rtcTraversableIntersect1(traversable, &rayhit, &args);
                    } else {
                        RTCIntersectArguments args;
                        rtcInitIntersectArguments(&args);
                        args.feature_mask = (RTCFeatureFlags)feats;
                        rtcTraversableIntersect1(traversable, &rayhit, &args);
                    }

                    if (rayhit.hit.geomID == RTC_INVALID_GEOMETRY_ID)
                        break;

                    if (!gpuHitInfo || (int)rayhit.hit.geomID >= gpuHitInfoSize ||
                        gpuHitInfo[rayhit.hit.geomID].type !=
                            SyclGPUHitInfo::Type::NativeTriangle) {
                        if (hasUserGeom && userHitValid[index]) {
                            const ShapeIntersection &si = userHits[index];
                            base = si.intr;
                            if (si.intr.material == w.material)
                                wrs.Add(SubsurfaceInteraction(si.intr), 1.f);
                            continue;
                        }
                        // Unknown geometry — treat as non-matching surface; continue.
                        break;
                    }

                    const SyclGPUHitInfo &hi = gpuHitInfo[rayhit.hit.geomID];
                    if (!hi.triMesh)
                        break;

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

                if (wrs.HasSample()) {
                    subsurfaceScatterQueue->reservoirPDF[index] = wrs.SampleProbability();
                    subsurfaceScatterQueue->ssi[index] = wrs.GetSample();
                } else
                    subsurfaceScatterQueue->reservoirPDF[index] = 0;
            });

            if (userHits)
                pbrt_sycl::free(userHits, queue);
            if (userHitValid)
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
