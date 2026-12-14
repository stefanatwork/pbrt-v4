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

struct SyclKernel_IntersectClosest;
struct SyclKernel_IntersectShadow;
struct SyclKernel_IntersectShadowTr;
struct SyclKernel_IntersectOneRandom;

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

// The callback writes through per-ray pointers, which may refer to private storage.
struct SYCLUserGeomContext {
    RTCRayQueryContext base;  // must be first — Embree reads this directly
    ShapeIntersection *userHit;
    int               *userHitValid;
};

#if defined(PBRT_SYCL_KERNELS_ENABLED) && PBRT_HAVE_SYCL_HEADERS
PBRT_CPU_GPU inline bool SYCLResolveInstance(const SyclGPUHitInfo *&table, int &tableSize,
                                              const RTCHit &hit,
                                              const Transform *&renderFromInstance) {
    if (hit.instID[0] == RTC_INVALID_GEOMETRY_ID)
        return true;
    unsigned int instanceID = hit.instID[0];
    if (!table || instanceID >= unsigned(tableSize))
        return false;
    const SyclGPUHitInfo &instance = table[instanceID];
    if (instance.type == SyclGPUHitInfo::Type::Instance) {
        table = instance.children;
        tableSize = instance.childCount;
        renderFromInstance = &instance.renderFromInstance;
        return true;
    }
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
    if (instance.type == SyclGPUHitInfo::Type::InstanceArray &&
        hit.instPrimID[0] < unsigned(instance.instanceCount)) {
        const SyclGPUInstanceInfo &entry = instance.instances[hit.instPrimID[0]];
        table = entry.children;
        tableSize = entry.childCount;
        renderFromInstance = &entry.renderFromInstance;
        return true;
    }
#endif
    return false;
}

PBRT_CPU_GPU inline pstd::optional<SurfaceInteraction> SYCLTriangleInteraction(
    const SyclGPUHitInfo *table, int tableSize, const RTCRayHit &hit, const Ray &ray) {
    if (!table)
        return {};
    const Transform *renderFromInstance = nullptr;
    if (!SYCLResolveInstance(table, tableSize, hit.hit, renderFromInstance))
        return {};
    if (!table || hit.hit.geomID >= unsigned(tableSize))
        return {};
    const SyclGPUHitInfo &info = table[hit.hit.geomID];
    const SyclBatchTriangle *batchTriangle = nullptr;
    const TriangleMesh *mesh = info.triMesh;
    int triIndex;
    if (info.type == SyclGPUHitInfo::Type::NativeTriangleBatch &&
        hit.hit.primID < unsigned(info.batchTriangleCount)) {
        batchTriangle = &info.batchTriangles[hit.hit.primID];
        mesh = batchTriangle->mesh;
        triIndex = batchTriangle->triangleIndex;
    } else if (info.type == SyclGPUHitInfo::Type::NativeTriangle && mesh)
        triIndex = info.triIndex;
    else if (info.type == SyclGPUHitInfo::Type::NativeTriangleMesh && mesh &&
             hit.hit.primID < unsigned(mesh->nTriangles))
        triIndex = int(hit.hit.primID);
    else
        return {};

    Float b1 = hit.hit.u, b2 = hit.hit.v;
    TriangleIntersection ti{1.f - b1 - b2, b1, b2, hit.ray.tfar};
    Vector3f wo = -ray.d;
    if (renderFromInstance)
        wo = renderFromInstance->ApplyInverse(wo);
    SurfaceInteraction intr =
        Triangle::InteractionFromIntersection(mesh, triIndex, ti, ray.time, wo);
    if (batchTriangle) {
        intr.material = batchTriangle->material;
        intr.areaLight = batchTriangle->areaLight;
        if (batchTriangle->hasMediumTransition)
            intr.mediumInterface = &batchTriangle->mediumInterface;
    } else if (info.type == SyclGPUHitInfo::Type::NativeTriangle) {
        intr.material = info.material;
        intr.areaLight = info.areaLight;
        if (info.hasMediumTransition)
            intr.mediumInterface = &info.mediumInterface;
    } else {
        if (info.materials)
            intr.material = info.materials[triIndex];
        if (info.areaLights)
            intr.areaLight = info.areaLights[triIndex];
        if (info.hasMediumTransitions && info.hasMediumTransitions[triIndex] &&
            info.mediumInterfaces)
            intr.mediumInterface = &info.mediumInterfaces[triIndex];
    }
    if (!intr.mediumInterface)
        intr.medium = ray.medium;
    if (renderFromInstance)
        intr = (*renderFromInstance)(intr);
    return intr;
}

PBRT_CPU_GPU inline pstd::optional<SurfaceInteraction> SYCLNativeInteraction(
    const SyclGPUHitInfo *table, int tableSize, const RTCRayHit &hit, const Ray &ray) {
    if (auto triangle = SYCLTriangleInteraction(table, tableSize, hit, ray))
        return triangle;
    const Transform *renderFromInstance = nullptr;
    if (!SYCLResolveInstance(table, tableSize, hit.hit, renderFromInstance) || !table ||
        hit.hit.geomID >= unsigned(tableSize))
        return {};
    const SyclGPUHitInfo &info = table[hit.hit.geomID];
    if (info.type != SyclGPUHitInfo::Type::NativeCurves ||
        hit.hit.primID >= unsigned(info.curveCount))
        return {};
    const SyclCurvePrimitive &curve = info.curves[hit.hit.primID];
    Ray localRay = ray;
    if (renderFromInstance)
        localRay = Ray(renderFromInstance->ApplyInverse(ray.o),
                       renderFromInstance->ApplyInverse(ray.d), ray.time, ray.medium);
    SurfaceInteraction intr =
        curve.curve->InteractionFromEmbree(localRay, hit.ray.tfar, hit.hit.u);
    intr.material = curve.material;
    intr.areaLight = curve.areaLight;
    if (curve.hasMediumTransition)
        intr.mediumInterface = &curve.mediumInterface;
    else
        intr.medium = ray.medium;
    if (renderFromInstance)
        intr = (*renderFromInstance)(intr);
    return intr;
}

PBRT_CPU_GPU inline SurfaceInteraction SYCLUserInteraction(
    const SyclGPUHitInfo *table, int tableSize, const RTCHit &hit,
    SurfaceInteraction intr) {
    const Transform *renderFromInstance = nullptr;
    bool valid = SYCLResolveInstance(table, tableSize, hit, renderFromInstance);
    CHECK(valid);
    if (renderFromInstance)
        intr = (*renderFromInstance)(intr);
    return intr;
}

PBRT_CPU_GPU inline bool SYCLIsUserHit(const SyclGPUHitInfo *table, int tableSize,
                                       const RTCHit &hit) {
    const Transform *renderFromInstance = nullptr;
    if (!SYCLResolveInstance(table, tableSize, hit, renderFromInstance))
        return false;
    return table && hit.geomID < unsigned(tableSize) &&
           table[hit.geomID].type == SyclGPUHitInfo::Type::UserPrimitive;
}
#endif

PBRT_CPU_GPU inline bool SYCLHitPassesAlpha(FloatTexture alpha, TextureEvalContext intr,
                                            const Ray &ray, Float tHit) {
    if (!alpha)
        return true;
    Float a = alpha.Evaluate(intr);
    if (a < 1) {
        Float u = a <= 0 ? 1.f : HashFloat(ray.o, ray.d, tHit);
        return u <= a;
    }
    return true;
}

PBRT_CPU_GPU inline pstd::optional<ShapeIntersection> SYCLIntersectAlphaShape(
    Shape shape, FloatTexture alpha, Ray ray, Float tMax) {
    Float tOffset = 0;
    while (true) {
        auto si = shape.Intersect(ray, tMax);
        if (!si)
            return {};
        if (SYCLHitPassesAlpha(alpha, si->intr, ray, si->tHit)) {
            si->tHit += tOffset;
            return si;
        }
        tOffset += si->tHit;
        tMax -= si->tHit;
        ray = si->intr.SpawnRay(ray.d);
    }
}

RTC_SYCL_INDIRECTLY_CALLABLE void SYCLGeometryAlphaFilter(
    const RTCFilterFunctionNArguments *args) {
    if (!args->valid[0])
        return;
    CHECK(args->geometryUserPtr && args->N == 1);
    const auto type = *static_cast<const SyclFilterType *>(args->geometryUserPtr);
    const auto *hit = reinterpret_cast<const RTCHit *>(args->hit);
    const auto *rtcRay = reinterpret_cast<const RTCRay *>(args->ray);
    Ray ray(Point3f(rtcRay->org_x, rtcRay->org_y, rtcRay->org_z),
            Vector3f(rtcRay->dir_x, rtcRay->dir_y, rtcRay->dir_z), rtcRay->time);
    if (type == SyclFilterType::Curve) {
        const auto *data =
            static_cast<const SyclCurveFilterData *>(args->geometryUserPtr);
        CHECK(hit->primID < unsigned(data->primitiveCount));
        const SyclCurvePrimitive &curve = data->curves[hit->primID];
        if (curve.alpha) {
            // Constructing a full SurfaceInteraction here can corrupt later SYCL hits.
            TextureEvalContext intr;
            curve.curve->AlphaGeometryFromEmbree(ray, rtcRay->tfar, hit->u, &intr.p,
                                                 &intr.n, &intr.uv);
            if (!SYCLHitPassesAlpha(curve.alpha, intr, ray, rtcRay->tfar))
                args->valid[0] = 0;
        }
        return;
    }
    CHECK(type == SyclFilterType::Triangle);
    const auto *data = static_cast<const SyclTriangleFilterData *>(args->geometryUserPtr);
    CHECK(hit->primID < unsigned(data->primitiveCount));
    if (!data->batchTriangles && !data->activeTriangles[hit->primID]) {
        args->valid[0] = 0;
        return;
    }
    const SyclBatchTriangle *batchTriangle =
        data->batchTriangles ? &data->batchTriangles[hit->primID] : nullptr;
    FloatTexture alpha =
        batchTriangle ? batchTriangle->alpha : data->alphaTextures[hit->primID];
    if (!alpha)
        return;
    const TriangleMesh *mesh = batchTriangle ? batchTriangle->mesh : data->mesh;
    int triangle = batchTriangle ? batchTriangle->triangleIndex
                                 : (data->triangleIndex >= 0 ? data->triangleIndex
                                                             : int(hit->primID));
    TriangleIntersection ti{1 - hit->u - hit->v, hit->u, hit->v, rtcRay->tfar};
    SurfaceInteraction intr =
        Triangle::InteractionFromIntersection(mesh, triangle, ti, ray.time, -ray.d);
    if (!SYCLHitPassesAlpha(alpha, intr, ray, ti.t))
        args->valid[0] = 0;
}

// SYCL device-callable user-geometry intersect context callback.
// Called by Embree SYCL traversal when a ray hits a RTC_GEOMETRY_TYPE_USER
// primitive.
RTC_SYCL_INDIRECTLY_CALLABLE void SYCLUserGeomIntersectCallback(
        const RTCIntersectFunctionNArguments *args) {
    if (!args->valid[0]) return;

    const auto *geom = &static_cast<const EmbreeAccelerationStructure::GeometryData *>(
        args->geometryUserPtr)[args->primID];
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
        si = SYCLIntersectAlphaShape(gp->GetShape(), gp->GetAlphaTexture(),
                                     r, rayhit->ray.tfar);
        if (si)
            si->intr.SetIntersectionProperties(gp->GetMaterial(), gp->GetAreaLight(),
                                               &gp->GetMediumInterface(), r.medium);
    } else if (prim.Is<SimplePrimitive>()) {
        const SimplePrimitive *sp = prim.Cast<SimplePrimitive>();
        si = sp->GetShape().Intersect(r, rayhit->ray.tfar);
        if (si)
            si->intr.SetIntersectionProperties(sp->GetMaterial(), {}, nullptr, r.medium);
    }

    // Embree's SYCL traversal uses the valid mask as the callback result.
    if (!si) {
        args->valid[0] = 0;
        return;
    }

    *ctx->userHit = *si;
    *ctx->userHitValid = 1;

    args->valid[0]       = -1;
    rayhit->ray.tfar     = si->tHit;
    rayhit->hit.geomID   = args->geomID;
    rayhit->hit.primID   = args->primID;
    rayhit->hit.instID[0] = args->context->instID[0];
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
    rayhit->hit.instPrimID[0] = args->context->instPrimID[0];
#endif
    rayhit->hit.Ng_x     = si->intr.n.x;
    rayhit->hit.Ng_y     = si->intr.n.y;
    rayhit->hit.Ng_z     = si->intr.n.z;
}

// SYCL device-callable user-geometry occluded context callback (shadow rays).
RTC_SYCL_INDIRECTLY_CALLABLE void SYCLUserGeomOccludedCallback(
        const RTCOccludedFunctionNArguments *args) {
    if (!args->valid[0]) return;

    const auto *geom = &static_cast<const EmbreeAccelerationStructure::GeometryData *>(
        args->geometryUserPtr)[args->primID];
    auto *rtcRay = reinterpret_cast<RTCRay *>(args->ray);

    Ray r;
    r.o    = Point3f(rtcRay->org_x, rtcRay->org_y, rtcRay->org_z);
    r.d    = Vector3f(rtcRay->dir_x, rtcRay->dir_y, rtcRay->dir_z);
    r.time = rtcRay->time;
    r.medium = nullptr;

    Primitive prim = geom->primitive;
    bool hit = false;

    if (prim.Is<GeometricPrimitive>()) {
        const auto *gp = prim.Cast<GeometricPrimitive>();
        hit = gp->GetAlphaTexture()
                  ? bool(SYCLIntersectAlphaShape(gp->GetShape(), gp->GetAlphaTexture(),
                                                 r, rtcRay->tfar))
                  : gp->GetShape().IntersectP(r, rtcRay->tfar);
    } else if (prim.Is<SimplePrimitive>())
        hit = prim.Cast<SimplePrimitive>()->GetShape().IntersectP(r, rtcRay->tfar);

    if (hit) {
        args->valid[0] = -1;
        rtcRay->tfar   = -Infinity;
    } else
        args->valid[0] = 0;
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

SyclAggregate::~SyclAggregate() {
    SYCLWait();
    delete aggregate.CastOrNullptr<EmbreeAggregate>();
}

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
            RTCTraversable traversable = embree->GetSYCLTraversable();
            RTCFeatureFlags featureMask = embree->GetSYCLFeatureMask();
            bool hasUserGeom = embree->HasSYCLUserGeometry();
            const SyclGPUHitInfo *gpuHitInfo = embree->GetGPUHitInfoTable();
            int gpuHitInfoSize = embree->GetGPUHitInfoTableSize();

            LOG_VERBOSE("SYCL IntersectClosest: traversable=%p nRays=%d featureMask=0x%x hasUserGeom=%d",
                        (void*)traversable, nRays, (unsigned)featureMask, (int)hasUserGeom);

            SYCLParallelForTraversal<SyclKernel_IntersectClosest>("SYCL IntersectClosest Traversal+Classify", nRays, featureMask, [=](int index, uint32_t feats) {
                // Derive this from the specialization constant to fold callback dispatch.
                const bool hasUserGeom =
                    feats & RTC_FEATURE_FLAG_USER_GEOMETRY_CALLBACK_IN_ARGUMENTS;
                const RayWorkItem r = (*rayQueue)[index];
                ShapeIntersection userHit;
                int userHitValid = 0;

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
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
                rayhit.hit.instPrimID[0] = RTC_INVALID_GEOMETRY_ID;
#endif

                if (hasUserGeom) {
                    SYCLUserGeomContext ctx;
                    rtcInitRayQueryContext(&ctx.base);
                    ctx.userHit = &userHit;
                    ctx.userHitValid = &userHitValid;

                    RTCIntersectArguments args;
                    rtcInitIntersectArguments(&args);
                    args.feature_mask = (RTCFeatureFlags)feats;
                    if (feats & RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS)
                        args.filter = SYCLGeometryAlphaFilter;
                    args.context = &ctx.base;
                    args.intersect = SYCLUserGeomIntersectCallback;
                    rtcTraversableIntersect1(traversable, &rayhit, &args);
                } else {
                    RTCIntersectArguments args;
                    rtcInitIntersectArguments(&args);
                    args.feature_mask = (RTCFeatureFlags)feats;
                    if (feats & RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS)
                        args.filter = SYCLGeometryAlphaFilter;
                    rtcTraversableIntersect1(traversable, &rayhit, &args);
                }

                if (rayhit.hit.geomID == RTC_INVALID_GEOMETRY_ID) {
                    EnqueueWorkAfterMiss(r, mediumSampleQueue, escapedRayQueue);
                    return;
                }

                auto native =
                    SYCLNativeInteraction(gpuHitInfo, gpuHitInfoSize, rayhit, r.ray);
                // Opportunistic-group appends can hang after divergent alpha callbacks.
                bool aggregatePushes =
                    !(feats & RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS);
                if (native) {
                    EnqueueWorkAfterIntersection(
                        r, r.ray.medium, rayhit.ray.tfar, *native, mediumSampleQueue,
                        nextRayQueue, hitAreaLightQueue, basicEvalMaterialQueue,
                        universalEvalMaterialQueue, aggregatePushes);
                    return;
                }

                if (hasUserGeom && userHitValid &&
                    SYCLIsUserHit(gpuHitInfo, gpuHitInfoSize, rayhit.hit)) {
                    const ShapeIntersection &si = userHit;
                    SurfaceInteraction intr = SYCLUserInteraction(
                        gpuHitInfo, gpuHitInfoSize, rayhit.hit, si.intr);
                    EnqueueWorkAfterIntersection(
                        r, r.ray.medium, si.tHit, intr, mediumSampleQueue,
                        nextRayQueue, hitAreaLightQueue, basicEvalMaterialQueue,
                        universalEvalMaterialQueue, aggregatePushes);
                } else {
                    EnqueueWorkAfterMiss(r, mediumSampleQueue, escapedRayQueue);
                }
            });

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
            SYCLParallelForTraversal<SyclKernel_IntersectShadow>("SYCL IntersectShadow", shadowRayQueue->Size(), featureMask, [=](int index, uint32_t feats) {
                                const bool hasUserGeom =
                                    feats & RTC_FEATURE_FLAG_USER_GEOMETRY_CALLBACK_IN_ARGUMENTS;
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
                                if (feats & RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS)
                                    args.filter = SYCLGeometryAlphaFilter;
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
            if (nRays == 0)
                return;
            RTCTraversable traversable = embree->GetSYCLTraversable();
            RTCFeatureFlags featureMask = embree->GetSYCLFeatureMask();
            const SyclGPUHitInfo *gpuHitInfo = embree->GetGPUHitInfoTable();
            int gpuHitInfoSize = embree->GetGPUHitInfoTableSize();

            SYCLParallelForTraversal<SyclKernel_IntersectShadowTr>("SYCL IntersectShadowTr", nRays, featureMask, [=](int index, uint32_t feats) {
                const bool hasUserGeom =
                    feats & RTC_FEATURE_FLAG_USER_GEOMETRY_CALLBACK_IN_ARGUMENTS;
                const ShadowRayWorkItem w = (*shadowRayQueue)[index];
                ShapeIntersection userHit;
                int userHitValid = 0;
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
                        userHitValid = 0;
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
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
                    rayhit.hit.instPrimID[0] = RTC_INVALID_GEOMETRY_ID;
#endif

                    if (hasUserGeom) {
                        SYCLUserGeomContext ctx;
                        rtcInitRayQueryContext(&ctx.base);
                        ctx.userHit = &userHit;
                        ctx.userHitValid = &userHitValid;

                        RTCIntersectArguments iargs;
                        rtcInitIntersectArguments(&iargs);
                        iargs.feature_mask = (RTCFeatureFlags)feats;
                        if (feats & RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS)
                            iargs.filter = SYCLGeometryAlphaFilter;
                        iargs.context = &ctx.base;
                        iargs.intersect = SYCLUserGeomIntersectCallback;
                        rtcTraversableIntersect1(traversable, &rayhit, &iargs);
                    } else {
                        RTCIntersectArguments iargs;
                        rtcInitIntersectArguments(&iargs);
                        iargs.feature_mask = (RTCFeatureFlags)feats;
                        if (feats & RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS)
                            iargs.filter = SYCLGeometryAlphaFilter;
                        rtcTraversableIntersect1(traversable, &rayhit, &iargs);
                    }

                    bool hit = (rayhit.hit.geomID != RTC_INVALID_GEOMETRY_ID);
                    Material hitMaterial;
                    Point3f pHit;

                    if (hit) {
                        auto native = SYCLNativeInteraction(gpuHitInfo, gpuHitInfoSize,
                                                            rayhit, ray);
                        if (!native) {
                            if (hasUserGeom && userHitValid &&
                                SYCLIsUserHit(gpuHitInfo, gpuHitInfoSize, rayhit.hit)) {
                                const ShapeIntersection &si = userHit;
                                SurfaceInteraction intr = SYCLUserInteraction(
                                    gpuHitInfo, gpuHitInfoSize, rayhit.hit, si.intr);
                                hitMaterial = intr.material;
                                pHit = intr.p();
                                nextRay = intr.SpawnRayTo(pLight);
                            } else {
                                // Unknown geometry type — treat as opaque blocker.
                                T_ray = SampledSpectrum(0.f);
                                break;
                            }
                        } else {
                            hitMaterial = native->material;
                            pHit = native->p();
                            nextRay = native->SpawnRayTo(pLight);
                        }
                    }

                    if (hit && hitMaterial) {
                        T_ray = SampledSpectrum(0.f);
                        break;
                    }

                    if (ray.medium) {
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
                    }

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
            if (nRays == 0)
                return;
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

            SYCLParallelForTraversal<SyclKernel_IntersectOneRandom>("SYCL IntersectOneRandom", nRays, featureMask, [=](int index, uint32_t feats) {
                const bool hasUserGeom =
                    feats & RTC_FEATURE_FLAG_USER_GEOMETRY_CALLBACK_IN_ARGUMENTS;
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
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
                    rayhit.hit.instPrimID[0] = RTC_INVALID_GEOMETRY_ID;
#endif

                    if (hasUserGeom) {
                        SYCLUserGeomContext ctx;
                        rtcInitRayQueryContext(&ctx.base);
                        ctx.userHit = &userHits[index];
                        ctx.userHitValid = &userHitValid[index];

                        RTCIntersectArguments args;
                        rtcInitIntersectArguments(&args);
                        args.feature_mask = (RTCFeatureFlags)feats;
                        if (feats & RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS)
                            args.filter = SYCLGeometryAlphaFilter;
                        args.context = &ctx.base;
                        args.intersect = SYCLUserGeomIntersectCallback;
                        rtcTraversableIntersect1(traversable, &rayhit, &args);
                    } else {
                        RTCIntersectArguments args;
                        rtcInitIntersectArguments(&args);
                        args.feature_mask = (RTCFeatureFlags)feats;
                        if (feats & RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS)
                            args.filter = SYCLGeometryAlphaFilter;
                        rtcTraversableIntersect1(traversable, &rayhit, &args);
                    }

                    if (rayhit.hit.geomID == RTC_INVALID_GEOMETRY_ID)
                        break;

                    auto native =
                        SYCLNativeInteraction(gpuHitInfo, gpuHitInfoSize, rayhit, r);
                    if (!native) {
                        if (hasUserGeom && userHitValid[index] &&
                            SYCLIsUserHit(gpuHitInfo, gpuHitInfoSize, rayhit.hit)) {
                            const ShapeIntersection &si = userHits[index];
                            SurfaceInteraction intr = SYCLUserInteraction(
                                gpuHitInfo, gpuHitInfoSize, rayhit.hit, si.intr);
                            base = intr;
                            if (intr.material == w.material)
                                wrs.Add(SubsurfaceInteraction(intr), 1.f);
                            continue;
                        }
                        // Unknown geometry — treat as non-matching surface; continue.
                        break;
                    }

                    base = *native;
                    if (native->material == w.material)
                        wrs.Add(SubsurfaceInteraction(*native), 1.f);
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
