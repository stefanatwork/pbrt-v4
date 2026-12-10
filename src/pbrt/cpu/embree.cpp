// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/cpu/embree.h>

#include <pbrt/cpu/aggregates.h>
#include <pbrt/cpu/primitive.h>
#include <pbrt/options.h>
#include <pbrt/paramdict.h>
#include <pbrt/shapes.h>
#include <pbrt/util/error.h>
#include <pbrt/util/math.h>
#include <pbrt/util/parallel.h>
#include <pbrt/util/print.h>
#include <pbrt/util/stats.h>

#include <embree4/rtcore_ray.h>
#include <embree4/rtcore_scene.h>
#if defined(PBRT_BUILD_SYCL_BACKEND)
#include <embree4/rtcore_device.h>
#endif

#include <cassert>
#include <cmath>

namespace pbrt {

STAT_COUNTER("Embree/Ray shape tests", rayShapeTests);

// Error callback for Embree
static void ErrorCallback(void *userPtr, enum RTCError error, const char *str) {
    if (error == RTC_ERROR_NONE)
        return;
    fprintf(stderr, "Embree error %d: %s\n", error, str);
}

static const Triangle *GetTriangleShape(const Primitive &prim) {
    if (prim.Is<GeometricPrimitive>()) {
        const GeometricPrimitive *gp = prim.Cast<GeometricPrimitive>();
        const Shape &shape = gp->GetShape();
        if (shape.Is<Triangle>())
            return shape.Cast<Triangle>();
    } else if (prim.Is<SimplePrimitive>()) {
        const SimplePrimitive *sp = prim.Cast<SimplePrimitive>();
        const Shape &shape = sp->GetShape();
        if (shape.Is<Triangle>())
            return shape.Cast<Triangle>();
    }
    return nullptr;
}

static const Curve *GetCurveShape(const Primitive &prim) {
    if (prim.Is<GeometricPrimitive>()) {
        const GeometricPrimitive *gp = prim.Cast<GeometricPrimitive>();
        const Shape &shape = gp->GetShape();
        if (shape.Is<Curve>())
            return shape.Cast<Curve>();
    } else if (prim.Is<SimplePrimitive>()) {
        const SimplePrimitive *sp = prim.Cast<SimplePrimitive>();
        const Shape &shape = sp->GetShape();
        if (shape.Is<Curve>())
            return shape.Cast<Curve>();
    }
    return nullptr;
}

static const TransformedPrimitive *GetTransformedPrimitive(const Primitive &prim) {
    if (prim.Is<TransformedPrimitive>())
        return prim.Cast<TransformedPrimitive>();
    return nullptr;
}

struct PrimitiveKey {
    int type;
    const void *ptr;
    bool operator==(const PrimitiveKey &other) const {
        return type == other.type && ptr == other.ptr;
    }
};

struct PrimitiveKeyHash {
    size_t operator()(const PrimitiveKey &k) const {
        size_t h1 = std::hash<int>{}(k.type);
        size_t h2 = std::hash<const void *>{}(k.ptr);
        return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
    }
};

static PrimitiveKey GetPrimitiveKey(const Primitive &p) {
    if (p.Is<SimplePrimitive>())
        return {0, p.Cast<SimplePrimitive>()};
    if (p.Is<GeometricPrimitive>())
        return {1, p.Cast<GeometricPrimitive>()};
    if (p.Is<TransformedPrimitive>())
        return {2, p.Cast<TransformedPrimitive>()};
    if (p.Is<AnimatedPrimitive>())
        return {3, p.Cast<AnimatedPrimitive>()};
    if (p.Is<BVHAggregate>())
        return {4, p.Cast<BVHAggregate>()};
    if (p.Is<KdTreeAggregate>())
        return {5, p.Cast<KdTreeAggregate>()};
    if (p.Is<EmbreeAggregate>())
        return {6, p.Cast<EmbreeAggregate>()};
    LOG_FATAL("Unhandled Primitive type");
    return {-1, nullptr};
}

static Ray RayFromRTCRay(const RTCRay &ray) {
    Ray r;
    r.o = Point3f(ray.org_x, ray.org_y, ray.org_z);
    r.d = Vector3f(ray.dir_x, ray.dir_y, ray.dir_z);
    r.time = ray.time;
    r.medium = nullptr;
    return r;
}

static bool TriangleHitPassesAlpha(const Primitive &prim, const RTCRay &rtcRay,
                                   const RTCHit &rtcHit) {
    if (!prim.Is<GeometricPrimitive>())
        return true;

    const GeometricPrimitive *gp = prim.Cast<GeometricPrimitive>();
    if (!gp->GetAlphaTexture())
        return true;
    const Shape &shape = gp->GetShape();
    if (!shape.Is<Triangle>())
        return true;

    const Triangle *tri = shape.Cast<Triangle>();
    const TriangleMesh *mesh = tri->GetMeshForEmbree();
    if (!mesh)
        return true;

    int triIdx = tri->GetTriangleIndex();
    const int *v = &mesh->vertexIndices[3 * triIdx];
    Point3f p0 = mesh->p[v[0]];
    Point3f p1 = mesh->p[v[1]];
    Point3f p2 = mesh->p[v[2]];

    TriangleIntersection ti;
    ti.b1 = rtcHit.u;
    ti.b2 = rtcHit.v;
    ti.b0 = 1 - ti.b1 - ti.b2;
    Point3f pHit = ti.b0 * p0 + ti.b1 * p1 + ti.b2 * p2;

    Ray ray = RayFromRTCRay(rtcRay);
    Float d2 = LengthSquared(ray.d);
    Float tHit = (d2 > 0) ? Dot(pHit - ray.o, ray.d) / d2 : 0;
    ti.t = tHit;
    SurfaceInteraction intr =
        Triangle::InteractionFromIntersection(mesh, triIdx, ti, ray.time, -ray.d);
    ShapeIntersection si{intr, tHit};
    return gp->PassesAlphaTest(si, ray);
}

static void UserPrimitiveBoundsFunc(const RTCBoundsFunctionArguments *args) {
    const EmbreeAccelerationStructure::GeometryData *geom =
        static_cast<const EmbreeAccelerationStructure::GeometryData *>(args->geometryUserPtr);
    Bounds3f b = geom->primitive.Bounds();
    RTCBounds *bounds = args->bounds_o;
    bounds->lower_x = b.pMin.x;
    bounds->lower_y = b.pMin.y;
    bounds->lower_z = b.pMin.z;
    bounds->upper_x = b.pMax.x;
    bounds->upper_y = b.pMax.y;
    bounds->upper_z = b.pMax.z;
}

// User primitive intersection callback
static void UserPrimitiveIntersectFunc(const RTCIntersectFunctionNArguments *args) {
    assert(args->N == 1);
    if (!args->valid[0])
        return;

    RTCRayHit *rayhit = (RTCRayHit *)args->rayhit;
    const EmbreeAccelerationStructure::GeometryData *geom =
        static_cast<const EmbreeAccelerationStructure::GeometryData *>(args->geometryUserPtr);

    Ray r;
    r.o = Point3f(rayhit->ray.org_x, rayhit->ray.org_y, rayhit->ray.org_z);
    r.d = Vector3f(rayhit->ray.dir_x, rayhit->ray.dir_y, rayhit->ray.dir_z);
    r.time = rayhit->ray.time;
    r.medium = nullptr;

    pstd::optional<ShapeIntersection> si = geom->primitive.Intersect(r, rayhit->ray.tfar);
    if (!si)
        return;

#if defined(PBRT_BUILD_SYCL_BACKEND)
    if (geom->owner)
        geom->owner->StoreSYCLUserHit(rayhit->ray.id, *si);
#endif

    args->valid[0] = -1;
    rayhit->ray.tfar = si->tHit;
    rayhit->hit.geomID = args->geomID;
    rayhit->hit.primID = args->primID;
    rayhit->hit.Ng_x = si->intr.n.x;
    rayhit->hit.Ng_y = si->intr.n.y;
    rayhit->hit.Ng_z = si->intr.n.z;
}

// User primitive occlusion callback
static void UserPrimitiveOccludedFunc(const RTCOccludedFunctionNArguments *args) {
    assert(args->N == 1);
    if (!args->valid[0])
        return;

    RTCRay *ray = (RTCRay *)args->ray;
    const EmbreeAccelerationStructure::GeometryData *geom =
        static_cast<const EmbreeAccelerationStructure::GeometryData *>(args->geometryUserPtr);

    Ray r;
    r.o = Point3f(ray->org_x, ray->org_y, ray->org_z);
    r.d = Vector3f(ray->dir_x, ray->dir_y, ray->dir_z);
    r.time = ray->time;
    r.medium = nullptr;

    if (geom->primitive.IntersectP(r, ray->tfar)) {
        args->valid[0] = -1;
        ray->tfar = -Infinity;
    }
}

static void TriangleOccludedFilterFunc(const RTCFilterFunctionNArguments *args) {
    assert(args->N == 1);
    if (!args->valid[0])
        return;

    RTCRay ray = rtcGetRayFromRayN(args->ray, args->N, 0);
    RTCHit hit = rtcGetHitFromHitN(args->hit, args->N, 0);
    const EmbreeAccelerationStructure::GeometryData *geom =
        static_cast<const EmbreeAccelerationStructure::GeometryData *>(args->geometryUserPtr);
    if (!geom) {
        args->valid[0] = 0;
        return;
    }

    if (!TriangleHitPassesAlpha(geom->primitive, ray, hit))
        args->valid[0] = 0;
}

void EmbreeAccelerationStructure::MeshTriangleFilterFunc(
    const RTCFilterFunctionNArguments *args) {
    assert(args->N == 1);
    if (!args->valid[0])
        return;
    const auto *group = static_cast<const MeshGroup *>(args->geometryUserPtr);
    RTCHit hit = rtcGetHitFromHitN(args->hit, args->N, 0);
    if (hit.primID >= group->trianglePrimitives.size() ||
        !group->trianglePrimitives[hit.primID] ||
        !TriangleHitPassesAlpha(group->trianglePrimitives[hit.primID],
                                rtcGetRayFromRayN(args->ray, args->N, 0), hit))
        args->valid[0] = 0;
}

// EmbreeAccelerationStructure Implementation
#if defined(PBRT_BUILD_SYCL_BACKEND)
EmbreeAccelerationStructure::EmbreeAccelerationStructure(
    const std::vector<Primitive> &prims)
    : EmbreeAccelerationStructure(prims, nullptr) {}

EmbreeAccelerationStructure::EmbreeAccelerationStructure(
    const std::vector<Primitive> &prims, RTCDevice sharedDevice) {
#else
EmbreeAccelerationStructure::EmbreeAccelerationStructure(
    const std::vector<Primitive> &prims) {
#endif
    if (prims.empty()) {
        device = nullptr;
        scene = nullptr;
        return;
    }
    this->prims = prims;

    // Create Embree device
#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
    if (sharedDevice) {
        device = sharedDevice;
        rtcRetainDevice(device);
    } else if (Options && Options->useGPU && Options->gpuBackend == GPUBackend::SYCL &&
        SYCLRuntimeAvailable() && SYCLIsInitialized()) {
        auto &queue = GetSYCLQueue();
        if (!rtcIsSYCLDeviceSupported(queue.get_device())) {
            Warning("Embree SYCL traversal is not supported by selected SYCL device; "
                    "using CPU Embree traversal path.");
            syclTraversalSupported = false;
        } else {
            device = rtcNewSYCLDevice(queue.get_context(), "");
            if (device)
                rtcSetDeviceSYCLDevice(device, queue.get_device());
            else {
                Warning("Failed to create Embree SYCL device; falling back to CPU Embree "
                        "device. Ensure Embree was built with SYCL support and that oneAPI "
                        "Level Zero runtime libraries are available.");
                syclTraversalSupported = false;
            }
        }
    }
#endif
    if (!device)
    device = rtcNewDevice(nullptr);
    if (!device) {
        ErrorExit("Failed to create Embree device");
    }
    rtcSetDeviceErrorFunction(device, ErrorCallback, nullptr);

    // Create Embree scene
    scene = rtcNewScene(device);
    if (!scene) {
        ErrorExit("Failed to create Embree scene");
    }
    bool useSYCL = false;
#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
    useSYCL = Options && Options->useGPU && Options->gpuBackend == GPUBackend::SYCL;
#endif
    cpuFiltersEnabled = !useSYCL;

    rtcSetSceneFlags(scene, RTC_SCENE_FLAG_ROBUST);

    // Add primitives to scene, using native Embree geometries where possible
    geometries.reserve(prims.size());
#if defined(PBRT_BUILD_SYCL_BACKEND)
    syclFeatureMask = RTC_FEATURE_FLAG_NONE;
#endif

    // Group Triangle primitives by TriangleMesh so that we create one Embree
    // geometry per mesh instead of one per triangle. This avoids 100K+ geometries
    // and is needed for both CPU and SYCL paths.
    std::unordered_map<const TriangleMesh *, int> meshGroupMap;
    for (size_t i = 0; i < prims.size(); ++i) {
        const Triangle *tri = GetTriangleShape(prims[i]);
        if (!tri) continue;
        const TriangleMesh *mesh = tri->GetMeshForEmbree();
        if (!mesh) continue;
        auto it = meshGroupMap.find(mesh);
        if (it == meshGroupMap.end()) {
            meshGroupMap.emplace(mesh, (int)meshGroups.size());
            meshGroups.push_back({});
            meshGroups.back().mesh = mesh;
            meshGroups.back().trianglePrimitives.resize(mesh->nTriangles);
            it = meshGroupMap.find(mesh);
        }
        meshGroups[it->second].primIndices.push_back((int)i);
        meshGroups[it->second].triIndices.push_back(tri->GetTriangleIndex());
        meshGroups[it->second].trianglePrimitives[tri->GetTriangleIndex()] = prims[i];
    }

    auto createNonInstancedGeometry = [&](GeometryData &geom) {
        RTCGeometry rtcGeom = nullptr;
        const Triangle *tri = GetTriangleShape(geom.primitive);
        const Curve *curve = GetCurveShape(geom.primitive);
        const auto *gp = geom.primitive.CastOrNullptr<GeometricPrimitive>();
        if (!useSYCL && curve && gp && gp->GetAlphaTexture())
            curve = nullptr;
        if (tri) {
            // Create native triangle geometry for Triangle shapes
            rtcGeom = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE);
            if (!rtcGeom) {
                ErrorExit("Failed to create Embree triangle geometry");
            }

            const TriangleMesh *mesh = tri->GetMeshForEmbree();
            if (!mesh) {
                ErrorExit("Triangle has no mesh");
            }

            int triIdx = tri->GetTriangleIndex();
            const int *v = &mesh->vertexIndices[3 * triIdx];
            Point3f p0 = mesh->p[v[0]];
            Point3f p1 = mesh->p[v[1]];
            Point3f p2 = mesh->p[v[2]];

            float *vertices = (float *)rtcSetNewGeometryBuffer(
                rtcGeom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3,
                3 * sizeof(float), 3);
            vertices[0] = p0.x;
            vertices[1] = p0.y;
            vertices[2] = p0.z;
            vertices[3] = p1.x;
            vertices[4] = p1.y;
            vertices[5] = p1.z;
            vertices[6] = p2.x;
            vertices[7] = p2.y;
            vertices[8] = p2.z;

            unsigned int *indices = (unsigned int *)rtcSetNewGeometryBuffer(
                rtcGeom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
                3 * sizeof(unsigned int), 1);
            indices[0] = 0;
            indices[1] = 1;
            indices[2] = 2;

            if (!useSYCL) {
                rtcSetGeometryUserData(rtcGeom, (void *)&geom);
                rtcSetGeometryOccludedFilterFunction(rtcGeom, TriangleOccludedFilterFunc);
            }
#if defined(PBRT_BUILD_SYCL_BACKEND)
            else
                ConfigureSYCLTriangleFilter(rtcGeom, mesh, {geom.primitive}, triIdx);
#endif

            geom.nativeTriangle = true;
#if defined(PBRT_BUILD_SYCL_BACKEND)
            syclFeatureMask = RTCFeatureFlags(syclFeatureMask | RTC_FEATURE_FLAG_TRIANGLE);
#endif
        } else if (curve) {
            RTCGeometryType curveType = RTC_GEOMETRY_TYPE_ROUND_BEZIER_CURVE;
            switch (curve->GetType()) {
            case CurveType::Cylinder:
                // pbrt "cylinder" curves use a flat curve intersection and only
                // apply a cylindrical normal model for shading.
                curveType = RTC_GEOMETRY_TYPE_FLAT_BEZIER_CURVE;
#if defined(PBRT_BUILD_SYCL_BACKEND)
                syclFeatureMask =
                    RTCFeatureFlags(syclFeatureMask | RTC_FEATURE_FLAG_FLAT_BEZIER_CURVE);
#endif
                break;
            case CurveType::Flat:
                curveType = RTC_GEOMETRY_TYPE_FLAT_BEZIER_CURVE;
#if defined(PBRT_BUILD_SYCL_BACKEND)
                syclFeatureMask =
                    RTCFeatureFlags(syclFeatureMask | RTC_FEATURE_FLAG_FLAT_BEZIER_CURVE);
#endif
                break;
            case CurveType::Ribbon:
                curveType = RTC_GEOMETRY_TYPE_NORMAL_ORIENTED_BEZIER_CURVE;
#if defined(PBRT_BUILD_SYCL_BACKEND)
                syclFeatureMask = RTCFeatureFlags(
                    syclFeatureMask | RTC_FEATURE_FLAG_NORMAL_ORIENTED_BEZIER_CURVE);
#endif
                break;
            default:
                ErrorExit("Unhandled curve type");
            }

            rtcGeom = rtcNewGeometry(device, curveType);
            if (!rtcGeom) {
                ErrorExit("Failed to create Embree curve geometry");
            }

            Point3f cp[4];
            Float width[4];
            curve->GetEmbreeControlPoints(cp);
            curve->GetEmbreeWidths(width);

            float *vertices = (float *)rtcSetNewGeometryBuffer(
                rtcGeom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT4,
                4 * sizeof(float), 4);
            for (int j = 0; j < 4; ++j) {
                vertices[4 * j + 0] = cp[j].x;
                vertices[4 * j + 1] = cp[j].y;
                vertices[4 * j + 2] = cp[j].z;
                vertices[4 * j + 3] = 0.5f * width[j];
            }

            unsigned int *indices = (unsigned int *)rtcSetNewGeometryBuffer(
                rtcGeom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT,
                sizeof(unsigned int), 1);
            indices[0] = 0;
            if (curve->GetType() == CurveType::Ribbon) {
                Normal3f n[4];
                curve->GetEmbreeNormals(n);
                float *normals = (float *)rtcSetNewGeometryBuffer(
                    rtcGeom, RTC_BUFFER_TYPE_NORMAL, 0, RTC_FORMAT_FLOAT3,
                    3 * sizeof(float), 4);
                for (int j = 0; j < 4; ++j) {
                    normals[3 * j + 0] = n[j].x;
                    normals[3 * j + 1] = n[j].y;
                    normals[3 * j + 2] = n[j].z;
                }
            }
        } else {
            // Create user-defined geometry for unsupported primitive types
            rtcGeom = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_USER);
            if (!rtcGeom) {
                ErrorExit("Failed to create Embree user geometry");
            }
#if defined(PBRT_BUILD_SYCL_BACKEND)
            syclFeatureMask = RTCFeatureFlags(syclFeatureMask | RTC_FEATURE_FLAG_USER_GEOMETRY_CALLBACK_IN_ARGUMENTS);
            syclHasUserGeometry = true;
#endif

            rtcSetGeometryUserPrimitiveCount(rtcGeom, 1);
            GeometryData *callbackGeom = &geom;
#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
            if (useSYCL) {
                // Both the metadata and the primitive it references are read on the GPU.
                auto &queue = GetSYCLQueue();
                callbackGeom = pbrt_sycl::malloc_shared<GeometryData>(1, queue);
                if (!callbackGeom)
                    LOG_FATAL("Failed to allocate SYCL user geometry metadata");
                new (callbackGeom) GeometryData(geom);
                syclUserGeometryAllocations.push_back(callbackGeom);

                if (const auto *gp = geom.primitive.CastOrNullptr<GeometricPrimitive>()) {
                    auto *copy = pbrt_sycl::malloc_shared<GeometricPrimitive>(1, queue);
                    if (!copy)
                        LOG_FATAL("Failed to allocate SYCL geometric primitive");
                    new (copy) GeometricPrimitive(*gp);
                    syclUserGeometryAllocations.push_back(copy);
                    callbackGeom->primitive = Primitive(copy);
                } else if (const auto *sp = geom.primitive.CastOrNullptr<SimplePrimitive>()) {
                    auto *copy = pbrt_sycl::malloc_shared<SimplePrimitive>(1, queue);
                    if (!copy)
                        LOG_FATAL("Failed to allocate SYCL simple primitive");
                    new (copy) SimplePrimitive(*sp);
                    syclUserGeometryAllocations.push_back(copy);
                    callbackGeom->primitive = Primitive(copy);
                } else {
                    ErrorExit("SYCL user geometry requires a simple or geometric primitive.");
                }
            }
#endif
            rtcSetGeometryUserData(rtcGeom, callbackGeom);
            rtcSetGeometryBoundsFunction(rtcGeom, UserPrimitiveBoundsFunc, nullptr);
            rtcSetGeometryIntersectFunction(rtcGeom, UserPrimitiveIntersectFunc);
            rtcSetGeometryOccludedFunction(rtcGeom, UserPrimitiveOccludedFunc);
        }
        return rtcGeom;
    };

    std::unordered_map<PrimitiveKey, RTCScene, PrimitiveKeyHash> instanceSceneCache;
#if defined(PBRT_BUILD_SYCL_BACKEND)
    std::unordered_map<RTCScene, EmbreeAccelerationStructure *> childAccelerators;
#endif
    constexpr size_t maxCurvesPerGeometry = 1 << 20;
    int currentCurveGroup[2] = {-1, -1};
    for (size_t i = 0; i < prims.size(); ++i) {
        // Masked curves need pbrt's intersection callback for alpha testing.
        // Keep the SYCL path unchanged until it supports grouped curve hits.
        const Curve *curve = !useSYCL ? GetCurveShape(prims[i]) : nullptr;
        const auto *gp = prims[i].CastOrNullptr<GeometricPrimitive>();
        if (curve && !(gp && gp->GetAlphaTexture())) {
            bool ribbon;
            switch (curve->GetType()) {
            case CurveType::Flat:
            case CurveType::Cylinder:
                ribbon = false;
                break;
            case CurveType::Ribbon:
                ribbon = true;
                break;
            default:
                ErrorExit("Unhandled curve type");
            }
            int &groupIndex = currentCurveGroup[ribbon];
            if (groupIndex < 0 ||
                curveGroups[groupIndex].primIndices.size() == maxCurvesPerGeometry) {
                groupIndex = int(curveGroups.size());
                curveGroups.push_back({});
                curveGroups.back().ribbon = ribbon;
            }
            curveGroups[groupIndex].primIndices.push_back(int(i));
            continue;
        }

        geometries.push_back({});
        GeometryData &geom = geometries.back();
        geom.owner = this;
        geom.primitiveIndex = int(i);
        geom.primitive = prims[i];

        RTCGeometry rtcGeom = nullptr;
        const TransformedPrimitive *tp = GetTransformedPrimitive(geom.primitive);
        if (useSYCL && tp && tp->GetRenderFromPrimitive()) {
            const Primitive &instanceBase = tp->GetPrimitive();
            PrimitiveKey key = GetPrimitiveKey(instanceBase);
            auto iter = instanceSceneCache.find(key);
            RTCScene childScene = nullptr;
            if (iter == instanceSceneCache.end()) {
#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
                std::vector<Primitive> childPrimitives;
                if (const BVHAggregate *bvh = instanceBase.CastOrNullptr<BVHAggregate>())
                    childPrimitives = bvh->Primitives();
                else
                    childPrimitives.push_back(instanceBase);
                auto child = std::unique_ptr<EmbreeAccelerationStructure>(
                    new EmbreeAccelerationStructure(childPrimitives, device));
                childScene = child->scene;
                syclFeatureMask =
                    RTCFeatureFlags(syclFeatureMask | child->syclFeatureMask);
                syclHasUserGeometry |= child->syclHasUserGeometry;
                childAccelerators[childScene] = child.get();
                instanceAccelerators.push_back(std::move(child));
#else
                childScene = rtcNewScene(device);
                if (!childScene)
                    ErrorExit("Failed to create Embree instance scene");
                rtcSetSceneFlags(childScene, RTC_SCENE_FLAG_ROBUST);

                instanceGeometries.push_back({});
                GeometryData &childGeom = instanceGeometries.back();
                childGeom.primitiveIndex = -1;
                childGeom.primitive = instanceBase;
                RTCGeometry childRTCGeom = createNonInstancedGeometry(childGeom);
                rtcCommitGeometry(childRTCGeom);
                rtcAttachGeometry(childScene, childRTCGeom);
                rtcReleaseGeometry(childRTCGeom);
                rtcCommitScene(childScene);

                instanceScenes.push_back(childScene);
#endif
                instanceSceneCache[key] = childScene;
            } else
                childScene = iter->second;

            rtcGeom = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_INSTANCE);
            if (!rtcGeom)
                ErrorExit("Failed to create Embree instance geometry");
#if defined(PBRT_BUILD_SYCL_BACKEND)
            syclFeatureMask = RTCFeatureFlags(syclFeatureMask | RTC_FEATURE_FLAG_INSTANCE);
#endif
            rtcSetGeometryInstancedScene(rtcGeom, childScene);
            const SquareMatrix<4> &m = tp->GetRenderFromPrimitive()->GetMatrix();
            float mColMajor[16] = {
                m[0][0], m[1][0], m[2][0], m[3][0], m[0][1], m[1][1], m[2][1], m[3][1],
                m[0][2], m[1][2], m[2][2], m[3][2], m[0][3], m[1][3], m[2][3], m[3][3]};
            rtcSetGeometryTransform(rtcGeom, 0, RTC_FORMAT_FLOAT4X4_COLUMN_MAJOR,
                                    mColMajor);
        } else {
            // Triangle primitives that belong to a mesh group are handled as a single
            // mesh geometry — skip per-triangle geometry creation.
            const Triangle *tri = GetTriangleShape(geom.primitive);
            if (tri && tri->GetMeshForEmbree() &&
                meshGroupMap.count(tri->GetMeshForEmbree())) {
                // geomID stays RTC_INVALID_GEOMETRY_ID; mesh group handles this prim.
                continue;
            }
            rtcGeom = createNonInstancedGeometry(geom);
        }

        rtcCommitGeometry(rtcGeom);
        geom.geometry = rtcGeom;
        geom.geomID = rtcAttachGeometry(scene, rtcGeom);
#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
        if (useSYCL && tp && tp->GetRenderFromPrimitive())
            instanceByGeomID[geom.geomID] = childAccelerators.at(
                instanceSceneCache.at(GetPrimitiveKey(tp->GetPrimitive())));
#endif
        geomIDToIndex[geom.geomID] = geometries.size() - 1;
        rtcReleaseGeometry(rtcGeom);
    }

    for (size_t gi = 0; gi < curveGroups.size(); ++gi) {
        const CurveGroup &group = curveGroups[gi];
        size_t nCurves = group.primIndices.size();
        RTCGeometry rtcGeom = rtcNewGeometry(
            device, group.ribbon ? RTC_GEOMETRY_TYPE_NORMAL_ORIENTED_BEZIER_CURVE
                                 : RTC_GEOMETRY_TYPE_FLAT_BEZIER_CURVE);
        if (!rtcGeom)
            ErrorExit("Failed to create Embree curve geometry");
        float *vertices = (float *)rtcSetNewGeometryBuffer(
            rtcGeom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT4,
            4 * sizeof(float), 4 * nCurves);
        unsigned int *indices = (unsigned int *)rtcSetNewGeometryBuffer(
            rtcGeom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT,
            sizeof(unsigned int), nCurves);
        float *normals = nullptr;
        if (group.ribbon)
            normals = (float *)rtcSetNewGeometryBuffer(
                rtcGeom, RTC_BUFFER_TYPE_NORMAL, 0, RTC_FORMAT_FLOAT3,
                3 * sizeof(float), 4 * nCurves);
        if (!vertices || !indices || (group.ribbon && !normals))
            ErrorExit("Failed to allocate Embree curve buffers");

        for (size_t ci = 0; ci < nCurves; ++ci) {
            const Curve *curve = GetCurveShape(prims[group.primIndices[ci]]);
            Point3f cp[4];
            Float width[4];
            curve->GetEmbreeControlPoints(cp);
            curve->GetEmbreeWidths(width);
            Normal3f n[4];
            if (normals)
                curve->GetEmbreeNormals(n);
            indices[ci] = 4 * ci;
            for (int j = 0; j < 4; ++j) {
                size_t v = 4 * ci + j;
                vertices[4 * v + 0] = cp[j].x;
                vertices[4 * v + 1] = cp[j].y;
                vertices[4 * v + 2] = cp[j].z;
                vertices[4 * v + 3] = 0.5f * width[j];
                if (normals) {
                    normals[3 * v + 0] = n[j].x;
                    normals[3 * v + 1] = n[j].y;
                    normals[3 * v + 2] = n[j].z;
                }
            }
        }
        rtcCommitGeometry(rtcGeom);
        unsigned int geomID = rtcAttachGeometry(scene, rtcGeom);
        rtcReleaseGeometry(rtcGeom);
        curveGeomToGroup[geomID] = gi;
    }

    // Create one Embree geometry per TriangleMesh group to avoid O(triangles)
    // geometries. This is used for both CPU and SYCL paths.
    for (int gi = 0; gi < (int)meshGroups.size(); ++gi) {
        const MeshGroup &group = meshGroups[gi];
        const TriangleMesh *mesh = group.mesh;

        RTCGeometry rtcGeom = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE);
        if (!rtcGeom)
            ErrorExit("Failed to create Embree mesh geometry");

        float *vertices = (float *)rtcSetNewGeometryBuffer(
            rtcGeom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3,
            3 * sizeof(float), mesh->nVertices);
        for (int vi = 0; vi < mesh->nVertices; ++vi) {
            vertices[3 * vi + 0] = mesh->p[vi].x;
            vertices[3 * vi + 1] = mesh->p[vi].y;
            vertices[3 * vi + 2] = mesh->p[vi].z;
        }

        unsigned int *indices = (unsigned int *)rtcSetNewGeometryBuffer(
            rtcGeom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
            3 * sizeof(unsigned int), mesh->nTriangles);
        for (int ti = 0; ti < mesh->nTriangles; ++ti) {
            indices[3 * ti + 0] = mesh->vertexIndices[3 * ti + 0];
            indices[3 * ti + 1] = mesh->vertexIndices[3 * ti + 1];
            indices[3 * ti + 2] = mesh->vertexIndices[3 * ti + 2];
        }
        if (!useSYCL) {
            bool needsFilter = group.primIndices.size() != size_t(mesh->nTriangles);
            for (Primitive prim : group.trianglePrimitives)
                if (const auto *gp = prim.CastOrNullptr<GeometricPrimitive>())
                    needsFilter |= bool(gp->GetAlphaTexture());
            if (needsFilter) {
                rtcSetGeometryUserData(rtcGeom, (void *)&group);
                rtcSetGeometryIntersectFilterFunction(rtcGeom, MeshTriangleFilterFunc);
                rtcSetGeometryOccludedFilterFunction(rtcGeom, MeshTriangleFilterFunc);
            }
        }
#if defined(PBRT_BUILD_SYCL_BACKEND)
        else
            ConfigureSYCLTriangleFilter(rtcGeom, mesh, group.trianglePrimitives);
#endif

#if defined(PBRT_BUILD_SYCL_BACKEND)
        syclFeatureMask = RTCFeatureFlags(syclFeatureMask | RTC_FEATURE_FLAG_TRIANGLE);
#endif
        rtcCommitGeometry(rtcGeom);
        unsigned int geomID = rtcAttachGeometry(scene, rtcGeom);
        rtcReleaseGeometry(rtcGeom);
        meshGeomEntries.push_back({geomID, gi});
    }

#if defined(PBRT_BUILD_SYCL_BACKEND)
    if (useSYCL && (syclFeatureMask & RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS))
        rtcSetSceneFlags(
            scene, RTC_SCENE_FLAG_ROBUST | RTC_SCENE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS);
#endif
    rtcCommitScene(scene);

#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
    if (Options && Options->useGPU && Options->gpuBackend == GPUBackend::SYCL &&
        SYCLRuntimeAvailable() && SYCLIsInitialized()) {
        auto &queue = GetSYCLQueue();
        // Re-commit the scene using our pbrt SYCL queue so that Embree's device-side
        // scene data (BVH buffer, geometry_data, scene_device) is uploaded on the
        // same queue that we will use for traversal kernels.  This ensures the GPU
        // can access the scene/BVH data before we launch any ray-tracing kernels.
        try {
            sycl::event commitEvent = rtcCommitSceneWithQueue(scene, queue);
            commitEvent.wait_and_throw();
        } catch (const std::exception &e) {
            LOG_FATAL("Embree SYCL RTAS build failed: %s", e.what());
        }
        LOG_VERBOSE("Embree SYCL RTAS build complete.");
        if (syclTraversalSupported)
            syclTraversable = rtcGetSceneTraversable(scene);
        LOG_VERBOSE("Embree SYCL traversable: %p (supported=%d)", (void*)syclTraversable, (int)syclTraversalSupported);
        if (syclTraversalSupported && !syclTraversable)
            Warning("Embree SYCL scene traversable creation failed; SYCL traversal is "
                    "unavailable for this scene/device.");

        // Build a flat USM-allocated table indexed by geomID so that the SYCL
        // hit-processing kernel can reconstruct SurfaceInteraction on GPU for
        // native triangle geometries without re-traversing the CPU BVH.
        if (!geometries.empty()) {
            // Find the maximum geomID.
            unsigned int maxGeomID = 0;
            for (const auto &g : geometries)
                if (g.geomID != RTC_INVALID_GEOMETRY_ID)
                    maxGeomID = std::max(maxGeomID, g.geomID);
            for (const auto &me : meshGeomEntries)
                if (me.geomID != RTC_INVALID_GEOMETRY_ID)
                    maxGeomID = std::max(maxGeomID, me.geomID);

            gpuHitInfoTableSize = int(maxGeomID) + 1;
            gpuHitInfoTable = pbrt_sycl::malloc_shared<SyclGPUHitInfo>(
                gpuHitInfoTableSize, queue);
            if (!gpuHitInfoTable)
                LOG_FATAL("Failed to allocate SYCL GPU hit info table (%d entries)",
                          gpuHitInfoTableSize);

            // Default-initialise all entries (UserPrimitive = CPU fallback).
            for (int i = 0; i < gpuHitInfoTableSize; ++i)
                new (&gpuHitInfoTable[i]) SyclGPUHitInfo();

            for (const auto &g : geometries) {
                if (g.geomID == RTC_INVALID_GEOMETRY_ID) continue;
                SyclGPUHitInfo &info = gpuHitInfoTable[g.geomID];

                if (auto inst = instanceByGeomID.find(g.geomID);
                    inst != instanceByGeomID.end()) {
                    const auto *tp = g.primitive.Cast<TransformedPrimitive>();
                    info.type = SyclGPUHitInfo::Type::Instance;
                    info.children = inst->second->gpuHitInfoTable;
                    info.childCount = inst->second->gpuHitInfoTableSize;
                    info.renderFromInstance = *tp->GetRenderFromPrimitive();
                } else if (g.nativeTriangle) {
                    const Triangle *tri = nullptr;
                    if (const GeometricPrimitive *gp =
                            g.primitive.CastOrNullptr<GeometricPrimitive>()) {
                        tri = gp->GetShape().Cast<Triangle>();
                        if (tri) {
                            info.type = SyclGPUHitInfo::Type::NativeTriangle;
                            info.triMesh = tri->GetMeshForEmbree();
                            info.triIndex = tri->GetTriangleIndex();
                            info.material = gp->GetMaterial();
                            info.areaLight = gp->GetAreaLight();
                            info.mediumInterface = gp->GetMediumInterface();
                            info.hasMediumTransition =
                                gp->GetMediumInterface().IsMediumTransition();
                        }
                    } else if (const SimplePrimitive *sp =
                                   g.primitive.CastOrNullptr<SimplePrimitive>()) {
                        tri = sp->GetShape().Cast<Triangle>();
                        if (tri) {
                            info.type = SyclGPUHitInfo::Type::NativeTriangle;
                            info.triMesh = tri->GetMeshForEmbree();
                            info.triIndex = tri->GetTriangleIndex();
                            info.material = sp->GetMaterial();
                        }
                    }
                }
                // UserPrimitive entries stay as default (CPU fallback).
            }

            // Fill NativeTriangleMesh entries for mesh-grouped geometries.
            for (const auto &me : meshGeomEntries) {
                if (me.geomID == RTC_INVALID_GEOMETRY_ID ||
                    me.geomID >= (unsigned int)gpuHitInfoTableSize) continue;
                const MeshGroup &group = meshGroups[me.groupIndex];
                SyclGPUHitInfo &info = gpuHitInfoTable[me.geomID];
                info.type = SyclGPUHitInfo::Type::NativeTriangleMesh;
                info.triMesh = group.mesh;

                int nTri = group.mesh->nTriangles;
                Material *matsArr = pbrt_sycl::malloc_shared<Material>(nTri, queue);
                Light *alsArr = pbrt_sycl::malloc_shared<Light>(nTri, queue);
                bool *hasMedArr = pbrt_sycl::malloc_shared<bool>(nTri, queue);
                MediumInterface *medArr =
                    pbrt_sycl::malloc_shared<MediumInterface>(nTri, queue);
                if (!matsArr || !alsArr || !hasMedArr || !medArr)
                    LOG_FATAL("Failed to allocate per-triangle metadata arrays for SYCL");

                for (int ti = 0; ti < nTri; ++ti) {
                    new (&matsArr[ti]) Material{};
                    new (&alsArr[ti]) Light{};
                    hasMedArr[ti] = false;
                    new (&medArr[ti]) MediumInterface{};
                }
                for (int k = 0; k < (int)group.primIndices.size(); ++k) {
                    int primIdx = group.primIndices[k];
                    int triIdx  = group.triIndices[k];
                    const Primitive &prim = prims[primIdx];
                    if (const GeometricPrimitive *gp =
                            prim.CastOrNullptr<GeometricPrimitive>()) {
                        matsArr[triIdx]   = gp->GetMaterial();
                        alsArr[triIdx]    = gp->GetAreaLight();
                        medArr[triIdx]    = gp->GetMediumInterface();
                        hasMedArr[triIdx] = gp->GetMediumInterface().IsMediumTransition();
                    } else if (const SimplePrimitive *sp =
                                   prim.CastOrNullptr<SimplePrimitive>()) {
                        matsArr[triIdx] = sp->GetMaterial();
                    }
                }

                info.materials           = matsArr;
                info.areaLights          = alsArr;
                info.hasMediumTransitions = hasMedArr;
                info.mediumInterfaces    = medArr;

                gpuPerMeshArrays.push_back(matsArr);
                gpuPerMeshArrays.push_back(alsArr);
                gpuPerMeshArrays.push_back(hasMedArr);
                gpuPerMeshArrays.push_back(medArr);
            }
        }
    }
#endif
}

#if defined(PBRT_BUILD_SYCL_BACKEND)
void EmbreeAccelerationStructure::ConfigureSYCLTriangleFilter(
    RTCGeometry geometry, const TriangleMesh *mesh,
    const std::vector<Primitive> &triangles, int triangleIndex) {
#if PBRT_HAVE_SYCL_HEADERS
    bool needsFilter = false;
    for (Primitive p : triangles) {
        if (!p)
            needsFilter = true;
        else if (const auto *gp = p.CastOrNullptr<GeometricPrimitive>())
            needsFilter |= bool(gp->GetAlphaTexture());
    }
    if (!needsFilter)
        return;

    auto &queue = GetSYCLQueue();
    int count = int(triangles.size());
    auto *data = pbrt_sycl::malloc_shared<SyclTriangleFilterData>(1, queue);
    auto *alpha = pbrt_sycl::malloc_shared<FloatTexture>(count, queue);
    auto *active = pbrt_sycl::malloc_shared<bool>(count, queue);
    if (!data || !alpha || !active)
        LOG_FATAL("Failed to allocate SYCL triangle alpha-filter metadata");
    new (data) SyclTriangleFilterData{mesh, triangleIndex, count, alpha, active};
    for (int i = 0; i < count; ++i) {
        new (&alpha[i]) FloatTexture();
        active[i] = bool(triangles[i]);
        if (active[i])
            if (const auto *gp = triangles[i].CastOrNullptr<GeometricPrimitive>())
                alpha[i] = gp->GetAlphaTexture();
    }
    syclUserGeometryAllocations.push_back(data);
    syclUserGeometryAllocations.push_back(alpha);
    syclUserGeometryAllocations.push_back(active);
    rtcSetGeometryUserData(geometry, data);
    rtcSetGeometryEnableFilterFunctionFromArguments(geometry, true);
    syclFeatureMask =
        RTCFeatureFlags(syclFeatureMask | RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS);
#endif
}
#endif

EmbreeAccelerationStructure::~EmbreeAccelerationStructure() {
    if (scene) {
        rtcReleaseScene(scene);
    }
    for (RTCScene instanceScene : instanceScenes)
        rtcReleaseScene(instanceScene);
    if (device) {
        rtcReleaseDevice(device);
    }
#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
    if (gpuHitInfoTable) {
        pbrt_sycl::free(gpuHitInfoTable, GetSYCLQueue());
        gpuHitInfoTable = nullptr;
    }
    for (void *ptr : gpuPerMeshArrays)
        pbrt_sycl::free(ptr, GetSYCLQueue());
    gpuPerMeshArrays.clear();
    for (void *ptr : syclUserGeometryAllocations)
        pbrt_sycl::free(ptr, GetSYCLQueue());
    syclUserGeometryAllocations.clear();
#endif
}

#if defined(PBRT_BUILD_SYCL_BACKEND)
void EmbreeAccelerationStructure::SetSYCLUserHitBuffers(ShapeIntersection *hits, int *valid,
                                                         int size) {
    syclUserHitBuffer = hits;
    syclUserHitValidBuffer = valid;
    syclUserHitBufferSize = size;
}

void EmbreeAccelerationStructure::ClearSYCLUserHitBuffers() {
    syclUserHitBuffer = nullptr;
    syclUserHitValidBuffer = nullptr;
    syclUserHitBufferSize = 0;
}

void EmbreeAccelerationStructure::StoreSYCLUserHit(unsigned int rayID,
                                                   const ShapeIntersection &si) const {
    if (!syclUserHitBuffer || !syclUserHitValidBuffer)
        return;
    if ((int)rayID < 0 || (int)rayID >= syclUserHitBufferSize)
        return;
    syclUserHitBuffer[rayID] = si;
    syclUserHitValidBuffer[rayID] = 1;
}
#endif

pstd::optional<ShapeIntersection> EmbreeAccelerationStructure::Intersect(
    const Ray &ray, Float tMax) const {
    if (!scene || prims.empty()) {
        return {};
    }

    RTCRayHit rayhit;
    rayhit.ray.org_x = ray.o.x;
    rayhit.ray.org_y = ray.o.y;
    rayhit.ray.org_z = ray.o.z;
    rayhit.ray.dir_x = ray.d.x;
    rayhit.ray.dir_y = ray.d.y;
    rayhit.ray.dir_z = ray.d.z;
    rayhit.ray.tnear = 0.0f;
    rayhit.ray.tfar = tMax;
    rayhit.ray.mask = 0xFFFFFFFF;
    rayhit.ray.flags = 0;
    rayhit.ray.time = ray.time;
    rayhit.ray.id = 0;
    rayhit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    rayhit.hit.primID = RTC_INVALID_GEOMETRY_ID;
    rayhit.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;

    RTCIntersectArguments args;
    rtcInitIntersectArguments(&args);
    rtcIntersect1(scene, &rayhit, &args);

    if (rayhit.hit.geomID == RTC_INVALID_GEOMETRY_ID)
        return {};

    unsigned int geomID = rayhit.hit.geomID;
    unsigned int primID = rayhit.hit.primID;
    const Primitive *prim = nullptr;
    bool groupedTriangle = false;

    auto iter = geomIDToIndex.find(geomID);
    if (iter != geomIDToIndex.end()) {
        const GeometryData &geom = geometries[iter->second];
        prim = &geom.primitive;
    } else if (auto curveIt = curveGeomToGroup.find(geomID);
               curveIt != curveGeomToGroup.end()) {
        const CurveGroup &group = curveGroups[curveIt->second];
        if (primID < group.primIndices.size())
            prim = &prims[group.primIndices[primID]];
    } else {
        // Check mesh grouped geometries
        for (const auto &me : meshGeomEntries) {
            if (me.geomID == geomID) {
                const MeshGroup &group = meshGroups[me.groupIndex];
                if (primID < group.trianglePrimitives.size() &&
                    group.trianglePrimitives[primID]) {
                    prim = &group.trianglePrimitives[primID];
                    groupedTriangle = true;
                }
                break;
            }
        }
    }

    if (!prim)
        return {};

    Float candidateTMax = std::min(
        tMax, Float(rayhit.ray.tfar) * (1 + 1e-4f) + 1e-6f);
    if (groupedTriangle && cpuFiltersEnabled) {
        if (const auto *gp = prim->CastOrNullptr<GeometricPrimitive>()) {
            auto si = gp->GetShape().Intersect(ray, candidateTMax);
            if (si)
                si->intr.SetIntersectionProperties(gp->GetMaterial(), gp->GetAreaLight(),
                                                   &gp->GetMediumInterface(), ray.medium);
            return si;
        }
    }
    return prim->Intersect(ray, candidateTMax);
}

bool EmbreeAccelerationStructure::IntersectP(const Ray &ray, Float tMax) const {
    if (!scene || prims.empty()) {
        return false;
    }

    RTCRay rtcRay;
    rtcRay.org_x = ray.o.x;
    rtcRay.org_y = ray.o.y;
    rtcRay.org_z = ray.o.z;
    rtcRay.dir_x = ray.d.x;
    rtcRay.dir_y = ray.d.y;
    rtcRay.dir_z = ray.d.z;
    rtcRay.tnear = ShadowEpsilon;
    rtcRay.tfar = tMax;
    rtcRay.mask = 0xFFFFFFFF;
    rtcRay.flags = 0;
    rtcRay.time = ray.time;
    rtcRay.id = 0;

    RTCOccludedArguments args;
    rtcInitOccludedArguments(&args);
    rtcOccluded1(scene, &rtcRay, &args);

    return rtcRay.tfar < 0;
}

const Primitive *EmbreeAccelerationStructure::GetPrimitiveForGeomID(
    unsigned int geomID) const {
    auto iter = geomIDToIndex.find(geomID);
    if (iter == geomIDToIndex.end())
        return nullptr;
    return &geometries[iter->second].primitive;
}

// EmbreeAggregate Method Definitions

EmbreeAggregate::EmbreeAggregate(std::vector<Primitive> prims)
    : primitives(std::move(prims)) {
    if (primitives.empty()) {
        return;
    }

    // Initialize Embree acceleration structure
    accelStructure = std::make_unique<EmbreeAccelerationStructure>(primitives);

    // Compute bounds
    bounds = Bounds3f();
    for (const auto &prim : primitives) {
        bounds = Union(bounds, prim.Bounds());
    }
}

EmbreeAggregate::~EmbreeAggregate() = default;

EmbreeAggregate *EmbreeAggregate::Create(std::vector<Primitive> prims,
                                         const ParameterDictionary &parameters) {
    return new EmbreeAggregate(std::move(prims));
}

Bounds3f EmbreeAggregate::Bounds() const {
    return bounds;
}

pstd::optional<ShapeIntersection> EmbreeAggregate::Intersect(const Ray &ray,
                                                             Float tMax) const {
    ++rayShapeTests;

    if (!accelStructure || primitives.empty()) {
        return {};
    }

    return accelStructure->Intersect(ray, tMax);
}

bool EmbreeAggregate::IntersectP(const Ray &ray, Float tMax) const {
    ++rayShapeTests;

    if (!accelStructure || primitives.empty()) {
        return false;
    }

    return accelStructure->IntersectP(ray, tMax);
}

const Primitive *EmbreeAggregate::GetPrimitiveForGeomID(unsigned int geomID) const {
    if (!accelStructure)
        return nullptr;
    return accelStructure->GetPrimitiveForGeomID(geomID);
}

#if defined(PBRT_BUILD_SYCL_BACKEND)
void EmbreeAggregate::SetSYCLUserHitBuffers(ShapeIntersection *hits, int *valid,
                                            int size) const {
    if (accelStructure)
        accelStructure->SetSYCLUserHitBuffers(hits, valid, size);
}

void EmbreeAggregate::ClearSYCLUserHitBuffers() const {
    if (accelStructure)
        accelStructure->ClearSYCLUserHitBuffers();
}
#endif

#if defined(PBRT_BUILD_SYCL_BACKEND)
bool EmbreeAggregate::HasSYCLGPUTraversal() const {
    return accelStructure && accelStructure->HasSYCLGPUTraversal();
}

RTCTraversable EmbreeAggregate::GetSYCLTraversable() const {
    return accelStructure ? accelStructure->GetSYCLTraversable() : nullptr;
}

RTCFeatureFlags EmbreeAggregate::GetSYCLFeatureMask() const {
    return accelStructure ? accelStructure->GetSYCLFeatureMask() : RTC_FEATURE_FLAG_ALL;
}

const SyclGPUHitInfo *EmbreeAggregate::GetGPUHitInfoTable() const {
    return accelStructure ? accelStructure->GetGPUHitInfoTable() : nullptr;
}

int EmbreeAggregate::GetGPUHitInfoTableSize() const {
    return accelStructure ? accelStructure->GetGPUHitInfoTableSize() : 0;
}

bool EmbreeAggregate::HasSYCLUserGeometry() const {
    return accelStructure && accelStructure->HasSYCLUserGeometry();
}
#endif

}  // namespace pbrt
