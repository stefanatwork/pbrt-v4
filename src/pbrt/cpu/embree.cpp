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
        &static_cast<const EmbreeAccelerationStructure::GeometryData *>(
            args->geometryUserPtr)[args->primID];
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
        &static_cast<const EmbreeAccelerationStructure::GeometryData *>(
            args->geometryUserPtr)[args->primID];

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
    if (args->context) {
        for (int level = 0; level < RTC_MAX_INSTANCE_LEVEL_COUNT; ++level) {
            rayhit->hit.instID[level] = args->context->instID[level];
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
            rayhit->hit.instPrimID[level] = args->context->instPrimID[level];
#endif
        }
    }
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
        &static_cast<const EmbreeAccelerationStructure::GeometryData *>(
            args->geometryUserPtr)[args->primID];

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
EmbreeAccelerationStructure::EmbreeAccelerationStructure(
    const std::vector<Primitive> &prims)
    : EmbreeAccelerationStructure(prims, nullptr) {}

EmbreeAccelerationStructure::EmbreeAccelerationStructure(
    const std::vector<Primitive> &prims, RTCDevice sharedDevice,
    bool allowMotionInstances) {
    if (prims.empty()) {
        device = nullptr;
        scene = nullptr;
        return;
    }
    this->prims = prims;

    // Create Embree device
    if (sharedDevice) {
        device = sharedDevice;
        rtcRetainDevice(device);
    }
#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
    else if (Options && Options->useGPU && Options->gpuBackend == GPUBackend::SYCL &&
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
#if defined(PBRT_BUILD_SYCL_BACKEND)
        if (useSYCL)
            LOG_FATAL("SYCL primitives must be grouped before geometry creation");
#endif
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

            rtcSetGeometryUserPrimitiveCount(rtcGeom, 1);
            rtcSetGeometryUserData(rtcGeom, &geom);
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
#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
    std::vector<int> syclUserPrimitives;
    size_t syclInstanceCount = 0;
    if (useSYCL)
        for (const Primitive &prim : prims) {
            const auto *tp = GetTransformedPrimitive(prim);
            if (tp && tp->GetRenderFromPrimitive())
                ++syclInstanceCount;
        }
#endif
    for (size_t i = 0; i < prims.size(); ++i) {
        // Masked curves need pbrt's intersection callback for alpha testing.
        const Curve *curve = GetCurveShape(prims[i]);
        const auto *gp = prims[i].CastOrNullptr<GeometricPrimitive>();
        if (curve && (useSYCL || !(gp && gp->GetAlphaTexture()))) {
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

#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
        const TransformedPrimitive *tp = GetTransformedPrimitive(prims[i]);
        if (useSYCL && (!tp || !tp->GetRenderFromPrimitive()) &&
            !GetTriangleShape(prims[i]) && !curve) {
            if (!gp && !prims[i].Is<SimplePrimitive>())
                ErrorExit("SYCL user geometry requires a simple or geometric primitive.");
            syclUserPrimitives.push_back(int(i));
            continue;
        }
#endif
        geometries.push_back({});
        GeometryData &geom = geometries.back();
        geom.owner = this;
        geom.primitiveIndex = int(i);
        geom.primitive = prims[i];

        RTCGeometry rtcGeom = nullptr;
#if !defined(PBRT_BUILD_SYCL_BACKEND) || !PBRT_HAVE_SYCL_HEADERS
        const TransformedPrimitive *tp = GetTransformedPrimitive(geom.primitive);
#endif
        const auto *animated =
            !useSYCL ? geom.primitive.CastOrNullptr<AnimatedPrimitive>() : nullptr;
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
        RTCQuaternionDecomposition motion[2];
        bool nativeMotion = false;
        if (animated && allowMotionInstances) {
            const AnimatedTransform &transform = animated->GetRenderFromPrimitive();
            // Embree time ranges can hide geometry outside the range, unlike pbrt's
            // clamped interpolation. Its quaternion scale matrix is upper triangular.
            if (transform.startTime == 0 && transform.endTime == 1) {
                nativeMotion = true;
                const Transform *endpoints[] = {&transform.startTransform,
                                                &transform.endTransform};
                for (int step = 0; step < 2; ++step) {
                    Vector3f translation;
                    SquareMatrix<4> rotation, scale;
                    endpoints[step]->Decompose(&translation, &rotation, &scale);
                    if (std::abs(scale[1][0]) > 1e-6f || std::abs(scale[2][0]) > 1e-6f ||
                        std::abs(scale[2][1]) > 1e-6f || Determinant(rotation) <= 0) {
                        nativeMotion = false;
                        break;
                    }
                    Quaternion q = Quaternion(Transform(rotation));
                    rtcInitQuaternionDecomposition(&motion[step]);
                    rtcQuaternionDecompositionSetQuaternion(&motion[step], q.w, q.v.x,
                                                            q.v.y, q.v.z);
                    rtcQuaternionDecompositionSetScale(&motion[step], scale[0][0],
                                                       scale[1][1], scale[2][2]);
                    rtcQuaternionDecompositionSetSkew(&motion[step], scale[0][1],
                                                      scale[0][2], scale[1][2]);
                    rtcQuaternionDecompositionSetTranslation(
                        &motion[step], translation.x, translation.y, translation.z);
                }
            }
        }
        if (nativeMotion) {
            const Primitive &instanceBase = animated->GetPrimitive();
            PrimitiveKey key = GetPrimitiveKey(instanceBase);
            auto iter = instanceSceneCache.find(key);
            RTCScene childScene;
            if (iter == instanceSceneCache.end()) {
                std::vector<Primitive> childPrimitives;
                if (const BVHAggregate *bvh = instanceBase.CastOrNullptr<BVHAggregate>())
                    childPrimitives = bvh->Primitives();
                else
                    childPrimitives.push_back(instanceBase);
                // Child animations use callbacks to avoid exceeding Embree's
                // configured instance nesting depth.
                auto child = std::unique_ptr<EmbreeAccelerationStructure>(
                    new EmbreeAccelerationStructure(childPrimitives, device, false));
                childScene = child->scene;
                instanceSceneCache[key] = childScene;
                instanceAccelerators.push_back(std::move(child));
            } else
                childScene = iter->second;
            constexpr size_t maxInstancesPerArray = 1 << 20;
            if (motionInstanceArrays.empty() ||
                motionInstanceArrays.back().primIndices.size() == maxInstancesPerArray)
                motionInstanceArrays.push_back({});
            MotionInstanceArray &array = motionInstanceArrays.back();
            array.primIndices.push_back(int(i));
            array.children.push_back(childScene);
            array.transforms.push_back({motion[0], motion[1]});
            geometries.pop_back();
            continue;
        }
#endif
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

#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
            if (syclInstanceCount > 1) {
                constexpr size_t maxInstancesPerArray = 1 << 20;
                if (syclInstanceArrays.empty() ||
                    syclInstanceArrays.back().primIndices.size() == maxInstancesPerArray)
                    syclInstanceArrays.push_back({});
                syclInstanceArrays.back().primIndices.push_back(int(i));
                syclInstanceArrays.back().children.push_back(childAccelerators.at(childScene));
                geometries.pop_back();
                continue;
            }
#else
            if (syclInstanceCount > 1)
                ErrorExit("SYCL requires Embree instance-array support");
#endif
#endif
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

#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
    for (size_t ai = 0; ai < motionInstanceArrays.size(); ++ai) {
        MotionInstanceArray &array = motionInstanceArrays[ai];
        size_t count = array.primIndices.size();
        RTCGeometry geometry = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_INSTANCE_ARRAY);
        if (!geometry)
            ErrorExit("Failed to create Embree motion instance array");
        rtcSetGeometryTimeStepCount(geometry, 2);
        std::vector<RTCScene> scenes;
        std::unordered_map<RTCScene, unsigned int> sceneIndices;
        for (RTCScene child : array.children)
            if (!sceneIndices.count(child)) {
                sceneIndices[child] = unsigned(scenes.size());
                scenes.push_back(child);
            }
        rtcSetGeometryInstancedScenes(geometry, scenes.data(), scenes.size());
        auto *indices = static_cast<unsigned int *>(
            rtcSetNewGeometryBuffer(geometry, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT,
                                    sizeof(unsigned int), count));
        if (!indices)
            ErrorExit("Failed to allocate Embree motion instance scene indices");
        for (size_t i = 0; i < count; ++i)
            indices[i] = sceneIndices.at(array.children[i]);
        for (int step = 0; step < 2; ++step) {
            auto *transforms = static_cast<RTCQuaternionDecomposition *>(
                rtcSetNewGeometryBuffer(geometry, RTC_BUFFER_TYPE_TRANSFORM, step,
                                        RTC_FORMAT_QUATERNION_DECOMPOSITION,
                                        sizeof(RTCQuaternionDecomposition), count));
            if (!transforms)
                ErrorExit("Failed to allocate Embree motion instance transforms");
            for (size_t i = 0; i < count; ++i)
                transforms[i] = array.transforms[i][step];
        }
        rtcCommitGeometry(geometry);
        array.geomID = rtcAttachGeometry(scene, geometry);
        rtcReleaseGeometry(geometry);
        if (array.geomID == RTC_INVALID_GEOMETRY_ID)
            ErrorExit("Failed to attach Embree motion instance array");
        motionInstanceGeomToArray[array.geomID] = ai;
        LOG_VERBOSE("Embree motion instance array: %d instances", int(count));
    }
#endif

#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
    if (syclInstanceArrays.size() > 1 &&
        syclInstanceArrays.back().primIndices.size() == 1) {
        InstanceArray &previous = syclInstanceArrays[syclInstanceArrays.size() - 2];
        InstanceArray &last = syclInstanceArrays.back();
        last.primIndices.push_back(previous.primIndices.back());
        last.children.push_back(previous.children.back());
        previous.primIndices.pop_back();
        previous.children.pop_back();
    }
    for (size_t ai = 0; ai < syclInstanceArrays.size(); ++ai) {
        InstanceArray &array = syclInstanceArrays[ai];
        size_t count = array.primIndices.size();
        RTCGeometry geometry = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_INSTANCE_ARRAY);
        if (!geometry)
            ErrorExit("Failed to create Embree instance array");

        std::vector<RTCScene> scenes;
        std::unordered_map<RTCScene, unsigned int> sceneIndices;
        for (const auto *child : array.children) {
            if (!sceneIndices.count(child->scene)) {
                sceneIndices[child->scene] = unsigned(scenes.size());
                scenes.push_back(child->scene);
            }
        }
        // Embree's SYCL conversion remaps the scene array, not the single-scene
        // pointer. Single-element arrays populate that pointer, so use a regular
        // instance for a lone instance and keep every array at least two elements.
        rtcSetGeometryInstancedScenes(geometry, scenes.data(), scenes.size());
        unsigned int *indices = (unsigned int *)rtcSetNewGeometryBuffer(
            geometry, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT, sizeof(unsigned int),
            count);
        if (!indices)
            ErrorExit("Failed to allocate Embree instance scene indices");
        float *transforms = (float *)rtcSetNewGeometryBuffer(
            geometry, RTC_BUFFER_TYPE_TRANSFORM, 0, RTC_FORMAT_FLOAT3X4_ROW_MAJOR,
            12 * sizeof(float), count);
        if (!transforms)
            ErrorExit("Failed to allocate Embree instance transforms");
        for (size_t i = 0; i < count; ++i) {
            const auto *tp = prims[array.primIndices[i]].Cast<TransformedPrimitive>();
            const SquareMatrix<4> &m = tp->GetRenderFromPrimitive()->GetMatrix();
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 4; ++col)
                    transforms[12 * i + 4 * row + col] = m[row][col];
            indices[i] = sceneIndices.at(array.children[i]->scene);
        }
        rtcCommitGeometry(geometry);
        array.geomID = rtcAttachGeometry(scene, geometry);
        rtcReleaseGeometry(geometry);
        if (array.geomID == RTC_INVALID_GEOMETRY_ID)
            ErrorExit("Failed to attach Embree instance array");
        syclInstanceGeomToArray[array.geomID] = ai;
        syclFeatureMask =
            RTCFeatureFlags(syclFeatureMask | RTC_FEATURE_FLAG_INSTANCE_ARRAY);
        LOG_VERBOSE("SYCL instance array: %d instances, %d child scenes", int(count),
                    int(scenes.size()));
    }
#endif

    constexpr size_t maxUserPrimitivesPerGeometry = 1 << 20;
    for (size_t start = 0; start < syclUserPrimitives.size();
         start += maxUserPrimitivesPerGeometry) {
        size_t count =
            std::min(maxUserPrimitivesPerGeometry, syclUserPrimitives.size() - start);
        size_t nSimple = 0, nGeometric = 0;
        for (size_t j = 0; j < count; ++j) {
            if (prims[syclUserPrimitives[start + j]].Is<SimplePrimitive>())
                ++nSimple;
            else
                ++nGeometric;
        }

        auto &queue = GetSYCLQueue();
        GeometryData *data = pbrt_sycl::malloc_shared<GeometryData>(count, queue);
        SimplePrimitive *simple =
            nSimple ? pbrt_sycl::malloc_shared<SimplePrimitive>(nSimple, queue) : nullptr;
        GeometricPrimitive *geometric =
            nGeometric ? pbrt_sycl::malloc_shared<GeometricPrimitive>(nGeometric, queue)
                       : nullptr;
        if (!data || (nSimple && !simple) || (nGeometric && !geometric))
            LOG_FATAL("Failed to allocate grouped SYCL user geometry");
        syclUserGeometryAllocations.push_back(data);
        if (simple)
            syclUserGeometryAllocations.push_back(simple);
        if (geometric)
            syclUserGeometryAllocations.push_back(geometric);

        UserGroup group;
        group.primIndices.reserve(count);
        size_t simpleIndex = 0, geometricIndex = 0;
        for (size_t j = 0; j < count; ++j) {
            int primIndex = syclUserPrimitives[start + j];
            Primitive prim = prims[primIndex];
            if (const auto *sp = prim.CastOrNullptr<SimplePrimitive>()) {
                new (&simple[simpleIndex]) SimplePrimitive(*sp);
                prim = Primitive(&simple[simpleIndex++]);
            } else {
                const auto *gp = prim.Cast<GeometricPrimitive>();
                new (&geometric[geometricIndex]) GeometricPrimitive(*gp);
                prim = Primitive(&geometric[geometricIndex++]);
            }
            new (&data[j]) GeometryData{this, primIndex, prim};
            group.primIndices.push_back(primIndex);
        }

        RTCGeometry rtcGeom = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_USER);
        if (!rtcGeom)
            ErrorExit("Failed to create grouped Embree user geometry");
        rtcSetGeometryUserPrimitiveCount(rtcGeom, unsigned(count));
        rtcSetGeometryUserData(rtcGeom, data);
        rtcSetGeometryBoundsFunction(rtcGeom, UserPrimitiveBoundsFunc, nullptr);
        rtcSetGeometryIntersectFunction(rtcGeom, UserPrimitiveIntersectFunc);
        rtcSetGeometryOccludedFunction(rtcGeom, UserPrimitiveOccludedFunc);
        rtcCommitGeometry(rtcGeom);
        group.geomID = rtcAttachGeometry(scene, rtcGeom);
        rtcReleaseGeometry(rtcGeom);
        if (group.geomID == RTC_INVALID_GEOMETRY_ID)
            ErrorExit("Failed to attach grouped Embree user geometry");
        syclUserGeomToGroup[group.geomID] = syclUserGroups.size();
        syclUserGroups.push_back(std::move(group));
        syclFeatureMask = RTCFeatureFlags(
            syclFeatureMask | RTC_FEATURE_FLAG_USER_GEOMETRY_CALLBACK_IN_ARGUMENTS);
        syclHasUserGeometry = true;
        LOG_VERBOSE("SYCL user geometry group: %d primitives", int(count));
    }
#endif

    for (size_t gi = 0; gi < curveGroups.size(); ++gi) {
        CurveGroup &group = curveGroups[gi];
        size_t nCurves = group.primIndices.size();
        RTCGeometry rtcGeom = rtcNewGeometry(
            device, group.ribbon ? RTC_GEOMETRY_TYPE_NORMAL_ORIENTED_BEZIER_CURVE
                                 : RTC_GEOMETRY_TYPE_FLAT_BEZIER_CURVE);
        if (!rtcGeom)
            ErrorExit("Failed to create Embree curve geometry");
#if defined(PBRT_BUILD_SYCL_BACKEND)
        if (useSYCL)
            syclFeatureMask = RTCFeatureFlags(
                syclFeatureMask |
                (group.ribbon ? RTC_FEATURE_FLAG_NORMAL_ORIENTED_BEZIER_CURVE
                              : RTC_FEATURE_FLAG_FLAT_BEZIER_CURVE));
#endif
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

#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
        bool needsCurveFilter = false;
        if (useSYCL) {
            group.syclCurves =
                pbrt_sycl::malloc_shared<SyclCurvePrimitive>(nCurves, GetSYCLQueue());
            if (!group.syclCurves)
                LOG_FATAL("Failed to allocate SYCL curve metadata");
            gpuPerMeshArrays.push_back(group.syclCurves);
        }
#endif
        for (size_t ci = 0; ci < nCurves; ++ci) {
            const Primitive &prim = prims[group.primIndices[ci]];
            const Curve *curve = GetCurveShape(prim);
#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
            if (useSYCL) {
                auto *info = new (&group.syclCurves[ci]) SyclCurvePrimitive();
                info->curve = curve;
                if (const auto *gp = prim.CastOrNullptr<GeometricPrimitive>()) {
                    info->material = gp->GetMaterial();
                    info->areaLight = gp->GetAreaLight();
                    info->mediumInterface = gp->GetMediumInterface();
                    info->hasMediumTransition =
                        gp->GetMediumInterface().IsMediumTransition();
                    info->alpha = gp->GetAlphaTexture();
                    needsCurveFilter |= bool(info->alpha);
                } else
                    info->material = prim.Cast<SimplePrimitive>()->GetMaterial();
            }
#endif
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
#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
        if (useSYCL && needsCurveFilter) {
            auto *filter =
                pbrt_sycl::malloc_shared<SyclCurveFilterData>(1, GetSYCLQueue());
            if (!filter)
                LOG_FATAL("Failed to allocate SYCL curve filter metadata");
            new (filter) SyclCurveFilterData{SyclFilterType::Curve, int(nCurves),
                                             group.syclCurves};
            syclUserGeometryAllocations.push_back(filter);
            rtcSetGeometryUserData(rtcGeom, filter);
            rtcSetGeometryEnableFilterFunctionFromArguments(rtcGeom, true);
            syclFeatureMask = RTCFeatureFlags(
                syclFeatureMask | RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS);
        }
#endif
        rtcCommitGeometry(rtcGeom);
        unsigned int geomID = rtcAttachGeometry(scene, rtcGeom);
        rtcReleaseGeometry(rtcGeom);
        if (geomID == RTC_INVALID_GEOMETRY_ID)
            ErrorExit("Failed to attach grouped Embree curve geometry");
        curveGeomToGroup[geomID] = gi;
#if defined(PBRT_BUILD_SYCL_BACKEND)
        if (useSYCL)
            LOG_VERBOSE("SYCL curve geometry group: %d primitives", int(nCurves));
#endif
    }

#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
    // Keep large meshes intact, but combine small meshes so that single-triangle
    // meshes do not each create a separate Embree geometry.
    constexpr int maxSmallMeshTriangles = 256;
    constexpr size_t maxBatchTriangles = 1 << 20;
    if (useSYCL) {
        for (const MeshGroup &group : meshGroups) {
            if (group.primIndices.size() > size_t(maxSmallMeshTriangles))
                continue;
            for (int primIndex : group.primIndices) {
                if (syclTriangleBatches.empty() ||
                    syclTriangleBatches.back().primIndices.size() == maxBatchTriangles)
                    syclTriangleBatches.push_back({});
                syclTriangleBatches.back().primIndices.push_back(primIndex);
            }
        }

        auto &queue = GetSYCLQueue();
        for (size_t bi = 0; bi < syclTriangleBatches.size(); ++bi) {
            TriangleBatch &batch = syclTriangleBatches[bi];
            size_t count = batch.primIndices.size();
            batch.triangles = pbrt_sycl::malloc_shared<SyclBatchTriangle>(count, queue);
            if (!batch.triangles)
                LOG_FATAL("Failed to allocate SYCL triangle batch metadata");
            gpuPerMeshArrays.push_back(batch.triangles);

            RTCGeometry rtcGeom = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE);
            if (!rtcGeom)
                ErrorExit("Failed to create Embree triangle batch");
            float *vertices = (float *)rtcSetNewGeometryBuffer(
                rtcGeom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, 3 * sizeof(float),
                3 * count);
            unsigned int *indices = (unsigned int *)rtcSetNewGeometryBuffer(
                rtcGeom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
                3 * sizeof(unsigned int), count);
            if (!vertices || !indices)
                ErrorExit("Failed to allocate Embree triangle batch buffers");
            bool needsFilter = false;
            for (size_t i = 0; i < count; ++i) {
                Primitive prim = prims[batch.primIndices[i]];
                const Triangle *tri = GetTriangleShape(prim);
                const TriangleMesh *mesh = tri->GetMeshForEmbree();
                int triIndex = tri->GetTriangleIndex();
                SyclBatchTriangle *info = new (&batch.triangles[i]) SyclBatchTriangle();
                info->mesh = mesh;
                info->triangleIndex = triIndex;
                if (const auto *gp = prim.CastOrNullptr<GeometricPrimitive>()) {
                    info->material = gp->GetMaterial();
                    info->areaLight = gp->GetAreaLight();
                    info->mediumInterface = gp->GetMediumInterface();
                    info->hasMediumTransition =
                        gp->GetMediumInterface().IsMediumTransition();
                    info->alpha = gp->GetAlphaTexture();
                    needsFilter |= bool(info->alpha);
                } else
                    info->material = prim.Cast<SimplePrimitive>()->GetMaterial();
                for (int j = 0; j < 3; ++j) {
                    Point3f p = mesh->p[mesh->vertexIndices[3 * triIndex + j]];
                    size_t v = 3 * i + j;
                    vertices[3 * v] = p.x;
                    vertices[3 * v + 1] = p.y;
                    vertices[3 * v + 2] = p.z;
                    indices[3 * i + j] = unsigned(v);
                }
            }
            if (needsFilter) {
                auto *filter = pbrt_sycl::malloc_shared<SyclTriangleFilterData>(1, queue);
                if (!filter)
                    LOG_FATAL("Failed to allocate SYCL triangle batch filter metadata");
                new (filter) SyclTriangleFilterData{
                    SyclFilterType::Triangle, nullptr, -1, int(count), nullptr, nullptr,
                    batch.triangles};
                syclUserGeometryAllocations.push_back(filter);
                rtcSetGeometryUserData(rtcGeom, filter);
                rtcSetGeometryEnableFilterFunctionFromArguments(rtcGeom, true);
                syclFeatureMask = RTCFeatureFlags(
                    syclFeatureMask | RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS);
            }
            syclFeatureMask =
                RTCFeatureFlags(syclFeatureMask | RTC_FEATURE_FLAG_TRIANGLE);
            rtcCommitGeometry(rtcGeom);
            batch.geomID = rtcAttachGeometry(scene, rtcGeom);
            rtcReleaseGeometry(rtcGeom);
            if (batch.geomID == RTC_INVALID_GEOMETRY_ID)
                ErrorExit("Failed to attach Embree triangle batch");
            syclTriangleGeomToBatch[batch.geomID] = bi;
            LOG_VERBOSE("SYCL triangle geometry batch: %d primitives", int(count));
        }
    }
#endif

    // Keep large SYCL meshes and all CPU meshes as individual geometries.
    for (int gi = 0; gi < (int)meshGroups.size(); ++gi) {
        const MeshGroup &group = meshGroups[gi];
        const TriangleMesh *mesh = group.mesh;
#if defined(PBRT_BUILD_SYCL_BACKEND) && PBRT_HAVE_SYCL_HEADERS
        if (useSYCL && group.primIndices.size() <= size_t(maxSmallMeshTriangles))
            continue;
#endif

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
        if (!geometries.empty() || !syclUserGroups.empty() || !curveGroups.empty() ||
            !syclTriangleBatches.empty() || !syclInstanceArrays.empty()) {
            // Find the maximum geomID.
            unsigned int maxGeomID = 0;
            for (const auto &g : geometries)
                if (g.geomID != RTC_INVALID_GEOMETRY_ID)
                    maxGeomID = std::max(maxGeomID, g.geomID);
            for (const auto &me : meshGeomEntries)
                if (me.geomID != RTC_INVALID_GEOMETRY_ID)
                    maxGeomID = std::max(maxGeomID, me.geomID);
            for (const auto &group : syclUserGroups)
                if (group.geomID != RTC_INVALID_GEOMETRY_ID)
                    maxGeomID = std::max(maxGeomID, group.geomID);
            for (const auto &batch : syclTriangleBatches)
                if (batch.geomID != RTC_INVALID_GEOMETRY_ID)
                    maxGeomID = std::max(maxGeomID, batch.geomID);
            for (const auto &array : syclInstanceArrays)
                maxGeomID = std::max(maxGeomID, array.geomID);
            for (const auto &entry : curveGeomToGroup)
                maxGeomID = std::max(maxGeomID, entry.first);

            gpuHitInfoTableSize = int(maxGeomID) + 1;
            gpuHitInfoTable = pbrt_sycl::malloc_shared<SyclGPUHitInfo>(
                gpuHitInfoTableSize, queue);
            if (!gpuHitInfoTable)
                LOG_FATAL("Failed to allocate SYCL GPU hit info table (%d entries)",
                          gpuHitInfoTableSize);

            // Default-initialise entries for unsupported or unassigned geometries.
            for (int i = 0; i < gpuHitInfoTableSize; ++i)
                new (&gpuHitInfoTable[i]) SyclGPUHitInfo();

            for (const auto &group : syclUserGroups)
                gpuHitInfoTable[group.geomID].type = SyclGPUHitInfo::Type::UserPrimitive;
            for (const auto &batch : syclTriangleBatches) {
                SyclGPUHitInfo &info = gpuHitInfoTable[batch.geomID];
                info.type = SyclGPUHitInfo::Type::NativeTriangleBatch;
                info.batchTriangles = batch.triangles;
                info.batchTriangleCount = int(batch.primIndices.size());
            }
            for (const auto &entry : curveGeomToGroup) {
                const CurveGroup &group = curveGroups[entry.second];
                SyclGPUHitInfo &info = gpuHitInfoTable[entry.first];
                info.type = SyclGPUHitInfo::Type::NativeCurves;
                info.curves = group.syclCurves;
                info.curveCount = int(group.primIndices.size());
            }
            for (const auto &array : syclInstanceArrays) {
                size_t count = array.primIndices.size();
                auto *instances = pbrt_sycl::malloc_shared<SyclGPUInstanceInfo>(count, queue);
                if (!instances)
                    LOG_FATAL("Failed to allocate SYCL instance-array metadata");
                gpuPerMeshArrays.push_back(instances);
                for (size_t i = 0; i < count; ++i) {
                    auto *entry = new (&instances[i]) SyclGPUInstanceInfo();
                    entry->children = array.children[i]->gpuHitInfoTable;
                    entry->childCount = array.children[i]->gpuHitInfoTableSize;
                    const auto *tp =
                        prims[array.primIndices[i]].Cast<TransformedPrimitive>();
                    entry->renderFromInstance = *tp->GetRenderFromPrimitive();
                }
                SyclGPUHitInfo &info = gpuHitInfoTable[array.geomID];
                info.type = SyclGPUHitInfo::Type::InstanceArray;
                info.instances = instances;
                info.instanceCount = int(count);
            }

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
            }

            size_t remainingMaterials = 0;
            for (const auto &me : meshGeomEntries) {
                if (me.geomID == RTC_INVALID_GEOMETRY_ID ||
                    me.geomID >= (unsigned int)gpuHitInfoTableSize)
                    continue;
                int nTri = meshGroups[me.groupIndex].mesh->nTriangles;
                CHECK_GE(nTri, 0);
                CHECK_LE(size_t(nTri), SIZE_MAX / sizeof(Material) - remainingMaterials);
                remainingMaterials += size_t(nTri);
            }
            Material *materialBlock = nullptr;
            size_t materialBlockRemaining = 0;

            // Fill NativeTriangleMesh entries for mesh-grouped geometries.
            for (const auto &me : meshGeomEntries) {
                if (me.geomID == RTC_INVALID_GEOMETRY_ID ||
                    me.geomID >= (unsigned int)gpuHitInfoTableSize) continue;
                const MeshGroup &group = meshGroups[me.groupIndex];
                SyclGPUHitInfo &info = gpuHitInfoTable[me.geomID];
                info.type = SyclGPUHitInfo::Type::NativeTriangleMesh;
                info.triMesh = group.mesh;

                int nTri = group.mesh->nTriangles;
                bool hasAreaLights = false, hasMediumTransitions = false;
                for (int primIdx : group.primIndices) {
                    if (const auto *gp =
                            prims[primIdx].CastOrNullptr<GeometricPrimitive>()) {
                        hasAreaLights |= bool(gp->GetAreaLight());
                        hasMediumTransitions |=
                            gp->GetMediumInterface().IsMediumTransition();
                    }
                }
                size_t count = size_t(nTri);
                if (count > materialBlockRemaining) {
                    constexpr size_t blockCapacity = 64 * 1024 / sizeof(Material);
                    size_t capacity = std::max(count, std::min(blockCapacity, remainingMaterials));
                    materialBlock = pbrt_sycl::malloc_shared<Material>(capacity, queue);
                    if (!materialBlock)
                        LOG_FATAL("Failed to allocate per-triangle material metadata for SYCL");
                    gpuPerMeshArrays.push_back(materialBlock);
                    materialBlockRemaining = capacity;
                }
                Material *matsArr = count ? materialBlock : nullptr;
                if (count)
                    materialBlock += count;
                materialBlockRemaining -= count;
                remainingMaterials -= count;
                Light *alsArr = hasAreaLights ? pbrt_sycl::malloc_shared<Light>(nTri, queue)
                                              : nullptr;
                bool *hasMedArr = hasMediumTransitions
                                      ? pbrt_sycl::malloc_shared<bool>(nTri, queue)
                                      : nullptr;
                MediumInterface *medArr = hasMediumTransitions
                                              ? pbrt_sycl::malloc_shared<MediumInterface>(
                                                    nTri, queue)
                                              : nullptr;
                if ((hasAreaLights && !alsArr) ||
                    (hasMediumTransitions && (!hasMedArr || !medArr)))
                    LOG_FATAL("Failed to allocate per-triangle metadata arrays for SYCL");

                for (int ti = 0; ti < nTri; ++ti) {
                    new (&matsArr[ti]) Material{};
                    if (alsArr)
                        new (&alsArr[ti]) Light{};
                    if (hasMedArr) {
                        hasMedArr[ti] = false;
                        new (&medArr[ti]) MediumInterface{};
                    }
                }
                for (int k = 0; k < (int)group.primIndices.size(); ++k) {
                    int primIdx = group.primIndices[k];
                    int triIdx  = group.triIndices[k];
                    const Primitive &prim = prims[primIdx];
                    if (const GeometricPrimitive *gp =
                            prim.CastOrNullptr<GeometricPrimitive>()) {
                        matsArr[triIdx]   = gp->GetMaterial();
                        if (alsArr)
                            alsArr[triIdx] = gp->GetAreaLight();
                        if (hasMedArr) {
                            medArr[triIdx] = gp->GetMediumInterface();
                            hasMedArr[triIdx] = gp->GetMediumInterface().IsMediumTransition();
                        }
                    } else if (const SimplePrimitive *sp =
                                   prim.CastOrNullptr<SimplePrimitive>()) {
                        matsArr[triIdx] = sp->GetMaterial();
                    }
                }

                info.materials           = matsArr;
                info.areaLights          = alsArr;
                info.hasMediumTransitions = hasMedArr;
                info.mediumInterfaces    = medArr;

                if (alsArr)
                    gpuPerMeshArrays.push_back(alsArr);
                if (hasMedArr) {
                    gpuPerMeshArrays.push_back(hasMedArr);
                    gpuPerMeshArrays.push_back(medArr);
                }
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
    new (data) SyclTriangleFilterData{
        SyclFilterType::Triangle, mesh, triangleIndex, count, alpha, active};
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

#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
const BVHAggregate &EmbreeAccelerationStructure::MotionFallback() const {
    std::call_once(motionFallbackOnce,
                   [&] { motionFallback = std::make_unique<BVHAggregate>(prims); });
    return *motionFallback;
}
#endif

pstd::optional<ShapeIntersection> EmbreeAccelerationStructure::Intersect(
    const Ray &ray, Float tMax) const {
    if (!scene || prims.empty()) {
        return {};
    }

#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
    if (!motionInstanceArrays.empty() && (ray.time < 0 || ray.time > 1))
        return MotionFallback().Intersect(ray, tMax);
#endif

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
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
    rayhit.hit.instPrimID[0] = RTC_INVALID_GEOMETRY_ID;
#endif

    RTCIntersectArguments args;
    rtcInitIntersectArguments(&args);
    rtcIntersect1(scene, &rayhit, &args);

    if (rayhit.hit.geomID == RTC_INVALID_GEOMETRY_ID)
        return {};

#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
    if (rayhit.hit.instID[0] != RTC_INVALID_GEOMETRY_ID) {
        auto it = motionInstanceGeomToArray.find(rayhit.hit.instID[0]);
        if (it != motionInstanceGeomToArray.end()) {
            const MotionInstanceArray &array = motionInstanceArrays[it->second];
            unsigned int index = rayhit.hit.instPrimID[0];
            if (index >= array.primIndices.size())
                LOG_FATAL("Invalid Embree motion instance index %u", index);
            Float candidateTMax =
                std::min(tMax, Float(rayhit.ray.tfar) * (1 + 1e-4f) + 1e-6f);
            return prims[array.primIndices[index]].Intersect(ray, candidateTMax);
        }
    }
#endif
#if defined(PBRT_BUILD_SYCL_BACKEND) && defined(RTC_GEOMETRY_INSTANCE_ARRAY)
    if (rayhit.hit.instID[0] != RTC_INVALID_GEOMETRY_ID) {
        auto it = syclInstanceGeomToArray.find(rayhit.hit.instID[0]);
        if (it != syclInstanceGeomToArray.end()) {
            const InstanceArray &array = syclInstanceArrays[it->second];
            unsigned int index = rayhit.hit.instPrimID[0];
            if (index >= array.primIndices.size())
                LOG_FATAL("Invalid Embree instance-array hit index %u", index);
            return prims[array.primIndices[index]].Intersect(ray, tMax);
        }
    }
#endif
    unsigned int geomID = rayhit.hit.geomID;
    unsigned int primID = rayhit.hit.primID;
    const Primitive *prim = nullptr;
    bool groupedTriangle = false;

    auto iter = geomIDToIndex.find(geomID);
    if (iter != geomIDToIndex.end()) {
        const GeometryData &geom = geometries[iter->second];
        prim = &geom.primitive;
#if defined(PBRT_BUILD_SYCL_BACKEND)
    } else if (auto userIt = syclUserGeomToGroup.find(geomID);
               userIt != syclUserGeomToGroup.end()) {
        const UserGroup &group = syclUserGroups[userIt->second];
        if (primID < group.primIndices.size())
            prim = &prims[group.primIndices[primID]];
    } else if (auto batchIt = syclTriangleGeomToBatch.find(geomID);
               batchIt != syclTriangleGeomToBatch.end()) {
        const TriangleBatch &batch = syclTriangleBatches[batchIt->second];
        if (primID < batch.primIndices.size())
            prim = &prims[batch.primIndices[primID]];
#endif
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

#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
    if (!motionInstanceArrays.empty() && (ray.time < 0 || ray.time > 1))
        return MotionFallback().IntersectP(ray, tMax);
#endif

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
