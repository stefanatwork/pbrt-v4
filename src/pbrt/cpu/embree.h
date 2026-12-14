// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_CPU_EMBREE_H
#define PBRT_CPU_EMBREE_H

#include <pbrt/pbrt.h>

#include <pbrt/base/light.h>
#include <pbrt/base/material.h>
#include <pbrt/cpu/primitive.h>
#ifdef PBRT_BUILD_SYCL_BACKEND
#include <pbrt/gpu/sycl/device.h>
#endif
#include <pbrt/interaction.h>
#include <pbrt/shapes.h>
#include <pbrt/util/parallel.h>

#include <embree4/rtcore.h>

#include <array>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace pbrt {

#if defined(PBRT_BUILD_SYCL_BACKEND)
struct SyclBatchTriangle {
    const TriangleMesh *mesh = nullptr;
    int triangleIndex = 0;
    Material material;
    Light areaLight;
    MediumInterface mediumInterface;
    bool hasMediumTransition = false;
    FloatTexture alpha;
};

enum class SyclFilterType : uint8_t { Triangle, Curve };

struct SyclTriangleFilterData {
    SyclFilterType type = SyclFilterType::Triangle;
    const TriangleMesh *mesh = nullptr;
    int triangleIndex = -1;
    int primitiveCount = 0;
    const FloatTexture *alphaTextures = nullptr;
    const bool *activeTriangles = nullptr;
    const SyclBatchTriangle *batchTriangles = nullptr;
};

struct SyclCurvePrimitive {
    const Curve *curve = nullptr;
    Material material;
    Light areaLight;
    MediumInterface mediumInterface;
    bool hasMediumTransition = false;
    FloatTexture alpha;
};

struct SyclCurveFilterData {
    SyclFilterType type = SyclFilterType::Curve;
    int primitiveCount = 0;
    const SyclCurvePrimitive *curves = nullptr;
};

struct SyclGPUHitInfo;
struct SyclGPUInstanceInfo {
    const SyclGPUHitInfo *children = nullptr;
    int childCount = 0;
    Transform renderFromInstance;
};

// GPU-accessible hit info for a single Embree geometry (one per geomID).
// For native triangle geometries this lets the SYCL hit-processing kernel
// reconstruct the full SurfaceInteraction without re-traversing the CPU BVH.
struct SyclGPUHitInfo {
    enum class Type : uint8_t {
        NativeTriangle,      // One Embree geom per triangle (legacy single-tri path)
        UserPrimitive,       // Embree user geometry, indexed by primitive ID
        NativeTriangleMesh,  // One Embree geom per entire TriangleMesh (grouped path)
        NativeTriangleBatch,
        NativeCurves,
        Instance,
        InstanceArray,
        Unknown,
    } type = Type::Unknown;

    // For NativeTriangle: pointer to the shared TriangleMesh (in USM) and
    // the index of this triangle within that mesh.
    const TriangleMesh *triMesh = nullptr;
    int triIndex = 0;

    // Per-primitive material and emitter data (NativeTriangle path).
    Material material;
    Light areaLight;
    MediumInterface mediumInterface;
    bool hasMediumTransition = false;

    // Per-triangle metadata arrays for NativeTriangleMesh path.
    // Length = triMesh->nTriangles, indexed by rayhit.hit.primID.
    // Allocated as USM shared memory (valid on GPU).
    const Material *materials = nullptr;
    const Light *areaLights = nullptr;
    const bool *hasMediumTransitions = nullptr;
    const MediumInterface *mediumInterfaces = nullptr;
    const SyclBatchTriangle *batchTriangles = nullptr;
    int batchTriangleCount = 0;
    const SyclCurvePrimitive *curves = nullptr;
    int curveCount = 0;

    const SyclGPUHitInfo *children = nullptr;
    int childCount = 0;
    Transform renderFromInstance;
    const SyclGPUInstanceInfo *instances = nullptr;
    int instanceCount = 0;
};
#endif  // PBRT_BUILD_SYCL_BACKEND

// EmbreeAccelerationStructure - Uses Embree for ray tracing
class EmbreeAccelerationStructure {
  public:
    struct GeometryData {
        const EmbreeAccelerationStructure *owner = nullptr;
        int primitiveIndex;
        Primitive primitive;
        RTCGeometry geometry = nullptr;
        unsigned int geomID = RTC_INVALID_GEOMETRY_ID;
        bool nativeTriangle = false;
    };

    EmbreeAccelerationStructure(const std::vector<Primitive> &prims);
    ~EmbreeAccelerationStructure();

    pstd::optional<ShapeIntersection> Intersect(const Ray &ray, Float tMax) const;
    bool IntersectP(const Ray &ray, Float tMax) const;
    const Primitive *GetPrimitiveForGeomID(unsigned int geomID) const;
#if defined(PBRT_BUILD_SYCL_BACKEND)
    void SetSYCLUserHitBuffers(ShapeIntersection *hits, int *valid, int size);
    void ClearSYCLUserHitBuffers();
    void StoreSYCLUserHit(unsigned int rayID, const ShapeIntersection &si) const;
    bool HasSYCLGPUTraversal() const {
        return syclTraversable != nullptr && syclTraversalSupported;
    }
    RTCTraversable GetSYCLTraversable() const { return syclTraversable; }
    RTCFeatureFlags GetSYCLFeatureMask() const { return syclFeatureMask; }
    bool HasSYCLUserGeometry() const { return syclHasUserGeometry; }

    // GPU hit-info table: indexed by geomID, allocated in USM shared memory.
    const SyclGPUHitInfo *GetGPUHitInfoTable() const { return gpuHitInfoTable; }
    int GetGPUHitInfoTableSize() const { return gpuHitInfoTableSize; }
#endif

  private:
    EmbreeAccelerationStructure(const std::vector<Primitive> &prims, RTCDevice device,
                                bool allowMotionInstances = true);
#if defined(PBRT_BUILD_SYCL_BACKEND)
    void ConfigureSYCLTriangleFilter(RTCGeometry geometry, const TriangleMesh *mesh,
                                     const std::vector<Primitive> &triangles,
                                     int triangleIndex = -1);
#endif
    struct MeshGroup {
        const TriangleMesh *mesh = nullptr;
        std::vector<int> primIndices;
        std::vector<int> triIndices;
        std::vector<Primitive> trianglePrimitives;
    };
    static void MeshTriangleFilterFunc(const RTCFilterFunctionNArguments *args);
    struct MeshGeomEntry {
        unsigned int geomID;
        int groupIndex;
    };
    struct CurveGroup {
        std::vector<int> primIndices;
        bool ribbon = false;
#if defined(PBRT_BUILD_SYCL_BACKEND)
        SyclCurvePrimitive *syclCurves = nullptr;
#endif
    };
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
    struct MotionInstanceArray {
        std::vector<int> primIndices;
        std::vector<RTCScene> children;
        std::vector<std::array<RTCQuaternionDecomposition, 2>> transforms;
        unsigned int geomID = RTC_INVALID_GEOMETRY_ID;
    };
#endif
#if defined(PBRT_BUILD_SYCL_BACKEND)
    struct UserGroup {
        std::vector<int> primIndices;
        unsigned int geomID = RTC_INVALID_GEOMETRY_ID;
    };
    struct TriangleBatch {
        std::vector<int> primIndices;
        unsigned int geomID = RTC_INVALID_GEOMETRY_ID;
        SyclBatchTriangle *triangles = nullptr;
    };
    struct InstanceArray {
        std::vector<int> primIndices;
        std::vector<const EmbreeAccelerationStructure *> children;
        unsigned int geomID = RTC_INVALID_GEOMETRY_ID;
    };
#endif

    std::vector<Primitive> prims;
    std::vector<GeometryData> geometries;
    std::deque<GeometryData> instanceGeometries;
    std::vector<RTCScene> instanceScenes;
    std::vector<std::unique_ptr<EmbreeAccelerationStructure>> instanceAccelerators;
#if defined(PBRT_BUILD_SYCL_BACKEND)
    std::unordered_map<unsigned int, EmbreeAccelerationStructure *> instanceByGeomID;
#endif
    std::unordered_map<unsigned int, size_t> geomIDToIndex;
    std::vector<MeshGroup> meshGroups;
    std::vector<MeshGeomEntry> meshGeomEntries;
    std::vector<CurveGroup> curveGroups;
    std::unordered_map<unsigned int, size_t> curveGeomToGroup;
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
    std::vector<MotionInstanceArray> motionInstanceArrays;
    std::unordered_map<unsigned int, size_t> motionInstanceGeomToArray;
    mutable std::once_flag motionFallbackOnce;
    mutable std::unique_ptr<BVHAggregate> motionFallback;
    const BVHAggregate &MotionFallback() const;
#endif
#if defined(PBRT_BUILD_SYCL_BACKEND)
    std::vector<UserGroup> syclUserGroups;
    std::unordered_map<unsigned int, size_t> syclUserGeomToGroup;
    std::vector<TriangleBatch> syclTriangleBatches;
    std::unordered_map<unsigned int, size_t> syclTriangleGeomToBatch;
    std::vector<InstanceArray> syclInstanceArrays;
    std::unordered_map<unsigned int, size_t> syclInstanceGeomToArray;
#endif
    bool cpuFiltersEnabled = true;
    RTCDevice device = nullptr;
    RTCScene scene = nullptr;
#if defined(PBRT_BUILD_SYCL_BACKEND)
    RTCTraversable syclTraversable = nullptr;
    RTCFeatureFlags syclFeatureMask = RTC_FEATURE_FLAG_ALL;
    bool syclTraversalSupported = true;
    bool syclHasUserGeometry = false;
    SyclGPUHitInfo *gpuHitInfoTable = nullptr;
    int gpuHitInfoTableSize = 0;
    pstd::vector<void *> gpuPerMeshArrays;  // USM allocations for per-mesh per-tri metadata
    std::vector<void *> syclUserGeometryAllocations;
    ShapeIntersection *syclUserHitBuffer = nullptr;
    int *syclUserHitValidBuffer = nullptr;
    int syclUserHitBufferSize = 0;
#endif
};

// EmbreeAggregate Definition
class EmbreeAggregate {
  public:
    // EmbreeAggregate Public Methods
    EmbreeAggregate(std::vector<Primitive> prims);
    ~EmbreeAggregate();

    static EmbreeAggregate *Create(std::vector<Primitive> prims,
                                   const ParameterDictionary &parameters);

    Bounds3f Bounds() const;
    pstd::optional<ShapeIntersection> Intersect(const Ray &ray, Float tMax) const;
    bool IntersectP(const Ray &ray, Float tMax) const;
    const Primitive *GetPrimitiveForGeomID(unsigned int geomID) const;
#if defined(PBRT_BUILD_SYCL_BACKEND)
    void SetSYCLUserHitBuffers(ShapeIntersection *hits, int *valid, int size) const;
    void ClearSYCLUserHitBuffers() const;
    bool HasSYCLGPUTraversal() const;
    RTCTraversable GetSYCLTraversable() const;
    RTCFeatureFlags GetSYCLFeatureMask() const;
    const SyclGPUHitInfo *GetGPUHitInfoTable() const;
    int GetGPUHitInfoTableSize() const;
    bool HasSYCLUserGeometry() const;
#endif

  private:
    // EmbreeAggregate Private Members
    std::vector<Primitive> primitives;
    std::unique_ptr<EmbreeAccelerationStructure> accelStructure;
    Bounds3f bounds;
};

}  // namespace pbrt

#endif  // PBRT_CPU_EMBREE_H
