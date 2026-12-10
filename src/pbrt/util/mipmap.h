// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_UTIL_MIPMAP_H
#define PBRT_UTIL_MIPMAP_H

#include <pbrt/pbrt.h>

#include <pbrt/util/image.h>
#include <pbrt/util/pstd.h>
#include <pbrt/util/vecmath.h>

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace pbrt {

#ifdef PBRT_BUILD_SYCL_BACKEND
struct SYCLImageLevel;
#endif

// FilterFunction Definition
enum class FilterFunction { Point, Bilinear, Trilinear, EWA };

inline pstd::optional<FilterFunction> ParseFilter(const std::string &f) {
    if (f == "ewa" || f == "EWA")
        return FilterFunction::EWA;
    else if (f == "trilinear")
        return FilterFunction::Trilinear;
    else if (f == "bilinear")
        return FilterFunction::Bilinear;
    else if (f == "point")
        return FilterFunction::Point;
    else
        return {};
}

std::string ToString(FilterFunction f);

// MIPMapFilterOptions Definition
struct MIPMapFilterOptions {
    FilterFunction filter = FilterFunction::EWA;
    Float maxAnisotropy = 8.f;
    bool operator<(MIPMapFilterOptions o) const {
        return std::tie(filter, maxAnisotropy) < std::tie(o.filter, o.maxAnisotropy);
    }
    std::string ToString() const;
};

// MIPMap Definition
class MIPMap {
  public:
    // MIPMap Public Methods
    MIPMap(Image image, const RGBColorSpace *colorSpace, WrapMode wrapMode,
           Allocator alloc, const MIPMapFilterOptions &options);
    static MIPMap *CreateFromFile(const std::string &filename,
                                  const MIPMapFilterOptions &options, WrapMode wrapMode,
                                  ColorEncoding encoding, Allocator alloc);

    template <typename T>
    PBRT_CPU_GPU PBRT_SYCL_DEVICE_FUNCTION
    T Filter(Point2f st, Vector2f dstdx, Vector2f dstdy) const;

    std::string ToString() const;

    PBRT_CPU_GPU Point2i LevelResolution(int level) const {
        CHECK(level >= 0 && level < pyramid.size());
        return pyramid[level].Resolution();
    }
    PBRT_CPU_GPU int Levels() const { return int(pyramid.size()); }
    PBRT_CPU_GPU const RGBColorSpace *GetRGBColorSpace() const { return colorSpace; }
    const Image &GetLevel(int level) const { return pyramid[level]; }

#ifdef PBRT_BUILD_SYCL_BACKEND
    void InitializeSYCLImages();
#endif

  private:
    // MIPMap Private Methods
    template <typename T>
    PBRT_CPU_GPU
    T Texel(int level, Point2i st) const;
    template <typename T>
    PBRT_CPU_GPU
    T Bilerp(int level, Point2f st) const;
    template <typename T>
    PBRT_CPU_GPU
    T EWA(int level, Point2f st, Vector2f dst0, Vector2f dst1) const;

    // MIPMap Private Members
    pstd::vector<Image> pyramid;
    const RGBColorSpace *colorSpace;
    WrapMode wrapMode;
    MIPMapFilterOptions options;
#ifdef PBRT_BUILD_SYCL_BACKEND
    std::once_flag bindlessInit;
    const SYCLImageLevel *bindlessLevels = nullptr;
#endif
};

}  // namespace pbrt

#endif  // PBRT_UTIL_MIPMAP_H
