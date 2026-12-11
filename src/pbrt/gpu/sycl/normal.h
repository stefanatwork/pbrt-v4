// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_GPU_SYCL_NORMAL_H
#define PBRT_GPU_SYCL_NORMAL_H

#include <pbrt/util/image.h>

namespace pbrt {

PBRT_CPU_GPU inline Vector3f SYCLSampleNormalMap(const Image &image, Point2f p) {
    WrapMode2D wrap(WrapMode::Repeat);
    const uint8_t *pixels = image.SYCLLinearRGB8();
    if (!pixels)
        return {image.BilerpChannel(p, 0, wrap), image.BilerpChannel(p, 1, wrap),
                image.BilerpChannel(p, 2, wrap)};

    Point2i resolution = image.Resolution();
    Float x = p[0] * resolution.x - 0.5f, y = p[1] * resolution.y - 0.5f;
    int xi = pstd::floor(x), yi = pstd::floor(y);
    Float dx = x - xi, dy = y - yi;
    Point2i coords[4] = {{xi, yi}, {xi + 1, yi}, {xi, yi + 1}, {xi + 1, yi + 1}};
    Float values[4][3];
    for (int i = 0; i < 4; ++i) {
        RemapPixelCoords(&coords[i], resolution, wrap);
        const uint8_t *texel = pixels + image.PixelOffset(coords[i]);
        for (int c = 0; c < 3; ++c)
            values[i][c] = texel[c] / 255.f;
    }
    Vector3f result;
    for (int c = 0; c < 3; ++c)
        result[c] = ((1 - dx) * (1 - dy) * values[0][c] + dx * (1 - dy) * values[1][c] +
                     (1 - dx) * dy * values[2][c] + dx * dy * values[3][c]);
    return result;
}

}  // namespace pbrt

#endif  // PBRT_GPU_SYCL_NORMAL_H
