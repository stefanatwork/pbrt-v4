// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_GPU_SYCL_IMAGE_H
#define PBRT_GPU_SYCL_IMAGE_H

#include <pbrt/gpu/sycl/device.h>
#include <pbrt/util/image.h>

#include <sycl/ext/oneapi/bindless_images.hpp>

namespace pbrt {

struct SYCLImageLevel {
    pbrt_sycl::ext::oneapi::experimental::sampled_image_handle sampled;
    pbrt_sycl::ext::oneapi::experimental::unsampled_image_handle fetched;
};

const SYCLImageLevel *CreateSYCLImageLevels(pstd::span<const Image> pyramid,
                                            WrapMode wrapMode);
void FreeSYCLImageResources();

}  // namespace pbrt

#endif  // PBRT_GPU_SYCL_IMAGE_H
